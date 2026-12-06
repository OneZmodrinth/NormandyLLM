//! HTTP server compatible with the parts of llama-server's API that clients (Rocky, OpenAI SDKs) use:
//!   GET  /health /props /v1/models
//!   POST /v1/chat/completions (stream + tools + reasoning_content)  /v1/completions  /completion
//!        /apply-template /tokenize /detokenize
//! std only: one thread per connection, one generation at a time (the engine is behind a mutex).

use crate::chat::{self, ChatOpts, Piece, Splitter};
use crate::engine::{Engine, Item, Sampling, Stats};
use crate::json::{obj, Json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct ServerCfg {
    pub host: String,
    pub port: u16,
    pub alias: String,
    pub model_path: String,
    /// chat template / tool-call syntax of the model
    pub family: chat::Family,
    /// recommended sampling from the model file, for requests that set none
    pub sampling: SamplingDefaults,
    /// prompt cache across restarts: file + identity of model and settings (NORMANDY_PROMPT_CACHE_DIR)
    pub prompt_cache: Option<(std::path::PathBuf, String)>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
}

struct Shared {
    engine: Mutex<Engine>,
    cfg: ServerCfg,
    n_ctx: usize,
    backend: String,
    vision: bool,
}

struct Req {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_req(s: &mut TcpStream) -> Result<Req, String> {
    let mut r = BufReader::new(s.try_clone().map_err(|e| e.to_string())?);
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).map_err(|e| e.to_string())?;
    let path = path.split('?').next().unwrap_or("/").to_string();
    Ok(Req { method, path, body })
}

fn respond(s: &mut TcpStream, code: u16, body: &str) {
    let reason = match code { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", 500 => "Internal Server Error", 503 => "Service Unavailable", _ => "OK" };
    let _ = write!(s, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}", body.len());
    let _ = s.flush();
}

fn err_json(msg: &str, code: u16) -> String {
    obj(vec![("error", obj(vec![("code", Json::n(code as f64)), ("message", Json::s(msg)), ("type", Json::s(if code == 400 { "invalid_request_error" } else { "server_error" }))]))]).dump()
}

struct Sse<'a> {
    s: &'a mut TcpStream,
    ok: bool,
}

impl<'a> Sse<'a> {
    fn start(s: &'a mut TcpStream) -> Sse<'a> {
        let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        let _ = s.flush();
        Sse { s, ok: true }
    }
    fn send(&mut self, j: &Json) -> bool {
        if self.ok {
            self.ok = write!(self.s, "data: {}\n\n", j.dump()).is_ok() && self.s.flush().is_ok();
        }
        self.ok
    }
    fn done(&mut self) {
        let _ = write!(self.s, "data: [DONE]\n\n");
        let _ = self.s.flush();
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn sampling_from(b: &Json, default_max: usize, d: &SamplingDefaults) -> Sampling {
    let mut s = Sampling::default();
    let f = |k: &str| b.get(k).and_then(|v| v.num());
    s.temperature = f("temperature").map(|t| t as f32).or(d.temperature).unwrap_or(0.8);
    if let Some(v) = f("top_k").map(|v| v.max(0.0) as usize).or(d.top_k) {
        s.top_k = v;
    }
    if let Some(v) = f("top_p").map(|v| v as f32).or(d.top_p) {
        s.top_p = v;
    }
    if let Some(v) = f("min_p").map(|v| v as f32).or(d.min_p) {
        s.min_p = v;
    }
    if let Some(v) = f("seed") {
        if v >= 0.0 {
            s.seed = v as u64;
        }
    } else {
        s.seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
    }
    s.max_tokens = f("max_tokens").or_else(|| f("max_completion_tokens")).or_else(|| f("n_predict"))
        .filter(|v| *v > 0.0).map(|v| v as usize).unwrap_or(default_max);
    match b.get("stop") {
        Some(Json::Str(x)) => s.stop = vec![x.clone()],
        Some(Json::Arr(a)) => s.stop = a.iter().filter_map(|x| x.str().map(String::from)).collect(),
        _ => {}
    }
    s
}

fn timings(st: &Stats) -> Json {
    let ps = (st.prompt_tokens - st.cached_tokens) as f64;
    obj(vec![("cache_n", Json::n(st.cached_tokens as f64)), ("prompt_n", Json::n(ps)), ("prompt_ms", Json::n(st.prompt_ms)),
             ("prompt_per_second", Json::n(if st.prompt_ms > 0.0 { ps / st.prompt_ms * 1e3 } else { 0.0 })),
             ("predicted_n", Json::n(st.gen_tokens as f64)), ("predicted_ms", Json::n(st.gen_ms)),
             ("predicted_per_second", Json::n(if st.gen_ms > 0.0 { st.gen_tokens as f64 / st.gen_ms * 1e3 } else { 0.0 })),
             ("draft_n", Json::n(st.drafts as f64)), ("draft_n_accepted", Json::n(st.accepted as f64))])
}

/// token stream -> UTF-8 text pieces: incomplete multi-byte sequences and possible beginnings of a stop string are
/// held back; text from a stop string on is dropped
struct Detok {
    pending: Vec<u8>,
    text: String,
    emitted: usize,
    stop: Vec<String>,
    hit_stop: bool,
}

impl Detok {
    fn new(stop: Vec<String>) -> Detok {
        Detok { pending: vec![], text: String::new(), emitted: 0, stop: stop.into_iter().filter(|s| !s.is_empty()).collect(), hit_stop: false }
    }
    fn push(&mut self, bytes: &[u8]) -> String {
        if self.hit_stop {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        let new = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        self.text.push_str(&new);
        let maxlen = self.stop.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut from = self.emitted.saturating_sub(maxlen);
        while !self.text.is_char_boundary(from) {
            from -= 1;
        }
        let mut cut: Option<usize> = None;
        for st in &self.stop {
            if let Some(p) = self.text[from..].find(st.as_str()) {
                cut = Some(cut.map_or(from + p, |c: usize| c.min(from + p)));
            }
        }
        if let Some(c) = cut {
            self.hit_stop = true;
            let c = c.max(self.emitted);
            let out = self.text[self.emitted..c].to_string();
            self.text.truncate(c);
            self.emitted = c;
            return out;
        }
        let mut hold = 0;
        for st in &self.stop {
            for k in (1..st.len().min(self.text.len() - self.emitted + 1)).rev() {
                if self.text.ends_with(&st[..k]) {
                    hold = hold.max(k);
                    break;
                }
            }
        }
        let mut end = self.text.len() - hold;
        while !self.text.is_char_boundary(end) {
            end -= 1;
        }
        if end <= self.emitted {
            return String::new();
        }
        let out = self.text[self.emitted..end].to_string();
        self.emitted = end;
        out
    }
    /// end of generation: everything not emitted yet
    fn finish(&mut self) -> String {
        if self.hit_stop {
            return String::new();
        }
        let out = self.text[self.emitted..].to_string();
        self.emitted = self.text.len();
        out
    }
}

pub fn serve(engine: Engine, cfg: ServerCfg) -> Result<(), String> {
    let n_ctx = engine.n_ctx;
    let backend = engine.backend_name();
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("{addr}: {e}"))?;
    println!("[normandy] listening on http://{addr} (model {}, {backend}, ctx {n_ctx}{})", cfg.alias,
             if engine.spec { ", MTP speculative decoding" } else { "" });
    let vision = engine.has_vision();
    let sh = Arc::new(Shared { engine: Mutex::new(engine), cfg, n_ctx, backend, vision });
    for conn in listener.incoming() {
        let Ok(mut s) = conn else { continue };
        let sh = sh.clone();
        std::thread::spawn(move || {
            let req = match read_req(&mut s) {
                Ok(r) => r,
                Err(_) => return,
            };
            if let Err((code, msg)) = handle(&sh, &req, &mut s) {
                respond(&mut s, code, &err_json(&msg, code));
            }
        });
    }
    Ok(())
}

fn body_json(req: &Req) -> Result<Json, (u16, String)> {
    let t = std::str::from_utf8(&req.body).map_err(|e| (400, e.to_string()))?;
    if t.trim().is_empty() {
        return Ok(Json::Obj(vec![]));
    }
    Json::parse(t).map_err(|e| (400, format!("invalid JSON: {e}")))
}

fn chat_opts(b: &Json, family: chat::Family) -> ChatOpts {
    let mut o = ChatOpts::default();
    o.family = family;
    if family == chat::Family::Qwen4 {
        o.reasoning_effort = String::new(); // the template's default (high)
    }
    let kw = b.get("chat_template_kwargs");
    if let Some(v) = kw.and_then(|k| k.get("enable_thinking")).and_then(|v| v.bool()) {
        o.enable_thinking = v;
    }
    if let Some(v) = kw.and_then(|k| k.get("reasoning_effort")).or_else(|| b.get("reasoning_effort")).and_then(|v| v.str()) {
        o.reasoning_effort = v.to_string();
    }
    if let Some(v) = kw.and_then(|k| k.get("preserve_thinking")).and_then(|v| v.bool()) {
        o.preserve_thinking = Some(v);
    }
    if let Some(v) = b.get("add_generation_prompt").and_then(|v| v.bool()) {
        o.add_generation_prompt = v;
    }
    o
}

fn handle(sh: &Shared, req: &Req, s: &mut TcpStream) -> Result<(), (u16, String)> {
    match (req.method.as_str(), req.path.as_str()) {
        ("OPTIONS", _) => {
            let _ = write!(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            Ok(())
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            respond(s, 200, &obj(vec![("status", Json::s("ok"))]).dump());
            Ok(())
        }
        ("GET", "/props") => {
            let j = obj(vec![
                ("default_generation_settings", obj(vec![("n_ctx", Json::n(sh.n_ctx as f64))])),
                ("n_ctx", Json::n(sh.n_ctx as f64)),
                ("total_slots", Json::n(1.0)),
                ("model_path", Json::s(&sh.cfg.model_path)),
                ("model_alias", Json::s(&sh.cfg.alias)),
                ("modalities", obj(vec![("vision", Json::Bool(sh.vision)), ("audio", Json::Bool(false))])),
                ("build_info", Json::s(&format!("normandy {} ({})", env!("CARGO_PKG_VERSION"), sh.backend))),
            ]);
            respond(s, 200, &j.dump());
            Ok(())
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let j = obj(vec![("object", Json::s("list")), ("data", Json::Arr(vec![obj(vec![("id", Json::s(&sh.cfg.alias)),
                ("object", Json::s("model")), ("owned_by", Json::s("normandy")), ("created", Json::n(now() as f64))])]))]);
            respond(s, 200, &j.dump());
            Ok(())
        }
        ("POST", "/apply-template") => {
            let b = body_json(req)?;
            let msgs = b.get("messages").and_then(|m| m.arr()).ok_or((400, "messages required".to_string()))?;
            let (p, _) = chat::render(msgs, b.get("tools").and_then(|t| t.arr()), &chat_opts(&b, sh.cfg.family)).map_err(|e| (400, e))?;
            respond(s, 200, &obj(vec![("prompt", Json::s(&p))]).dump());
            Ok(())
        }
        ("POST", "/cache/save") => {
            // before a restart (Rocky's core stops): the prompt cache into a file, loaded again at the next start
            let Some((path, tag)) = sh.cfg.prompt_cache.clone() else {
                return Err((404, "no prompt cache directory configured (NORMANDY_PROMPT_CACHE_DIR)".into()));
            };
            let cap = std::env::var("NORMANDY_PROMPT_CACHE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4096) << 20;
            let t = std::time::Instant::now();
            // a request still running (e.g. a long prompt whose client is already gone): stop it, keep what is valid
            let mut e = match sh.engine.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    crate::engine::CANCEL.store(true, std::sync::atomic::Ordering::Relaxed);
                    sh.engine.lock().unwrap_or_else(|p| p.into_inner())
                }
            };
            crate::engine::CANCEL.store(false, std::sync::atomic::Ordering::Relaxed);
            let (n, b) = e.save_cache(&path, &tag, cap).map_err(|x| (500, x))?;
            eprintln!("[normandy] prompt cache: {n} entries ({} MB) saved in {:.1?}", b >> 20, t.elapsed());
            respond(s, 200, &obj(vec![("entries", Json::n(n as f64)), ("bytes", Json::n(b as f64)),
                                      ("ms", Json::n(t.elapsed().as_millis() as f64))]).dump());
            Ok(())
        }
        ("POST", "/tokenize") => {
            let b = body_json(req)?;
            let text = b.get("content").and_then(|c| c.str()).unwrap_or("");
            let e = sh.engine.lock().unwrap();
            let ids = e.tok.encode(text, true);
            respond(s, 200, &obj(vec![("tokens", Json::Arr(ids.iter().map(|&i| Json::n(i as f64)).collect()))]).dump());
            Ok(())
        }
        ("POST", "/detokenize") => {
            let b = body_json(req)?;
            let ids: Vec<u32> = b.get("tokens").and_then(|t| t.arr()).unwrap_or(&[]).iter().filter_map(|x| x.num()).map(|x| x as u32).collect();
            let e = sh.engine.lock().unwrap();
            respond(s, 200, &obj(vec![("content", Json::s(&e.tok.decode(&ids)))]).dump());
            Ok(())
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => chat_completions(sh, req, s),
        ("POST", "/completion") | ("POST", "/completions") => completion(sh, req, s, false),
        ("POST", "/v1/completions") => completion(sh, req, s, true),
        _ => Err((404, format!("{} {} not found", req.method, req.path))),
    }
}

fn chat_completions(sh: &Shared, req: &Req, s: &mut TcpStream) -> Result<(), (u16, String)> {
    let b = body_json(req)?;
    let msgs = b.get("messages").and_then(|m| m.arr()).ok_or((400, "messages required".to_string()))?;
    let tools = b.get("tools").and_then(|t| t.arr());
    let opts = chat_opts(&b, sh.cfg.family);
    let (prompt, images) = chat::render(msgs, tools, &opts).map_err(|e| (400, e))?;
    if !images.is_empty() && !sh.vision {
        return Err((400, "image input is not supported: this model is loaded without a vision encoder (start it with --mmproj)".into()));
    }
    let stream = b.get("stream").and_then(|v| v.bool()).unwrap_or(false);
    let include_usage = b.path(&["stream_options", "include_usage"]).and_then(|v| v.bool()).unwrap_or(false);
    let samp = sampling_from(&b, sh.n_ctx, &sh.cfg.sampling);
    let mut e = sh.engine.lock().unwrap();
    let ids = e.tok.encode(&prompt, true);
    // <|image_pad|> placeholders -> the images' embedding rows, in order
    let mut items: Vec<Item> = Vec::with_capacity(ids.len());
    {
        let pad = e.tok.token_id("<|image_pad|>");
        let mut next_img = 0;
        for &t in &ids {
            if Some(t) == pad && next_img < images.len() {
                let bytes = crate::image::data_url_bytes(&images[next_img]).map_err(|er| (400, format!("image {}: {er}", next_img + 1)))?;
                items.push(e.image_item(&bytes).map_err(|er| (400, format!("image {}: {er}", next_img + 1)))?);
                next_img += 1;
            } else {
                items.push(Item::Tok(t));
            }
        }
    }
    let id = format!("chatcmpl-{}", now());
    let created = now() as f64;
    let model = sh.cfg.alias.clone();
    let chunk = |delta: Json, finish: Json| -> Json {
        obj(vec![("id", Json::s(&id)), ("object", Json::s("chat.completion.chunk")), ("created", Json::n(created)), ("model", Json::s(&model)),
                 ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("delta", delta), ("finish_reason", finish)])]))])
    };
    // Qwen4 with effort "off" pre-fills an empty think block (even when enable_thinking was not turned off)
    let thinking = match opts.family {
        chat::Family::Qwen4 => chat::qwen4_effort(&opts).map(|e| e != "off").unwrap_or(true),
        _ => opts.enable_thinking,
    };
    let mut sp = Splitter::new(thinking);
    let mut det = Detok::new(samp.stop.clone());
    let tokr: *const crate::tokenizer::Tokenizer = &e.tok;
    let mut sse = if stream { Some(Sse::start(s)) } else { None };
    if let Some(x) = sse.as_mut() {
        x.send(&chunk(obj(vec![("role", Json::s("assistant")), ("content", Json::Null)]), Json::Null));
    }
    let mut pieces: Vec<Piece> = vec![];
    let mut alive = true;
    let stats = {
        let mut on_tok = |t: u32| -> bool {
            let text = det.push(&unsafe { &*tokr }.token_bytes(t));
            if !text.is_empty() {
                sp.push(&text, &mut pieces);
            }
            if let Some(x) = sse.as_mut() {
                for p in pieces.drain(..) {
                    let d = match p {
                        Piece::Reasoning(r) => obj(vec![("reasoning_content", Json::s(&r))]),
                        Piece::Content(c) => obj(vec![("content", Json::s(&c))]),
                    };
                    alive = x.send(&chunk(d, Json::Null));
                }
            }
            alive && !det.hit_stop
        };
        e.generate_items(&items, &samp, &mut on_tok).map_err(|er| (500, er))?
    };
    let rest = det.finish();
    if !rest.is_empty() {
        sp.push(&rest, &mut pieces);
    }
    sp.finish(&mut pieces);
    let calls = chat::parse_tool_calls(&sp.tool_text, tools);
    let finish = if !calls.is_empty() { "tool_calls" } else if det.hit_stop { "stop" } else { stats.finish };
    let usage = obj(vec![("prompt_tokens", Json::n(stats.prompt_tokens as f64)), ("completion_tokens", Json::n(stats.gen_tokens as f64)),
                         ("total_tokens", Json::n((stats.prompt_tokens + stats.gen_tokens) as f64)),
                         ("prompt_tokens_details", obj(vec![("cached_tokens", Json::n(stats.cached_tokens as f64))]))]);
    let call_json: Vec<Json> = calls.iter().enumerate().map(|(i, c)| chat::tool_call_json(i, &format!("call_{}_{i}", now()), c)).collect();
    if let Some(mut x) = sse {
        for p in pieces.drain(..) {
            let d = match p {
                Piece::Reasoning(r) => obj(vec![("reasoning_content", Json::s(&r))]),
                Piece::Content(c) => obj(vec![("content", Json::s(&c))]),
            };
            x.send(&chunk(d, Json::Null));
        }
        if !call_json.is_empty() {
            x.send(&chunk(obj(vec![("tool_calls", Json::Arr(call_json.clone()))]), Json::Null));
        }
        let mut last = chunk(obj(vec![]), Json::s(finish));
        if let Json::Obj(o) = &mut last {
            o.push(("timings".into(), timings(&stats)));
        }
        x.send(&last);
        if include_usage {
            x.send(&obj(vec![("id", Json::s(&id)), ("object", Json::s("chat.completion.chunk")), ("created", Json::n(created)),
                             ("model", Json::s(&model)), ("choices", Json::Arr(vec![])), ("usage", usage)]));
        }
        x.done();
        return Ok(());
    }
    let mut msg = vec![("role", Json::s("assistant")), ("content", if sp.content.is_empty() && !call_json.is_empty() { Json::Null } else { Json::s(&sp.content) })];
    if !sp.reasoning.is_empty() {
        msg.push(("reasoning_content", Json::s(&sp.reasoning)));
    }
    if !call_json.is_empty() {
        msg.push(("tool_calls", Json::Arr(call_json)));
    }
    let j = obj(vec![("id", Json::s(&id)), ("object", Json::s("chat.completion")), ("created", Json::n(created)), ("model", Json::s(&model)),
                     ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("message", obj(msg)), ("finish_reason", Json::s(finish))])])),
                     ("usage", usage), ("timings", timings(&stats))]);
    respond(s, 200, &j.dump());
    Ok(())
}

/// llama-server's native /completion (and OpenAI /v1/completions): raw prompt text or token ids
fn completion(sh: &Shared, req: &Req, s: &mut TcpStream, openai: bool) -> Result<(), (u16, String)> {
    let b = body_json(req)?;
    let samp = sampling_from(&b, if openai { 16 } else { sh.n_ctx }, &sh.cfg.sampling);
    let stream = b.get("stream").and_then(|v| v.bool()).unwrap_or(false);
    let mut e = sh.engine.lock().unwrap();
    let ids: Vec<u32> = match b.get("prompt") {
        Some(Json::Str(p)) => e.tok.encode(p, true),
        Some(Json::Arr(a)) => a.iter().filter_map(|x| x.num()).map(|x| x as u32).collect(),
        _ => return Err((400, "prompt required".into())),
    };
    let tokr: *const crate::tokenizer::Tokenizer = &e.tok;
    let mut det = Detok::new(samp.stop.clone());
    let mut sse = if stream { Some(Sse::start(s)) } else { None };
    let mut alive = true;
    let stats = {
        let mut on_tok = |t: u32| -> bool {
            let text = det.push(&unsafe { &*tokr }.token_bytes(t));
            if let Some(x) = sse.as_mut() {
                if !text.is_empty() {
                    let j = if openai {
                        obj(vec![("object", Json::s("text_completion")), ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("text", Json::s(&text)), ("finish_reason", Json::Null)])]))])
                    } else {
                        obj(vec![("content", Json::s(&text)), ("stop", Json::Bool(false))])
                    };
                    alive = x.send(&j);
                }
            }
            alive && !det.hit_stop
        };
        e.generate(&ids, &samp, &mut on_tok).map_err(|er| (500, er))?
    };
    let stop_type = if det.hit_stop { "word" } else if stats.finish == "stop" { "eos" } else { "limit" };
    let rest = det.finish();
    if let (Some(x), false) = (sse.as_mut(), rest.is_empty()) {
        x.send(&if openai {
            obj(vec![("object", Json::s("text_completion")), ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("text", Json::s(&rest)), ("finish_reason", Json::Null)])]))])
        } else {
            obj(vec![("content", Json::s(&rest)), ("stop", Json::Bool(false))])
        });
    }
    if let Some(mut x) = sse {
        let j = if openai {
            obj(vec![("object", Json::s("text_completion")), ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("text", Json::s("")),
                     ("finish_reason", Json::s(if stop_type == "limit" { "length" } else { "stop" }))])]))])
        } else {
            obj(vec![("content", Json::s("")), ("stop", Json::Bool(true)), ("stop_type", Json::s(stop_type)), ("timings", timings(&stats)),
                     ("tokens_predicted", Json::n(stats.gen_tokens as f64)), ("tokens_evaluated", Json::n(stats.prompt_tokens as f64))])
        };
        x.send(&j);
        x.done();
        return Ok(());
    }
    let j = if openai {
        obj(vec![("object", Json::s("text_completion")), ("model", Json::s(&sh.cfg.alias)),
                 ("choices", Json::Arr(vec![obj(vec![("index", Json::n(0.0)), ("text", Json::s(&det.text)),
                     ("finish_reason", Json::s(if stop_type == "limit" { "length" } else { "stop" }))])])),
                 ("usage", obj(vec![("prompt_tokens", Json::n(stats.prompt_tokens as f64)), ("completion_tokens", Json::n(stats.gen_tokens as f64))]))])
    } else {
        obj(vec![("content", Json::s(&det.text)), ("stop", Json::Bool(true)), ("stop_type", Json::s(stop_type)), ("stopped_eos", Json::Bool(stop_type == "eos")),
                 ("tokens_predicted", Json::n(stats.gen_tokens as f64)), ("tokens_evaluated", Json::n(stats.prompt_tokens as f64)), ("timings", timings(&stats))])
    };
    respond(s, 200, &j.dump());
    Ok(())
}
