//! Text generation on top of a model backend: prompt cache (prefix reuse with a state snapshot at the end of the
//! previous prompt, needed because the recurrent DeltaNet state cannot be rewound), sampling, MTP speculative
//! decoding (exact: a draft is accepted only if the target model's own sample equals it).

use crate::gguf::Gguf;
use crate::models::qwen35::{Model, State};
use crate::models::qwen35_gpu::{GpuModel, GpuState};
use crate::models::vision::ImageEmb;
use crate::tokenizer::Tokenizer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// set by the server (e.g. /cache/save before a restart): the running prompt is dropped, the running answer ends early
pub static CANCEL: AtomicBool = AtomicBool::new(false);

/// prompt element: a token, or an image (its rows of input embeddings) with a content key for the prompt cache
#[derive(Clone)]
pub enum Item {
    Tok(u32),
    Img(Arc<ImageEmb>, u32),
}

/// cache key of every input row (image rows get keys with the top bit set, derived from the image content)
pub fn item_keys(items: &[Item]) -> Vec<u32> {
    let mut k = vec![];
    for it in items {
        match it {
            Item::Tok(t) => k.push(*t),
            Item::Img(e, key) => {
                for i in 0..(e.nx * e.ny) as u32 {
                    k.push(0x8000_0000 | (key.wrapping_add(i.wrapping_mul(0x9E37_79B9)) & 0x7FFF_FFFF));
                }
            }
        }
    }
    k
}

fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub enum Backend {
    Gpu(Box<GpuModel>, Box<GpuState>),
    Cpu(Box<Model>, Box<State>, Vec<Option<Box<State>>>),
}

#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub max_tokens: usize,
    pub stop: Vec<String>,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 0x9e3779b97f4a7c15, max_tokens: 4096, stop: vec![] }
    }
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x2545F4914F6CDD1D | 1)
    }
    pub fn f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

/// sample one token from logits with temperature / top-k / top-p / min-p
pub fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> u32 {
    if s.temperature <= 0.0 {
        return argmax(logits);
    }
    // candidates: top-k (default 64 to keep the sort small; the tail has no mass after top-p/min-p anyway)
    let k = if s.top_k == 0 { 64 } else { s.top_k.min(logits.len()) };
    let mut idx: Vec<u32> = Vec::with_capacity(k + 1);
    let mut thr = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if idx.len() < k || v > thr {
            idx.push(i as u32);
            if idx.len() > 2 * k {
                idx.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
                idx.truncate(k);
                thr = logits[idx[k - 1] as usize];
            }
        }
    }
    idx.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    idx.truncate(k);
    let mx = logits[idx[0] as usize];
    let mut p: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - mx) / s.temperature).exp()).collect();
    let sum: f32 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= sum);
    // min-p
    if s.min_p > 0.0 {
        let cut = p[0] * s.min_p;
        let n = p.iter().take_while(|&&x| x >= cut).count().max(1);
        p.truncate(n);
    }
    // top-p
    if s.top_p < 1.0 {
        let mut c = 0.0;
        let mut n = p.len();
        for (i, &x) in p.iter().enumerate() {
            c += x;
            if c >= s.top_p {
                n = i + 1;
                break;
            }
        }
        p.truncate(n);
    }
    let sum: f32 = p.iter().sum();
    let mut r = rng.f32() * sum;
    for (i, &x) in p.iter().enumerate() {
        r -= x;
        if r <= 0.0 {
            return idx[i];
        }
    }
    idx[p.len() - 1]
}

pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_ms: f64,
    pub gen_tokens: usize,
    pub gen_ms: f64,
    pub drafts: usize,
    pub accepted: usize,
    pub finish: &'static str, // "stop" | "length"
}

pub struct Engine {
    pub be: Backend,
    pub tok: Tokenizer,
    pub n_ctx: usize,
    pub spec: bool,
    pub max_draft: usize,
    pub pmin: f32,
    /// tokens represented by the current state
    tokens: Vec<u32>,
    /// prompt cache checkpoints: tokens they represent (+ the logits after them for the end-of-prompt one)
    ckpt: Vec<Option<(Vec<u32>, Option<Vec<f32>>)>>,
    im_start: Option<u32>,
    end_think: Option<u32>,
    /// encoded images by content hash (chat clients resend the whole history every turn)
    images: Vec<(u64, Arc<ImageEmb>)>,
    /// prompt cache in host RAM (LRU): turn checkpoints that other requests pushed out of the GPU state
    host: Vec<(Vec<u32>, crate::models::qwen35_gpu::HostState)>,
    host_budget: usize,
}

/// checkpoint slots: start of the last turn of the previous prompt, end of the previous prompt, end of thinking during decode
const CK_TURN: usize = 0;
const CK_END: usize = 1;
const CK_GEN: usize = 2;

impl Engine {
    pub fn new(g: &'static Gguf, n_ctx: usize, cpu: bool, spec: bool) -> Result<Engine, String> {
        Self::new_with(g, n_ctx, cpu, spec, None)
    }

    pub fn new_with(g: &'static Gguf, n_ctx: usize, cpu: bool, spec: bool, mmproj: Option<&'static Gguf>) -> Result<Engine, String> {
        let tok = Tokenizer::from_gguf(g)?;
        let gpu_ok = !cpu && crate::cuda::device_count() > 0;
        if mmproj.is_some() && !gpu_ok {
            eprintln!("[normandy] vision needs the GPU backend: images are disabled");
        }
        let be = if gpu_ok {
            let mut m = GpuModel::load_with(g, n_ctx, mmproj)?;
            m.spec = spec;
            let st = m.new_state()?;
            Backend::Gpu(Box::new(m), Box::new(st))
        } else {
            let m = Model::load(g)?;
            let st = m.new_state();
            Backend::Cpu(Box::new(m), Box::new(st), vec![None; crate::models::qwen35_gpu::PS_SLOTS])
        };
        let spec = spec && matches!(&be, Backend::Gpu(m, _) if m.has_mtp());
        let mut be = be;
        if let Backend::Gpu(m, _) = &mut be {
            // drafts over the frequent tokens (low ids of the byte-level BPE vocab) + the special tokens at the end
            let k: usize = std::env::var("NORMANDY_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(98304);
            let first_special = tok.token_type.iter().enumerate().skip(k).find(|(_, &t)| t == 3 || t == 4).map(|(i, _)| i);
            if k > 0 && k < m.cfg.n_vocab {
                if let Some(st) = first_special.filter(|&s| m.cfg.n_vocab - s <= 4096) {
                    m.draft_vocab = Some((k, st));
                }
            }
        }
        let n_ctx = match &be { Backend::Gpu(m, _) => m.max_ctx, _ => n_ctx };
        let max_draft = match &be { Backend::Gpu(m, _) => m.max_draft, _ => 1 };
        let pmin = std::env::var("NORMANDY_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.65);
        let im_start = tok.token_id("<|im_start|>");
        let end_think = tok.token_id("</think>");
        let host_budget = std::env::var("NORMANDY_CACHE_RAM_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(8192) << 20;
        Ok(Engine { be, tok, n_ctx, spec, max_draft, pmin, tokens: vec![], ckpt: vec![None; crate::models::qwen35_gpu::PS_SLOTS], im_start, end_think, images: vec![], host: vec![], host_budget })
    }

    pub fn backend_name(&self) -> String {
        match &self.be {
            Backend::Gpu(m, _) => format!("cuda ({})", m.devs.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(" + ")),
            Backend::Cpu(..) => format!("cpu ({} threads)", crate::linalg::n_threads()),
        }
    }

    pub fn has_vision(&self) -> bool {
        matches!(&self.be, Backend::Gpu(m, _) if m.vision.is_some())
    }

    /// decode + encode an image (LRU-cached by content)
    pub fn image_item(&mut self, bytes: &[u8]) -> Result<Item, String> {
        let h = fnv(bytes);
        if let Some(pos) = self.images.iter().position(|(k, _)| *k == h) {
            let entry = self.images.remove(pos);
            let emb = entry.1.clone();
            self.images.push(entry);
            return Ok(Item::Img(emb, h as u32));
        }
        let Backend::Gpu(m, _) = &mut self.be else { return Err("images need the GPU backend".into()) };
        let img = crate::image::decode(bytes)?;
        let t = std::time::Instant::now();
        let e = Arc::new(m.encode_image(&img)?);
        eprintln!("[normandy] image {}x{} -> {}x{} tokens in {:.0?}", img.w, img.h, e.nx, e.ny, t.elapsed());
        if self.images.len() >= 64 {
            self.images.remove(0);
        }
        self.images.push((h, e.clone()));
        Ok(Item::Img(e, h as u32))
    }

    fn n_vocab(&self) -> usize {
        match &self.be {
            Backend::Gpu(m, _) => m.cfg.n_vocab,
            Backend::Cpu(m, _, _) => m.cfg.n_vocab,
        }
    }

    fn forward(&mut self, toks: &[u32]) -> Result<Vec<f32>, String> {
        match &mut self.be {
            Backend::Gpu(m, st) => {
                // long prompts in pieces, so a cancel does not wait for the whole prompt (same result as one call)
                let mut logits = vec![];
                for part in toks.chunks(1024) {
                    if CANCEL.load(Ordering::Relaxed) {
                        return Err("cancelled".into());
                    }
                    logits = m.forward(st, part)?;
                }
                Ok(logits)
            }
            Backend::Cpu(m, st, _) => {
                let h = m.forward(st, toks, None);
                let d = m.cfg.n_embd;
                Ok(m.logits(&h[(toks.len() - 1) * d..], 1))
            }
        }
    }

    /// run rows [a, b) of the prompt (tokens / image rows) through the model; logits after the last one
    fn forward_range(&mut self, items: &[Item], a: usize, b: usize) -> Result<Vec<f32>, String> {
        let mut logits = vec![];
        let mut row = 0usize; // first row of the current item
        let mut toks: Vec<u32> = vec![];
        for it in items {
            let n = match it { Item::Tok(_) => 1, Item::Img(e, _) => e.nx * e.ny };
            let (lo, hi) = (a.max(row), b.min(row + n));
            if lo < hi {
                match it {
                    Item::Tok(t) => toks.push(*t),
                    Item::Img(e, _) => {
                        if !toks.is_empty() {
                            logits = self.forward(&std::mem::take(&mut toks))?;
                        }
                        let Backend::Gpu(m, st) = &mut self.be else { return Err("images need the GPU backend".into()) };
                        let d = e.rows.len() / (e.nx * e.ny);
                        // M-RoPE: t = p0, h = p0 + row, w = p0 + column (p0 = rope position of the image's first row)
                        let p0 = (st.pos - (lo - row)) as i64 + st.rope_delta;
                        let mut p3 = Vec::with_capacity((hi - lo) * 3);
                        for i in lo - row..hi - row {
                            p3.extend_from_slice(&[p0 as i32, (p0 + (i / e.nx) as i64) as i32, (p0 + (i % e.nx) as i64) as i32]);
                        }
                        logits = m.forward_embd(st, &e.rows[(lo - row) * d..(hi - row) * d], Some(&p3), 1)?;
                        if hi == row + n {
                            // the image takes max(w, h) positions for w * h rows
                            st.rope_delta += e.nx.max(e.ny) as i64 - (e.nx * e.ny) as i64;
                        }
                    }
                }
            }
            row += n;
        }
        if !toks.is_empty() {
            logits = self.forward(&toks)?;
        }
        Ok(logits)
    }

    fn reset(&mut self) -> Result<(), String> {
        match &mut self.be {
            Backend::Gpu(m, st) => m.reset(st)?,
            Backend::Cpu(m, st, _) => **st = m.new_state(),
        }
        self.tokens.clear();
        Ok(())
    }

    /// device checkpoint -> host RAM cache (evicting the oldest entries beyond the budget)
    fn save_host(&mut self, slot: usize) -> Result<(), String> {
        let Some((keys, _)) = self.ckpt[slot].clone() else { return Ok(()) };
        let Backend::Gpu(m, st) = &mut self.be else { return Ok(()) };
        let t = std::time::Instant::now();
        if let Some(h) = m.ckpt_to_host(st, slot)? {
            let b = h.bytes();
            if b > self.host_budget {
                return Ok(());
            }
            self.host.retain(|(k, _)| *k != keys);
            self.host.push((keys.clone(), h));
            while self.host.iter().map(|(_, h)| h.bytes()).sum::<usize>() > self.host_budget {
                self.host.remove(0);
            }
            eprintln!("[normandy] prompt cache: {} tokens -> RAM ({} MB, {:.0?})", keys.len(), b >> 20, t.elapsed());
        }
        Ok(())
    }

    /// Prompt cache across restarts: the current conversation's turn checkpoint and the RAM entries (newest first, at
    /// most `cap` bytes) go into one file; `tag` names model + settings, so a file never meets another model.
    /// Returns (entries, bytes).
    pub fn save_cache(&mut self, path: &std::path::Path, tag: &str, cap: usize) -> Result<(usize, usize), String> {
        use crate::models::qwen35_gpu::pc;
        use std::io::Write;
        if !matches!(self.be, Backend::Gpu(..)) {
            return Ok((0, 0));
        }
        let best_slot = [CK_GEN, CK_END, CK_TURN].into_iter()
            .filter_map(|slot| self.ckpt[slot].as_ref().map(|(t, _)| (slot, t.len())))
            .max_by_key(|&(_, len)| len)
            .map(|(slot, _)| slot);
        if let Some(slot) = best_slot {
            if let Some((t, _)) = &self.ckpt[slot] {
                if !self.host.iter().any(|(k, _)| k == t) {
                    self.save_host(slot)?;
                }
            }
        }
        let tmp = path.with_extension("tmp");
        let f = std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        let mut picked: Vec<(&Vec<u32>, &crate::models::qwen35_gpu::HostState)> = vec![];
        let mut total = 0usize;
        for (k, h) in self.host.iter().rev() {
            // Skip older strict prefixes of a newer turn already picked for the same conversation
            if picked.iter().any(|(pk, _)| pk.len() > k.len() && pk.starts_with(k)) {
                continue;
            }
            if total + h.bytes() > cap {
                continue;
            }
            total += h.bytes();
            picked.push((k, h));
        }
        let io = |e: std::io::Error| e.to_string();
        w.write_all(b"NMDPC001").map_err(io)?;
        pc::bytes(&mut w, tag.as_bytes()).map_err(io)?;
        pc::u(&mut w, picked.len() as u64).map_err(io)?;
        for (k, h) in &picked {
            pc::u32s(&mut w, k).map_err(io)?;
            h.write_to(&mut w).map_err(io)?;
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok((picked.len(), total))
    }

    /// the counterpart of save_cache: entries of a matching file go into the RAM prompt cache. Returns (entries, bytes).
    pub fn load_cache(&mut self, path: &std::path::Path, tag: &str) -> Result<(usize, usize), String> {
        use crate::models::qwen35_gpu::{pc, HostState};
        use std::io::Read;
        if !matches!(self.be, Backend::Gpu(..)) {
            return Ok((0, 0));
        }
        let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut r = std::io::BufReader::with_capacity(8 << 20, f);
        let io = |e: std::io::Error| e.to_string();
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(io)?;
        if &magic != b"NMDPC001" || pc::rbytes(&mut r).map_err(io)? != tag.as_bytes() {
            return Err("prompt cache file of another model or version".into());
        }
        let n = pc::ru(&mut r).map_err(io)? as usize;
        let mut got = vec![];
        for _ in 0..n {
            let k = pc::ru32s(&mut r).map_err(io)?;
            let h = HostState::read_from(&mut r).map_err(io)?;
            got.push((k, h));
        }
        // the file is newest first: pick within the RAM budget in that order, then add oldest first (newest ends last)
        let mut bytes = 0;
        let mut keep = vec![];
        for (k, h) in got {
            if bytes + h.bytes() <= self.host_budget {
                bytes += h.bytes();
                keep.push((k, h));
            }
        }
        let cnt = keep.len();
        for (k, h) in keep.into_iter().rev() {
            self.host.retain(|(x, _)| *x != k);
            self.host.push((k, h));
        }
        Ok((cnt, bytes))
    }

    fn save_ckpt(&mut self, slot: usize, logits: Option<Vec<f32>>) -> Result<(), String> {
        match &mut self.be {
            Backend::Gpu(m, st) => m.save_prompt(st, slot)?,
            Backend::Cpu(_, st, snap) => snap[slot] = Some(st.clone()),
        }
        self.ckpt[slot] = Some((self.tokens.clone(), logits));
        Ok(())
    }

    fn restore_ckpt(&mut self, slot: usize) -> Result<bool, String> {
        let ok = match &mut self.be {
            Backend::Gpu(m, st) => m.restore_prompt(st, slot)?,
            Backend::Cpu(_, st, snap) => match &snap[slot] {
                Some(s) => {
                    **st = (**s).clone();
                    true
                }
                None => false,
            },
        };
        if ok {
            self.tokens = self.ckpt[slot].as_ref().unwrap().0.clone();
        }
        Ok(ok)
    }

    /// Bring the state to `items`, reusing the current state or a checkpoint whose rows are a prefix of it.
    /// Returns (logits after the last prompt row, number of reused rows).
    pub fn prefill(&mut self, items: &[Item]) -> Result<(Vec<f32>, usize), String> {
        let r = self.prefill_inner(items);
        if r.is_err() {
            // the state may be half way through the prompt: never reuse it directly, only the checkpoints / RAM cache
            self.tokens.clear();
        }
        r
    }

    fn prefill_inner(&mut self, items: &[Item]) -> Result<(Vec<f32>, usize), String> {
        let prompt = item_keys(items);
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() + 1 >= self.n_ctx {
            return Err(format!("the prompt ({} tokens) does not fit into the context ({} tokens)", prompt.len(), self.n_ctx));
        }
        let is_prefix = |a: &[u32], b: &[u32]| a.len() > b.len() && a[..b.len()] == *b;
        // identical to the last prompt (regenerate): its end checkpoint has the logits
        if let Some((t, Some(lg))) = &self.ckpt[CK_END] {
            if *t == prompt {
                let lg = lg.clone();
                if self.restore_ckpt(CK_END)? {
                    return Ok((lg, prompt.len()));
                }
            }
        }
        // the last turn's checkpoint is about to be lost (this request does not continue it, e.g. a background job
        // between two chat turns): keep it in RAM
        if let Some((t, _)) = &self.ckpt[CK_TURN] {
            if t.len() >= 256 && !is_prefix(&prompt, t) && !self.host.iter().any(|(k, _)| k == t) {
                self.save_host(CK_TURN)?;
            }
        }
        // best reuse on the GPU vs. in RAM
        let dev_best = if !self.tokens.is_empty() && is_prefix(&prompt, &self.tokens) { self.tokens.len() } else {
            self.ckpt.iter().filter_map(|c| c.as_ref()).filter(|(t, _)| !t.is_empty() && is_prefix(&prompt, t)).map(|(t, _)| t.len()).max().unwrap_or(0)
        };
        let host_best = self.host.iter().enumerate().filter(|(_, (k, _))| is_prefix(&prompt, k)).max_by_key(|(_, (k, _))| k.len()).map(|(i, (k, _))| (i, k.len()));
        let mut cached = 0;
        if let Some((hi, hl)) = host_best.filter(|&(_, hl)| hl > dev_best + 64) {
            let entry = self.host.remove(hi);
            let t = std::time::Instant::now();
            if let Backend::Gpu(m, st) = &mut self.be {
                m.host_to_state(st, &entry.1)?;
            }
            eprintln!("[normandy] prompt cache: {} tokens <- RAM ({:.0?})", hl, t.elapsed());
            self.tokens = entry.0.clone();
            self.ckpt = vec![None; crate::models::qwen35_gpu::PS_SLOTS];
            self.host.push(entry); // most recently used
            cached = hl;
        } else if !self.tokens.is_empty() && is_prefix(&prompt, &self.tokens) {
            cached = self.tokens.len();
        } else {
            let best = (0..self.ckpt.len())
                .filter(|&k| matches!(&self.ckpt[k], Some((t, _)) if !t.is_empty() && is_prefix(&prompt, t)))
                .max_by_key(|&k| self.ckpt[k].as_ref().unwrap().0.len());
            match best {
                Some(k) if self.restore_ckpt(k)? => cached = self.tokens.len(),
                _ => self.reset()?,
            }
        }
        // rows from `cached` on get rewritten: checkpoints beyond that point lose their KV rows
        for c in self.ckpt.iter_mut() {
            if matches!(c, Some((t, _)) if t.len() > cached) {
                *c = None;
            }
        }
        // checkpoint at the start of the last turn (before the last <|im_start|>): the next request usually repeats
        // everything up to there and re-renders the rest (assistant turn with reasoning / tool calls)
        let cut = self.im_start.and_then(|im| prompt.iter().rposition(|&t| t == im)).filter(|&c| c > cached);
        if let Some(cut) = cut {
            self.forward_range(items, cached, cut)?;
            self.tokens = prompt[..cut].to_vec();
            self.save_ckpt(CK_TURN, None)?;
            let logits = self.forward_range(items, cut, prompt.len())?;
            self.tokens = prompt.to_vec();
            self.save_ckpt(CK_END, Some(logits.clone()))?;
            return Ok((logits, cached));
        }
        let logits = self.forward_range(items, cached, prompt.len())?;
        self.tokens = prompt.to_vec();
        self.save_ckpt(CK_END, Some(logits.clone()))?;
        Ok((logits, cached))
    }

    /// Generate after `prompt`; `on_token(id)` returns false to stop early.
    pub fn generate(&mut self, prompt: &[u32], s: &Sampling, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Stats, String> {
        let items: Vec<Item> = prompt.iter().map(|&t| Item::Tok(t)).collect();
        self.generate_items(&items, s, on_token)
    }

    pub fn generate_items(&mut self, items: &[Item], s: &Sampling, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Stats, String> {
        let r = self.generate_inner(items, s, on_token);
        self.keepalive(false);
        r
    }

    fn keepalive(&mut self, on: bool) {
        if let Backend::Gpu(m, _) = &mut self.be {
            for d in m.devs.iter_mut() {
                let _ = if on { d.keepalive_start(30_000) } else { d.keepalive_stop() };
            }
        }
    }

    fn generate_inner(&mut self, items: &[Item], s: &Sampling, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Stats, String> {
        let t0 = std::time::Instant::now();
        let (logits, cached) = self.prefill(items)?;
        let prompt_len = item_keys(items).len();
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        // keep-alive kernels while decoding (see Device::keepalive_start); not during prefill: large pageable copies
        // would wait for them
        let mut ka_t = std::time::Instant::now();
        self.keepalive(true);
        if crate::prof::enabled() {
            eprintln!("[prefill {} tokens]", prompt_len - cached);
            crate::prof::report();
            crate::prof::reset();
        }
        let t1 = std::time::Instant::now();
        let mut rng = Rng::new(s.seed);
        let v = self.n_vocab();
        let mut st = Stats { prompt_tokens: prompt_len, cached_tokens: cached, prompt_ms, gen_tokens: 0, gen_ms: 0.0, drafts: 0, accepted: 0, finish: "length" };
        let max_new = s.max_tokens.min(self.n_ctx.saturating_sub(prompt_len + 2));
        let eot = self.tok.eot.clone();
        let mut saved_think = false;
        let mut next = sample(&logits, s, &mut rng);
        loop {
            if CANCEL.load(Ordering::Relaxed) {
                st.finish = "cancelled";
                break;
            }
            if ka_t.elapsed().as_secs() >= 20 {
                self.keepalive(true);
                ka_t = std::time::Instant::now();
            }
            if eot.contains(&next) {
                st.finish = "stop";
                break;
            }
            if st.gen_tokens >= max_new {
                break;
            }
            st.gen_tokens += 1;
            if !on_token(next) {
                st.finish = "stop";
                break;
            }
            if st.gen_tokens >= max_new {
                break; // the last token is not run through the model (and not part of `tokens`)
            }
            if self.spec && self.tokens.len() + 2 + self.max_draft < self.n_ctx {
                let (kmax, pmin) = (self.max_draft, self.pmin);
                let Backend::Gpu(m, gs) = &mut self.be else { unreachable!() };
                let drafts = {
                    let _p = crate::prof::scope("step: draft chain");
                    m.mtp_draft_chain(gs, next, kmax, pmin)?
                };
                let mut toks = vec![next];
                toks.extend_from_slice(&drafts);
                let n = toks.len();
                let lg = {
                    let _p = crate::prof::scope(["", "step: verify 2", "step: verify 3", "step: verify 4", "step: verify 5", "step: verify 6", "step: verify 7"][n - 1]);
                    m.forward_n(gs, &toks, n, true)?
                };
                st.drafts += drafts.len();
                self.tokens.push(next);
                let mut keep = 1;
                let mut stop = false;
                let mut new_next = None;
                for i in 0..drafts.len() {
                    let a = sample(&lg[i * v..(i + 1) * v], s, &mut rng);
                    if a != drafts[i] {
                        new_next = Some(a);
                        break;
                    }
                    st.accepted += 1;
                    keep += 1;
                    self.tokens.push(a);
                    if eot.contains(&a) {
                        st.finish = "stop";
                        stop = true;
                        break;
                    }
                    st.gen_tokens += 1;
                    if !on_token(a) {
                        st.finish = "stop";
                        stop = true;
                        break;
                    }
                    if st.gen_tokens >= max_new {
                        stop = true;
                        break;
                    }
                }
                let Backend::Gpu(m, gs) = &mut self.be else { unreachable!() };
                if keep < n {
                    let _p = crate::prof::scope("step: rollback");
                    m.rollback_to(gs, keep, n)?;
                }
                if !saved_think && st.gen_tokens >= 64 && self.end_think.is_some_and(|et| self.tokens.last() == Some(&et)) {
                    saved_think = true;
                    let _ = self.save_ckpt(CK_GEN, None);
                }
                if stop {
                    break;
                }
                next = match new_next {
                    Some(a) => a,
                    None => sample(&lg[(n - 1) * v..n * v], s, &mut rng),
                };
            } else {
                let _p = crate::prof::scope("step: forward 1");
                let ts = std::time::Instant::now();
                let lg = self.forward(&[next])?;
                if std::env::var("NORMANDY_TRACE").is_ok() && ts.elapsed().as_millis() > 200 {
                    eprintln!("[trace] decode step {} took {:.0?}", st.gen_tokens, ts.elapsed());
                }
                self.tokens.push(next);
                if !saved_think && st.gen_tokens >= 64 && self.end_think == Some(next) {
                    saved_think = true;
                    let _ = self.save_ckpt(CK_GEN, None);
                }
                next = sample(&lg, s, &mut rng);
            }
        }
        st.gen_ms = t1.elapsed().as_secs_f64() * 1e3;
        if crate::prof::enabled() {
            eprintln!("[generate {} tokens]", st.gen_tokens);
            crate::prof::report();
            crate::prof::reset();
        }
        Ok(st)
    }
}
