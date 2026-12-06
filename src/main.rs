use normandy::gguf::Gguf;
use normandy::quant;
use std::io::Write;
use std::path::Path;

fn usage() -> ! {
    eprintln!("normandy <command> ...\n  info <model.gguf>\n  dequant <model.gguf> <tensor> <rows> <out.f32>\n  tokenize <model.gguf> <text-file> <out.u32>\n  verify <model.gguf> <llama-ref-dir>\n  run <model.gguf> \"<prompt>\" [max_tokens] [--think]");
    std::process::exit(2)
}

fn main() {
    // same GPU numbering as nvidia-smi
    std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    // load every kernel with the module: lazily loaded kernels wait for the device to go idle on their first launch,
    // which never happens while the keep-alive kernel runs
    if std::env::var("CUDA_MODULE_LOADING").is_err() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    let a: Vec<String> = std::env::args().collect();
    if a.len() >= 2 && a[1] == "serve" {
        return serve_cmd(&a[2..]);
    }
    if a.len() >= 4 && a[1] == "tokenize" {
        // tokenize MODEL FILE: token ids of the file's text (no BOS), one Python-style list
        std::env::set_var("NORMANDY_HEADER_ONLY", "1");
        let g = Gguf::open(Path::new(&a[2])).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        let tk = normandy::tokenizer::Tokenizer::from_gguf(&g).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        let text = std::fs::read_to_string(&a[3]).unwrap();
        let ids = tk.encode(&text, true);
        println!("[{}]", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
        return;
    }
    if a.len() >= 3 && a[1] == "expertbench" {
        // expertbench MODEL [layers] : expert store over the first `layers` MoE layers - correctness + speed
        std::env::set_var("NORMANDY_HEADER_ONLY", "1");
        let g: &'static Gguf = Box::leak(Box::new(Gguf::open(Path::new(&a[2])).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) })));
        let nl: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(2);
        let ram_gb: f64 = std::env::var("NORMANDY_EXPERT_RAM_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0);
        let tensors = |il: usize| -> Option<[&'static normandy::gguf::TensorInfo; 3]> {
            let t = |n: &str| g.tensor(&format!("blk.{il}.ffn_{n}_exps.weight"));
            Some([t("gate")?, t("up")?, t("down")?])
        };
        let st = normandy::experts::ExpertStore::open(g, nl, tensors, (ram_gb * 1e9) as usize).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        let n_exp = tensors(0).map(|t| t[0].dims[2] as usize).unwrap_or(0);
        println!("{} layers x {n_exp} experts, {} RAM slots of {:.1} MB, disks: {:?}", nl, st.n_slots(), st.slot_bytes() as f64 / 1e6, st.disks);
        // 1. correctness: bytes from the store == bytes in the file (mapping)
        let mut x = 0x2545F4914F6CDD1Du64;
        let mut rnd = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % n as u64) as usize };
        for _ in 0..12 {
            let k = normandy::experts::Key { layer: rnd(nl) as u16, expert: rnd(n_exp) as u16 };
            let got = st.get(&[k]);
            let ts = tensors(k.layer as usize).unwrap();
            for p in 0..3 {
                let per = ts[p].nbytes() / n_exp;
                let want = &g.data(ts[p])[k.expert as usize * per..(k.expert as usize + 1) * per];
                assert!(got[0].1[p] == want, "mismatch layer {} expert {} part {p}", k.layer, k.expert);
            }
            st.release(&[got[0].0]);
        }
        println!("correctness: 12 random experts x 3 parts identical to the file");
        // 2. speed: tokens route 6 experts per layer; 60% of picks repeat one of the last tokens' experts (locality)
        let toks: usize = std::env::var("TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
        let mut recent: Vec<Vec<usize>> = vec![Vec::new(); nl];
        let t0 = std::time::Instant::now();
        let mut bytes = 0usize;
        for _ in 0..toks {
            let picks: Vec<Vec<normandy::experts::Key>> = (0..nl).map(|il| {
                let mut v: Vec<usize> = Vec::new();
                while v.len() < 6 {
                    let e = if !recent[il].is_empty() && rnd(100) < 60 { recent[il][rnd(recent[il].len())] } else { rnd(n_exp) };
                    if !v.contains(&e) { v.push(e); }
                }
                recent[il] = v.iter().cloned().chain(recent[il].iter().cloned()).take(24).collect();
                v.iter().map(|&e| normandy::experts::Key { layer: il as u16, expert: e as u16 }).collect()
            }).collect();
            for il in 0..nl {
                if il + 1 < nl { st.prefetch(&picks[il + 1]); }
                let got = st.get(&picks[il]);
                bytes += picks[il].iter().map(|&k| st.expert_bytes(k)).sum::<usize>();
                let s: Vec<usize> = got.iter().map(|x| x.0).collect();
                st.release(&s);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!("speed: {toks} tokens x {nl} layers in {dt:.2} s = {:.1} tokens/s for these layers, {:.2} GB/s of expert data delivered",
                 toks as f64 / dt, bytes as f64 / dt / 1e9);
        println!("{}", st.report());
        return;
    }
    if a.len() >= 3 && a[1] == "disktest" {
        // disktest FILE... : random 12.8 MB direct reads (the expert access pattern), all files at once
        let block = std::env::var("BLOCK_MB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(12.8);
        let threads = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let secs = std::env::var("SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0);
        let paths: Vec<&Path> = a[2..].iter().map(|s| Path::new(s.as_str())).collect();
        let r = normandy::dio::bench(&paths, (block * 1e6) as usize, threads, secs);
        let mut tot = 0.0;
        for (p, gbs, direct) in &r {
            println!("{gbs:6.2} GB/s  {}{p}", if *direct { "" } else { "(buffered) " });
            tot += gbs;
        }
        println!("{tot:6.2} GB/s  total ({threads} readers per file, {block} MB blocks)");
        return;
    }
    if a.len() >= 2 && a[1] == "pcietest" {
        // host -> device copy speed through the pinned staging buffer
        let m = normandy::models::qwen35_gpu::pcie_test();
        println!("{m}");
        return;
    }
    if a.len() >= 4 && a[1] == "imgtest" {
        // imgtest in out.rgb [w h]: decode (+ resize) to raw RGB, prints "w h"
        let bytes = std::fs::read(&a[2]).unwrap();
        let t = std::time::Instant::now();
        let mut img = normandy::image::decode(&bytes).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        let dt = t.elapsed();
        if a.len() >= 6 {
            img = normandy::image::resize_bicubic(&img, a[4].parse().unwrap(), a[5].parse().unwrap());
        }
        std::fs::write(&a[3], &img.px).unwrap();
        println!("{} {} {:.1?}", img.w, img.h, dt);
        return;
    }
    if a.len() < 3 {
        usage();
    }
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(Path::new(&a[2])).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    })));
    match a[1].as_str() {
        "check" => match normandy::models::qwen35_gpu::supported(g) {
            Ok(()) => println!("ok"),
            Err(e) => {
                println!("unsupported: {e}");
                std::process::exit(3);
            }
        },
        "info" => {
            let mut keys: Vec<_> = g.kv.keys().collect();
            keys.sort();
            for k in keys {
                let v = &g.kv[k];
                match v.as_arr() {
                    Some(arr) => println!("{k} = [{} values]{}", arr.len(), if arr.len() <= 32 { format!(" {:?}", arr) } else { String::new() }),
                    None => println!("{k} = {v:?}"),
                }
            }
            let mut by_ty = std::collections::BTreeMap::new();
            for t in &g.tensors {
                *by_ty.entry(t.ty.name()).or_insert(0usize) += t.nbytes();
            }
            println!("{} tensors", g.tensors.len());
            for (k, v) in by_ty {
                println!("  {k:8} {:8.2} GB", v as f64 / 1e9);
            }
        }
        "dequant" => {
            if a.len() < 6 {
                usage();
            }
            let t = g.tensor(&a[3]).expect("no such tensor");
            let rows: usize = a[4].parse().unwrap();
            let cols = t.cols();
            let rb = t.ty.row_bytes(cols);
            let data = g.data(t);
            let mut out = vec![0f32; cols];
            let mut f = std::fs::File::create(&a[5]).unwrap();
            for r in 0..rows.min(t.rows()) {
                quant::dequant_row(t.ty, &data[r * rb..(r + 1) * rb], &mut out);
                for v in &out {
                    f.write_all(&v.to_le_bytes()).unwrap();
                }
            }
            println!("{} {:?} {} rows x {cols}", t.ty.name(), t.dims, rows.min(t.rows()));
        }
        "tokenize" => {
            let t0 = std::time::Instant::now();
            let tok = normandy::tokenizer::Tokenizer::from_gguf(&g).unwrap();
            let t1 = t0.elapsed();
            let text = std::fs::read_to_string(&a[3]).unwrap();
            let t2 = std::time::Instant::now();
            let ids = tok.encode(&text, true);
            let dt = t2.elapsed();
            let mut f = std::fs::File::create(&a[4]).unwrap();
            for v in &ids {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            let back = tok.decode(&ids);
            println!("{} tokens from {} bytes (load {:.2?}, encode {:.2?}, {:.1} MB/s); decode round trip {}",
                     ids.len(), text.len(), t1, dt, text.len() as f64 / dt.as_secs_f64() / 1e6, if back == text { "OK" } else { "DIFFERS" });
        }
        "chat-render" => {
            // normandy chat-render MODEL request.json  -> the prompt text of a chat request (template check)
            let req = normandy::json::Json::parse(&std::fs::read_to_string(&a[3]).unwrap()).unwrap();
            let fam = if g.str("general.architecture").unwrap_or("").starts_with("qwen4") { normandy::chat::Family::Qwen4 } else { normandy::chat::Family::Qwen35 };
            let o = normandy::chat::ChatOpts {
                enable_thinking: req.get("enable_thinking").and_then(|v| v.bool()).unwrap_or(true),
                reasoning_effort: req.get("reasoning_effort").and_then(|v| v.str()).unwrap_or("").to_string(),
                preserve_thinking: req.get("preserve_thinking").and_then(|v| v.bool()),
                add_generation_prompt: true, family: fam };
            let msgs = req.get("messages").and_then(|m| m.arr()).map(|a| a.to_vec()).unwrap_or_default();
            let tools = req.get("tools").and_then(|t| t.arr()).map(|a| a.to_vec());
            match normandy::chat::render(&msgs, tools.as_deref(), &o) {
                Ok((p, _)) => print!("{p}"),
                Err(e) => { eprintln!("{e}"); std::process::exit(1) }
            }
        }
        "detok" => {
            let tok = normandy::tokenizer::Tokenizer::from_gguf(&g).unwrap();
            for x in &a[3..] {
                let id: u32 = x.parse().unwrap();
                println!("{id:7} {:?} {:?}", tok.tokens[id as usize], String::from_utf8_lossy(&tok.token_bytes(id)));
            }
        }
        "verify" => verify(g, Path::new(&a[3])),
        "run" => run(g, &a[3..]),
        "ds41" => ds41(g, &a[3..]),
        "q4" => q4(g, &a[3..]),
        "selftest" => selftest(g),
        "membench" => membench(g),
        "kbench" => kbench(g, &a[3]),
        "gputest" => gputest(g),
        "verify-gpu" => verify_gpu(g, Path::new(&a[3])),
        "gpubench" => gpubench(g),
        "bf16test" => bf16test(g),
        "moebench" => moebench(g),
        _ => usage(),
    }
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Compares Normandy's intermediate tensors with llama.cpp's (tools/llama_ref.py).
fn verify(g: &'static Gguf, dir: &Path) {
    use normandy::models::qwen35::Model;
    use std::collections::BTreeMap;
    let toks: Vec<u32> = std::fs::read(dir.join("tokens.u32")).unwrap().chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let t0 = std::time::Instant::now();
    let m = Model::load(g).unwrap();
    println!("model loaded in {:.2?}: {} layers, {} tokens", t0.elapsed(), m.cfg.n_layer, toks.len());
    let mut mine: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut tap = |name: &str, il: usize, data: &[f32], _cols: usize| {
        mine.insert(format!("{name}-{il}"), data.to_vec());
    };
    let mut st = m.new_state();
    let t1 = std::time::Instant::now();
    let hidden = m.forward(&mut st, &toks, Some(&mut tap));
    let logits = m.logits(&hidden, toks.len());
    println!("forward + logits: {:.2?}", t1.elapsed());
    mine.insert("result_norm".into(), hidden);
    mine.insert("result_output".into(), logits.clone());
    let err = |a: &[f32], b: &[f32]| {
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
            mx = mx.max((x - y).abs());
        }
        ((num / den.max(1e-30)).sqrt(), mx)
    };
    let mut keys: Vec<_> = mine.keys().cloned().collect();
    keys.sort_by_key(|k| (k.rsplit('-').next().and_then(|x| x.parse::<usize>().ok()).unwrap_or(9999), k.clone()));
    for k in keys {
        let p = dir.join(format!("{k}.f32"));
        if !p.exists() {
            continue;
        }
        let r = read_f32(&p);
        let a = &mine[&k];
        if r.len() != a.len() {
            println!("{k:24} size mismatch: normandy {} vs llama.cpp {}", a.len(), r.len());
            continue;
        }
        let (rel, mx) = err(a, &r);
        let flag = if rel < 0.02 { "ok" } else if rel < 0.1 { "~" } else { "DIFF" };
        println!("{k:24} rel err {rel:9.2e}  max abs {mx:9.3e}  {flag}");
    }
    // greedy next-token agreement on every position
    let v = m.cfg.n_vocab;
    let r = read_f32(&dir.join("result_output.f32"));
    let argmax = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let same = (0..toks.len()).filter(|&i| argmax(&logits[i * v..(i + 1) * v]) == argmax(&r[i * v..(i + 1) * v])).count();
    let tok = normandy::tokenizer::Tokenizer::from_gguf(g).unwrap();
    let last = argmax(&logits[(toks.len() - 1) * v..]);
    println!("same top-1 token as llama.cpp: {same}/{}; next token after the prompt: {:?}", toks.len(), tok.decode(&[last as u32]));
}

/// Chat with the model: ChatML prompt, greedy decoding, tokens streamed to stdout.
/// DeepSeek-V4.1 reference path: raw prompt (BOS added), prints the top logits of every position (to compare with
/// llama-eval-callback), then greedy-generates `n` tokens. NORMANDY_EXPERT_STORE=0 uses the mmap instead of the store.
/// normandy q4 MODEL ["prompt"] [n_new] [--batch]: Qwen4 CPU reference (NORMANDY_DUMP=pos prints activations)
fn q4(g: &'static Gguf, args: &[String]) {
    use normandy::models::qwen4::Model;
    let prompt = args.first().cloned().unwrap_or_else(|| "The capital of France is".into());
    let n_new: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(0);
    let batch = args.iter().any(|a| a == "--batch");
    let tok = normandy::tokenizer::Tokenizer::from_gguf(g).unwrap();
    if let Some(i) = args.iter().position(|a| a == "--eval") {
        return q4_eval(g, &tok, &args[i + 1], args.get(i + 2).and_then(|v| v.parse().ok()).unwrap_or(512), args.get(i + 3).map(|s| s.as_str()));
    }
    if args.iter().any(|a| a == "--gpu") {
        return q4_gpu(g, &tok, &prompt, n_new);
    }
    let t0 = std::time::Instant::now();
    let m = Model::load(g).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("[loaded in {:.2?}, {} layers]", t0.elapsed(), m.cfg.n_layer);
    let mut ids = tok.encode(&prompt, true);
    println!("tokens: {ids:?}");
    let mut st = m.new_state();
    let top = |x: &[f32]| {
        let mut o: Vec<usize> = (0..x.len()).collect();
        o.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        o.truncate(5);
        o.iter().map(|&i| format!("{i}:{:.4}", x[i])).collect::<Vec<_>>().join(" ")
    };
    let show = |p: usize, t: u32, logits: &[f32]| {
        let sum: f64 = logits.iter().map(|&v| v as f64).sum();
        let n = logits.len();
        println!("pos {p:3} tok {t:6}  sum {sum:.4}  first [{:.4} {:.4} {:.4}] last [{:.4} {:.4} {:.4}]  top {}",
                 logits[0], logits[1], logits[2], logits[n - 3], logits[n - 2], logits[n - 1], top(logits));
    };
    let t1 = std::time::Instant::now();
    let mut logits = Vec::new();
    if batch {
        logits = m.forward(&mut st, &ids);
        show(ids.len() - 1, *ids.last().unwrap(), &logits);
    } else {
        for (p, &t) in ids.iter().enumerate() {
            logits = m.forward(&mut st, &[t]);
            show(p, t, &logits);
        }
    }
    let pp = t1.elapsed();
    let t2 = std::time::Instant::now();
    for _ in 0..n_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        ids.push(next);
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(next)));
        use std::io::Write;
        std::io::stdout().flush().ok();
        logits = m.forward(&mut st, &[next]);
    }
    println!();
    eprintln!("[prompt {} tok in {:.2?}, gen {} tok in {:.2?} = {:.2} t/s]", ids.len() - n_new, pp, n_new, t2.elapsed(),
              n_new as f64 / t2.elapsed().as_secs_f64().max(1e-9));
}

/// quality check: the first n tokens of a file one by one (decode path); perplexity, and with `cmp` (a file written by
/// an earlier run, else written now) top-1 agreement and KL over the reference's top-32 tokens
fn q4_eval(g: &'static Gguf, tok: &normandy::tokenizer::Tokenizer, file: &str, n: usize, cmp: Option<&str>) {
    use normandy::models::qwen35_gpu::GpuModel;
    let mut m = GpuModel::load(g, n + 64).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let mut st = m.new_state().unwrap();
    let ids = tok.encode(&std::fs::read_to_string(file).unwrap(), true);
    let n = n.min(ids.len() - 1);
    let mut nll = 0f64;
    let mut rows: Vec<Vec<(u32, f32)>> = vec![];
    for i in 0..n {
        let lg = m.forward(&mut st, &[ids[i]]).unwrap();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + lg.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
        nll -= (lg[ids[i + 1] as usize] - lse) as f64;
        let mut o: Vec<usize> = (0..lg.len()).collect();
        o.select_nth_unstable_by(31, |&a, &b| lg[b].total_cmp(&lg[a]));
        o.truncate(32);
        o.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
        rows.push(o.iter().map(|&j| (j as u32, lg[j] - lse)).collect());
    }
    println!("tokens {n}  ppl {:.4}", (nll / n as f64).exp());
    let enc = |rows: &[Vec<(u32, f32)>]| rows.iter().map(|r| r.iter().map(|(a, b)| format!("{a}:{b}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n");
    match cmp {
        Some(p) if std::path::Path::new(p).exists() => {
            let refr: Vec<Vec<(u32, f32)>> = std::fs::read_to_string(p).unwrap().lines().map(|l| l.split(' ').map(|kv| {
                let (a, b) = kv.split_once(':').unwrap();
                (a.parse().unwrap(), b.parse().unwrap())
            }).collect()).collect();
            let k = refr.len().min(rows.len());
            let mut agree = 0;
            let mut kl = 0f64;
            for i in 0..k {
                agree += (refr[i][0].0 == rows[i][0].0) as usize;
                let mine: std::collections::HashMap<u32, f32> = rows[i].iter().cloned().collect();
                let floor = rows[i].last().unwrap().1;
                for &(t, lp) in &refr[i] {
                    let q = mine.get(&t).copied().unwrap_or(floor);
                    kl += (lp.exp() * (lp - q)) as f64;
                }
            }
            println!("vs {p}: top-1 agreement {:.2} %, KL(ref||this) {:.5} (top-32 approx)", 100.0 * agree as f64 / k as f64, kl / k as f64);
        }
        Some(p) => {
            std::fs::write(p, enc(&rows)).unwrap();
            println!("reference written to {p}");
        }
        None => {}
    }
}

/// Qwen4 on the GPU engine: prompt in chunks, then greedy decoding (one token per step)
fn q4_gpu(g: &'static Gguf, tok: &normandy::tokenizer::Tokenizer, prompt: &str, n_new: usize) {
    use normandy::models::qwen35_gpu::GpuModel;
    let ctx: usize = std::env::var("NORMANDY_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
    let t0 = std::time::Instant::now();
    let mut m = GpuModel::load(g, ctx).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let mut st = m.new_state().unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("[loaded in {:.2?}, context {}]", t0.elapsed(), m.max_ctx);
    if std::env::var("NORMANDY_VERBOSE").is_ok() {
        for d in &m.devs {
            eprintln!("[normandy] {} with state: {:.2} GB free", d.name, d.mem_info().0 as f64 / 1e9);
        }
    }
    // as the server does while decoding (not during prefill): a sleeping kernel keeps the GPUs clocked up
    let ka = |m: &mut GpuModel, on: bool| for d in m.devs.iter_mut() {
        let _ = if on { d.keepalive_start(600_000) } else { d.keepalive_stop() };
    };
    let reps: usize = std::env::var("NORMANDY_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for rep in 1..reps {
        // warm-up / benchmark repetitions: same prompt + generation, fresh context
        let ids0 = tok.encode(prompt, true);
        if let Some(p) = std::env::var("NORMANDY_BENCH_PAUSE").ok().and_then(|v| v.parse::<u64>().ok()) {
            std::thread::sleep(std::time::Duration::from_secs(p));
        }
        m.reset(&mut st).unwrap();
        let t = std::time::Instant::now();
        ka(&mut m, false);
        let mut lg = m.forward(&mut st, &ids0).unwrap();
        let pp = t.elapsed();
        ka(&mut m, true);
        let t = std::time::Instant::now();
        for _ in 0..n_new {
            let next = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            lg = m.forward(&mut st, &[next]).unwrap();
        }
        eprintln!("[rep {rep}: prompt {:.0} t/s, gen {:.2} t/s]", ids0.len() as f64 / pp.as_secs_f64(), n_new as f64 / t.elapsed().as_secs_f64());
    }
    if reps > 1 {
        m.reset(&mut st).unwrap();
    }
    let mut ids = tok.encode(prompt, true);
    println!("tokens: {} {:?}", ids.len(), &ids[..ids.len().min(16)]);
    let top = |x: &[f32]| {
        let mut o: Vec<usize> = (0..x.len()).collect();
        o.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        o.truncate(5);
        o.iter().map(|&i| format!("{i}:{:.4}", x[i])).collect::<Vec<_>>().join(" ")
    };
    ka(&mut m, false);
    let t1 = std::time::Instant::now();
    let mut logits = m.forward(&mut st, &ids).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let pp = t1.elapsed();
    ka(&mut m, true);
    let n = logits.len();
    let sum: f64 = logits.iter().map(|&v| v as f64).sum();
    println!("pos {:3} tok {:6}  sum {sum:.4}  first [{:.4} {:.4} {:.4}] last [{:.4} {:.4} {:.4}]  top {}", ids.len() - 1, ids[ids.len() - 1],
             logits[0], logits[1], logits[2], logits[n - 3], logits[n - 2], logits[n - 1], top(&logits));
    let t2 = std::time::Instant::now();
    for _ in 0..n_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        ids.push(next);
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(next)));
        use std::io::Write;
        std::io::stdout().flush().ok();
        logits = m.forward(&mut st, &[next]).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    }
    println!();
    ka(&mut m, false); // the sleeping kernel would hold up the exit
    let np = ids.len() - n_new;
    eprintln!("[prompt {np} tok in {:.2?} = {:.0} t/s, gen {n_new} tok in {:.2?} = {:.2} t/s]", pp, np as f64 / pp.as_secs_f64(), t2.elapsed(),
              n_new as f64 / t2.elapsed().as_secs_f64().max(1e-9));
    normandy::prof::report();
}

fn ds41(g: &'static Gguf, args: &[String]) {
    use normandy::models::deepseek41::Model;
    let prompt = args.first().cloned().unwrap_or_else(|| "The capital of France is".into());
    let n_new: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(0);
    if let Some(i) = args.iter().position(|a| a == "--lora") {
        std::env::set_var("NORMANDY_LORA", &args[i + 1]);
    }
    let tok = normandy::tokenizer::Tokenizer::from_gguf(g).unwrap();
    if args.iter().any(|a| a == "--gpu") {
        return ds41_gpu(g, &tok, &prompt, n_new);
    }
    let t0 = std::time::Instant::now();
    let m = Model::load(g).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("[loaded in {:.2?}, {} layers]", t0.elapsed(), m.cfg.n_layer);
    let mut ids = tok.encode(&prompt, true);
    println!("tokens: {ids:?}");
    let mut st = m.new_state();
    let top = |x: &[f32]| {
        let mut o: Vec<usize> = (0..x.len()).collect();
        o.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        o.truncate(5);
        o.iter().map(|&i| format!("{i}:{:.4}", x[i])).collect::<Vec<_>>().join(" ")
    };
    let t1 = std::time::Instant::now();
    let mut logits = Vec::new();
    for (p, &t) in ids.iter().enumerate() {
        logits = m.forward(t, &mut st);
        let sum: f64 = logits.iter().map(|&v| v as f64).sum();
        let n = logits.len();
        println!("pos {p:3} tok {t:6}  sum {sum:.4}  first [{:.4} {:.4} {:.4}] last [{:.4} {:.4} {:.4}]  top {}",
                 logits[0], logits[1], logits[2], logits[n - 3], logits[n - 2], logits[n - 1], top(&logits));
    }
    let pp = t1.elapsed();
    let t2 = std::time::Instant::now();
    for _ in 0..n_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        ids.push(next);
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(next)));
        use std::io::Write;
        std::io::stdout().flush().ok();
        logits = m.forward(next, &mut st);
    }
    println!();
    eprintln!("[prompt {} tok in {:.2?}, gen {} tok in {:.2?} = {:.2} t/s]", ids.len() - n_new, pp, n_new, t2.elapsed(),
              n_new as f64 / t2.elapsed().as_secs_f64().max(1e-9));
    if let Some(st) = &m.store {
        eprintln!("{}", st.report());
    }
}

fn ds41_gpu(g: &'static Gguf, tok: &normandy::tokenizer::Tokenizer, prompt: &str, n_new: usize) {
    use normandy::models::deepseek41_gpu::GpuModel;
    let ctx: usize = std::env::var("NORMANDY_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20);
    let t0 = std::time::Instant::now();
    let mut m = GpuModel::load(g, ctx).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    let mut st = m.new_state().unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("[loaded in {:.2?}, {} layers, context {}]", t0.elapsed(), m.cpu.cfg.n_layer, ctx);
    let mut ids = tok.encode(prompt, true);
    println!("tokens: {ids:?}");
    let top = |x: &[f32]| {
        let mut o: Vec<usize> = (0..x.len()).collect();
        o.sort_by(|&a, &b| x[b].total_cmp(&x[a]));
        o.truncate(5);
        o.iter().map(|&i| format!("{i}:{:.4}", x[i])).collect::<Vec<_>>().join(" ")
    };
    let t1 = std::time::Instant::now();
    let mut logits = Vec::new();
    for (p, &t) in ids.iter().enumerate() {
        logits = m.forward(t, &mut st).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
        let n = logits.len();
        let sum: f64 = logits.iter().map(|&v| v as f64).sum();
        println!("pos {p:3} tok {t:6}  sum {sum:.4}  first [{:.4} {:.4} {:.4}] last [{:.4} {:.4} {:.4}]  top {}",
                 logits[0], logits[1], logits[2], logits[n - 3], logits[n - 2], logits[n - 1], top(&logits));
    }
    let pp = t1.elapsed();
    m.t_experts = Default::default();
    let t2 = std::time::Instant::now();
    for _ in 0..n_new {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        ids.push(next);
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(next)));
        use std::io::Write;
        std::io::stdout().flush().ok();
        logits = m.forward(next, &mut st).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    }
    println!();
    let dt = t2.elapsed();
    eprintln!("[prompt {} tok in {:.2?}, gen {} tok in {:.2?} = {:.2} t/s; CPU experts+engram {:.2?}]", ids.len() - n_new, pp, n_new, dt,
              n_new as f64 / dt.as_secs_f64().max(1e-9), m.t_experts);
    if let Some(s) = &m.cpu.store {
        eprintln!("{}", s.report());
    }
    if let Some(t) = &m.timing {
        for (k, v) in t {
            eprintln!("  {k:18} {:8.2} ms/token", v.as_secs_f64() * 1e3 / (ids.len()) as f64);
        }
    }
}

fn run(g: &'static Gguf, args: &[String]) {
    use normandy::models::qwen35::Model;
    let prompt = args.first().cloned().unwrap_or_else(|| "Hallo! Wer bist du?".into());
    let max_new: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(64);
    let think = args.iter().any(|a| a == "--think");
    if args.iter().any(|a| a == "--gpu") {
        return run_gpu(g, &prompt, max_new, think);
    }
    let tok = normandy::tokenizer::Tokenizer::from_gguf(g).unwrap();
    let m = Model::load(g).unwrap();
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{}", if think { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    let ids = tok.encode(&text, true);
    let mut st = m.new_state();
    let t0 = std::time::Instant::now();
    let h = m.forward(&mut st, &ids, None);
    let d = m.cfg.n_embd;
    let mut logits = m.logits(&h[(ids.len() - 1) * d..], 1);
    let pp = t0.elapsed();
    let argmax = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let t1 = std::time::Instant::now();
    let mut out = std::io::stdout();
    let mut n = 0;
    let mut pending: Vec<u8> = Vec::new();
    while n < max_new {
        let next = argmax(&logits);
        if tok.eot.contains(&next) {
            break;
        }
        pending.extend(tok.token_bytes(next));
        // print complete UTF-8 only
        let valid = match std::str::from_utf8(&pending) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        out.write_all(&pending[..valid]).unwrap();
        out.flush().unwrap();
        pending.drain(..valid);
        n += 1;
        let h = m.forward(&mut st, &[next], None);
        logits = m.logits(&h, 1);
    }
    let tg = t1.elapsed();
    eprintln!("\n\n[prompt {} tok in {:.2?} = {:.1} tok/s | generated {n} tok in {:.2?} = {:.2} tok/s]",
              ids.len(), pp, ids.len() as f64 / pp.as_secs_f64(), tg, n as f64 / tg.as_secs_f64());
    normandy::prof::report();
}

/// Fast CPU path vs exact reference on real tensors of every quant type in the model.
fn selftest(g: &'static Gguf) {
    use normandy::cpu;
    use normandy::linalg::{matmul_ref, Weight};
    let mut seen = std::collections::HashSet::new();
    for t in &g.tensors {
        if t.dims.len() < 2 || !t.name.starts_with("blk") || !seen.insert(t.ty) {
            continue;
        }
        let w = Weight::from(g, t);
        let iq1 = matches!(w.ty, normandy::quant::GType::IQ1_S | normandy::quant::GType::IQ1_M);
        if !cpu::supported(w.ty) && !iq1 {
            println!("{:8} {:32} reference path only", t.ty.name(), t.name);
            continue;
        }
        // decoder exactness on the first rows (IQ1 has only the AVX2 decoder: checked through the matmul below)
        let (bb, be) = (w.ty.block_bytes(), w.ty.block_elems());
        let mut dec = cpu::Dec::new();
        let (mut a, mut b) = (vec![0f32; 256], vec![0f32; 256]);
        let mut worst = 0f32;
        for blk in w.data[..if iq1 { 0 } else { w.row_bytes() * 4 }].chunks_exact(bb) {
            cpu::decode(w.ty, blk, &mut dec);
            cpu::dec_to_f32(&dec, &mut a);
            normandy::quant::dequant_block(w.ty, blk, &mut b);
            for i in 0..be {
                worst = worst.max((a[i] - b[i]).abs() / b[i].abs().max(1e-6));
            }
        }
        // matmul fast vs reference on 64 rows
        let rows = 64.min(w.rows);
        let ws = Weight { rows, ..w };
        let mut rng = 1234567u64;
        let x: Vec<f32> = (0..2 * w.cols).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % 2000) as f32 / 1000.0 - 1.0 }).collect();
        let (mut y1, mut y2) = (vec![0f32; 2 * rows], vec![0f32; 2 * rows]);
        cpu::matmul(&ws, &x, 2, &mut y1);
        matmul_ref(&ws, &x, 2, &mut y2);
        let num: f32 = y1.iter().zip(&y2).map(|(p, q)| (p - q) * (p - q)).sum();
        let den: f32 = y2.iter().map(|q| q * q).sum();
        println!("{:8} {:32} decode max rel diff {:.1e}   matmul rel err {:.2e}", t.ty.name(), t.name, worst, (num / den).sqrt());
    }
}

/// Read bandwidth of the weights: straight from the file mapping vs. an anonymous (huge page) copy.
fn membench(g: &'static Gguf) {
    let data = &g.map.bytes()[g.data_offset..];
    let pool = normandy::pool::pool();
    let bench = |name: &str, buf: &[u8]| {
        for rep in 0..3 {
            let t = std::time::Instant::now();
            let chunk = 1 << 22;
            let n = buf.len().div_ceil(chunk);
            let sum = std::sync::atomic::AtomicU64::new(0);
            pool.run(n, &|i| {
                let s = &buf[i * chunk..((i + 1) * chunk).min(buf.len())];
                let mut acc = 0u64;
                for c in s.chunks_exact(64) {
                    acc = acc.wrapping_add(u64::from_le_bytes(c[..8].try_into().unwrap()));
                }
                sum.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
            });
            let dt = t.elapsed().as_secs_f64();
            println!("{name:18} pass {rep}: {:.1} GB/s", buf.len() as f64 / dt / 1e9);
        }
    };
    bench("mmap (page cache)", data);
    let t = std::time::Instant::now();
    let copy: Vec<u8> = data.to_vec();
    println!("anonymous copy made in {:.2?}", t.elapsed());
    bench("anonymous copy", &copy);
}

/// One weight, n = 1, repeated: time and effective GB/s.
fn kbench(g: &'static Gguf, name: &str) {
    use normandy::linalg::Weight;
    let w = Weight::from(g, g.tensor(name).expect("no such tensor"));
    let x: Vec<f32> = (0..w.cols).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    let mut y = vec![0f32; w.rows];
    normandy::cpu::matmul(&w, &x, 1, &mut y);
    let reps = 20;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        normandy::cpu::matmul(&w, &x, 1, &mut y);
    }
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    println!("{name} {} {}x{}: {:.2} ms per matvec, {:.1} GB/s, {:.2} G values/s", w.ty.name(), w.rows, w.cols, dt * 1e3,
             w.data.len() as f64 / dt / 1e9, (w.rows * w.cols) as f64 / dt / 1e9);
}

fn mmvq_name(t: normandy::quant::GType) -> Option<&'static str> {
    use normandy::quant::GType::*;
    Some(match t {
        IQ2_XXS => "mmvq_iq2_xxs", IQ2_XS => "mmvq_iq2_xs", IQ2_S => "mmvq_iq2_s", IQ3_XXS => "mmvq_iq3_xxs", IQ3_S => "mmvq_iq3_s",
        IQ4_XS => "mmvq_iq4_xs", IQ1_S => "mmvq_iq1_s", IQ1_M => "mmvq_iq1_m", Q2_K => "mmvq_q2_k", Q3_K => "mmvq_q3_k", Q4_K => "mmvq_q4_k", Q5_K => "mmvq_q5_k", Q6_K => "mmvq_q6_k",
        _ => return None,
    })
}

/// GPU kernels vs. the exact CPU reference on real tensors of every quant type.
fn gputest(g: &'static Gguf) {
    use normandy::cuda::{Arg, Device};
    use normandy::linalg::{matmul_ref, Weight};
    let mut dev = Device::open(0).unwrap();
    println!("GPU 0: {} (sm_{})", dev.name, dev.cc);
    let mut seen = std::collections::HashSet::new();
    for t in &g.tensors {
        let want = std::env::var("GT").ok();
        let key = (t.ty, t.cols());
        if want.as_deref().map(|w| !t.name.contains(w)).unwrap_or(false) || t.dims.len() < 2 || !t.name.starts_with("blk") || !seen.insert(key) {
            continue;
        }
        let Some(kname) = mmvq_name(t.ty) else { println!("{:8} no GPU kernel", t.ty.name()); continue };
        let w = Weight::from(g, t);
        let rows = 256.min(w.rows);
        let ws = Weight { rows, ..w };
        let n: usize = std::env::var("GN").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
        let mut rng = 99u64;
        let x: Vec<f32> = (0..n * w.cols).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % 2000) as f32 / 1000.0 - 1.0 }).collect();
        let mut yr = vec![0f32; n * rows];
        matmul_ref(&ws, &x, n, &mut yr);
        let wb = dev.upload(&normandy::cuda::repack(w.ty, &w.data[..rows * w.row_bytes()])).unwrap();
        let xb = dev.upload_f32(&x).unwrap();
        let nblk = n * w.cols / 32;
        let qb = dev.alloc(nblk * 40).unwrap();
        let yb = dev.alloc(n * rows * 4).unwrap();
        dev.launch("quantize_q8", (nblk as u32).div_ceil(8), 256, 0, &[Arg::P(xb.ptr), Arg::P(qb.ptr), Arg::I(nblk as i32)]).unwrap();
        let v4 = n > 8;
        let kname = if v4 { kname.replacen("mmvq_", "mmv4_", 1) } else if n <= 4 { kname.replacen("mmvq_", ["mmvr1_", "mmvr2_", "mmvr3_", "mmvr4_"][n - 1], 1) } else { kname.to_string() };
        let kname = kname.as_str();
        let grid = if v4 { ((rows as u32).div_ceil(128), (n as u32).div_ceil(64)) } else if n <= 4 { ((rows as u32).div_ceil(16), 1) } else { (normandy::cuda::mmvq_grid(rows), 1) };
        if v4 {
            dev.launch("quantize_q8k", ((n * w.cols / 256) as u32).div_ceil(8), 256, 0, &[Arg::P(xb.ptr), Arg::P(qb.ptr), Arg::I((n * w.cols / 256) as i32)]).unwrap();
        }
        dev.launch2(kname, grid, 256, if v4 { normandy::cuda::v4_smem(t.ty) } else { 0 }, &[Arg::P(wb.ptr), Arg::I(rows as i32), Arg::I((w.cols / 256) as i32),
                   Arg::P(qb.ptr), Arg::P(yb.ptr), Arg::I(n as i32)]).unwrap();
        let mut yg = vec![0f32; n * rows];
        dev.read_f32(&yb, 0, &mut yg).unwrap();
        let num: f32 = yg.iter().zip(&yr).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = yr.iter().map(|b| b * b).sum();
        println!("{:8} {:30} GPU vs exact: rel err {:.2e}", t.ty.name(), t.name, (num / den).sqrt());
    }
}

fn chat_prompt(prompt: &str, think: bool) -> String {
    format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{}", if think { "<think>\n" } else { "<think>\n\n</think>\n\n" })
}

fn run_gpu(g: &'static Gguf, prompt: &str, max_new: usize, think: bool) {
    use normandy::models::qwen35_gpu::GpuModel;
    let tok = normandy::tokenizer::Tokenizer::from_gguf(g).unwrap();
    let t0 = std::time::Instant::now();
    let mut m = GpuModel::load(g, 8192).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
    eprintln!("[loaded to GPU in {:.2?}]", t0.elapsed());
    m.spec = std::env::var("NORMANDY_NO_SPEC").is_err();
    let spec = m.has_mtp();
    let ids = tok.encode(&chat_prompt(prompt, think), true);
    let mut st = m.new_state().unwrap();
    let t1 = std::time::Instant::now();
    let logits = m.forward(&mut st, &ids).unwrap();
    let pp = t1.elapsed();
    let v = m.cfg.n_vocab;
    let argmax = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
    let t2 = std::time::Instant::now();
    let mut out = std::io::stdout();
    let mut pending: Vec<u8> = vec![];
    let mut emit = |t: u32, pending: &mut Vec<u8>| {
        pending.extend(tok.token_bytes(t));
        let valid = match std::str::from_utf8(pending) { Ok(s) => s.len(), Err(e) => e.valid_up_to() };
        out.write_all(&pending[..valid]).unwrap();
        out.flush().unwrap();
        pending.drain(..valid);
    };
    let (mut n, mut drafts, mut accepted) = (0usize, 0usize, 0usize);
    let mut next = argmax(&logits);
    while n < max_new && !tok.eot.contains(&next) {
        emit(next, &mut pending);
        n += 1;
        if spec && n < max_new {
            let ta = std::time::Instant::now();
            let dl = m.mtp_draft(&mut st, next).unwrap();
            let d = argmax(&dl);
            let tb = std::time::Instant::now();
            let lg = m.forward_n(&mut st, &[next, d], 2, true).unwrap();
            let a = argmax(&lg[..v]);
            let tc = std::time::Instant::now();
            normandy::prof::add("step: draft", (tb - ta).as_nanos() as u64);
            normandy::prof::add("step: verify", (tc - tb).as_nanos() as u64);
            drafts += 1;
            if a == d {
                accepted += 1;
                if tok.eot.contains(&d) {
                    break;
                }
                emit(d, &mut pending);
                n += 1;
                next = argmax(&lg[v..]);
            } else {
                let tr = std::time::Instant::now();
                m.rollback(&mut st).unwrap();
                normandy::prof::add("step: rollback", tr.elapsed().as_nanos() as u64);
                next = a;
            }
        } else {
            let ta = std::time::Instant::now();
            let lg = m.forward(&mut st, &[next]).unwrap();
            normandy::prof::add("step: single", ta.elapsed().as_nanos() as u64);
            next = argmax(&lg);
        }
    }
    let tg = t2.elapsed();
    let sp = if drafts > 0 { format!(" | MTP drafts accepted {accepted}/{drafts} = {:.0} %", 100.0 * accepted as f64 / drafts as f64) } else { String::new() };
    eprintln!("\n\n[GPU | prompt {} tok in {:.2?} = {:.1} tok/s | generated {n} tok in {:.2?} = {:.2} tok/s{sp}]",
              ids.len(), pp, ids.len() as f64 / pp.as_secs_f64(), tg, n as f64 / tg.as_secs_f64());
    normandy::prof::report();
}

/// last-token logits of the GPU path vs llama.cpp's reference
fn verify_gpu(g: &'static Gguf, dir: &Path) {
    use normandy::models::qwen35_gpu::GpuModel;
    let toks: Vec<u32> = std::fs::read(dir.join("tokens.u32")).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut m = GpuModel::load(g, 4096).unwrap();
    let v = m.cfg.n_vocab;
    let r = read_f32(&dir.join("result_output.f32"));
    {
        // layer by layer, whole prompt in one chunk if it fits
        m.taps = Some(vec![]);
        let mut st = m.new_state().unwrap();
        // all but the last token normally, then the last token alone with taps on
        m.taps = None;
        m.forward(&mut st, &toks[..toks.len() - 1]).unwrap();
        m.taps = Some(vec![]);
        let lg = m.forward(&mut st, &toks[toks.len() - 1..]).unwrap();
        let d = m.cfg.n_embd;
        let last = toks.len() - 1;
        let n0 = 1;
        // logits from the GPU hidden state computed on the CPU (isolates the GPU LM head)
        let hid: Vec<f32> = m.taps.as_ref().unwrap().last().unwrap().1.clone();
        let cpu = normandy::models::qwen35::Model::load(g).unwrap();
        let mut hn = hid.clone();
        let onw = g.tensor("output_norm.weight").map(|t| normandy::linalg::Weight::from(g, t).to_f32()).unwrap();
        normandy::ops::rms_norm_inplace(&mut hn, &onw, m.cfg.eps);
        let cl = cpu.logits(&hn, 1);
        let rl = &r[last * v..(last + 1) * v];
        let e = |a: &[f32], b: &[f32]| { let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum(); let dd: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum(); (n / dd).sqrt() };
        {
            let mut cpu_l = vec![];
            let mut tap = |name: &str, il: usize, data: &[f32], _c: usize| {
                if name == "l_out" && (il == 3 || il == 31 || il == 63) {
                    cpu_l.push((il, data[last * d..(last + 1) * d].to_vec()));
                }
            };
            let mut cst = cpu.new_state();
            cpu.forward(&mut cst, &toks, Some(&mut tap));
            let gl = m.taps.as_ref().unwrap();
            for (il, cx) in cpu_l {
                let rr = read_f32(&dir.join(format!("l_out-{il}.f32")));
                let rr = &rr[last * d..(last + 1) * d];
                let gx = &gl.iter().find(|t| t.0 == il).unwrap().1;
                println!("pos {last} l_out-{il}: CPU vs llama {:.2e} | GPU vs llama {:.2e} | GPU vs CPU {:.2e}", e(&cx, rr), e(gx, rr), e(gx, &cx));
            }
        }
        println!("last token: GPU logits vs llama {:.2e} | CPU head on GPU hidden vs llama {:.2e} | GPU vs CPU head {:.2e}", e(&lg, rl), e(&cl, rl), e(&lg, &cl));
        for (il, x) in m.taps.take().unwrap() {
            if il % 4 != 3 && il > 4 && il != m.cfg.n_layer - 1 {
                continue;
            }
            let r = read_f32(&dir.join(format!("l_out-{il}.f32")));
            let r = &r[last * d..(last + n0) * d];
            let num: f64 = x.iter().zip(r).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum();
            println!("GPU l_out-{il:<3} rel err {:.2e}", (num / den).sqrt());
        }
    }
    let r = read_f32(&dir.join("result_output.f32"));
    let argmax = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    // token by token (exercises the recurrent state + KV cache), and the whole prompt at once (chunked)
    for mode in ["one token at a time", "whole prompt"] {
        let mut st = m.new_state().unwrap();
        let mut same = 0;
        let mut last = vec![];
        if mode == "whole prompt" {
            last = m.forward(&mut st, &toks).unwrap();
        } else {
            for (i, &t) in toks.iter().enumerate() {
                let lg = m.forward(&mut st, &[t]).unwrap();
                if argmax(&lg) == argmax(&r[i * v..(i + 1) * v]) {
                    same += 1;
                }
                last = lg;
            }
        }
        let rl = &r[(toks.len() - 1) * v..];
        let num: f64 = last.iter().zip(rl).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = rl.iter().map(|b| (*b as f64).powi(2)).sum();
        println!("{mode:22}: last-token logits rel err {:.2e}, same top-1 {}{}", (num / den).sqrt(),
                 argmax(&last) == argmax(rl), if mode == "whole prompt" { String::new() } else { format!(", all positions {same}/{}", toks.len()) });
    }
}

/// mmvq throughput per quant type (n = 1), effective GB/s of weight reading
fn gpubench(g: &'static Gguf) {
    use normandy::cuda::{Arg, Device};
    use normandy::linalg::Weight;
    let mut dev = Device::open(0).unwrap();
    let mut seen = std::collections::HashSet::new();
    for t in &g.tensors {
        if !t.name.starts_with("blk") || t.dims.len() < 2 || t.cols() < 5120 || !seen.insert((t.ty, t.cols())) {
            continue;
        }
        let Some(k) = mmvq_name(t.ty) else { continue };
        let nt: usize = std::env::var("GBN").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let v4b = nt > 4 || std::env::var("GBV").is_ok();
        let gv = std::env::var("GBG").is_ok() && nt > 1;
        let rv = std::env::var("GBR").ok().and_then(|v| v.parse::<u32>().ok());
        let k1 = if rv.is_some() { k.replacen("mmvq_", ["mmvr1_", "mmvr2_", "mmvr3_", "mmvr4_"][nt - 1], 1) } else if v4b { k.replacen("mmvq_", "mmv4_", 1) } else if gv { k.replacen("mmvq_", ["", "mmvg2_", "mmvg3_", "mmvg4_"][nt - 1], 1) } else if nt <= 4 { k.replacen("mmvq_", ["mmvq1_", "mmvq2_", "mmvq3_", "mmvq4_"][nt - 1], 1) } else { k.replacen("mmvq_", "mmv4_", 1) };
        let k = k1.as_str();
        let w = Weight::from(g, t);
        let wb = dev.upload(&normandy::cuda::repack(w.ty, w.data)).unwrap();
        let x: Vec<f32> = (0..w.cols * nt).map(|i| ((i * 7) % 13) as f32 / 13.0 - 0.5).collect();
        let xb = dev.upload_f32(&x).unwrap();
        let qb = dev.alloc(nt * w.cols / 32 * 40).unwrap();
        let yb = dev.alloc(nt * w.rows * 4).unwrap();
        dev.launch("quantize_q8", ((nt * w.cols / 32) as u32).div_ceil(8), 256, 0, &[Arg::P(xb.ptr), Arg::P(qb.ptr), Arg::I((nt * w.cols / 32) as i32)]).unwrap();
        let args = [Arg::P(wb.ptr), Arg::I(w.rows as i32), Arg::I((w.cols / 256) as i32), Arg::P(qb.ptr), Arg::P(yb.ptr), Arg::I(nt as i32)];
        let grid = if let Some(r) = rv { (((w.rows as u32).div_ceil(8 * r)).min(std::env::var("GBB").ok().and_then(|v| v.parse().ok()).unwrap_or(100000)), 1) } else if !v4b { (normandy::cuda::mmvq_grid(w.rows), 1) } else { ((w.rows as u32).div_ceil(128), (nt as u32).div_ceil(64)) };
        let blk = 256;
        let smem = if v4b { normandy::cuda::v4_smem(t.ty) } else if gv || rv.is_some() { 0 } else { (nt * w.cols / 32 * 40) as u32 };
        if v4b && nt > 1 {
            dev.launch("quantize_q8k", ((nt * w.cols / 256) as u32).div_ceil(8), 256, 0, &[Arg::P(xb.ptr), Arg::P(qb.ptr), Arg::I((nt * w.cols / 256) as i32)]).unwrap();
        }
        dev.launch2(k, grid, blk, smem, &args).unwrap();
        dev.sync().unwrap();
        // warm up until the clocks are up (~0.4 s), then measure
        let tw = std::time::Instant::now();
        while tw.elapsed().as_secs_f64() < 0.4 {
            for _ in 0..20 {
                dev.launch2(k, grid, blk, smem, &args).unwrap();
            }
            dev.sync().unwrap();
        }
        let reps = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            dev.launch2(k, grid, blk, smem, &args).unwrap();
        }
        dev.sync().unwrap();
        let dt = t0.elapsed().as_secs_f64() / reps as f64;
        println!("{:8} {:28} {:6}x{:<6} {:7.1} us  {:6.1} GB/s  {:8.0} tok/s", t.ty.name(), t.name, w.rows, w.cols, dt * 1e6, w.data.len() as f64 / dt / 1e9, nt as f64 / dt);
    }
}

/// normandy serve -m model.gguf [--host 127.0.0.1] [--port 8080] [-c ctx] [--alias name] [--cpu] [--no-spec] [-t threads]
fn serve_cmd(args: &[String]) {
    let mut model = String::new();
    let mut mmproj = String::new();
    let (mut host, mut port, mut ctx, mut alias, mut cpu, mut spec) = ("127.0.0.1".to_string(), 8080u16, 16384usize, String::new(), false, true);
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "-m" | "--model" => { model = v; i += 1; }
            "--host" => { host = v; i += 1; }
            "--port" => { port = v.parse().unwrap_or(8080); i += 1; }
            "-c" | "--ctx-size" => { ctx = v.parse().unwrap_or(16384); i += 1; }
            "--alias" | "-a" => { alias = v; i += 1; }
            "-t" | "--threads" => { std::env::set_var("NORMANDY_THREADS", &v); i += 1; }
            "--mmproj" => { mmproj = v; i += 1; }
            "--no-mmproj" => mmproj.clear(),
            "--cpu" => cpu = true,
            "--devices" => { std::env::set_var("NORMANDY_DEVICES", &v); i += 1; }
            "--experts-ram" => std::env::set_var("NORMANDY_MOE_CPU", "100000"),
            "--no-spec" => spec = false,
            other => eprintln!("[normandy] ignoring argument {other}"),
        }
        i += 1;
    }
    if model.is_empty() {
        eprintln!("normandy serve -m <model.gguf> [--host H] [--port P] [-c CTX] [--alias NAME] [--cpu] [--no-spec]");
        std::process::exit(2);
    }
    if ctx == 0 {
        ctx = 16384;
    }
    let g: &'static Gguf = Box::leak(Box::new(Gguf::open(Path::new(&model)).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) })));
    let t0 = std::time::Instant::now();
    let mm: Option<&'static Gguf> = if mmproj.is_empty() { None } else {
        Some(Box::leak(Box::new(Gguf::open(Path::new(&mmproj)).unwrap_or_else(|e| { eprintln!("[normandy] mmproj: {e}"); std::process::exit(1) }))))
    };
    let mut engine = normandy::engine::Engine::new_with(g, ctx, cpu, spec, mm).unwrap_or_else(|e| { eprintln!("[normandy] load failed: {e}"); std::process::exit(1) });
    // prompt cache across restarts: same model file, context and cache formats -> the saved conversations come back
    let prompt_cache = std::env::var("NORMANDY_PROMPT_CACHE_DIR").ok().filter(|d| !d.is_empty()).map(|dir| {
        let md = std::fs::metadata(&model).ok();
        let mtime = md.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let tag = format!("normandy {} pc1|{}|{}|{}|ctx {ctx}|mmproj {}|kv {}|pool {}{}|cpu {cpu}", env!("CARGO_PKG_VERSION"), model,
                          md.as_ref().map_or(0, |m| m.len()), mtime, mmproj, env("NORMANDY_KV"), env("NORMANDY_Q4_POOL_F16"), env("NORMANDY_Q4_POOL_I8"));
        let h = tag.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
        let _ = std::fs::create_dir_all(&dir);
        (Path::new(&dir).join(format!("{h:016x}.bin")), tag)
    });
    if let Some((p, tag)) = &prompt_cache {
        if p.exists() {
            let t = std::time::Instant::now();
            match engine.load_cache(p, tag) {
                Ok((n, b)) => println!("[normandy] prompt cache: {n} entries ({} MB) restored in {:.1?}", b >> 20, t.elapsed()),
                Err(e) => eprintln!("[normandy] prompt cache not restored: {e}"),
            }
            let _ = std::fs::remove_file(p);   // used once: it lives in RAM again (and the file held conversation data)
        }
    }
    println!("[normandy] model loaded in {:.1?} on {}", t0.elapsed(), engine.backend_name());
    if alias.is_empty() {
        alias = Path::new(&model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    }
    let family = if g.str("general.architecture").unwrap_or("").starts_with("qwen4") { normandy::chat::Family::Qwen4 } else { normandy::chat::Family::Qwen35 };
    // the sampling the model's authors recommend (general.sampling.* in the GGUF): used when a request sets none
    let defaults = normandy::server::SamplingDefaults {
        temperature: g.f32("general.sampling.temp"), top_p: g.f32("general.sampling.top_p"),
        top_k: g.u64("general.sampling.top_k").map(|v| v as usize), min_p: g.f32("general.sampling.min_p"),
    };
    if defaults.temperature.is_some() || defaults.top_p.is_some() || defaults.top_k.is_some() {
        println!("[normandy] default sampling from the model: temperature {:?}, top_p {:?}, top_k {:?}, min_p {:?}",
                 defaults.temperature, defaults.top_p, defaults.top_k, defaults.min_p);
    }
    let cfg = normandy::server::ServerCfg { host, port, alias, model_path: model, family, sampling: defaults, prompt_cache };
    if let Err(e) = normandy::server::serve(engine, cfg) {
        eprintln!("[normandy] {e}");
        std::process::exit(1);
    }
}

/// small BF16 matvec kernels against each other and the CPU (real alpha/beta tensors)
fn bf16test(g: &'static Gguf) {
    use normandy::cuda::{Arg, Device};
    use normandy::linalg::Weight;
    let mut dev = Device::open(0).unwrap();
    let t = g.tensors.iter().find(|t| t.name.contains("ssm_alpha") || t.name.contains("ssm_beta")).expect("no bf16 tensor");
    let w = Weight::from(g, t);
    println!("{} {}x{} {:?}", t.name, w.rows, w.cols, w.ty.name());
    let n = 37;
    let x: Vec<f32> = (0..n * w.cols).map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0).collect();
    let wf = w.to_f32();
    let mut yr = vec![0f32; n * w.rows];
    for tt in 0..n { for r in 0..w.rows { yr[tt * w.rows + r] = (0..w.cols).map(|c| wf[r * w.cols + c] as f64 * x[tt * w.cols + c] as f64).sum::<f64>() as f32; } }
    let wb = dev.upload(w.data).unwrap();
    let xb = dev.upload_f32(&x).unwrap();
    let yb = dev.alloc(n * w.rows * 4).unwrap();
    for (k, grid) in [("mv_bf16_b", ((w.rows * n) as u32).div_ceil(8)), ("mv_bf16_t", (n as u32).div_ceil(16)), ("mv_bf16_t2", (n as u32).div_ceil(4))] {
        dev.zero(&yb).unwrap();
        dev.launch(k, grid, 256, 0, &[Arg::P(wb.ptr), Arg::I(w.rows as i32), Arg::I(w.cols as i32), Arg::P(xb.ptr), Arg::P(yb.ptr), Arg::I(n as i32)]).unwrap();
        let mut y = vec![0f32; n * w.rows];
        dev.read_f32(&yb, 0, &mut y).unwrap();
        let num: f32 = y.iter().zip(&yr).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = yr.iter().map(|b| b * b).sum();
        println!("{k:12} rel err {:.2e}", (num / den).sqrt());
    }
}

/// CPU MoE experts of one layer for 1 / 8 / 64 tokens (MB = NORMANDY_THREADS etc.)
fn moebench(g: &'static Gguf) {
    use normandy::linalg::Weight;
    let w = |n: &str| Weight::from(g, g.tensor(n).expect(n));
    let (ge, ue, de) = (w("blk.30.ffn_gate_exps.weight"), w("blk.30.ffn_up_exps.weight"), w("blk.30.ffn_down_exps.weight"));
    let (d, fe, k) = (ge.cols, de.cols, 8);
    let ne = ge.rows / fe;
    for n in [1usize, 8, 64, 256, 1024] {
        let h: Vec<f32> = (0..n * d).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        let mut rng = 12345u64;
        let ids: Vec<usize> = (0..n * k).map(|_| { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng % ne as u64) as usize }).collect();
        let wts = vec![0.125f32; n * k];
        normandy::cpu::moe_experts(&ge, &ue, &de, &h, n, d, fe, &ids, &wts, k);
        let reps = if n == 1 { 50 } else { 5 };
        let t = std::time::Instant::now();
        for _ in 0..reps {
            normandy::cpu::moe_experts(&ge, &ue, &de, &h, n, d, fe, &ids, &wts, k);
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        let distinct = { let mut v = ids.clone(); v.sort(); v.dedup(); v.len() };
        let bytes = distinct as f64 * (2.0 * fe as f64 * ge.row_bytes() as f64 + d as f64 * de.row_bytes() as f64);
        println!("{n:3} tokens: {:.2} ms, {} experts, {:.1} GB/s", dt * 1e3, distinct, bytes / dt / 1e9);
    }
}
