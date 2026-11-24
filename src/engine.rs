//! Text generation on top of a model backend: prompt cache (prefix reuse with a state snapshot at the end of the
//! previous prompt, needed because the recurrent DeltaNet state cannot be rewound), sampling, MTP speculative
//! decoding (exact: a draft is accepted only if the target model's own sample equals it).

use crate::gguf::Gguf;
use crate::models::qwen35::{Model, State};
use crate::models::qwen35_gpu::{GpuModel, GpuState};
use crate::tokenizer::Tokenizer;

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
}

/// checkpoint slots: start of the last turn of the previous prompt, end of the previous prompt
const CK_TURN: usize = 0;
const CK_END: usize = 1;

impl Engine {
    pub fn new(g: &'static Gguf, n_ctx: usize, cpu: bool, spec: bool) -> Result<Engine, String> {
        let tok = Tokenizer::from_gguf(g)?;
        let gpu_ok = !cpu && crate::cuda::device_count() > 0;
        let be = if gpu_ok {
            let mut m = GpuModel::load(g, n_ctx)?;
            m.spec = spec;
            let st = m.new_state()?;
            Backend::Gpu(Box::new(m), Box::new(st))
        } else {
            let m = Model::load(g)?;
            let st = m.new_state();
            Backend::Cpu(Box::new(m), Box::new(st), vec![None, None])
        };
        let spec = spec && matches!(&be, Backend::Gpu(m, _) if m.has_mtp());
        let n_ctx = match &be { Backend::Gpu(m, _) => m.max_ctx, _ => n_ctx };
        let max_draft = match &be { Backend::Gpu(m, _) => m.max_draft, _ => 1 };
        let pmin = std::env::var("NORMANDY_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.65);
        let im_start = tok.token_id("<|im_start|>");
        Ok(Engine { be, tok, n_ctx, spec, max_draft, pmin, tokens: vec![], ckpt: vec![None, None], im_start })
    }

    pub fn backend_name(&self) -> String {
        match &self.be {
            Backend::Gpu(m, _) => format!("cuda ({})", m.devs.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(" + ")),
            Backend::Cpu(..) => format!("cpu ({} threads)", crate::linalg::n_threads()),
        }
    }

    fn n_vocab(&self) -> usize {
        match &self.be {
            Backend::Gpu(m, _) => m.cfg.n_vocab,
            Backend::Cpu(m, _, _) => m.cfg.n_vocab,
        }
    }

    fn forward(&mut self, toks: &[u32]) -> Result<Vec<f32>, String> {
        match &mut self.be {
            Backend::Gpu(m, st) => m.forward(st, toks),
            Backend::Cpu(m, st, _) => {
                let h = m.forward(st, toks, None);
                let d = m.cfg.n_embd;
                Ok(m.logits(&h[(toks.len() - 1) * d..], 1))
            }
        }
    }

    fn reset(&mut self) -> Result<(), String> {
        match &mut self.be {
            Backend::Gpu(m, st) => m.reset(st)?,
            Backend::Cpu(m, st, _) => **st = m.new_state(),
        }
        self.tokens.clear();
        Ok(())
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

    /// Bring the state to `prompt`, reusing the current state or a checkpoint whose tokens are a prefix of it.
    /// Returns (logits after the last prompt token, number of reused tokens).
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(Vec<f32>, usize), String> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() + 1 >= self.n_ctx {
            return Err(format!("the prompt ({} tokens) does not fit into the context ({} tokens)", prompt.len(), self.n_ctx));
        }
        let is_prefix = |a: &[u32], b: &[u32]| a.len() > b.len() && a[..b.len()] == *b;
        // identical to the last prompt (regenerate): its end checkpoint has the logits
        if let Some((t, Some(lg))) = &self.ckpt[CK_END] {
            if t.as_slice() == prompt {
                let lg = lg.clone();
                if self.restore_ckpt(CK_END)? {
                    return Ok((lg, prompt.len()));
                }
            }
        }
        let mut cached = 0;
        if !self.tokens.is_empty() && is_prefix(prompt, &self.tokens) {
            cached = self.tokens.len();
        } else {
            let best = (0..self.ckpt.len())
                .filter(|&k| matches!(&self.ckpt[k], Some((t, _)) if !t.is_empty() && is_prefix(prompt, t)))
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
            self.forward(&prompt[cached..cut])?;
            self.tokens = prompt[..cut].to_vec();
            self.save_ckpt(CK_TURN, None)?;
            let logits = self.forward(&prompt[cut..])?;
            self.tokens = prompt.to_vec();
            self.save_ckpt(CK_END, Some(logits.clone()))?;
            return Ok((logits, cached));
        }
        let logits = self.forward(&prompt[cached..])?;
        self.tokens = prompt.to_vec();
        self.save_ckpt(CK_END, Some(logits.clone()))?;
        Ok((logits, cached))
    }

    /// Generate after `prompt`; `on_token(id)` returns false to stop early.
    pub fn generate(&mut self, prompt: &[u32], s: &Sampling, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Stats, String> {
        let t0 = std::time::Instant::now();
        let (logits, cached) = self.prefill(prompt)?;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        if crate::prof::enabled() {
            eprintln!("[prefill {} tokens]", prompt.len() - cached);
            crate::prof::report();
            crate::prof::reset();
        }
        let t1 = std::time::Instant::now();
        let mut rng = Rng::new(s.seed);
        let v = self.n_vocab();
        let mut st = Stats { prompt_tokens: prompt.len(), cached_tokens: cached, prompt_ms, gen_tokens: 0, gen_ms: 0.0, drafts: 0, accepted: 0, finish: "length" };
        let max_new = s.max_tokens.min(self.n_ctx.saturating_sub(prompt.len() + 2));
        let eot = self.tok.eot.clone();
        let mut next = sample(&logits, s, &mut rng);
        loop {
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
                if stop {
                    break;
                }
                next = match new_next {
                    Some(a) => a,
                    None => sample(&lg[(n - 1) * v..n * v], s, &mut rng),
                };
            } else {
                let lg = self.forward(&[next])?;
                self.tokens.push(next);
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
