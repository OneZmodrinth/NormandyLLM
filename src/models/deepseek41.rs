//! DeepSeek-V4.1-Flash ("deepseek41"), CPU reference implementation, written against the official
//! deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py + engram.py (and llama.cpp's deepseek41 graph).
//! It is the yardstick every fast path is checked against: one token at a time, f32 everywhere.
//!
//! Per layer (the residual stream is carried as hc = 4 copies, "hyper-connections"):
//!   [Engram at layers 1, 14]  h += sigmoid(signed_sqrt(<rms(h_k) * w_k, rms(key_k)> / sqrt(d))) * value
//!   attention:  mixes = hc_fn . rms(h) -> pre/post/comb (comb doubly stochastic by Sinkhorn)
//!               x = sum_k pre_prev[k] h_k  (pre_prev = mix of the previous sublayer; layer 0: copy 0)
//!               h'_k = post[k] * Attn(RMSNorm(x)) + sum_j comb[j][k] h_j
//!   FFN:        same with the FFN's own mixes, collapsed with the attention's `pre`
//!               MoE: 6 of 384 experts by sqrt(softplus(router)) + bias, weights renormalised x 1.5, + shared expert
//! Attention: q = Wq_b RMSNorm(Wq_a x) (64 heads x 512), one shared K=V row per token (512), RoPE on the last
//!   64 dims (interleaved pairs). Keys = sliding window (128 raw rows) + up to 512 compressed rows picked by an
//!   indexer. Compressed KV: layers 2-19 pool 2 tokens into one row (softmax gate), layers 20-39 keep one row per
//!   token; only the "kv source" layers 2, 8, 14, 20 write it, the layers after them read it. Indexer: 32 heads x
//!   128, scores = sum_h relu(q_h . k_t) w_h; layer 20 first keeps the best 2048 blocks of 8 rows ("candidates")
//!   and the later index layers only score inside them. Output: per-head inverse RoPE, grouped low-rank Wo_a
//!   (8 groups) then Wo_b. Softmax with a learned per-head sink.

use crate::gguf::Gguf;
use crate::linalg::Weight;
use crate::ops::{rms_norm_inplace, sigmoid, silu};

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub window: usize,
    pub ratios: Vec<usize>,
    pub kv_src: Vec<i32>,  // per layer: the layer whose compressed KV it reads (-1 none)
    pub idx_src: Vec<i32>, // per layer: the layer whose top-k it uses (-1 none)
    pub cand_src: i32,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub topk: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub hc: usize,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub eps: f32,
    pub rope_base: f64,
    pub comp_rope_base: f64,
    pub yarn_factor: f64,
    pub yarn_orig: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub n_vocab: usize,
    // engram
    pub engram_layers: Vec<usize>,
    pub ngram: usize,
    pub engram_heads: usize,
    pub engram_dim: usize,
    pub engram_mult: Vec<u64>,   // [layer][ngram]
    pub engram_primes: Vec<u64>, // [layer][(ngram-1) * heads]
    pub engram_offs: Vec<u64>,
    pub engram_map: Vec<u32>,
    pub engram_pad: u32,
}

fn arr_u64(g: &Gguf, k: &str) -> Option<Vec<u64>> {
    g.get(k).and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0)).collect())
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let a = "deepseek41";
        let k = |s: &str| g.u64(&format!("{a}.{s}")).ok_or_else(|| format!("missing {a}.{s}"));
        let f = |s: &str, d: f32| g.f32(&format!("{a}.{s}")).unwrap_or(d);
        let n_layer = k("block_count")? as usize;
        let ratios: Vec<usize> = arr_u64(g, &format!("{a}.attention.compress_ratios")).ok_or("missing compress_ratios")?
            .iter().take(n_layer).map(|&x| x as usize).collect();
        // not in every GGUF: the values of the released config.json
        let kv_layers = arr_u64(g, &format!("{a}.attention.kv_source_layers")).unwrap_or(vec![2, 8, 14, 20]);
        let idx_layers = arr_u64(g, &format!("{a}.attention.indexer.source_layers")).unwrap_or(vec![2, 8, 14, 20, 24, 28, 32, 36]);
        let (mut kv_src, mut idx_src) = (vec![-1i32; n_layer], vec![-1i32; n_layer]);
        let (mut lk, mut li) = (-1i32, -1i32);
        for il in 0..n_layer {
            if kv_layers.contains(&(il as u64)) {
                lk = il as i32;
            }
            if idx_layers.contains(&(il as u64)) {
                li = il as i32;
            }
            if ratios[il] > 0 {
                if lk < 0 || li < 0 || ratios[lk as usize] != ratios[il] {
                    return Err(format!("layer {il}: compress ratio {} without a matching source layer", ratios[il]));
                }
                kv_src[il] = lk;
                idx_src[il] = li;
            }
        }
        let n_ngram = k("engram.max_ngram_size").unwrap_or(0) as usize;
        let ehe = k("engram.head_count").unwrap_or(0) as usize;
        let rope = |s: &str, d: f64| g.f32(&format!("{a}.rope.{s}")).map(|v| v as f64).unwrap_or(d);
        Ok(Config {
            n_layer,
            n_embd: k("embedding_length")? as usize,
            n_head: k("attention.head_count")? as usize,
            head_dim: k("attention.key_length")? as usize,
            rope_dim: k("rope.dimension_count")? as usize,
            q_lora: k("attention.q_lora_rank")? as usize,
            o_groups: k("attention.output_group_count")? as usize,
            o_lora: k("attention.output_lora_rank")? as usize,
            window: k("attention.sliding_window")? as usize,
            ratios,
            kv_src,
            idx_src,
            cand_src: g.u64(&format!("{a}.attention.indexer.candidate_source_layer")).map(|v| v as i32).unwrap_or(20),
            cand_blocks: g.u64(&format!("{a}.attention.indexer.candidate_top_k_blocks")).unwrap_or(2048) as usize,
            cand_block: g.u64(&format!("{a}.attention.indexer.candidate_block_size")).unwrap_or(8) as usize,
            idx_heads: k("attention.indexer.head_count")? as usize,
            idx_dim: k("attention.indexer.key_length")? as usize,
            topk: k("attention.indexer.top_k")? as usize,
            n_expert: k("expert_count")? as usize,
            n_used: k("expert_used_count")? as usize,
            n_ff: k("expert_feed_forward_length")? as usize,
            route_scale: f("expert_weights_scale", 1.0),
            swiglu_limit: g.get(&format!("{a}.swiglu_clamp_exp")).and_then(|v| v.as_arr()).and_then(|v| v.first())
                .and_then(|v| v.as_f32()).unwrap_or(0.0),
            hc: k("hyper_connection.count")? as usize,
            sinkhorn: k("hyper_connection.sinkhorn_iterations")? as usize,
            hc_eps: f("hyper_connection.epsilon", 1e-6),
            eps: f("attention.layer_norm_rms_epsilon", 1e-20),
            rope_base: rope("freq_base", 10000.0),
            comp_rope_base: g.f32(&format!("{a}.attention.compress_rope_freq_base")).map(|v| v as f64).unwrap_or(160000.0),
            yarn_factor: rope("scaling.factor", 1.0),
            yarn_orig: g.u64(&format!("{a}.rope.scaling.original_context_length")).unwrap_or(0) as f64,
            beta_fast: rope("scaling.yarn_beta_fast", 32.0),
            beta_slow: rope("scaling.yarn_beta_slow", 1.0),
            n_vocab: g.tensor("token_embd.weight").map(|t| t.rows()).unwrap_or(0),
            engram_layers: arr_u64(g, &format!("{a}.engram.layer_ids")).unwrap_or_default().iter().map(|&x| x as usize).collect(),
            ngram: n_ngram,
            engram_heads: ehe,
            engram_dim: k("engram.key_length").unwrap_or(0) as usize,
            engram_mult: arr_u64(g, &format!("{a}.engram.multipliers")).unwrap_or_default(),
            engram_primes: arr_u64(g, &format!("{a}.engram.primes")).unwrap_or_default(),
            engram_offs: arr_u64(g, &format!("{a}.engram.offsets")).unwrap_or_default(),
            engram_map: arr_u64(g, &format!("{a}.engram.token_map")).unwrap_or_default().iter().map(|&x| x as u32).collect(),
            engram_pad: k("engram.pad_id").unwrap_or(2) as u32,
        })
    }
}

/// RoPE angle table for one theta: YaRN as model.py's precompute_freqs_cis (ramp over pair index, in dim units)
pub fn rope_freqs(dim: usize, base: f64, yarn: Option<(f64, f64, f64, f64)>) -> Vec<f64> {
    let mut fr: Vec<f64> = (0..dim / 2).map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64)).collect();
    if let Some((orig, factor, bfast, bslow)) = yarn {
        let pi = std::f64::consts::PI;
        let corr = |rot: f64| dim as f64 * (orig / (rot * 2.0 * pi)).ln() / (2.0 * base.ln());
        let low = corr(bfast).floor().max(0.0);
        let high = corr(bslow).ceil().min(dim as f64 - 1.0);
        for (i, f) in fr.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = *f / factor * (1.0 - smooth) + *f * smooth;
        }
    }
    fr
}

/// rotate the last `fr.len() * 2` values of x by position `pos` (adjacent pairs as complex numbers)
pub fn rope_tail(x: &mut [f32], fr: &[f64], pos: usize, inverse: bool) {
    let n = x.len();
    let st = n - fr.len() * 2;
    for (i, f) in fr.iter().enumerate() {
        // model.py builds the angle as float32(pos) * float32(freq)
        let ang = (pos as f32 * *f as f32) as f64;
        let (s, c) = ang.sin_cos();
        let s = if inverse { -s } else { s };
        let (a, b) = (x[st + 2 * i] as f64, x[st + 2 * i + 1] as f64);
        x[st + 2 * i] = (a * c - b * s) as f32;
        x[st + 2 * i + 1] = (a * s + b * c) as f32;
    }
}

/// y = W x for one vector
fn mv(w: &Weight, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; w.rows];
    crate::cpu::matmul(w, x, 1, &mut y);
    y
}

fn rms_noweight(x: &[f32], eps: f32) -> f32 {
    let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    (1.0 / (ms + eps as f64).sqrt()) as f32
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    sinks: Vec<f32>,
    wq_a: Weight,
    q_norm: Vec<f32>,
    wq_b: Weight,
    wkv: Weight,
    kv_norm: Vec<f32>,
    wo_a: Weight,
    wo_b: Weight,
    hc_attn: (Weight, Vec<f32>, Vec<f32>), // fn, base, scale
    hc_ffn: (Weight, Vec<f32>, Vec<f32>),
    comp: Option<(Weight, Option<Weight>, Vec<f32>)>, // compressor wkv, wgate (ratio > 1), norm
    idx_k: Option<(Weight, Vec<f32>)>,                // indexer wk + k_norm (kv sources)
    idx_q: Option<(Weight, Weight)>,                  // indexer wq_b + weights_proj (index sources)
    engram: Option<(Weight, Weight, Vec<f32>)>,       // table, wkv, q*k weight [hc][d]
    router: Weight,
    bias: Vec<f32>,
    gate_e: Weight,
    up_e: Weight,
    down_e: Weight,
    sh: (Weight, Weight, Weight),
}

/// Per-sequence state.
pub struct State {
    pub pos: usize,
    window: Vec<Vec<f32>>,        // [layer][window * head_dim] ring of post-RoPE rows
    comp_kv: Vec<Vec<f32>>,       // [layer (kv sources)][n * head_dim] post-RoPE compressed rows
    comp_ik: Vec<Vec<f32>>,       // [layer (kv sources)][n * idx_dim] index keys
    cstate: Vec<(Vec<f32>, Vec<f32>)>, // compressor tail: kv, score [ratio * head_dim]
    toks: Vec<u32>,               // engram-compressed ids of the sequence so far (u32::MAX = dead)
}

pub struct Model {
    pub cfg: Config,
    embd: Weight,
    out_norm: Vec<f32>,
    head: Weight,
    layers: Vec<Layer>,
    fr_base: Vec<f64>,
    fr_comp: Vec<f64>,
}

impl Model {
    pub fn load(g: &'static Gguf) -> Result<Model, String> {
        let cfg = Config::from_gguf(g)?;
        let w = |n: &str| g.tensor(n).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {n}"));
        let v = |n: &str| w(n).map(|x| x.to_f32());
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let is_kv = cfg.kv_src[il] == il as i32;
            let is_idx = cfg.idx_src[il] == il as i32;
            let engram = if cfg.engram_layers.contains(&il) {
                let q = v(&p("engram_q.weight"))?;
                let k = v(&p("engram_k.weight"))?;
                Some((w(&p("engram_embd.weight"))?, w(&p("engram_wkv.weight"))?, q.iter().zip(&k).map(|(a, b)| a * b).collect()))
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: v(&p("attn_norm.weight"))?,
                ffn_norm: v(&p("ffn_norm.weight"))?,
                sinks: v(&p("attn_sinks.weight"))?,
                wq_a: w(&p("attn_q_a.weight"))?,
                q_norm: v(&p("attn_q_a_norm.weight"))?,
                wq_b: w(&p("attn_q_b.weight"))?,
                wkv: w(&p("attn_kv.weight"))?,
                kv_norm: v(&p("attn_kv_a_norm.weight"))?,
                wo_a: w(&p("attn_output_a.weight"))?,
                wo_b: w(&p("attn_output_b.weight"))?,
                hc_attn: (w(&p("hc_attn_fn.weight"))?, v(&p("hc_attn_base.weight"))?, v(&p("hc_attn_scale.weight"))?),
                hc_ffn: (w(&p("hc_ffn_fn.weight"))?, v(&p("hc_ffn_base.weight"))?, v(&p("hc_ffn_scale.weight"))?),
                comp: if is_kv {
                    Some((w(&p("attn_compressor_kv.weight"))?,
                          if cfg.ratios[il] > 1 { Some(w(&p("attn_compressor_gate.weight"))?) } else { None },
                          v(&p("attn_compressor_norm.weight"))?))
                } else {
                    None
                },
                idx_k: if is_kv { Some((w(&p("indexer.attn_k.weight"))?, v(&p("indexer.k_norm.weight"))?)) } else { None },
                idx_q: if is_idx { Some((w(&p("indexer.attn_q_b.weight"))?, w(&p("indexer.proj.weight"))?)) } else { None },
                engram,
                router: w(&p("ffn_gate_inp.weight"))?,
                bias: v(&p("exp_probs_b.bias"))?,
                gate_e: w(&p("ffn_gate_exps.weight"))?,
                up_e: w(&p("ffn_up_exps.weight"))?,
                down_e: w(&p("ffn_down_exps.weight"))?,
                sh: (w(&p("ffn_gate_shexp.weight"))?, w(&p("ffn_up_shexp.weight"))?, w(&p("ffn_down_shexp.weight"))?),
            });
        }
        let yarn = (cfg.yarn_orig > 0.0).then_some((cfg.yarn_orig, cfg.yarn_factor, cfg.beta_fast, cfg.beta_slow));
        Ok(Model {
            fr_base: rope_freqs(cfg.rope_dim, cfg.rope_base, None),
            fr_comp: rope_freqs(cfg.rope_dim, cfg.comp_rope_base, yarn),
            embd: w("token_embd.weight")?,
            out_norm: v("output_norm.weight")?,
            head: w("output.weight")?,
            layers,
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let r = |il: usize| c.ratios[il].max(1);
        State {
            pos: 0,
            window: (0..c.n_layer).map(|_| vec![0f32; c.window * c.head_dim]).collect(),
            comp_kv: (0..c.n_layer).map(|_| Vec::new()).collect(),
            comp_ik: (0..c.n_layer).map(|_| Vec::new()).collect(),
            cstate: (0..c.n_layer).map(|il| (vec![0f32; r(il) * c.head_dim], vec![f32::NEG_INFINITY; r(il) * c.head_dim])).collect(),
            toks: Vec::new(),
        }
    }

    /// pre / post / comb of one sublayer (Block.hc_mixes + hc_split_sinkhorn)
    fn hc_mixes(&self, h: &[f32], m: &(Weight, Vec<f32>, Vec<f32>)) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let hc = c.hc;
        let rs = rms_noweight(h, c.eps);
        let mix: Vec<f32> = mv(&m.0, h).iter().map(|v| v * rs).collect();
        let (base, sc) = (&m.1, &m.2);
        let pre: Vec<f32> = (0..hc).map(|j| sigmoid(mix[j] * sc[0] + base[j]) + c.hc_eps).collect();
        let post: Vec<f32> = (0..hc).map(|j| 2.0 * sigmoid(mix[hc + j] * sc[1] + base[hc + j])).collect();
        let mut cm: Vec<f32> = (0..hc * hc).map(|i| mix[2 * hc + i] * sc[2] + base[2 * hc + i]).collect();
        let eps = c.hc_eps;
        for j in 0..hc {
            let r = &mut cm[j * hc..(j + 1) * hc];
            let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            r.iter_mut().for_each(|v| *v = (*v - mx).exp());
            let s: f32 = r.iter().sum();
            r.iter_mut().for_each(|v| *v = *v / s + eps);
        }
        let col = |cm: &mut Vec<f32>| {
            for k in 0..hc {
                let s: f32 = (0..hc).map(|j| cm[j * hc + k]).sum();
                (0..hc).for_each(|j| cm[j * hc + k] /= s + eps);
            }
        };
        col(&mut cm);
        for _ in 1..c.sinkhorn {
            for j in 0..hc {
                let s: f32 = cm[j * hc..(j + 1) * hc].iter().sum();
                cm[j * hc..(j + 1) * hc].iter_mut().for_each(|v| *v /= s + eps);
            }
            col(&mut cm);
        }
        (pre, post, cm)
    }

    fn hc_pre(&self, h: &[f32], pre: &[f32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        (0..d).map(|i| (0..self.cfg.hc).map(|k| pre[k] * h[k * d + i]).sum()).collect()
    }

    fn hc_post(&self, x: &[f32], res: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
        let (d, hc) = (self.cfg.n_embd, self.cfg.hc);
        let mut y = vec![0f32; hc * d];
        for k in 0..hc {
            for i in 0..d {
                let mut s = post[k] * x[i];
                for j in 0..hc {
                    s += comb[j * hc + k] * res[j * d + i];
                }
                y[k * d + i] = s;
            }
        }
        y
    }

    /// Engram hash ids of the newest token (engram.py NgramHashState.forward)
    fn engram_ids(&self, st: &State, e: usize) -> Vec<usize> {
        let c = &self.cfg;
        let (ng, nh) = (c.ngram, c.engram_heads);
        let ncol = (ng - 1) * nh;
        let pad = c.engram_map[c.engram_pad as usize] as u64;
        let n = st.toks.len();
        let mut toks = vec![0u64; ng];
        let mut blocked = false;
        for s in 0..ng {
            let src = if s < n { st.toks[n - 1 - s] } else { u32::MAX };
            blocked = blocked || s >= n || src == u32::MAX;
            toks[s] = if blocked { pad } else { src as u64 };
        }
        let mult = &c.engram_mult[e * ng..(e + 1) * ng];
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        let mut out = vec![0usize; ncol];
        for o in 1..ng {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..nh {
                let col = (o - 1) * nh + h;
                out[col] = (rolling % c.engram_primes[e * ncol + col] + c.engram_offs[e * ncol + col]) as usize;
            }
        }
        out
    }

    fn engram(&self, il: usize, e: usize, st: &State, h: &mut [f32]) {
        let c = &self.cfg;
        let (table, wkv, qk) = self.layers[il].engram.as_ref().unwrap();
        let ids = self.engram_ids(st, e);
        let ed = c.engram_dim;
        let mut rows = vec![0f32; ids.len() * ed];
        for (i, &r) in ids.iter().enumerate() {
            table.row(r, &mut rows[i * ed..(i + 1) * ed]);
        }
        let kv = mv(wkv, &rows);
        let d = c.n_embd;
        let value = &kv[c.hc * d..(c.hc + 1) * d];
        for k in 0..c.hc {
            let key = &kv[k * d..(k + 1) * d];
            let hk = &h[k * d..(k + 1) * d];
            let rstd = rms_noweight(hk, c.eps) * rms_noweight(key, c.eps);
            let dot: f32 = (0..d).map(|i| hk[i] * qk[k * d + i] * key[i]).sum::<f32>() * rstd / (d as f32).sqrt();
            let gate = sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
            for i in 0..d {
                h[k * d + i] += gate * value[i];
            }
        }
    }

    fn attention(&self, il: usize, x: &[f32], st: &mut State, topk_of: &mut Vec<Vec<usize>>, cand: &mut Option<Vec<bool>>) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[il];
        let (hd, rd, pos) = (c.head_dim, c.rope_dim, st.pos);
        let ratio = c.ratios[il];
        let fr = if ratio > 0 { &self.fr_comp } else { &self.fr_base };
        let mut qr = mv(&l.wq_a, x);
        rms_norm_inplace(&mut qr, &l.q_norm, c.eps);
        let mut q = mv(&l.wq_b, &qr);
        for h in 0..c.n_head {
            rope_tail(&mut q[h * hd..(h + 1) * hd], fr, pos, false);
        }
        let mut kv = mv(&l.wkv, x);
        rms_norm_inplace(&mut kv, &l.kv_norm, c.eps);
        rope_tail(&mut kv, fr, pos, false);
        let slot = pos % c.window;
        st.window[il][slot * hd..(slot + 1) * hd].copy_from_slice(&kv);
        // keys: the window, then the selected compressed rows
        let nwin = (pos + 1).min(c.window);
        let mut n_comp = 0;
        // compressed part first (a kv source appends to the shared cache before anyone reads it)
        if ratio > 0 {
            if c.kv_src[il] == il as i32 {
                // compressor of this kv source
                let (wkv, wgate, norm) = l.comp.as_ref().unwrap();
                let lat = if ratio == 1 {
                    let mut z = mv(wkv, x);
                    rms_norm_inplace(&mut z, norm, c.eps);
                    Some(z)
                } else {
                    let s = pos % ratio;
                    let (ks, ss) = &mut st.cstate[il];
                    ks[s * hd..(s + 1) * hd].copy_from_slice(&mv(wkv, x));
                    ss[s * hd..(s + 1) * hd].copy_from_slice(&mv(wgate.as_ref().unwrap(), x));
                    if (pos + 1) % ratio == 0 {
                        let mut z = vec![0f32; hd];
                        for dd in 0..hd {
                            let mx = (0..ratio).map(|r| ss[r * hd + dd]).fold(f32::NEG_INFINITY, f32::max);
                            let e: Vec<f32> = (0..ratio).map(|r| (ss[r * hd + dd] - mx).exp()).collect();
                            let se: f32 = e.iter().sum();
                            z[dd] = (0..ratio).map(|r| ks[r * hd + dd] * e[r] / se).sum();
                        }
                        rms_norm_inplace(&mut z, norm, c.eps);
                        Some(z)
                    } else {
                        None
                    }
                };
                if let Some(mut z) = lat {
                    let gpos = pos + 1 - ratio; // a latent stands for the first token of its group
                    let (wk, kn) = l.idx_k.as_ref().unwrap();
                    let mut ik = mv(wk, &z);
                    rms_norm_inplace(&mut ik, kn, c.eps);
                    rope_tail(&mut ik, fr, gpos, false);
                    st.comp_ik[il].extend_from_slice(&ik);
                    rope_tail(&mut z, fr, gpos, false);
                    st.comp_kv[il].extend_from_slice(&z);
                }
            }
            let src = c.kv_src[il] as usize;
            n_comp = (pos + 1) / ratio;
            debug_assert_eq!(st.comp_kv[src].len(), n_comp * hd);
            if c.idx_src[il] == il as i32 && n_comp > 0 {
                let (wqb, wproj) = l.idx_q.as_ref().unwrap();
                let (ih, id) = (c.idx_heads, c.idx_dim);
                let mut iq = mv(wqb, &qr);
                for h in 0..ih {
                    rope_tail(&mut iq[h * id..(h + 1) * id], fr, pos, false);
                }
                let wsc = 1.0 / ((id as f32).sqrt() * (ih as f32).sqrt());
                let iw: Vec<f32> = mv(wproj, x).iter().map(|v| v * wsc).collect();
                let ik = &st.comp_ik[src];
                let mut score: Vec<f32> = (0..n_comp).map(|t| {
                    let k = &ik[t * id..(t + 1) * id];
                    (0..ih).map(|h| {
                        let qh = &iq[h * id..(h + 1) * id];
                        qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0) * iw[h]
                    }).sum()
                }).collect();
                if il as i32 == c.cand_src {
                    let bs = c.cand_block;
                    let nb = n_comp.div_ceil(bs);
                    let mut bsc: Vec<(f32, usize)> = (0..nb).map(|b| {
                        (score[b * bs..((b + 1) * bs).min(n_comp)].iter().cloned().fold(f32::NEG_INFINITY, f32::max), b)
                    }).collect();
                    bsc[(n_comp - 1) / bs].0 = f32::INFINITY;
                    bsc.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let mut keep = vec![false; n_comp];
                    for &(s, b) in bsc.iter().take(c.cand_blocks) {
                        if s > f32::NEG_INFINITY {
                            (b * bs..((b + 1) * bs).min(n_comp)).for_each(|t| keep[t] = true);
                        }
                    }
                    *cand = Some(keep);
                } else if c.cand_src >= 0 && (c.cand_src as usize) < il {
                    if let Some(keep) = cand.as_ref() {
                        for t in 0..n_comp {
                            if !keep.get(t).copied().unwrap_or(true) {
                                score[t] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                let k = c.topk.min(n_comp);
                let mut ord: Vec<usize> = (0..n_comp).collect();
                ord.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
                let mut sel: Vec<usize> = ord[..k].iter().cloned().filter(|&t| score[t] > f32::NEG_INFINITY).collect();
                sel.sort();
                topk_of[il] = sel;
            }
        }
        let win = &st.window[il];
        let mut keys: Vec<&[f32]> = (0..nwin).map(|k| &win[k * hd..(k + 1) * hd]).collect();
        if n_comp > 0 {
            let ckv = &st.comp_kv[c.kv_src[il] as usize];
            for &t in &topk_of[c.idx_src[il] as usize] {
                keys.push(&ckv[t * hd..(t + 1) * hd]);
            }
        }
        // sparse attention with sink, K = V
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; c.n_head * hd];
        for h in 0..c.n_head {
            let qh = &q[h * hd..(h + 1) * hd];
            let lg: Vec<f32> = keys.iter().map(|k| qh.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let mx = lg.iter().cloned().fold(-1e30f32, f32::max);
            let ex: Vec<f32> = lg.iter().map(|v| (v - mx).exp()).collect();
            let den = ex.iter().sum::<f32>() + (l.sinks[h] - mx).exp();
            let oh = &mut o[h * hd..(h + 1) * hd];
            for (e, k) in ex.iter().zip(&keys) {
                for (a, b) in oh.iter_mut().zip(k.iter()) {
                    *a += e * b;
                }
            }
            oh.iter_mut().for_each(|v| *v /= den);
            rope_tail(oh, fr, pos, true);
        }
        let _ = rd;
        // grouped Wo_a: group g reads heads [g*H/G, (g+1)*H/G) and writes o_lora rows
        let gin = c.n_head / c.o_groups * hd;
        let mut oa = vec![0f32; c.o_groups * c.o_lora];
        for g in 0..c.o_groups {
            let rb = l.wo_a.row_bytes();
            let wg = Weight { ty: l.wo_a.ty, rows: c.o_lora, cols: gin, data: &l.wo_a.data[g * c.o_lora * rb..(g + 1) * c.o_lora * rb] };
            let y = mv(&wg, &o[g * gin..(g + 1) * gin]);
            oa[g * c.o_lora..(g + 1) * c.o_lora].copy_from_slice(&y);
        }
        mv(&l.wo_b, &oa)
    }

    fn expert(&self, g: &Weight, u: &Weight, d: &Weight, x: &[f32], wt: f32) -> Vec<f32> {
        let lim = self.cfg.swiglu_limit;
        let gv = mv(g, x);
        let uv = mv(u, x);
        let a: Vec<f32> = gv.iter().zip(&uv).map(|(&g, &u)| {
            let (g, u) = if lim > 0.0 { (g.min(lim), u.clamp(-lim, lim)) } else { (g, u) };
            silu(g) * u * wt
        }).collect();
        mv(d, &a)
    }

    /// routed experts of a layer for x: (expert ids, weights)
    pub fn route(&self, il: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let c = &self.cfg;
        let l = &self.layers[il];
        let lg = mv(&l.router, x);
        let sc: Vec<f32> = lg.iter().map(|&v| {
            let sp = if v > 20.0 { v } else { v.exp().ln_1p() };
            sp.sqrt()
        }).collect();
        let mut ord: Vec<usize> = (0..c.n_expert).collect();
        ord.sort_by(|&a, &b| (sc[b] + l.bias[b]).total_cmp(&(sc[a] + l.bias[a])));
        let ids: Vec<usize> = ord[..c.n_used].to_vec();
        let mut w: Vec<f32> = ids.iter().map(|&e| sc[e]).collect();
        if c.n_used > 1 {
            let s: f32 = w.iter().sum::<f32>() + 1e-20;
            w.iter_mut().for_each(|v| *v /= s);
        }
        w.iter_mut().for_each(|v| *v *= c.route_scale);
        (ids, w)
    }

    fn moe(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[il];
        let (ids, wts) = self.route(il, x);
        let view = |w: &Weight, e: usize, rows: usize| {
            let rb = w.row_bytes();
            Weight { ty: w.ty, rows, cols: w.cols, data: &w.data[e * rows * rb..(e + 1) * rows * rb] }
        };
        let mut y = self.expert(&l.sh.0, &l.sh.1, &l.sh.2, x, 1.0);
        for (&e, &wt) in ids.iter().zip(&wts) {
            let ye = self.expert(&view(&l.gate_e, e, c.n_ff), &view(&l.up_e, e, c.n_ff), &view(&l.down_e, e, c.n_embd), x, wt);
            y.iter_mut().zip(&ye).for_each(|(a, b)| *a += b);
        }
        y
    }

    /// one token at position st.pos -> logits
    pub fn forward(&self, tok: u32, st: &mut State) -> Vec<f32> {
        let c = &self.cfg;
        let (d, hc) = (c.n_embd, c.hc);
        st.toks.push(c.engram_map.get(tok as usize).copied().unwrap_or(u32::MAX));
        let mut e0 = vec![0f32; d];
        self.embd.row(tok as usize, &mut e0);
        let mut h: Vec<f32> = (0..hc).flat_map(|_| e0.iter().cloned()).collect();
        let mut pre_prev: Option<Vec<f32>> = None;
        let mut topk_of: Vec<Vec<usize>> = vec![Vec::new(); c.n_layer];
        let mut cand: Option<Vec<bool>> = None;
        for il in 0..c.n_layer {
            let l = &self.layers[il];
            if let Some(e) = c.engram_layers.iter().position(|&x| x == il) {
                self.engram(il, e, st, &mut h);
            }
            let (apre, apost, acomb) = self.hc_mixes(&h, &l.hc_attn);
            let mut x = match &pre_prev {
                Some(p) => self.hc_pre(&h, p),
                None => h[..d].to_vec(),
            };
            rms_norm_inplace(&mut x, &l.attn_norm, c.eps);
            let a = self.attention(il, &x, st, &mut topk_of, &mut cand);
            h = self.hc_post(&a, &h, &apost, &acomb);
            let (fpre, fpost, fcomb) = self.hc_mixes(&h, &l.hc_ffn);
            let mut x = self.hc_pre(&h, &apre);
            rms_norm_inplace(&mut x, &l.ffn_norm, c.eps);
            let f = self.moe(il, &x);
            h = self.hc_post(&f, &h, &fpost, &fcomb);
            pre_prev = Some(fpre);
        }
        let mut x = self.hc_pre(&h, pre_prev.as_ref().unwrap());
        rms_norm_inplace(&mut x, &self.out_norm, c.eps);
        st.pos += 1;
        mv(&self.head, &x)
    }
}
