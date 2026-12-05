//! Qwen4 35B-A3B ("qwen4exp") CPU reference, written from llama.cpp's qwen4exp graph (b13000):
//!
//!   residual: hc = 4 parallel streams [hc][n_embd], starting as copies of the token embedding
//!   per layer:  (PLE at its layer)  mix_attn -> Mixer -> combine   mix_ffn -> MoE -> combine
//!     mix:      xn_s = RMSNorm(h_s) * g_s;  [lo | inject] = W_down_inject xn / hc;  gate = W_up silu(lo)
//!               x = mean_s(xn_s * sigmoid(gate_s))
//!     combine:  h_s += block_out * 2 sigmoid(inject_s)
//!   Mixer: Gated DeltaNet (3 of 4 layers, sigmoid output gate) | gated GQA attention with QSA: the attention
//!          only reads the top 512 blocks of 4 cells (scored by an indexer on mean-pooled keys) plus the tail
//!   MoE:   softmax top-8 of 256 experts (renormalised) + shared expert * sigmoid(w . x)
//!   PLE:   16 hashed n-gram rows (2- and 3-grams) of a 160M-row table -> gated value + dilated causal conv
//!   out:   final mix (no inject) is the output norm -> lm head

use super::deepseek41::dump;
use super::qwen35::delta_step;
use crate::gguf::Gguf;
use crate::linalg::{dot, matmul, par_for, Weight};
use crate::ops::*;

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub recurrent: Vec<bool>,
    pub d_conv: usize,
    pub d_inner: usize,
    pub k_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub n_vocab: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub kpool: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_dim: usize,
    pub ple_kernel: usize,
    pub ple_eos: u32,
    /// token id the n-gram hash uses for image rows
    pub ple_image: u32,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

fn arr_u64(g: &Gguf, k: &str) -> Vec<u64> {
    g.get(k).and_then(|v| v.as_arr()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0)).collect()).unwrap_or_default()
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let a = g.str("general.architecture").unwrap_or("qwen4exp").to_string();
        let k = |s: &str| g.u64(&format!("{a}.{s}")).ok_or_else(|| format!("missing {a}.{s}"));
        let n_layer = k("block_count")? as usize;
        let d_inner = k("ssm.inner_size")? as usize;
        let interval = g.u64(&format!("{a}.full_attention_interval")).unwrap_or(4) as usize;
        let recurrent: Vec<bool> = match g.get(&format!("{a}.attention.recurrent_layers")).and_then(|v| v.as_arr()) {
            Some(v) => v.iter().take(n_layer).map(|x| x.as_u64().map(|n| n != 0).unwrap_or(true)).collect(),
            None => (0..n_layer).map(|i| (i + 1) % interval != 0).collect(),
        };
        let ratios = arr_u64(g, &format!("{a}.attention.compress_ratios"));
        let kpool = ratios.iter().copied().find(|&r| r > 0).unwrap_or(0) as usize;
        let ple_layers = arr_u64(g, &format!("{a}.ple.layers"));
        let per_gram = k("ple.heads_per_ngram").unwrap_or(0) as usize;
        Ok(Config {
            n_layer,
            n_embd: k("embedding_length")? as usize,
            n_head: k("attention.head_count")? as usize,
            n_head_kv: k("attention.head_count_kv")? as usize,
            head_dim: k("attention.key_length")? as usize,
            n_rot: k("rope.dimension_count")? as usize,
            rope_base: g.f32(&format!("{a}.rope.freq_base")).unwrap_or(1e7),
            eps: g.f32(&format!("{a}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            recurrent,
            d_conv: k("ssm.conv_kernel")? as usize,
            d_inner,
            k_dim: k("ssm.state_size")? as usize,
            k_heads: k("ssm.group_count")? as usize,
            v_heads: k("ssm.time_step_rank")? as usize,
            n_vocab: g.tensor("token_embd.weight").map(|t| t.rows()).unwrap_or(0),
            hc: k("hyper_connection.count")? as usize,
            hc_lr: k("hyper_connection.low_rank")? as usize,
            idx_heads: k("attention.indexer.head_count")? as usize,
            idx_dim: k("attention.indexer.key_length")? as usize,
            idx_topk: k("attention.indexer.top_k")? as usize,
            kpool,
            n_expert: k("expert_count")? as usize,
            n_expert_used: k("expert_used_count")? as usize,
            n_ff_exp: k("expert_feed_forward_length")? as usize,
            n_ff_shexp: k("expert_shared_feed_forward_length")? as usize,
            ple_layer: ple_layers.first().map(|&l| l as usize),
            ple_ngram: k("ple.ngram_size").unwrap_or(0) as usize,
            ple_per_gram: per_gram,
            ple_dim: k("embedding_length_per_layer_input").unwrap_or(0) as usize,
            ple_kernel: k("ple.conv_kernel").unwrap_or(0) as usize,
            ple_eos: k("ple.eos_token_id").unwrap_or(0) as u32,
            ple_image: k("ple.image_token_id").unwrap_or(0) as u32,
            ple_mult: arr_u64(g, &format!("{a}.ple.layer_multipliers")),
            ple_off: arr_u64(g, &format!("{a}.ple.head_offsets")),
            ple_vocab: arr_u64(g, &format!("{a}.ple.head_vocab_sizes")),
        })
    }
    pub fn v_dim(&self) -> usize {
        self.d_inner / self.v_heads
    }
    pub fn conv_ch(&self) -> usize {
        self.d_inner + 2 * self.k_heads * self.k_dim
    }
    pub fn ple_heads(&self) -> usize {
        (self.ple_ngram.saturating_sub(1)) * self.ple_per_gram
    }

    /// PLE table rows of token i of `toks` (its n-grams with the tokens before it; EOS or the sequence start cuts
    /// the context, the missing tokens count as EOS)
    pub fn ple_rows(&self, toks: &[u32], i: usize) -> Vec<usize> {
        let ng = self.ple_ngram;
        let eos = self.ple_eos as i64;
        let mut ctx = vec![0i64; ng];
        ctx[0] = toks[i] as i64;
        let mut cut = false;
        for s in 1..ng {
            let t = if cut || i < s { -1 } else { toks[i - s] as i64 };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        let mut out = vec![0usize; self.ple_heads()];
        for gram in 2..=ng {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.ple_mult[0]);
            for j in 1..gram {
                mixed ^= (ctx[j] as u64).wrapping_mul(self.ple_mult[j]);
            }
            for gi in 0..self.ple_per_gram {
                let h = (gram - 2) * self.ple_per_gram + gi;
                out[h] = (mixed % self.ple_vocab[h] + self.ple_off[h]) as usize;
            }
        }
        out
    }
}

/// one hyper-connection mixer: grouped norm gamma [hc][n_embd], down (+ inject rows), up
pub(crate) struct Hc {
    pub norm: Vec<f32>,
    pub down: Weight,
    pub up: Weight,
    pub inject: bool,
}

pub(crate) enum Mixer {
    Delta { qkvz: Weight, ba: Weight, dt_bias: Vec<f32>, a: Vec<f32>, conv: Vec<f32>, norm: Vec<f32>, out: Weight },
    Attn { q: Weight, k: Weight, v: Weight, q_norm: Vec<f32>, k_norm: Vec<f32>, o: Weight,
           iq: Weight, ik: Weight, iq_norm: Vec<f32>, ik_norm: Vec<f32> },
}

pub(crate) struct Ple {
    pub key: Weight,
    pub value: Weight,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv: Vec<f32>, // [hc*n_embd][kernel]
}

pub(crate) struct Layer {
    pub hc_attn: Hc,
    pub hc_ffn: Hc,
    pub mixer: Mixer,
    pub ple: Option<Ple>,
    pub router: Weight,
    pub gate_e: Weight,
    pub up_e: Weight,
    pub down_e: Weight,
    pub sh_gate_w: Vec<f32>,
    pub sh: (Weight, Weight, Weight),
}

pub struct Model {
    pub cfg: Config,
    pub(crate) embd: Weight,
    pub(crate) ple_table: Option<Weight>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) head_hc: Hc,
    pub(crate) output: Weight,
}

/// Per-sequence state.
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    pub(crate) toks: Vec<u32>,
    pub(crate) kv: Vec<(Vec<f32>, Vec<f32>)>, // attention layers: [cell][kv_head][head_dim]
    pub(crate) idx_raw: Vec<Vec<f32>>,        // attention layers: [cell][idx_dim] raw indexer keys
    pub(crate) idx_pool: Vec<Vec<f32>>,       // attention layers: [block][idx_dim] pooled, normed, rotated keys
    pub(crate) conv: Vec<Vec<f32>>,           // linear layers: [d_conv-1][conv_ch]
    pub(crate) ssm: Vec<Vec<f32>>,            // linear layers: [v_heads][k_dim][v_dim]
    pub(crate) ple_hist: Vec<f32>,            // [(kernel-1)*ngram][hc*n_embd] previous normalized PLE values
}

fn sgn(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

impl Model {
    pub fn load(g: &'static Gguf) -> Result<Model, String> {
        let cfg = Config::from_gguf(g)?;
        let w = |n: &str| g.tensor(n).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {n}"));
        let v = |n: &str| w(n).map(|x| x.to_f32());
        let rows = |wt: &Weight, r0: usize, n: usize| {
            let rb = wt.row_bytes();
            Weight { ty: wt.ty, rows: n, cols: wt.cols, data: &wt.data[r0 * rb..(r0 + n) * rb] }
        };
        let hc = |p: &str, inject: bool| -> Result<Hc, String> {
            let down = if inject { w(&format!("{p}_down_inject.weight"))? } else { w(&format!("{p}_down.weight"))? };
            Ok(Hc { norm: v(&format!("{p}_norm.weight"))?, down, up: w(&format!("{p}_up.weight"))?, inject })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let mixer = if cfg.recurrent[il] {
                Mixer::Delta {
                    qkvz: w(&p("attn_qkv_gate.weight"))?,
                    ba: w(&p("ssm_beta_alpha.weight"))?,
                    dt_bias: v(&p("ssm_dt.bias"))?,
                    a: v(&p("ssm_a"))?,
                    conv: v(&p("ssm_conv1d.weight"))?,
                    norm: v(&p("ssm_norm.weight"))?,
                    out: w(&p("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: w(&p("attn_q.weight"))?,
                    k: w(&p("attn_k.weight"))?,
                    v: w(&p("attn_v.weight"))?,
                    q_norm: v(&p("attn_q_norm.weight"))?,
                    k_norm: v(&p("attn_k_norm.weight"))?,
                    o: w(&p("attn_output.weight"))?,
                    iq: w(&p("indexer.q_proj.weight"))?,
                    ik: w(&p("indexer.k_proj.weight"))?,
                    iq_norm: v(&p("indexer.q_norm.weight"))?,
                    ik_norm: v(&p("indexer.k_norm.weight"))?,
                }
            };
            let ple = if cfg.ple_layer == Some(il) {
                Some(Ple {
                    key: w(&p("ple_key.weight"))?,
                    value: w(&p("ple_value.weight"))?,
                    norm_key: v(&p("ple_norm_key.weight"))?,
                    norm_query: v(&p("ple_norm_query.weight"))?,
                    norm_conv: v(&p("ple_norm_conv.weight"))?,
                    conv: v(&p("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let _ = rows;
            layers.push(Layer {
                hc_attn: hc(&p("hc_attn"), true)?,
                hc_ffn: hc(&p("hc_ffn"), true)?,
                mixer,
                ple,
                router: w(&p("ffn_gate_inp.weight"))?,
                gate_e: w(&p("ffn_gate_exps.weight"))?,
                up_e: w(&p("ffn_up_exps.weight"))?,
                down_e: w(&p("ffn_down_exps.weight"))?,
                sh_gate_w: v(&p("ffn_gate_inp_shexp.weight"))?,
                sh: (w(&p("ffn_gate_shexp.weight"))?, w(&p("ffn_up_shexp.weight"))?, w(&p("ffn_down_shexp.weight"))?),
            });
        }
        Ok(Model {
            embd: w("token_embd.weight")?,
            ple_table: w("per_layer_token_embd.weight").ok(),
            head_hc: hc("output_hc", false)?,
            output: w("output.weight").or_else(|_| w("token_embd.weight"))?,
            layers,
            cfg,
        })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let mut st = State { pos: 0, toks: vec![], kv: vec![], idx_raw: vec![], idx_pool: vec![], conv: vec![], ssm: vec![],
                             ple_hist: vec![0.0; (c.ple_kernel.max(1) - 1) * c.ple_ngram * c.hc * c.n_embd] };
        for il in 0..c.n_layer {
            let rec = c.recurrent[il];
            st.kv.push((vec![], vec![]));
            st.idx_raw.push(vec![]);
            st.idx_pool.push(vec![]);
            st.conv.push(if rec { vec![0.0; (c.d_conv - 1) * c.conv_ch()] } else { vec![] });
            st.ssm.push(if rec { vec![0.0; c.v_heads * c.k_dim * c.v_dim()] } else { vec![] });
        }
        st
    }

    /// hyper-connection mixer for n tokens of h [n][hc][d] -> (mixed [n][d], inject [n][hc])
    fn hc_mix(&self, m: &Hc, h: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (d, hc, lr) = (c.n_embd, c.hc, c.hc_lr);
        let mut xn = vec![0f32; n * hc * d];
        for r in 0..n * hc {
            rms_norm(&h[r * d..(r + 1) * d], &m.norm[(r % hc) * d..(r % hc + 1) * d], c.eps, &mut xn[r * d..(r + 1) * d]);
        }
        let nd = m.down.rows;
        let mut lo = vec![0f32; n * nd];
        matmul(&m.down, &xn, n, &mut lo);
        lo.iter_mut().for_each(|v| *v /= hc as f32);
        let mut inject = vec![0f32; n * hc];
        let mut act = vec![0f32; n * lr];
        for t in 0..n {
            for j in 0..lr {
                act[t * lr + j] = silu(lo[t * nd + j]);
            }
            if m.inject {
                inject[t * hc..(t + 1) * hc].copy_from_slice(&lo[t * nd + lr..t * nd + lr + hc]);
            }
        }
        let mut gate = vec![0f32; n * hc * d];
        matmul(&m.up, &act, n, &mut gate);
        let mut mixed = vec![0f32; n * d];
        for t in 0..n {
            for s in 0..hc {
                let b = (t * hc + s) * d;
                for i in 0..d {
                    mixed[t * d + i] += xn[b + i] * sigmoid(gate[b + i]);
                }
            }
            mixed[t * d..(t + 1) * d].iter_mut().for_each(|v| *v /= hc as f32);
        }
        (mixed, inject)
    }

    fn hc_combine(&self, h: &mut [f32], out: &[f32], inject: &[f32], n: usize) {
        let (d, hc) = (self.cfg.n_embd, self.cfg.hc);
        for t in 0..n {
            for s in 0..hc {
                let w = 2.0 * sigmoid(inject[t * hc + s]);
                let b = (t * hc + s) * d;
                for i in 0..d {
                    h[b + i] += out[t * d + i] * w;
                }
            }
        }
    }

    fn ple(&self, il: usize, st: &mut State, h: &mut [f32], n: usize) {
        let c = &self.cfg;
        let p = self.layers[il].ple.as_ref().unwrap();
        let table = self.ple_table.as_ref().unwrap();
        let (d, hc, pd, nh) = (c.n_embd, c.hc, c.ple_dim, c.ple_heads());
        let hd = hc * d;
        let t0 = st.toks.len() - n;
        let mut emb = vec![0f32; n * nh * pd];
        for t in 0..n {
            for (hh, r) in c.ple_rows(&st.toks, t0 + t).into_iter().enumerate() {
                table.row(r, &mut emb[(t * nh + hh) * pd..(t * nh + hh + 1) * pd]);
            }
        }
        let mut key = vec![0f32; n * hd];
        let mut value = vec![0f32; n * d];
        matmul(&p.key, &emb, n, &mut key);
        matmul(&p.value, &emb, n, &mut value);
        let grouped = |x: &mut [f32], w: &[f32]| {
            for r in 0..x.len() / d {
                rms_norm_inplace(&mut x[r * d..(r + 1) * d], &w[(r % hc) * d..(r % hc + 1) * d], c.eps);
            }
        };
        grouped(&mut key, &p.norm_key);
        let mut query = h.to_vec();
        grouped(&mut query, &p.norm_query);
        let mut gated = vec![0f32; n * hd];
        for t in 0..n {
            for s in 0..hc {
                let b = (t * hc + s) * d;
                let sc = dot(&key[b..b + d], &query[b..b + d]) / (d as f32).sqrt();
                let gate = sigmoid(sgn(sc) * sc.abs().max(1e-6).sqrt());
                for i in 0..d {
                    gated[b + i] = value[t * d + i] * gate;
                }
            }
        }
        dump(&format!("ple_gated_value-{il}"), &gated[(n - 1) * hd..]);
        let mut normed = gated.clone();
        grouped(&mut normed, &p.norm_conv);
        // depthwise causal conv, dilation = n-gram size: out[c,t] = sum_k w[c,k] x[c, t - (K-1-k)*dil]
        let (kern, dil) = (c.ple_kernel, c.ple_ngram);
        let hist_n = (kern - 1) * dil;
        let mut seq = st.ple_hist.clone(); // hist_n rows, then this batch
        seq.extend_from_slice(&normed);
        for t in 0..n {
            for ch in 0..hd {
                let mut s = 0.0;
                for k in 0..kern {
                    let src = hist_n + t - (kern - 1 - k) * dil;
                    s += p.conv[ch * kern + k] * seq[src * hd + ch];
                }
                let cv = silu(s);
                if t == n - 1 {
                    normed[t * hd + ch] = cv;
                }
                h[t * hd + ch] += gated[t * hd + ch] + cv;
            }
        }
        dump(&format!("ple_conv_out-{il}"), &normed[(n - 1) * hd..]);
        st.ple_hist = seq[seq.len() - hist_n * hd..].to_vec();
    }

    fn delta(&self, il: usize, st: &mut State, x: &[f32], n: usize, out: &mut [f32]) {
        let Mixer::Delta { qkvz, ba, dt_bias, a, conv, norm, out: wout } = &self.layers[il].mixer else { unreachable!() };
        let c = &self.cfg;
        let (ch, kc, kd, vd, kh, vh) = (c.conv_ch(), c.d_conv, c.k_dim, c.v_dim(), c.k_heads, c.v_heads);
        let nz = c.d_inner;
        let mut qz = vec![0f32; n * (ch + nz)];
        matmul(qkvz, x, n, &mut qz);
        let mut bab = vec![0f32; n * 2 * vh];
        matmul(ba, x, n, &mut bab);
        let cs = &mut st.conv[il];
        let mut conv_out = vec![0f32; n * ch];
        for t in 0..n {
            for cc in 0..ch {
                let mut s = 0.0;
                for j in 0..kc {
                    let src = t as isize - (kc as isize - 1) + j as isize;
                    let v = if src >= 0 { qz[src as usize * (ch + nz) + cc] } else { cs[(kc as isize - 1 + src) as usize * ch + cc] };
                    s += conv[cc * kc + j] * v;
                }
                conv_out[t * ch + cc] = silu(s);
            }
        }
        let mut hist = cs.clone();
        for t in 0..n {
            hist.extend_from_slice(&qz[t * (ch + nz)..t * (ch + nz) + ch]);
        }
        let keep = (kc - 1) * ch;
        *cs = hist[hist.len() - keep..].to_vec();
        let scale = 1.0 / (kd as f32).sqrt();
        let ssm = &mut st.ssm[il];
        let mut o = vec![0f32; n * vh * vd];
        let ssm_p = ssm.as_mut_ptr() as usize;
        let o_p = o.as_mut_ptr() as usize;
        par_for(vh, |hv| {
            let s = unsafe { std::slice::from_raw_parts_mut((ssm_p as *mut f32).add(hv * kd * vd), kd * vd) };
            let kh_i = hv % kh;
            let mut q = vec![0f32; kd];
            let mut k = vec![0f32; kd];
            let mut kv = vec![0f32; vd];
            for t in 0..n {
                let row = &conv_out[t * ch..(t + 1) * ch];
                q.copy_from_slice(&row[kh_i * kd..(kh_i + 1) * kd]);
                k.copy_from_slice(&row[(kh + kh_i) * kd..(kh + kh_i + 1) * kd]);
                let v = &row[2 * kh * kd + hv * vd..2 * kh * kd + (hv + 1) * vd];
                l2_norm_inplace(&mut q, c.eps);
                l2_norm_inplace(&mut k, c.eps);
                let g = softplus(bab[t * 2 * vh + vh + hv] + dt_bias[hv]) * a[hv];
                let b = sigmoid(bab[t * 2 * vh + hv]);
                let op = unsafe { std::slice::from_raw_parts_mut((o_p as *mut f32).add((t * vh + hv) * vd), vd) };
                delta_step(s, &q, &k, v, g.exp(), b, scale, &mut kv, op);
            }
        });
        for t in 0..n {
            for hv in 0..vh {
                let base = (t * vh + hv) * vd;
                rms_norm_inplace(&mut o[base..base + vd], norm, c.eps);
                for j in 0..vd {
                    o[base + j] *= sigmoid(qz[t * (ch + nz) + ch + hv * vd + j]);
                }
            }
        }
        matmul(wout, &o, n, out);
    }

    fn attn(&self, il: usize, st: &mut State, x: &[f32], n: usize, out: &mut [f32]) {
        let Mixer::Attn { q: wq, k: wk, v: wv, q_norm, k_norm, o: wo, iq, ik, iq_norm, ik_norm } = &self.layers[il].mixer else { unreachable!() };
        let c = &self.cfg;
        let (hd, nh, nkv, id, ih, kp) = (c.head_dim, c.n_head, c.n_head_kv, c.idx_dim, c.idx_heads, c.kpool);
        let p0 = st.pos;
        // indexer: raw keys into the cache, pools that complete get their pooled key
        let mut kraw = vec![0f32; n * id];
        matmul(ik, x, n, &mut kraw);
        st.idx_raw[il].extend_from_slice(&kraw);
        let total = p0 + n;
        while (st.idx_pool[il].len() / id + 1) * kp <= total && kp > 0 {
            let b = st.idx_pool[il].len() / id;
            let mut pk = vec![0f32; id];
            for m in 0..kp {
                for j in 0..id {
                    pk[j] += st.idx_raw[il][(b * kp + m) * id + j];
                }
            }
            pk.iter_mut().for_each(|v| *v /= kp as f32);
            rms_norm_inplace(&mut pk, ik_norm, c.eps);
            rope_neox(&mut pk, b * kp, c.n_rot, c.rope_base);
            st.idx_pool[il].extend_from_slice(&pk);
        }
        let mut iqv = vec![0f32; n * ih * id];
        matmul(iq, x, n, &mut iqv);
        // q / gate / k / v
        let mut qg = vec![0f32; n * nh * hd * 2];
        let mut k = vec![0f32; n * nkv * hd];
        let mut v = vec![0f32; n * nkv * hd];
        matmul(wq, x, n, &mut qg);
        matmul(wk, x, n, &mut k);
        matmul(wv, x, n, &mut v);
        let mut q = vec![0f32; n * nh * hd];
        let mut gate = vec![0f32; n * nh * hd];
        for t in 0..n {
            let pos = p0 + t;
            for hh in 0..nh {
                let src = &qg[(t * nh + hh) * 2 * hd..];
                let qd = &mut q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
                qd.copy_from_slice(&src[..hd]);
                gate[(t * nh + hh) * hd..(t * nh + hh + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
                rms_norm_inplace(qd, q_norm, c.eps);
                rope_neox(qd, pos, c.n_rot, c.rope_base);
            }
            for hh in 0..nkv {
                let kd = &mut k[(t * nkv + hh) * hd..(t * nkv + hh + 1) * hd];
                rms_norm_inplace(kd, k_norm, c.eps);
                rope_neox(kd, pos, c.n_rot, c.rope_base);
            }
            for hh in 0..ih {
                let qd = &mut iqv[(t * ih + hh) * id..(t * ih + hh + 1) * id];
                rms_norm_inplace(qd, iq_norm, c.eps);
                rope_neox(qd, pos, c.n_rot, c.rope_base);
            }
        }
        st.kv[il].0.extend_from_slice(&k);
        st.kv[il].1.extend_from_slice(&v);
        // QSA selection per token: top pools by indexer score among the complete visible pools, plus the tail
        let n_top = if kp > 0 { c.idx_topk / kp } else { 0 };
        let isc = 1.0 / (id as f32).sqrt();
        let pool = &st.idx_pool[il];
        let sel: Vec<Vec<usize>> = (0..n).map(|t| {
            let pos = p0 + t;
            if kp == 0 {
                return (0..=pos).collect();
            }
            let nv = (pos + 1) / kp;
            let mut cells: Vec<usize> = if nv <= n_top {
                (0..nv * kp).collect()
            } else {
                let qv = &iqv[t * ih * id..(t + 1) * ih * id];
                let mut sc: Vec<(f32, usize)> = (0..nv).map(|b| {
                    let kb = &pool[b * id..(b + 1) * id];
                    ((0..ih).map(|hh| dot(&qv[hh * id..(hh + 1) * id], kb).max(0.0)).sum::<f32>() * isc, b)
                }).collect();
                sc.select_nth_unstable_by(n_top - 1, |a, b| b.0.total_cmp(&a.0));
                let mut bl: Vec<usize> = sc[..n_top].iter().map(|x| x.1).collect();
                bl.sort();
                bl.iter().flat_map(|&b| b * kp..(b + 1) * kp).collect()
            };
            let n_tail = (pos + 1) % kp;
            cells.extend(pos + 1 - n_tail..=pos);
            cells
        }).collect();
        let (kc, vc) = (&st.kv[il].0, &st.kv[il].1);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut att = vec![0f32; n * nh * hd];
        let att_p = att.as_mut_ptr() as usize;
        par_for(n * nh, |idx| {
            let (t, hh) = (idx / nh, idx % nh);
            let kvh = hh / group;
            let qv = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
            let cells = &sel[t];
            let mut sc: Vec<f32> = cells.iter().map(|&p| dot(qv, &kc[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd]) * scale).collect();
            softmax_inplace(&mut sc);
            let o = unsafe { std::slice::from_raw_parts_mut((att_p as *mut f32).add((t * nh + hh) * hd), hd) };
            for (&p, w) in cells.iter().zip(&sc) {
                let vrow = &vc[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
                for j in 0..hd {
                    o[j] += w * vrow[j];
                }
            }
        });
        for (a, g) in att.iter_mut().zip(&gate) {
            *a *= sigmoid(*g);
        }
        dump(&format!("attn_gated-{il}"), &att[(n - 1) * nh * hd..]);
        matmul(wo, &att, n, out);
    }

    fn moe(&self, il: usize, x: &[f32], n: usize, out: &mut [f32]) {
        let c = &self.cfg;
        let l = &self.layers[il];
        let (d, e, k, f) = (c.n_embd, c.n_expert, c.n_expert_used, c.n_ff_exp);
        let mut logits = vec![0f32; n * e];
        matmul(&l.router, x, n, &mut logits);
        let view = |w: &Weight, ex: usize, rows: usize| {
            let rb = w.row_bytes();
            Weight { ty: w.ty, rows, cols: w.cols, data: &w.data[ex * rows * rb..(ex + 1) * rows * rb] }
        };
        let fs = c.n_ff_shexp;
        let mut sg = vec![0f32; n * fs];
        let mut su = vec![0f32; n * fs];
        matmul(&l.sh.0, x, n, &mut sg);
        matmul(&l.sh.1, x, n, &mut su);
        for (g, u) in sg.iter_mut().zip(&su) {
            *g = silu(*g) * u;
        }
        matmul(&l.sh.2, &sg, n, out);
        for t in 0..n {
            let xt = &x[t * d..(t + 1) * d];
            let gsh = sigmoid(dot(&l.sh_gate_w, xt));
            out[t * d..(t + 1) * d].iter_mut().for_each(|v| *v *= gsh);
            let mut p = logits[t * e..(t + 1) * e].to_vec();
            softmax_inplace(&mut p);
            let mut ord: Vec<usize> = (0..e).collect();
            ord.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let ids = &ord[..k];
            let s: f32 = ids.iter().map(|&i| p[i]).sum();
            for &ex in ids {
                let w = p[ex] / s;
                let mut g = vec![0f32; f];
                let mut u = vec![0f32; f];
                matmul(&view(&l.gate_e, ex, f), xt, 1, &mut g);
                matmul(&view(&l.up_e, ex, f), xt, 1, &mut u);
                for (gv, uv) in g.iter_mut().zip(&u) {
                    *gv = silu(*gv) * uv;
                }
                let mut y = vec![0f32; d];
                matmul(&view(&l.down_e, ex, d), &g, 1, &mut y);
                for (o, yv) in out[t * d..(t + 1) * d].iter_mut().zip(&y) {
                    *o += w * yv;
                }
            }
        }
    }

    /// Runs `toks` (continuing the state); returns the logits of the last token.
    pub fn forward(&self, st: &mut State, toks: &[u32]) -> Vec<f32> {
        let c = &self.cfg;
        let (n, d, hc) = (toks.len(), c.n_embd, c.hc);
        super::deepseek41::dump_pos(st.pos + n - 1);
        st.toks.extend_from_slice(toks);
        let mut h = vec![0f32; n * hc * d];
        let mut e = vec![0f32; d];
        for (t, &tok) in toks.iter().enumerate() {
            self.embd.row(tok as usize, &mut e);
            for s in 0..hc {
                h[(t * hc + s) * d..(t * hc + s + 1) * d].copy_from_slice(&e);
            }
        }
        let last = |v: &[f32], w: usize| v[(n - 1) * w..n * w].to_vec();
        let mut out = vec![0f32; n * d];
        for il in 0..c.n_layer {
            if c.ple_layer == Some(il) && self.ple_table.is_some() {
                self.ple(il, st, &mut h, n);
                dump(&format!("ple_out-{il}"), &last(&h, hc * d));
            }
            let (x, inject) = self.hc_mix(&self.layers[il].hc_attn, &h, n);
            dump(&format!("hc_mixed-{il}"), &last(&x, d));
            if c.recurrent[il] {
                self.delta(il, st, &x, n, &mut out);
                dump(&format!("linear_attn_out-{il}"), &last(&out, d));
            } else {
                self.attn(il, st, &x, n, &mut out);
                dump(&format!("attn_out_wo-{il}"), &last(&out, d));
            }
            self.hc_combine(&mut h, &out, &inject, n);
            dump(&format!("hc_combine-{il}"), &last(&h, hc * d));
            let (x, inject) = self.hc_mix(&self.layers[il].hc_ffn, &h, n);
            dump(&format!("hc_mixed-{il}"), &last(&x, d));
            self.moe(il, &x, n, &mut out);
            dump(&format!("ffn_out-{il}"), &last(&out, d));
            self.hc_combine(&mut h, &out, &inject, n);
            dump(&format!("l_last-{il}"), &last(&h, hc * d));
        }
        st.pos += n;
        let hl = last(&h, hc * d);
        let (x, _) = self.hc_mix(&self.head_hc, &hl, 1);
        dump("result_norm", &x);
        let mut logits = vec![0f32; self.output.rows];
        matmul(&self.output, &x, 1, &mut logits);
        logits
    }
}
