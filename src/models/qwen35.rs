//! Qwen3.5 / 3.6 / 3.8 dense ("qwen35"): hybrid of Gated DeltaNet (linear attention) and gated full attention
//! (every `full_attention_interval`-th layer), SwiGLU FFN. Matches llama.cpp's qwen35 graph:
//!
//!   h   = x + Mixer(RMSNorm(x))                       Mixer = GatedDeltaNet | GatedAttention
//!   out = h + FFN(RMSNorm_post(h))
//!
//! GatedDeltaNet: qkv = W_qkv x -> causal conv1d(k=4) -> SiLU -> q,k (16 heads, L2-normed), v (48 heads)
//!   S <- S * exp(g);  S <- S + k (beta (v - S^T k))^T;  o = S^T q / sqrt(d_k)     (per value head, k heads tiled)
//!   g = softplus(W_alpha x + dt_bias) * a,  beta = sigmoid(W_beta x)
//!   y = W_out (RMSNorm_head(o) * silu(W_z x))
//! GatedAttention: [q | gate] = W_q x (per head), q/k RMSNorm per head, partial NeoX RoPE (64 of 256 dims),
//!   GQA softmax attention, y = W_o (attn * sigmoid(gate))

use crate::gguf::Gguf;
use crate::linalg::{dot, matmul, par_for, Weight};
use crate::ops::*;

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub attn_interval: usize,
    pub d_conv: usize,
    pub d_inner: usize,
    pub k_dim: usize,    // ssm.state_size: head dim of q/k (and v)
    pub k_heads: usize,  // ssm.group_count
    pub v_heads: usize,  // ssm.time_step_rank
    pub n_vocab: usize,
    /// M-RoPE sections (t, h, w) of the rotated pairs
    pub rope_sections: [i32; 3],
    /// mixture of experts (qwen35moe): experts, experts per token, expert / shared expert FFN width (0 = dense)
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Config, String> {
        let a = g.str("general.architecture").unwrap_or("");
        let k = |s: &str| g.u64(&format!("{a}.{s}")).ok_or_else(|| format!("missing {a}.{s}"));
        let n_all = k("block_count")? as usize;
        let nextn = g.u64(&format!("{a}.nextn_predict_layers")).unwrap_or(0) as usize;
        let d_inner = k("ssm.inner_size")? as usize;
        let v_heads = k("ssm.time_step_rank")? as usize;
        Ok(Config {
            n_layer: n_all - nextn,
            n_embd: k("embedding_length")? as usize,
            n_ff: g.u64(&format!("{a}.feed_forward_length")).unwrap_or(0) as usize,
            n_head: k("attention.head_count")? as usize,
            n_head_kv: k("attention.head_count_kv")? as usize,
            head_dim: k("attention.key_length")? as usize,
            n_rot: k("rope.dimension_count")? as usize,
            rope_base: g.f32(&format!("{a}.rope.freq_base")).unwrap_or(10000.0),
            eps: g.f32(&format!("{a}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            attn_interval: g.u64(&format!("{a}.full_attention_interval")).unwrap_or(4) as usize,
            d_conv: k("ssm.conv_kernel")? as usize,
            d_inner,
            k_dim: k("ssm.state_size")? as usize,
            k_heads: k("ssm.group_count")? as usize,
            v_heads,
            n_vocab: g.tensor("token_embd.weight").map(|t| t.rows()).unwrap_or(0),
            rope_sections: {
                let mut sec = [11, 11, 10];
                if let Some(crate::gguf::Value::Arr(v)) = g.kv.get(&format!("{a}.rope.dimension_sections")) {
                    for (i, x) in v.iter().take(3).enumerate() {
                        if let crate::gguf::Value::I32(n) = x {
                            sec[i] = *n;
                        }
                    }
                }
                sec
            },
            n_expert: g.u64(&format!("{a}.expert_count")).unwrap_or(0) as usize,
            n_expert_used: g.u64(&format!("{a}.expert_used_count")).unwrap_or(0) as usize,
            n_ff_exp: g.u64(&format!("{a}.expert_feed_forward_length")).unwrap_or(0) as usize,
            n_ff_shexp: g.u64(&format!("{a}.expert_shared_feed_forward_length")).unwrap_or(0) as usize,
        })
    }
    pub fn is_recurrent(&self, il: usize) -> bool {
        (il + 1) % self.attn_interval != 0
    }
    pub fn v_dim(&self) -> usize {
        self.d_inner / self.v_heads
    }
    pub fn conv_ch(&self) -> usize {
        self.d_inner + 2 * self.k_heads * self.k_dim
    }
}

enum Mixer {
    Delta {
        qkv: Weight,
        z: Weight,
        beta: Weight,
        alpha: Weight,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        conv: Vec<f32>, // conv_ch x d_conv
        norm: Vec<f32>,
        out: Weight,
    },
    Attn {
        q: Weight,
        k: Weight,
        v: Weight,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o: Weight,
    },
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    gate: Weight,
    up: Weight,
    down: Weight,
}

pub struct Model {
    pub cfg: Config,
    embd: Weight,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    output: Weight,
}

/// Per-sequence state: KV cache for attention layers, conv + delta state for linear layers.
#[derive(Clone)]
pub struct State {
    pub pos: usize,
    kv: Vec<(Vec<f32>, Vec<f32>)>, // per layer (keys, values): [pos][kv_head][head_dim]
    conv: Vec<Vec<f32>>,           // per layer: [d_conv-1][conv_ch] previous inputs
    ssm: Vec<Vec<f32>>,            // per layer: [v_heads][k_dim][v_dim]
}

/// Optional tap on intermediate tensors (name, layer, rows x cols) for verification against llama.cpp.
pub type Tap<'a> = Option<&'a mut dyn FnMut(&str, usize, &[f32], usize)>;

impl Model {
    pub fn load(g: &'static Gguf) -> Result<Model, String> {
        let cfg = Config::from_gguf(g)?;
        let w = |n: &str| g.tensor(n).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {n}"));
        let v = |n: &str| w(n).map(|x| x.to_f32());
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let mixer = if cfg.is_recurrent(il) {
                Mixer::Delta {
                    qkv: w(&p("attn_qkv.weight"))?,
                    z: w(&p("attn_gate.weight"))?,
                    beta: w(&p("ssm_beta.weight"))?,
                    alpha: w(&p("ssm_alpha.weight"))?,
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
                }
            };
            layers.push(Layer {
                attn_norm: v(&p("attn_norm.weight"))?,
                post_norm: v(&p("post_attention_norm.weight"))?,
                mixer,
                gate: w(&p("ffn_gate.weight"))?,
                up: w(&p("ffn_up.weight"))?,
                down: w(&p("ffn_down.weight"))?,
            });
        }
        let embd = w("token_embd.weight")?;
        let output = w("output.weight").or_else(|_| w("token_embd.weight"))?;
        Ok(Model { out_norm: v("output_norm.weight")?, embd, output, layers, cfg })
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let mut st = State { pos: 0, kv: vec![], conv: vec![], ssm: vec![] };
        for il in 0..c.n_layer {
            let rec = c.is_recurrent(il);
            st.kv.push((vec![], vec![]));
            st.conv.push(if rec { vec![0.0; (c.d_conv - 1) * c.conv_ch()] } else { vec![] });
            st.ssm.push(if rec { vec![0.0; c.v_heads * c.k_dim * c.v_dim()] } else { vec![] });
        }
        st
    }

    /// Runs `toks` (continuing the state) and returns the final hidden states (n x n_embd, after output norm).
    pub fn forward(&self, st: &mut State, toks: &[u32], mut tap: Tap) -> Vec<f32> {
        let c = &self.cfg;
        let (n, d) = (toks.len(), c.n_embd);
        let mut x = vec![0f32; n * d];
        for (i, &t) in toks.iter().enumerate() {
            self.embd.row(t as usize, &mut x[i * d..(i + 1) * d]);
        }
        let mut h = vec![0f32; n * d];
        let mut mix = vec![0f32; n * d];
        for (il, l) in self.layers.iter().enumerate() {
            for i in 0..n {
                rms_norm(&x[i * d..(i + 1) * d], &l.attn_norm, c.eps, &mut h[i * d..(i + 1) * d]);
            }
            if let Some(t) = tap.as_mut() {
                t("attn_norm", il, &h, d);
            }
            match &l.mixer {
                Mixer::Delta { .. } => self.delta(il, l, st, &h, n, &mut mix, &mut tap),
                Mixer::Attn { .. } => self.attn(il, l, st, &h, n, &mut mix, &mut tap),
            }
            for (xv, m) in x.iter_mut().zip(&mix) {
                *xv += m;
            }
            if let Some(t) = tap.as_mut() {
                t("attn_residual", il, &x, d);
            }
            for i in 0..n {
                rms_norm(&x[i * d..(i + 1) * d], &l.post_norm, c.eps, &mut h[i * d..(i + 1) * d]);
            }
            // SwiGLU FFN
            let f = c.n_ff;
            let mut g = vec![0f32; n * f];
            let mut u = vec![0f32; n * f];
            matmul(&l.gate, &h, n, &mut g);
            matmul(&l.up, &h, n, &mut u);
            for (gv, uv) in g.iter_mut().zip(&u) {
                *gv = silu(*gv) * uv;
            }
            matmul(&l.down, &g, n, &mut mix);
            if let Some(t) = tap.as_mut() {
                t("ffn_out", il, &mix, d);
            }
            for (xv, m) in x.iter_mut().zip(&mix) {
                *xv += m;
            }
            if let Some(t) = tap.as_mut() {
                t("l_out", il, &x, d);
            }
        }
        st.pos += n;
        for i in 0..n {
            rms_norm_inplace(&mut x[i * d..(i + 1) * d], &self.out_norm, c.eps);
        }
        x
    }

    /// logits for hidden rows (n x n_embd) -> n x n_vocab
    pub fn logits(&self, hidden: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * self.output.rows];
        matmul(&self.output, hidden, n, &mut out);
        out
    }

    fn delta(&self, il: usize, l: &Layer, st: &mut State, h: &[f32], n: usize, out: &mut [f32], tap: &mut Tap) {
        let Mixer::Delta { qkv, z, beta, alpha, dt_bias, a, conv, norm, out: wout } = &l.mixer else { unreachable!() };
        let c = &self.cfg;
        let (ch, kc, kd, vd, kh, vh) = (c.conv_ch(), c.d_conv, c.k_dim, c.v_dim(), c.k_heads, c.v_heads);
        let mut xqkv = vec![0f32; n * ch];
        let mut zz = vec![0f32; n * c.d_inner];
        let mut bb = vec![0f32; n * vh];
        let mut aa = vec![0f32; n * vh];
        matmul(qkv, h, n, &mut xqkv);
        matmul(z, h, n, &mut zz);
        matmul(beta, h, n, &mut bb);
        matmul(alpha, h, n, &mut aa);
        // causal conv over time with the previous d_conv-1 inputs, then SiLU
        let cs = &mut st.conv[il];
        let mut conv_out = vec![0f32; n * ch];
        for t in 0..n {
            for cc in 0..ch {
                let mut s = 0.0;
                for j in 0..kc {
                    // tap j sees input t - (kc-1) + j
                    let src = t as isize - (kc as isize - 1) + j as isize;
                    let v = if src >= 0 { xqkv[src as usize * ch + cc] } else { cs[(kc as isize - 1 + src) as usize * ch + cc] };
                    s += conv[cc * kc + j] * v;
                }
                conv_out[t * ch + cc] = silu(s);
            }
        }
        // new conv state: last kc-1 inputs (state rows followed by this batch)
        let mut hist = cs.clone();
        hist.extend_from_slice(&xqkv);
        let keep = (kc - 1) * ch;
        *cs = hist[hist.len() - keep..].to_vec();
        if let Some(t) = tap.as_mut() {
            t("conv_output_silu", il, &conv_out, ch);
        }
        // recurrence
        let _p = crate::prof::scope("deltanet recurrence");
        let scale = 1.0 / (kd as f32).sqrt();
        let ssm = &mut st.ssm[il];
        let mut o = vec![0f32; n * vh * vd];
        let ssm_p = ssm.as_mut_ptr() as usize;
        let o_p = o.as_mut_ptr() as usize;
        par_for(vh, |hv| {
            let s = unsafe { std::slice::from_raw_parts_mut((ssm_p as *mut f32).add(hv * kd * vd), kd * vd) };
            let kh_i = hv % kh; // ggml_repeat tiles the k heads over the value heads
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
                let g = softplus(aa[t * vh + hv] + dt_bias[hv]) * a[hv];
                let b = sigmoid(bb[t * vh + hv]);
                let decay = g.exp();
                let op = unsafe { std::slice::from_raw_parts_mut((o_p as *mut f32).add((t * vh + hv) * vd), vd) };
                delta_step(s, &q, &k, v, decay, b, scale, &mut kv, op);
            }
        });
        // gated RMSNorm per value head, then output projection
        for t in 0..n {
            for hv in 0..vh {
                let base = (t * vh + hv) * vd;
                rms_norm_inplace(&mut o[base..base + vd], norm, c.eps);
                for j in 0..vd {
                    o[base + j] *= silu(zz[t * c.d_inner + hv * vd + j]);
                }
            }
        }
        if let Some(t) = tap.as_mut() {
            t("final_output", il, &o, c.d_inner);
        }
        matmul(wout, &o, n, out);
        if let Some(t) = tap.as_mut() {
            t("linear_attn_out", il, out, c.n_embd);
        }
    }

    fn attn(&self, il: usize, l: &Layer, st: &mut State, h: &[f32], n: usize, out: &mut [f32], tap: &mut Tap) {
        let Mixer::Attn { q: wq, k: wk, v: wv, q_norm, k_norm, o: wo } = &l.mixer else { unreachable!() };
        let c = &self.cfg;
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let mut qg = vec![0f32; n * nh * hd * 2];
        let mut k = vec![0f32; n * nkv * hd];
        let mut v = vec![0f32; n * nkv * hd];
        matmul(wq, h, n, &mut qg);
        matmul(wk, h, n, &mut k);
        matmul(wv, h, n, &mut v);
        let mut q = vec![0f32; n * nh * hd];
        let mut gate = vec![0f32; n * nh * hd];
        for t in 0..n {
            let pos = st.pos + t;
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
        }
        let (kc, vc) = &mut st.kv[il];
        kc.extend_from_slice(&k);
        vc.extend_from_slice(&v);
        let total = st.pos + n;
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let _p = crate::prof::scope("attention core");
        let mut att = vec![0f32; n * nh * hd];
        let att_p = att.as_mut_ptr() as usize;
        let (kc, vc) = (&*kc, &*vc);
        par_for(n * nh, |idx| {
            let (t, hh) = (idx / nh, idx % nh);
            let kvh = hh / group; // ggml broadcast: consecutive query heads share a kv head
            let qv = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
            let upto = st.pos + t + 1; // causal
            let mut sc: Vec<f32> = (0..upto).map(|p| dot(qv, &kc[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd]) * scale).collect();
            softmax_inplace(&mut sc);
            let o = unsafe { std::slice::from_raw_parts_mut((att_p as *mut f32).add((t * nh + hh) * hd), hd) };
            for (p, w) in sc.iter().enumerate() {
                let vrow = &vc[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
                for j in 0..hd {
                    o[j] += w * vrow[j];
                }
            }
        });
        let _ = total;
        for (a, g) in att.iter_mut().zip(&gate) {
            *a *= sigmoid(*g);
        }
        if let Some(t) = tap.as_mut() {
            t("attn_gated", il, &att, nh * hd);
        }
        matmul(wo, &att, n, out);
        if let Some(t) = tap.as_mut() {
            t("attn_output", il, out, c.n_embd);
        }
    }
}

/// One gated delta-rule step for one head, two passes over the state S (k_dim x v_dim, row-major):
///   kv = decay * S^T k;  delta = beta (v - kv);  S = decay S + k delta^T;  o = S^T q * scale
#[inline]
pub(crate) fn delta_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, scale: f32, kv: &mut [f32], o: &mut [f32]) {
    let vd = v.len();
    if vd == 128 {
        return delta_step_n::<128>(s, q, k, v, decay, beta, scale, kv, o);
    }
    kv.iter_mut().for_each(|x| *x = 0.0);
    for (i, &ki) in k.iter().enumerate() {
        for (a, sv) in kv.iter_mut().zip(&s[i * vd..(i + 1) * vd]) {
            *a += sv * ki;
        }
    }
    for j in 0..vd {
        kv[j] = (v[j] - kv[j] * decay) * beta;
    }
    o.iter_mut().for_each(|x| *x = 0.0);
    for (i, (&ki, &qi)) in k.iter().zip(q).enumerate() {
        let qi = qi * scale;
        for ((sv, d), ov) in s[i * vd..(i + 1) * vd].iter_mut().zip(kv.iter()).zip(o.iter_mut()) {
            *sv = *sv * decay + ki * d;
            *ov += *sv * qi;
        }
    }
}

/// fixed v_dim so the inner loops become straight SIMD code
#[inline]
fn delta_step_n<const V: usize>(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, scale: f32, kv: &mut [f32], o: &mut [f32]) {
    let mut acc = [0f32; V];
    for (i, &ki) in k.iter().enumerate() {
        let row: &[f32; V] = s[i * V..(i + 1) * V].try_into().unwrap();
        for j in 0..V {
            acc[j] += row[j] * ki;
        }
    }
    let mut d = [0f32; V];
    for j in 0..V {
        d[j] = (v[j] - acc[j] * decay) * beta;
    }
    let mut out = [0f32; V];
    for (i, (&ki, &qi)) in k.iter().zip(q).enumerate() {
        let qi = qi * scale;
        let row: &mut [f32; V] = (&mut s[i * V..(i + 1) * V]).try_into().unwrap();
        for j in 0..V {
            row[j] = row[j] * decay + ki * d[j];
            out[j] += row[j] * qi;
        }
    }
    kv[..V].copy_from_slice(&d);
    o[..V].copy_from_slice(&out);
}
