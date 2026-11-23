//! Qwen3.5 on the GPU(s): same math as `qwen35` (CPU), layers split over all CUDA devices by free memory.
//! Weights stay in their GGUF quant format on the device (repacked to aligned blocks); activations are quantized
//! per matmul: Q8 (per 32) + dp4a matvec for up to 8 tokens, Q8K (per 256) + int8 tensor-core GEMM for prompts.
//!
//! Speculative decoding with the model's own MTP layer ("nextn"): the MTP block predicts the token after next from
//! the final hidden state + the next token; the trunk verifies [token, draft] in one pass. Recurrent state after the
//! first token is snapshotted so a rejected draft can be rolled back.

use super::qwen35::Config;
use crate::cuda::{Arg, Buf, Device};
use crate::gguf::Gguf;
use crate::linalg::Weight;
use crate::quant::GType;

/// tokens per pass through the layers (prompts)
pub const CHUNK: usize = 256;
/// rows of logits computed per pass at most
pub const MAX_LOGITS: usize = 8;

struct DW {
    buf: Buf,
    ty: GType,
    rows: usize,
    cols: usize,
}

enum Mixer {
    Delta { qkv: DW, z: DW, beta: DW, alpha: DW, dt_bias: Buf, a: Buf, conv: Buf, norm: Buf, out: DW },
    Attn { q: DW, k: DW, v: DW, q_norm: Buf, k_norm: Buf, o: DW },
}

struct Layer {
    dev: usize,
    attn_norm: Buf,
    post_norm: Buf,
    mixer: Mixer,
    gate: DW,
    up: DW,
    down: DW,
}

/// the MTP ("nextn") block: [RMSNorm(emb(t+1)) | RMSNorm(h_t)] -> eh_proj -> attention block -> head norm -> LM head
struct Mtp {
    layer: Layer,
    eh_proj: DW,
    enorm: Buf,
    hnorm: Buf,
    head_norm: Buf,
}

/// per-device scratch for CHUNK tokens
struct Scratch {
    x: Buf,
    h: Buf,
    mix: Buf,
    q8: Buf,
    g: Buf,
    u: Buf,
    qkv: Buf,
    conv: Buf,
    z: Buf,
    beta: Buf,
    alpha: Buf,
    o: Buf,
    qg: Buf,
    k: Buf,
    v: Buf,
    q: Buf,
    gate: Buf,
}

pub struct GpuModel {
    pub cfg: Config,
    pub devs: Vec<Device>,
    layers: Vec<Layer>,
    mtp: Option<Mtp>,
    scratch: Vec<Scratch>,
    embd: Weight,
    out_norm: Buf,
    output: DW,
    logits: Buf,
    /// device 0: normalized final hidden states of the last chunk (MTP input)
    hn: Buf,
    /// device 0: MTP inputs (embeddings, hidden rows, concat)
    me: Buf,
    mh: Buf,
    mc: Buf,
    pub max_ctx: usize,
    /// debugging: hidden state after every layer of the last chunk (layer, n x n_embd)
    pub taps: Option<Vec<(usize, Vec<f32>)>>,
    /// the last layer's FFN output still has to be added to x (fused into the next layer's norm)
    pending: bool,
    /// speculative decoding on: the MTP block's KV cache is kept up to date
    pub spec: bool,
}

pub struct GpuState {
    pub pos: usize,
    kv: Vec<Option<(Buf, Buf)>>,
    conv: Vec<Option<Buf>>,
    ssm: Vec<Option<Buf>>,
    conv_snap: Vec<Option<Buf>>,
    ssm_snap: Vec<Option<Buf>>,
    /// MTP block: own KV cache, number of positions filled, and a hidden row waiting for its next token
    mtp_kv: Option<(Buf, Buf)>,
    pub mtp_pos: usize,
    h_last: Option<Buf>,
    h_pending: bool,
}

fn kname(t: GType) -> Result<&'static str, String> {
    use GType::*;
    Ok(match t {
        IQ2_XXS => "mmvq_iq2_xxs", IQ2_XS => "mmvq_iq2_xs", IQ2_S => "mmvq_iq2_s", IQ3_XXS => "mmvq_iq3_xxs", IQ3_S => "mmvq_iq3_s",
        IQ4_XS => "mmvq_iq4_xs", IQ1_S => "mmvq_iq1_s", IQ1_M => "mmvq_iq1_m", Q2_K => "mmvq_q2_k", Q4_K => "mmvq_q4_k", Q6_K => "mmvq_q6_k",
        BF16 => "mv_bf16", F32 => "mv_f32",
        t => return Err(format!("no GPU kernel for {} yet", t.name())),
    })
}

/// big batches use the Q8K tensor-core GEMM, small ones the Q8 matvec kernels
fn big(n: usize) -> bool {
    n > 8
}

impl GpuModel {
    pub fn load(g: &'static Gguf, max_ctx: usize) -> Result<GpuModel, String> {
        let cfg = Config::from_gguf(g)?;
        let n = crate::cuda::device_count();
        if n == 0 {
            return Err("no CUDA device".into());
        }
        let devs: Vec<Device> = (0..n as i32).map(Device::open).collect::<Result<_, _>>()?;
        let w = |nm: &str| g.tensor(nm).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {nm}"));
        let blk_bytes = |il: usize| -> usize { g.tensors.iter().filter(|t| t.name.starts_with(&format!("blk.{il}."))).map(|t| t.nbytes()).sum() };
        let layer_bytes: Vec<usize> = (0..cfg.n_layer).map(blk_bytes).collect();
        let has_mtp = g.tensor(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer)).is_some() && std::env::var("NORMANDY_NO_MTP").is_err();
        let out_bytes = w("output.weight").map(|x| x.data.len()).unwrap_or(0);
        let kv_per_layer = max_ctx * cfg.n_head_kv * cfg.head_dim * 4 * 2;
        let state_per_layer = 2 * (cfg.v_heads * cfg.k_dim * cfg.v_dim() * 4 + (cfg.d_conv - 1) * cfg.conv_ch() * 4);
        let scratch_bytes = 160 << 20;
        let mut budget: Vec<isize> = devs.iter().map(|d| d.mem_info().0 as isize - (600 << 20) - scratch_bytes as isize).collect();
        budget[0] -= (out_bytes + MAX_LOGITS * cfg.n_vocab * 4 + 4 * CHUNK * cfg.n_embd * 4) as isize; // LM head, logits, MTP buffers
        if has_mtp {
            budget[0] -= (blk_bytes(cfg.n_layer) + kv_per_layer) as isize;
        }
        let need: Vec<usize> = (0..cfg.n_layer).map(|il| layer_bytes[il] + if cfg.is_recurrent(il) { state_per_layer } else { kv_per_layer }).collect();
        let total: usize = need.iter().sum();
        let free_total: isize = budget.iter().sum();
        if (total as isize) > free_total {
            return Err(format!("model needs {:.1} GB on the GPUs, only {:.1} GB free", total as f64 / 1e9, free_total as f64 / 1e9));
        }
        // Layers run one after another, so the GPUs should each get work in proportion to their memory bandwidth
        // (decode reads every weight once per token). Device 0 also reads the LM head (+ MTP block) every step.
        let bw: Vec<f64> = devs.iter().map(|d| d.bandwidth()).collect();
        let bw_sum: f64 = bw.iter().sum();
        let extra0 = out_bytes + if has_mtp { blk_bytes(cfg.n_layer) } else { 0 };
        let work_total = layer_bytes.iter().sum::<usize>() + extra0;
        let mut target: Vec<f64> = bw.iter().map(|b| work_total as f64 * b / bw_sum).collect();
        target[0] -= extra0 as f64;
        let mut assign = vec![0usize; cfg.n_layer];
        let mut d = 0;
        let (mut used, mut work) = (0isize, 0f64);
        let forced: Option<usize> = std::env::var("NORMANDY_SPLIT").ok().and_then(|v| v.parse().ok());
        for il in 0..cfg.n_layer {
            let full = match forced {
                Some(k) => il == k,
                None => used + need[il] as isize > budget[d] || (work + layer_bytes[il] as f64 / 2.0 > target[d] && d + 1 < devs.len()),
            };
            if full && d + 1 < devs.len() {
                d += 1;
                used = 0;
                work = 0.0;
            }
            if used + need[il] as isize > budget[d] && d + 1 == devs.len() {
                // the last GPU is full: fall back to the first one with room
                if let Some(dd) = (0..devs.len()).find(|&x| assign.iter().take(il).filter(|&&a| a == x).map(|_| 0).count() == 0 && false) { d = dd; }
            }
            assign[il] = d;
            used += need[il] as isize;
            work += layer_bytes[il] as f64;
        }
        // memory check per device (bandwidth targets can overshoot a small card): move layers back to device 0
        for dv in (1..devs.len()).rev() {
            let mut load: isize = (0..cfg.n_layer).filter(|&il| assign[il] == dv).map(|il| need[il] as isize).sum();
            while load > budget[dv] {
                // give the first layer of this device to the previous device
                let Some(il) = (0..cfg.n_layer).find(|&il| assign[il] == dv) else { break };
                assign[il] = dv - 1;
                load -= need[il] as isize;
            }
        }
        let up = |dev: &Device, x: Weight| -> Result<DW, String> {
            Ok(DW { buf: dev.upload(&crate::cuda::repack(x.ty, x.data))?, ty: x.ty, rows: x.rows, cols: x.cols })
        };
        let upf = |dev: &Device, nm: &str| -> Result<Buf, String> { dev.upload_f32(&w(nm)?.to_f32()) };
        let load_layer = |il: usize, dv: usize, recurrent: bool| -> Result<Layer, String> {
            let dev = &devs[dv];
            let p = |s: &str| format!("blk.{il}.{s}");
            let mixer = if recurrent {
                Mixer::Delta {
                    qkv: up(dev, w(&p("attn_qkv.weight"))?)?,
                    z: up(dev, w(&p("attn_gate.weight"))?)?,
                    beta: up(dev, w(&p("ssm_beta.weight"))?)?,
                    alpha: up(dev, w(&p("ssm_alpha.weight"))?)?,
                    dt_bias: upf(dev, &p("ssm_dt.bias"))?,
                    a: upf(dev, &p("ssm_a"))?,
                    conv: upf(dev, &p("ssm_conv1d.weight"))?,
                    norm: upf(dev, &p("ssm_norm.weight"))?,
                    out: up(dev, w(&p("ssm_out.weight"))?)?,
                }
            } else {
                Mixer::Attn {
                    q: up(dev, w(&p("attn_q.weight"))?)?,
                    k: up(dev, w(&p("attn_k.weight"))?)?,
                    v: up(dev, w(&p("attn_v.weight"))?)?,
                    q_norm: upf(dev, &p("attn_q_norm.weight"))?,
                    k_norm: upf(dev, &p("attn_k_norm.weight"))?,
                    o: up(dev, w(&p("attn_output.weight"))?)?,
                }
            };
            Ok(Layer {
                dev: dv,
                attn_norm: upf(dev, &p("attn_norm.weight"))?,
                post_norm: upf(dev, &p("post_attention_norm.weight"))?,
                mixer,
                gate: up(dev, w(&p("ffn_gate.weight"))?)?,
                up: up(dev, w(&p("ffn_up.weight"))?)?,
                down: up(dev, w(&p("ffn_down.weight"))?)?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            layers.push(load_layer(il, assign[il], cfg.is_recurrent(il))?);
        }
        let mtp = if has_mtp {
            let il = cfg.n_layer;
            let p = |s: &str| format!("blk.{il}.{s}");
            Some(Mtp {
                layer: load_layer(il, 0, false)?,
                eh_proj: up(&devs[0], w(&p("nextn.eh_proj.weight"))?)?,
                enorm: upf(&devs[0], &p("nextn.enorm.weight"))?,
                hnorm: upf(&devs[0], &p("nextn.hnorm.weight"))?,
                head_norm: upf(&devs[0], &p("nextn.shared_head_norm.weight")).or_else(|_| upf(&devs[0], "output_norm.weight"))?,
            })
        } else {
            None
        };
        let c = CHUNK;
        let maxcols = cfg.n_ff.max(cfg.conv_ch()).max(2 * cfg.n_embd);
        let scratch = devs.iter().map(|d| -> Result<Scratch, String> {
            let f = |n: usize| d.alloc(n * 4);
            Ok(Scratch {
                x: f(c * cfg.n_embd)?, h: f(c * cfg.n_embd)?, mix: f(c * cfg.n_embd)?, q8: d.alloc(c * maxcols / 32 * 40)?,
                g: f(c * cfg.n_ff)?, u: f(c * cfg.n_ff)?, qkv: f(c * cfg.conv_ch())?, conv: f(c * cfg.conv_ch())?,
                z: f(c * cfg.d_inner)?, beta: f(c * cfg.v_heads)?, alpha: f(c * cfg.v_heads)?, o: f(c * cfg.d_inner)?,
                qg: f(c * cfg.n_head * cfg.head_dim * 2)?, k: f(c * cfg.n_head_kv * cfg.head_dim)?, v: f(c * cfg.n_head_kv * cfg.head_dim)?,
                q: f(c * cfg.n_head * cfg.head_dim)?, gate: f(c * cfg.n_head * cfg.head_dim)?,
            })
        }).collect::<Result<Vec<_>, _>>()?;
        let d0 = &devs[0];
        let output = up(d0, w("output.weight").or_else(|_| w("token_embd.weight"))?)?;
        let out_norm = d0.upload_f32(&w("output_norm.weight")?.to_f32())?;
        let logits = d0.alloc(MAX_LOGITS * cfg.n_vocab * 4)?;
        let rows = (c + 1) * cfg.n_embd * 4;
        let (hn, me, mh, mc) = (d0.alloc(rows)?, d0.alloc(rows)?, d0.alloc(rows)?, d0.alloc(2 * rows)?);
        let split: Vec<String> = (0..devs.len()).map(|d| format!("{}: {} layers", devs[d].name, assign.iter().filter(|&&a| a == d).count())).collect();
        eprintln!("[normandy] GPU split: {}{}", split.join(", "), if mtp.is_some() { " + MTP head" } else { "" });
        Ok(GpuModel { embd: w("token_embd.weight")?, cfg, devs, layers, mtp, scratch, out_norm, output, logits, hn, me, mh, mc, max_ctx,
                      taps: None, pending: false, spec: true })
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.spec
    }

    pub fn new_state(&self) -> Result<GpuState, String> {
        let c = &self.cfg;
        let mut st = GpuState { pos: 0, kv: vec![], conv: vec![], ssm: vec![], conv_snap: vec![], ssm_snap: vec![], mtp_kv: None, mtp_pos: 0,
                                h_last: None, h_pending: false };
        let kvb = self.max_ctx * c.n_head_kv * c.head_dim * 4;
        for (il, l) in self.layers.iter().enumerate() {
            let d = &self.devs[l.dev];
            if c.is_recurrent(il) {
                let cb = (c.d_conv - 1) * c.conv_ch() * 4;
                let sb = c.v_heads * c.k_dim * c.v_dim() * 4;
                let (b1, b2) = (d.alloc(cb)?, d.alloc(sb)?);
                d.zero(&b1)?;
                d.zero(&b2)?;
                st.conv.push(Some(b1));
                st.ssm.push(Some(b2));
                let spec = self.mtp.is_some();
                st.conv_snap.push(if spec { Some(d.alloc(cb)?) } else { None });
                st.ssm_snap.push(if spec { Some(d.alloc(sb)?) } else { None });
                st.kv.push(None);
            } else {
                st.kv.push(Some((d.alloc(kvb)?, d.alloc(kvb)?)));
                st.conv.push(None);
                st.ssm.push(None);
                st.conv_snap.push(None);
                st.ssm_snap.push(None);
            }
        }
        if self.mtp.is_some() {
            st.mtp_kv = Some((self.devs[0].alloc(kvb)?, self.devs[0].alloc(kvb)?));
            st.h_last = Some(self.devs[0].alloc(c.n_embd * 4)?);
        }
        for d in &self.devs {
            d.sync()?;
        }
        Ok(st)
    }

    fn cfg_clone(&self) -> Config {
        let c = &self.cfg;
        Config { n_layer: c.n_layer, n_embd: c.n_embd, n_ff: c.n_ff, n_head: c.n_head, n_head_kv: c.n_head_kv, head_dim: c.head_dim,
                 n_rot: c.n_rot, rope_base: c.rope_base, eps: c.eps, attn_interval: c.attn_interval, d_conv: c.d_conv, d_inner: c.d_inner,
                 k_dim: c.k_dim, k_heads: c.k_heads, v_heads: c.v_heads, n_vocab: c.n_vocab }
    }

    /// quantize `n` rows of `x` (cols each) into the device's activation scratch
    fn quant(&mut self, dev: usize, x: u64, n: usize, cols: usize) -> Result<(), String> {
        let q8 = self.scratch[dev].q8.ptr;
        if !big(n) {
            let nb = n * cols / 32;
            self.devs[dev].launch("quantize_q8", (nb as u32).div_ceil(8), 256, 0, &[Arg::P(x), Arg::P(q8), Arg::I(nb as i32)])
        } else {
            let nb = n * cols / 256;
            self.devs[dev].launch("quantize_q8k", (nb as u32).div_ceil(8), 256, 0, &[Arg::P(x), Arg::P(q8), Arg::I(nb as i32)])
        }
    }

    /// y = W x for n rows, x already quantized (or raw f32 for float weights)
    fn mv(&mut self, dev: usize, w: &DW, x: u64, n: usize, y: u64) -> Result<(), String> {
        let name = kname(w.ty)?;
        let q8 = self.scratch[dev].q8.ptr;
        let d = &mut self.devs[dev];
        let args = [Arg::P(w.buf.ptr), Arg::I(w.rows as i32), Arg::I((w.cols / 256) as i32), Arg::P(q8), Arg::P(y), Arg::I(n as i32)];
        let fargs = [Arg::P(w.buf.ptr), Arg::I(w.rows as i32), Arg::I(w.cols as i32), Arg::P(x), Arg::P(y), Arg::I(n as i32)];
        match w.ty {
            GType::BF16 if n >= 32 && w.rows <= 64 && w.cols % 128 == 0 => d.launch("mv_bf16_t", (n as u32).div_ceil(16), 256, 0, &fargs),
            GType::BF16 if n > 1 => d.launch("mv_bf16_b", ((w.rows * n) as u32).div_ceil(8), 256, 0, &fargs),
            GType::BF16 | GType::F32 => d.launch(name, (w.rows as u32).div_ceil(4), 128, 0, &fargs),
            _ if n <= 2 => {
                let nm = name.replacen("mmvq_", if n == 1 { "mmvq1_" } else { "mmvq2_" }, 1);
                d.launch2(&nm, (crate::cuda::mmvq_grid(w.rows), 1), 256, (n * w.cols / 32 * 40) as u32, &args)
            }
            _ if !big(n) => d.launch2(name, (crate::cuda::mmvq_grid(w.rows), 1), 256, 0, &args),
            _ => {
                let nm = name.replacen("mmvq_", "mmv4_", 1);
                d.launch2(&nm, ((w.rows as u32).div_ceil(128), (n as u32).div_ceil(64)), 256, crate::cuda::v4_smem(w.ty), &args)
            }
        }
    }

    /// Runs the tokens through the model; returns the logits of the last `n_logits` tokens (row-major).
    /// With `snap` the recurrent state after the first token is saved (speculative decoding, see `rollback`).
    pub fn forward(&mut self, st: &mut GpuState, toks: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_n(st, toks, 1, false)
    }

    pub fn forward_n(&mut self, st: &mut GpuState, toks: &[u32], n_logits: usize, snap: bool) -> Result<Vec<f32>, String> {
        if st.pos + toks.len() > self.max_ctx {
            return Err(format!("context full ({} tokens)", self.max_ctx));
        }
        let mut last = vec![];
        let nc = toks.len().div_ceil(CHUNK);
        for (ci, chunk) in toks.chunks(CHUNK).enumerate() {
            let k = if ci + 1 == nc { n_logits.min(chunk.len()) } else { 0 };
            last = self.forward_chunk(st, chunk, k, snap && ci == 0)?;
        }
        Ok(last)
    }

    fn forward_chunk(&mut self, st: &mut GpuState, toks: &[u32], n_logits: usize, snap: bool) -> Result<Vec<f32>, String> {
        let n = toks.len();
        let c = self.cfg_clone();
        let d = c.n_embd;
        let mut x = vec![0f32; n * d];
        for (i, &t) in toks.iter().enumerate() {
            self.embd.row(t as usize, &mut x[i * d..(i + 1) * d]);
        }
        let mut cur = self.layers[0].dev;
        self.devs[cur].write_f32(&self.scratch[cur].x, &x)?;
        for il in 0..c.n_layer {
            let ld = self.layers[il].dev;
            if ld != cur {
                self.flush(cur, n)?;
                self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut x)?;
                self.devs[ld].write_f32(&self.scratch[ld].x, &x)?;
                cur = ld;
            }
            let l: *const Layer = &self.layers[il];
            let (kv, cs, ss, csn, ssn) = (st.kv[il].as_ref().map(|(a, b)| (a.ptr, b.ptr)), st.conv[il].as_ref().map(|b| b.ptr),
                                          st.ssm[il].as_ref().map(|b| b.ptr), st.conv_snap[il].as_ref().map(|b| b.ptr),
                                          st.ssm_snap[il].as_ref().map(|b| b.ptr));
            let snaps = if snap { (csn.unwrap_or(0), ssn.unwrap_or(0)) } else { (0, 0) };
            self.layer(unsafe { &*l }, n, st.pos, kv, cs.zip(ss), snaps)?;
            if self.taps.is_some() {
                self.flush(cur, n)?;
                let mut v = vec![0f32; n * d];
                self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut v)?;
                self.taps.as_mut().unwrap().push((il, v));
            }
        }
        self.flush(cur, n)?;
        // final hidden rows -> device 0, output norm for all rows (MTP input), LM head for the last n_logits rows
        let (hn, on) = (self.hn.ptr, self.out_norm.ptr);
        if cur != 0 {
            self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut x)?;
            self.devs[0].write_f32(&self.scratch[0].x, &x)?;
        }
        let x0 = self.scratch[0].x.ptr;
        self.devs[0].launch("rmsnorm", n as u32, 256, 0, &[Arg::P(x0), Arg::P(on), Arg::P(hn), Arg::I(d as i32), Arg::F(c.eps)])?;
        let mut logits = vec![];
        if n_logits > 0 {
            let row0 = hn + ((n - n_logits) * d * 4) as u64;
            self.quant(0, row0, n_logits, d)?;
            let (outw, lg) = (&self.output as *const DW, self.logits.ptr);
            self.mv(0, unsafe { &*outw }, row0, n_logits, lg)?;
            logits = vec![0f32; n_logits * c.n_vocab];
            self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
        }
        // MTP catch-up: every hidden row whose next token is known fills the MTP KV cache
        if self.mtp.is_some() && self.spec {
            self.mtp_catch_up(st, toks)?;
        }
        st.pos += n;
        Ok(logits)
    }

    /// add a pending FFN output into x
    fn flush(&mut self, dev: usize, n: usize) -> Result<(), String> {
        if !self.pending {
            return Ok(());
        }
        self.pending = false;
        let nd = (n * self.cfg.n_embd) as i32;
        let (x, m) = (self.scratch[dev].x.ptr, self.scratch[dev].mix.ptr);
        self.devs[dev].launch("add_inplace", (nd as u32).div_ceil(256), 256, 0, &[Arg::P(x), Arg::P(m), Arg::I(nd)])
    }

    /// x += mix (optional); h = RMSNorm(x) * w (stored only if `keep_h`); quantized h -> activation scratch
    fn add_norm_q(&mut self, dev: usize, n: usize, add: bool, w: u64, keep_h: bool) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let s = &self.scratch[dev];
        let (x, mix, h, q8) = (s.x.ptr, s.mix.ptr, s.h.ptr, s.q8.ptr);
        self.devs[dev].launch("add_rms_q", n as u32, 256, (d * 4) as u32, &[Arg::P(x), Arg::P(if add { mix } else { 0 }), Arg::P(w),
            Arg::P(if keep_h { h } else { 0 }), Arg::P(q8), Arg::I(d as i32), Arg::F(self.cfg.eps), Arg::I(big(n) as i32)])
    }

    /// K/V of an attention layer for n rows of normalized input (already quantized) at positions pos.. -> cache
    fn attn_kv(&mut self, dv: usize, k: &DW, v: &DW, k_norm: u64, n: usize, pos: usize, kc: u64, vc: u64) -> Result<(), String> {
        let c = self.cfg_clone();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        self.mv(dv, k, s.h.ptr, n, s.k.ptr)?;
        self.mv(dv, v, s.h.ptr, n, s.v.ptr)?;
        let (nkv, hd) = (c.n_head_kv, c.head_dim);
        let dev = &mut self.devs[dv];
        dev.launch("attn_prep_k", (n * nkv) as u32, 128, 0, &[Arg::P(s.k.ptr), Arg::P(k_norm), Arg::I(nkv as i32), Arg::I(hd as i32),
            Arg::I(pos as i32), Arg::I(c.n_rot as i32), Arg::F(c.rope_base), Arg::F(c.eps)])?;
        let row = (nkv * hd * 4) as u64;
        dev.copy(kc + pos as u64 * row, s.k.ptr, n * nkv * hd * 4)?;
        dev.copy(vc + pos as u64 * row, s.v.ptr, n * nkv * hd * 4)
    }

    /// one transformer block on scratch.x (n rows at positions pos..); the FFN output is left pending
    fn layer(&mut self, l: &Layer, n: usize, pos: usize, kv: Option<(u64, u64)>, rec: Option<(u64, u64)>, snaps: (u64, u64)) -> Result<(), String> {
        let c = self.cfg_clone();
        let dv = l.dev;
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let eps = Arg::F(c.eps);
        let q8k = Arg::I(big(n) as i32);
        let pend = self.pending;
        self.pending = false;
        self.add_norm_q(dv, n, pend, l.attn_norm.ptr, matches!(l.mixer, Mixer::Delta { .. }))?;
        match &l.mixer {
            Mixer::Delta { qkv, z, beta, alpha, dt_bias, a, conv, norm, out } => {
                let ch = c.conv_ch();
                let (cs, ss) = rec.unwrap();
                self.mv(dv, qkv, s.h.ptr, n, s.qkv.ptr)?;
                self.mv(dv, z, s.h.ptr, n, s.z.ptr)?;
                self.mv(dv, beta, s.h.ptr, n, s.beta.ptr)?;
                self.mv(dv, alpha, s.h.ptr, n, s.alpha.ptr)?;
                let dev = &mut self.devs[dv];
                dev.launch("conv_silu", (ch as u32).div_ceil(256), 256, 0,
                    &[Arg::P(s.qkv.ptr), Arg::P(s.conv.ptr), Arg::P(cs), Arg::P(conv.ptr), Arg::I(n as i32), Arg::I(ch as i32), Arg::I(c.d_conv as i32),
                      Arg::P(snaps.0), Arg::I(0)])?;
                dev.launch("delta_net32", (c.v_heads * c.k_dim / 32) as u32 / 4, 128, 0,
                    &[Arg::P(s.conv.ptr), Arg::P(s.o.ptr), Arg::P(ss), Arg::P(s.alpha.ptr), Arg::P(s.beta.ptr), Arg::P(dt_bias.ptr), Arg::P(a.ptr),
                      Arg::I(n as i32), Arg::I(ch as i32), Arg::I(c.k_heads as i32), Arg::I(c.v_heads as i32), eps, Arg::P(snaps.1), Arg::I(0)])?;
                let nrows = (n * c.v_heads) as u32;
                dev.launch("gated_norm_q", (nrows / 2).div_ceil(8), 256, 0,
                    &[Arg::P(s.o.ptr), Arg::P(s.z.ptr), Arg::P(norm.ptr), Arg::P(s.q8.ptr), Arg::I(nrows as i32), eps, q8k])?;
                self.mv(dv, out, s.o.ptr, n, s.mix.ptr)?;
            }
            Mixer::Attn { q, k, v, q_norm, k_norm, o } => {
                let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
                let (kc, vc) = kv.unwrap();
                self.mv(dv, q, s.h.ptr, n, s.qg.ptr)?;
                self.attn_kv(dv, k, v, k_norm.ptr, n, pos, kc, vc)?;
                let dev = &mut self.devs[dv];
                dev.launch("attn_prep_q", (n * nh) as u32, 128, 0, &[Arg::P(s.qg.ptr), Arg::P(s.q.ptr), Arg::P(s.gate.ptr), Arg::P(q_norm.ptr),
                    Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(pos as i32), Arg::I(c.n_rot as i32), Arg::F(c.rope_base), eps])?;
                if n > 1 && hd == 256 && nh / nkv == 6 {
                    let smem = ((48 * 256 + 32 * 257 + 48 * 32 + 3 * 48) * 4) as u32;
                    dev.launch2("attn_flash", (nkv as u32, (n as u32).div_ceil(8)), 256, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.gate.ptr),
                        Arg::P(s.o.ptr), Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(n as i32), Arg::I(pos as i32), Arg::F(1.0 / (hd as f32).sqrt())])?;
                } else {
                    let smem = ((pos + n) * 4) as u32;
                    dev.launch("attention", (n * nh) as u32, 256, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.gate.ptr), Arg::P(s.o.ptr),
                        Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(hd as i32), Arg::I(pos as i32), Arg::F(1.0 / (hd as f32).sqrt())])?;
                }
                self.quant(dv, s.o.ptr, n, nh * hd)?;
                self.mv(dv, o, s.o.ptr, n, s.mix.ptr)?;
            }
        }
        self.add_norm_q(dv, n, true, l.post_norm.ptr, false)?;
        self.mv(dv, &l.gate, s.h.ptr, n, s.g.ptr)?;
        self.mv(dv, &l.up, s.h.ptr, n, s.u.ptr)?;
        let nf = (n * c.n_ff) as u32;
        self.devs[dv].launch("silu_mul_q", (nf / 256).div_ceil(8), 256, 0, &[Arg::P(s.g.ptr), Arg::P(s.u.ptr), Arg::P(s.q8.ptr), Arg::I(nf as i32), q8k])?;
        self.mv(dv, &l.down, s.g.ptr, n, s.mix.ptr)?;
        self.pending = true;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------- MTP

    /// MTP input rows: [RMSNorm(emb(tok_j)) | RMSNorm(h_j)] -> eh_proj -> device-0 scratch.x ; h rows at `hrows`
    fn mtp_input(&mut self, toks: &[u32], hrows: u64) -> Result<(), String> {
        let n = toks.len();
        let d = self.cfg.n_embd;
        let mut e = vec![0f32; n * d];
        for (i, &t) in toks.iter().enumerate() {
            self.embd.row(t as usize, &mut e[i * d..(i + 1) * d]);
        }
        self.devs[0].write_f32(&self.me, &e)?;
        let m: *const Mtp = self.mtp.as_ref().unwrap();
        let m = unsafe { &*m };
        let (mep, mcp) = (self.me.ptr, self.mc.ptr);
        self.devs[0].launch("mtp_concat", n as u32, 256, 0, &[Arg::P(mep), Arg::P(hrows), Arg::P(m.enorm.ptr), Arg::P(m.hnorm.ptr), Arg::P(mcp),
                            Arg::I(d as i32), Arg::F(self.cfg.eps)])?;
        self.quant(0, mcp, n, 2 * d)?;
        let x0 = self.scratch[0].x.ptr;
        self.mv(0, &m.eh_proj, mcp, n, x0)
    }

    /// MTP KV for rows whose next token is known: (pending h_last, toks[0]), (hn[0], toks[1]), ..., (hn[n-2], toks[n-1]);
    /// hn[n-1] becomes the new pending row
    fn mtp_catch_up(&mut self, st: &mut GpuState, toks: &[u32]) -> Result<(), String> {
        let n = toks.len();
        let d = self.cfg.n_embd;
        let rowb = (d * 4) as u64;
        let mh = self.mh.ptr;
        let mut pairs: Vec<u32> = vec![];
        let mut r = 0u64;
        if st.h_pending {
            self.devs[0].copy(mh, st.h_last.as_ref().unwrap().ptr, d * 4)?;
            pairs.push(toks[0]);
            r = 1;
        }
        if n > 1 {
            self.devs[0].copy(mh + r * rowb, self.hn.ptr, (n - 1) * d * 4)?;
            pairs.extend_from_slice(&toks[1..]);
        }
        self.devs[0].copy(st.h_last.as_ref().unwrap().ptr, self.hn.ptr + (n as u64 - 1) * rowb, d * 4)?;
        st.h_pending = true;
        if pairs.is_empty() {
            return Ok(());
        }
        for chunk_start in (0..pairs.len()).step_by(CHUNK) {
            let toks2: Vec<u32> = pairs[chunk_start..(chunk_start + CHUNK).min(pairs.len())].to_vec();
            let k = toks2.len();
            self.mtp_input(&toks2, mh + chunk_start as u64 * rowb)?;
            let m: *const Mtp = self.mtp.as_ref().unwrap();
            let m = unsafe { &*m };
            let (kc, vc) = st.mtp_kv.as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
            // KV only: attn_norm(x) -> K, V
            self.pending = false;
            self.add_norm_q(0, k, false, m.layer.attn_norm.ptr, false)?;
            if let Mixer::Attn { k: kw, v: vw, k_norm, .. } = &m.layer.mixer {
                self.attn_kv(0, kw, vw, k_norm.ptr, k, st.mtp_pos, kc, vc)?;
            }
            st.mtp_pos += k;
        }
        Ok(())
    }

    /// Draft: the MTP block on (pending h_last, next token) at position mtp_pos -> logits of the token after next.
    /// Consumes the pending row.
    pub fn mtp_draft(&mut self, st: &mut GpuState, next: u32) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        let hl = st.h_last.as_ref().unwrap().ptr;
        self.mtp_input(&[next], hl)?;
        let m: *const Mtp = self.mtp.as_ref().unwrap();
        let m = unsafe { &*m };
        let kv = st.mtp_kv.as_ref().map(|(a, b)| (a.ptr, b.ptr));
        self.pending = false;
        self.layer(&m.layer, 1, st.mtp_pos, kv, None, (0, 0))?;
        self.flush(0, 1)?;
        st.mtp_pos += 1;
        st.h_pending = false;
        let (x0, h0) = (self.scratch[0].x.ptr, self.scratch[0].h.ptr);
        self.devs[0].launch("rmsnorm", 1, 256, 0, &[Arg::P(x0), Arg::P(m.head_norm.ptr), Arg::P(h0), Arg::I(d as i32), Arg::F(self.cfg.eps)])?;
        self.quant(0, h0, 1, d)?;
        let (outw, lg) = (&self.output as *const DW, self.logits.ptr);
        self.mv(0, unsafe { &*outw }, h0, 1, lg)?;
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
        Ok(logits)
    }

    /// After a verify pass over [t, draft] whose draft was rejected: recurrent state back to "after t", positions back
    /// by one, MTP: the row of t is pending again (its catch-up entry with the wrong draft gets overwritten).
    pub fn rollback(&mut self, st: &mut GpuState) -> Result<(), String> {
        let c = self.cfg_clone();
        for il in 0..c.n_layer {
            if let (Some(cs), Some(csn), Some(ss), Some(ssn)) = (&st.conv[il], &st.conv_snap[il], &st.ssm[il], &st.ssm_snap[il]) {
                let dv = self.layers[il].dev;
                self.devs[dv].copy(cs.ptr, csn.ptr, cs.bytes)?;
                self.devs[dv].copy(ss.ptr, ssn.ptr, ss.bytes)?;
            }
        }
        st.pos -= 1;
        if self.mtp.is_some() {
            // catch-up of the verify pass added (h_t, draft) at mtp_pos - 1 and made h_draft pending: undo both
            st.mtp_pos -= 1;
            let d = self.cfg.n_embd;
            self.devs[0].copy(st.h_last.as_ref().unwrap().ptr, self.hn.ptr, d * 4)?;
            st.h_pending = true;
        }
        Ok(())
    }
}
