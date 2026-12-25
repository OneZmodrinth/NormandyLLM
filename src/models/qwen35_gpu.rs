//! Qwen3.5 on the GPU(s): same math as `qwen35` (CPU), layers split over all CUDA devices by free memory.
//! Weights stay in their GGUF quant format on the device (repacked to aligned blocks); activations are quantized
//! per matmul: Q8 (per 32) + dp4a matvec for up to 8 tokens, Q8K (per 256) + int8 tensor-core GEMM for prompts.
//!
//! Speculative decoding with the model's own MTP layer ("nextn"): the MTP block predicts the token after next from
//! the final hidden state + the next token; the trunk verifies [token, draft] in one pass. Recurrent state after the
//! first token is snapshotted so a rejected draft can be rolled back.

use super::qwen35::Config;

#[path = "qwen4_gpu.rs"]
mod q4;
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

/// non-owning view of (a row range of) a device weight
#[derive(Clone, Copy)]
struct WV {
    ptr: u64,
    ty: GType,
    rows: usize,
    cols: usize,
}

enum Mixer {
    Delta { qkv: DW, z: DW, beta: DW, alpha: DW, dt_bias: Buf, a: Buf, conv: Buf, norm: Buf, out: DW },
    Attn { q: DW, k: DW, v: DW, q_norm: Buf, k_norm: Buf, o: DW },
}

enum Ffn {
    Dense { gate: DW, up: DW, down: DW },
    /// mixture of experts (+ sigmoid-gated shared expert); the routed experts live on the layer's GPU or, when the
    /// VRAM is full, in host memory (computed on the CPU)
    Moe { router: DW, sh_inp: DW, sh_gate: DW, sh_up: DW, sh_down: DW, gpu: Option<(DW, DW, DW)>, cpu: Option<(Weight, Weight, Weight)> },
}

struct Layer {
    dev: usize,
    attn_norm: Buf,
    post_norm: Buf,
    mixer: Mixer,
    ffn: Ffn,
    /// Qwen4: hyper-connection mixers, QSA indexer, PLE
    q4: Option<q4::Q4L>,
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
    /// split-K decode attention partials
    apart: Buf,
    aml: Buf,
    /// per-row M-RoPE positions (t, h, w) of the current chunk (image rows)
    pos3: Buf,
    /// MoE: router logits, shared-expert gate, top-k ids / weights, sort tables, expert activations
    moe: Option<MoeScratch>,
    q4: Option<q4::Q4S>,
}

struct MoeScratch {
    logits: Buf,
    sg: Buf,
    ids: Buf,
    wts: Buf,
    seg: Buf,
    tok_of: Buf,
    e_of: Buf,
    pos_of: Buf,
    xq: Buf,
    g: Buf,
    u: Buf,
    hq: Buf,
    d: Buf,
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
    /// KV cache format: int8 + scale per 32 (q8_0-like) or f16
    pub kv_q8: bool,
    /// debugging: hidden state after every layer of the last chunk (layer, n x n_embd)
    pub taps: Option<Vec<(usize, Vec<f32>)>>,
    /// the last layer's FFN output still has to be added to x (fused into the next layer's norm)
    pending: bool,
    /// speculative decoding on: the MTP block's KV cache is kept up to date
    pub spec: bool,
    /// snapshot slots per recurrent layer = max MTP drafts per step
    pub max_draft: usize,
    snap_n: usize,
    /// tokens per forward chunk (scratch buffers are sized for it)
    chunk: usize,
    /// vision encoder (mmproj) on device 0
    pub vision: Option<crate::models::vision::Vision>,
    /// MTP drafts only over LM-head rows [0, k) and [s, n_vocab) (frequent tokens + the special tokens)
    pub draft_vocab: Option<(usize, usize)>,
    /// rope position of KV row r = r + rope_delta (set per forward); `use_pos3`: per-row (t, h, w) in scratch.pos3
    rope_delta: i64,
    use_pos3: bool,
    /// Qwen4 (qwen4exp): model parts; tokens of the rows of the next forward (PLE n-grams)
    q4: Option<q4::Q4M>,
    cur_toks: Vec<u32>,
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
    /// RoPE position = KV row + rope_delta (images take max(w, h) positions for w * h rows)
    pub rope_delta: i64,
    /// prompt cache checkpoints (PS_SLOTS): recurrent state + MTP position, e.g. at the start of the last assistant
    /// turn and at the end of the last prompt (the KV cache needs no copy: later rows are simply overwritten)
    conv_ps: Vec<Option<Buf>>,
    ssm_ps: Vec<Option<Buf>>,
    h_last_ps: Option<Buf>,
    ps_meta: [Option<(usize, usize, bool, i64)>; PS_SLOTS], // pos, mtp_pos, h_pending, rope_delta
    /// Qwen4: token history, position rings, pooled indexer keys
    q4: Option<q4::Q4St>,
}

pub const PS_SLOTS: usize = 3;

/// a prompt checkpoint copied to host memory (prompt cache in RAM): recurrent state, used KV rows, MTP state
pub struct HostState {
    meta: (usize, usize, bool, i64),
    conv: Vec<Option<Vec<u8>>>,
    ssm: Vec<Option<Vec<u8>>>,
    kv: Vec<Option<(Vec<u8>, Vec<u8>)>>,
    mtp_kv: Option<(Vec<u8>, Vec<u8>)>,
    h_last: Option<Vec<u8>>,
    q4: Option<q4::Q4Host>,
}

/// little binary codec for the prompt cache file (lengths as u64 LE, optional parts with a 0/1 tag)
pub mod pc {
    use std::io::{Read, Result, Write, Error, ErrorKind};
    pub fn u(w: &mut impl Write, v: u64) -> Result<()> { w.write_all(&v.to_le_bytes()) }
    pub fn ru(r: &mut impl Read) -> Result<u64> { let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
    pub fn bytes(w: &mut impl Write, v: &[u8]) -> Result<()> { u(w, v.len() as u64)?; w.write_all(v) }
    pub fn rbytes(r: &mut impl Read) -> Result<Vec<u8>> {
        let n = ru(r)? as usize;
        if n > (64usize << 30) { return Err(Error::new(ErrorKind::InvalidData, "prompt cache: implausible length")); }
        let mut v = vec![0u8; n]; r.read_exact(&mut v)?; Ok(v)
    }
    pub fn opt(w: &mut impl Write, v: &Option<Vec<u8>>) -> Result<()> {
        match v { Some(b) => { u(w, 1)?; bytes(w, b) } None => u(w, 0) }
    }
    pub fn ropt(r: &mut impl Read) -> Result<Option<Vec<u8>>> { Ok(if ru(r)? == 1 { Some(rbytes(r)?) } else { None }) }
    pub fn pair(w: &mut impl Write, v: &Option<(Vec<u8>, Vec<u8>)>) -> Result<()> {
        match v { Some((a, b)) => { u(w, 1)?; bytes(w, a)?; bytes(w, b) } None => u(w, 0) }
    }
    pub fn rpair(r: &mut impl Read) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        Ok(if ru(r)? == 1 { Some((rbytes(r)?, rbytes(r)?)) } else { None })
    }
    pub fn u32s(w: &mut impl Write, v: &[u32]) -> Result<()> {
        u(w, v.len() as u64)?;
        for x in v { w.write_all(&x.to_le_bytes())?; }
        Ok(())
    }
    pub fn ru32s(r: &mut impl Read) -> Result<Vec<u32>> {
        let n = ru(r)? as usize;
        if n > (1usize << 28) { return Err(Error::new(ErrorKind::InvalidData, "prompt cache: implausible token count")); }
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

impl HostState {
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        let (a, b, c, d) = self.meta;
        pc::u(w, a as u64)?; pc::u(w, b as u64)?; pc::u(w, c as u64)?; pc::u(w, d as u64)?;
        pc::u(w, self.conv.len() as u64)?;
        for x in &self.conv { pc::opt(w, x)?; }
        pc::u(w, self.ssm.len() as u64)?;
        for x in &self.ssm { pc::opt(w, x)?; }
        pc::u(w, self.kv.len() as u64)?;
        for x in &self.kv { pc::pair(w, x)?; }
        pc::pair(w, &self.mtp_kv)?;
        pc::opt(w, &self.h_last)?;
        match &self.q4 { Some(q) => { pc::u(w, 1)?; q.write_to(w) } None => pc::u(w, 0) }
    }

    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<HostState> {
        let meta = (pc::ru(r)? as usize, pc::ru(r)? as usize, pc::ru(r)? != 0, pc::ru(r)? as i64);
        let n = pc::ru(r)? as usize;
        let conv = (0..n).map(|_| pc::ropt(r)).collect::<std::io::Result<Vec<_>>>()?;
        let n = pc::ru(r)? as usize;
        let ssm = (0..n).map(|_| pc::ropt(r)).collect::<std::io::Result<Vec<_>>>()?;
        let n = pc::ru(r)? as usize;
        let kv = (0..n).map(|_| pc::rpair(r)).collect::<std::io::Result<Vec<_>>>()?;
        let mtp_kv = pc::rpair(r)?;
        let h_last = pc::ropt(r)?;
        let q4 = if pc::ru(r)? == 1 { Some(q4::Q4Host::read_from(r)?) } else { None };
        Ok(HostState { meta, conv, ssm, kv, mtp_kv, h_last, q4 })
    }

    pub fn bytes(&self) -> usize {
        let v = |x: &Option<Vec<u8>>| x.as_ref().map_or(0, |b| b.len());
        let p = |x: &Option<(Vec<u8>, Vec<u8>)>| x.as_ref().map_or(0, |(a, b)| a.len() + b.len());
        self.conv.iter().map(v).sum::<usize>() + self.ssm.iter().map(v).sum::<usize>() + self.kv.iter().map(p).sum::<usize>()
            + p(&self.mtp_kv) + v(&self.h_last) + self.q4.as_ref().map_or(0, |q| q.bytes())
    }
}

/// Can this model run on the GPU backend? (architecture + a kernel for every matrix type)
pub fn supported(g: &Gguf) -> Result<(), String> {
    Config::from_gguf(g)?;
    for t in &g.tensors {
        if t.dims.len() >= 2 && t.dims[1] > 1 && (t.name.starts_with("blk.") || t.name == "output.weight") {
            kname(t.ty).map_err(|e| format!("{}: {e}", t.name))?;
        }
    }
    Ok(())
}

fn kname(t: GType) -> Result<&'static str, String> {
    use GType::*;
    Ok(match t {
        IQ2_XXS => "mmvq_iq2_xxs", IQ2_XS => "mmvq_iq2_xs", IQ2_S => "mmvq_iq2_s", IQ3_XXS => "mmvq_iq3_xxs", IQ3_S => "mmvq_iq3_s",
        IQ4_XS => "mmvq_iq4_xs", IQ1_S => "mmvq_iq1_s", IQ1_M => "mmvq_iq1_m", Q2_K => "mmvq_q2_k", Q3_K => "mmvq_q3_k", Q4_K => "mmvq_q4_k", Q5_K => "mmvq_q5_k", Q6_K => "mmvq_q6_k",
        BF16 => "mv_bf16", F32 => "mv_f32",
        t => return Err(format!("no GPU kernel for {} yet", t.name())),
    })
}

/// big batches use the Q8K tensor-core GEMM, small ones the Q8 matvec kernels
/// shared memory of the lookup table a matvec kernel stages (see Tab<T> in kernels.cu)
fn tab_bytes(t: GType) -> usize {
    use GType::*;
    128 + match t {
        IQ2_XXS => 2048, IQ2_XS => 4096, IQ2_S => 8192, IQ3_XXS => 1024, IQ3_S => 2048, IQ1_S | IQ1_M => 16384, IQ4_XS => 16, _ => 0,
    }
}

/// argmax and its softmax probability
fn top1_prob(x: &[f32]) -> (u32, f32) {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    let sum: f32 = x.iter().map(|&v| (v - bv).exp()).sum();
    (best as u32, 1.0 / sum)
}

fn trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("NORMANDY_TRACE").is_ok())
}

/// bytes of one cache row (one position, one kv head)
fn kv_row_bytes(q8: bool, hd: usize) -> usize {
    if q8 { hd + hd / 32 * 2 } else { hd * 2 }
}

/// max key splits of the decode attention
const AD_SPLITS: usize = 64;

fn big(n: usize) -> bool {
    n > 8
}

impl GpuModel {
    pub fn load(g: &'static Gguf, max_ctx: usize) -> Result<GpuModel, String> {
        Self::load_with(g, max_ctx, None)
    }

    /// with an mmproj (vision encoder on device 0)
    pub fn load_with(g: &'static Gguf, max_ctx: usize, mmproj: Option<&'static Gguf>) -> Result<GpuModel, String> {
        let cfg = Config::from_gguf(g)?;
        let max_ctx = max_ctx.max(256);
        let is_q4 = q4::is_q4(g);
        let n = crate::cuda::device_count();
        if n == 0 {
            return Err("no CUDA device".into());
        }
        // NORMANDY_DEVICES=0,1 (nvidia-smi numbering): only these GPUs
        let ids: Vec<i32> = match std::env::var("NORMANDY_DEVICES") {
            Ok(v) if !v.trim().is_empty() => v.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&i: &i32| (i as usize) < n).collect(),
            _ => (0..n as i32).collect(),
        };
        if ids.is_empty() {
            return Err(format!("NORMANDY_DEVICES selects no existing GPU ({n} found)"));
        }
        let devs: Vec<Device> = ids.iter().map(|&i| Device::open(i)).collect::<Result<_, _>>()?;
        let w = |nm: &str| g.tensor(nm).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {nm}"));
        let is_exp = |n: &str| n.ends_with("_exps.weight");
        // bytes on the device: the file's + the pad bytes of the repacked blocks (+ small f32 vectors uploaded as f32)
        let dev_bytes = |t: &crate::gguf::TensorInfo| -> usize {
            let (a, b) = crate::cuda::block_pad(t.ty);
            let nb = if t.ty.block_bytes() > 0 { t.nbytes() / t.ty.block_bytes() } else { 0 };
            t.nbytes() + nb * (a + b) + if t.dims.len() < 2 || t.dims[1] <= 1 { t.n_elems() as usize * 4 } else { 0 }
        };
        let blk_bytes = |il: usize| -> usize { g.tensors.iter().filter(|t| t.name.starts_with(&format!("blk.{il}.")) && !is_exp(&t.name)).map(|t| dev_bytes(t)).sum() };
        let exp_bytes: Vec<usize> = (0..cfg.n_layer)
            .map(|il| g.tensors.iter().filter(|t| t.name.starts_with(&format!("blk.{il}.")) && is_exp(&t.name)).map(|t| dev_bytes(t)).sum()).collect();
        let moe = cfg.n_expert > 0;
        // per-token work of a layer: its dense weights + the active share of its experts
        let layer_bytes: Vec<usize> = (0..cfg.n_layer)
            .map(|il| blk_bytes(il) + if moe { exp_bytes[il] * cfg.n_expert_used / cfg.n_expert } else { 0 }).collect();
        let has_mtp = g.tensor(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer)).is_some() && std::env::var("NORMANDY_NO_MTP").is_err();
        let out_bytes = w("output.weight").map(|x| x.data.len()).unwrap_or(0);
        let kv_q8 = cfg.head_dim == 256 && std::env::var("NORMANDY_KV").map(|v| v != "f16").unwrap_or(true);
        let kv_per_tok = cfg.n_head_kv * kv_row_bytes(kv_q8, cfg.head_dim) * 2; // K + V
        // Qwen4: pooled indexer keys for the whole context stay on the GPU (scored every token); the KV cache can
        // continue in host memory beyond what fits (QSA reads at most ~2k cells per token)
        let pooled = if is_q4 { q4::pooled_bytes(g, max_ctx) } else { 0 };
        let max_draft: usize = std::env::var("NORMANDY_DRAFT").ok().and_then(|v| v.parse().ok()).unwrap_or(3).clamp(1, 4);
        let state_per_layer = (1 + PS_SLOTS + max_draft) * (cfg.v_heads * cfg.k_dim * cfg.v_dim() * 4 + (cfg.d_conv - 1) * cfg.conv_ch() * 4);
        let scratch_bytes = if is_q4 { 120 << 20 } else { 180 << 20 };
        // repacked weights are a few % larger than in the file (pad bytes per block)
        let wb = |b: usize| b + b / 200 + (1 << 20);
        let reserve: isize = std::env::var("NORMANDY_VRAM_RESERVE_MB").ok().and_then(|v| v.parse::<isize>().ok()).unwrap_or(if is_q4 { 300 } else { 500 }) << 20;
        let mut budget: Vec<isize> = devs.iter().map(|d| d.mem_info().0 as isize - reserve - scratch_bytes as isize).collect();
        // prompt chunk: larger for MoE (CPU experts then see more tokens per expert)
        let chunk: usize = std::env::var("NORMANDY_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK).clamp(64, 4096);
        budget[0] -= (wb(out_bytes) + MAX_LOGITS * cfg.n_vocab * 4 + 4 * chunk * cfg.n_embd * 4) as isize; // LM head, logits, MTP buffers
        let vis_tokens: usize = std::env::var("NORMANDY_IMAGE_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        if let Some(mm) = mmproj {
            budget[0] -= crate::models::vision::vram_bytes(mm, vis_tokens) as isize;
        }
        if has_mtp {
            budget[0] -= wb(blk_bytes(cfg.n_layer)) as isize;
        }
        // Qwen4: MTP block from its own GGUF on device 0 (experts too: a draft step should not wait for the CPU)
        let q4_mtp = if is_q4 { q4::find_mtp(g, cfg.n_layer) } else { None };
        let q4_mtp_exp_gpu = std::env::var("NORMANDY_MTP_EXPERTS_CPU").is_err();
        if let Some(gm) = q4_mtp {
            let (dn, ex) = q4::mtp_bytes(gm, cfg.n_layer);
            budget[0] -= (dn + if q4_mtp_exp_gpu { ex } else { 0 } + pooled + state_per_layer / 4) as isize;
        }
        // weights + recurrent state per layer (the KV cache is sized afterwards from what is left)
        let mut need: Vec<usize> = (0..cfg.n_layer).map(|il| wb(blk_bytes(il)) + if cfg.is_recurrent(il) { state_per_layer } else { pooled }).collect();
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
            assign[il] = d;
            used += need[il] as isize;
            work += layer_bytes[il] as f64;
        }
        // memory check per device (bandwidth targets can overshoot a small card): move layers back
        for dv in (1..devs.len()).rev() {
            let mut load: isize = (0..cfg.n_layer).filter(|&il| assign[il] == dv).map(|il| need[il] as isize).sum();
            while load > budget[dv] {
                let Some(il) = (0..cfg.n_layer).find(|&il| assign[il] == dv) else { break };
                assign[il] = dv - 1;
                load -= need[il] as isize;
            }
        }
        // MoE: routed experts on the layer's GPU while there is room next to the dense weights and a KV cache for
        // NORMANDY_MOE_MIN_CTX tokens (default 65536); the rest stay in host memory
        let mut exp_gpu = vec![false; cfg.n_layer];
        if moe {
            // memory decides here (only k of E experts are read per token): fill the GPUs in order with whole layers
            // (dense part + experts + KV for NORMANDY_MOE_MIN_CTX tokens); the remaining layers keep their experts in
            // host memory and put their small dense part where there is room
            let min_ctx = std::env::var("NORMANDY_MOE_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(65536usize).min(max_ctx);
            let cpu_only = std::env::var("NORMANDY_MOE_CPU").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let kv_l = |il: usize| if cfg.is_recurrent(il) { 0 } else { kv_per_tok * min_ctx };
            let mut used: Vec<isize> = vec![64 << 20; devs.len()];
            if has_mtp || q4_mtp.is_some() {
                used[0] += (kv_per_tok * min_ctx) as isize;
            }
            // two GPUs: try every split point (layers [0, k) on GPU 0); dense parts + KV first, then experts into the
            // room left; most expert layers on the GPUs wins, then the best bandwidth balance
            if devs.len() == 2 && std::env::var("NORMANDY_OLD_PLACEMENT").is_err() {
                let l = cfg.n_layer;
                let mut best: Option<(usize, f64, Vec<usize>, Vec<bool>)> = None;
                for k in 1..l {
                    let asg: Vec<usize> = (0..l).map(|il| (il >= k) as usize).collect();
                    let mut room: Vec<isize> = (0..2).map(|d| budget[d] - used[d]).collect();
                    for il in 0..l {
                        room[asg[il]] -= (need[il] + kv_l(il)) as isize;
                    }
                    if room.iter().any(|&x| x < 0) {
                        continue;
                    }
                    let mut ex = vec![false; l];
                    // experts first on the faster-to-fill device order: layers in order, each where it lives
                    for il in 0..l {
                        let e = wb(exp_bytes[il]) as isize;
                        if il + cpu_only < l && room[asg[il]] >= e {
                            room[asg[il]] -= e;
                            ex[il] = true;
                        }
                    }
                    let n = ex.iter().filter(|&&x| x).count();
                    let mut work = [0f64; 2];
                    for il in 0..l {
                        work[asg[il]] += (blk_bytes(il) + if ex[il] { exp_bytes[il] * cfg.n_expert_used / cfg.n_expert } else { 0 }) as f64;
                    }
                    work[0] += extra0 as f64;
                    let t = (work[0] / bw[0]).max(work[1] / bw[1]);
                    if best.as_ref().map_or(true, |b| n > b.0 || (n == b.0 && t < b.1)) {
                        best = Some((n, t, asg, ex));
                    }
                }
                if let (Some((_, _, asg, ex)), true) = (&best, std::env::var("NORMANDY_VERBOSE").is_ok()) {
                    for d in 0..2 {
                        let dense: usize = (0..l).filter(|&il| asg[il] == d).map(|il| need[il] + kv_l(il)).sum();
                        let exps: usize = (0..l).filter(|&il| asg[il] == d && ex[il]).map(|il| wb(exp_bytes[il])).sum();
                        eprintln!("[normandy] placement dev {d}: budget {:.2} GB, dense+kv {:.2} GB, experts {:.2} GB ({} layers), left {:.2} GB",
                                  budget[d] as f64 / 1e9, dense as f64 / 1e9, exps as f64 / 1e9, (0..l).filter(|&il| asg[il] == d && ex[il]).count(),
                                  (budget[d] - used[d] - dense as isize - exps as isize) as f64 / 1e9);
                    }
                }
                if let Some((_, _, asg, ex)) = best {
                    for il in 0..l {
                        assign[il] = asg[il];
                        exp_gpu[il] = ex[il];
                        if ex[il] {
                            need[il] += wb(exp_bytes[il]);
                        }
                    }
                }
            }
            let mut d = 0;
            for il in 0..cfg.n_layer {
                if devs.len() == 2 && std::env::var("NORMANDY_OLD_PLACEMENT").is_err() {
                    break;
                }
                let full = (need[il] + wb(exp_bytes[il]) + kv_l(il)) as isize;
                while d < devs.len() && used[d] + full > budget[d] {
                    d += 1;
                }
                if d < devs.len() && il + cpu_only < cfg.n_layer {
                    assign[il] = d;
                    used[d] += full;
                    exp_gpu[il] = true;
                    need[il] += wb(exp_bytes[il]);
                } else {
                    let dd = (0..devs.len()).max_by_key(|&x| budget[x] - used[x]).unwrap();
                    assign[il] = dd;
                    used[dd] += (need[il] + kv_l(il)) as isize;
                }
            }
        }
        // context: as requested if it fits next to the weights on every device, else the largest that does
        let mut max_ctx = max_ctx;
        // (tokens that fit, bottleneck device) for a layer assignment
        let fit_of = |assign: &[usize], need: &[usize]| -> (usize, usize) {
            let mut best = (usize::MAX, 0);
            for dv in 0..devs.len() {
                let load: isize = (0..cfg.n_layer).filter(|&il| assign[il] == dv).map(|il| need[il] as isize).sum();
                let n_attn = (0..cfg.n_layer).filter(|&il| assign[il] == dv && !cfg.is_recurrent(il)).count() + (dv == 0 && has_mtp) as usize;
                if n_attn > 0 {
                    let room = (budget[dv] - load).max(0) as usize;
                    let f = room / (n_attn * kv_per_tok);
                    if f < best.0 {
                        best = (f, dv);
                    }
                }
            }
            best
        };
        let (mut fit, mut bott) = fit_of(&assign, &need);
        if moe {
            // keep a context of at least NORMANDY_MOE_MIN_CTX: experts of the bottleneck GPU go to the CPU if needed
            let min_ctx = std::env::var("NORMANDY_MOE_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(65536usize).min(max_ctx);
            while fit < min_ctx {
                let Some(il) = (0..cfg.n_layer).rev().find(|&il| exp_gpu[il] && assign[il] == bott) else { break };
                exp_gpu[il] = false;
                need[il] -= wb(exp_bytes[il]);
                (fit, bott) = fit_of(&assign, &need);
            }
            let ng = exp_gpu.iter().filter(|&&x| x).count();
            eprintln!("[normandy] experts: {ng} of {} layers on the GPUs, {} in host memory", cfg.n_layer, cfg.n_layer - ng);
        }
        // the requested context does not fit next to the bandwidth-balanced split: shift layers away from the
        // bottleneck device (a little slower decode, but the full context) as long as that helps
        while fit < max_ctx && forced.is_none() && !moe {
            let mut a2 = assign.clone();
            let moved = if bott + 1 < devs.len() {
                // move the bottleneck's last layer to the next device
                (0..cfg.n_layer).rev().find(|&il| a2[il] == bott).map(|il| a2[il] = bott + 1).is_some()
            } else if bott > 0 {
                (0..cfg.n_layer).find(|&il| a2[il] == bott).map(|il| a2[il] = bott - 1).is_some()
            } else {
                false
            };
            if !moved {
                break;
            }
            let (f2, b2) = fit_of(&a2, &need);
            if f2 <= fit {
                break;
            }
            assign = a2;
            fit = f2;
            bott = b2;
        }
        let mut kv_vram = max_ctx;
        if fit < max_ctx && is_q4 {
            kv_vram = fit / 1024 * 1024;
            if kv_vram < 4096 {
                return Err(format!("not enough GPU memory for 4096 cached tokens next to the model ({} fit)", fit));
            }
            eprintln!("[normandy] context {max_ctx}: the first {kv_vram} tokens of the KV cache on the GPUs, the rest in host memory");
        } else if fit < max_ctx {
            let f = fit / 1024 * 1024;
            if f < 2048 {
                return Err(format!("not enough GPU memory for a context of 2048 tokens next to the model ({} tokens fit)", fit));
            }
            eprintln!("[normandy] a context of {max_ctx} tokens does not fit into GPU memory ({} KV cache), using {f}", if kv_q8 { "q8" } else { "f16" });
            max_ctx = f;
        }
        let up = |dev: &Device, x: Weight| -> Result<DW, String> {
            let dw = DW { buf: dev.upload(&crate::cuda::repack(x.ty, x.data))?, ty: x.ty, rows: x.rows, cols: x.cols };
            g.release(x.data); // on the GPU now: free the page cache for what the CPU still reads
            Ok(dw)
        };
        let upf = |dev: &Device, nm: &str| -> Result<Buf, String> { dev.upload_f32(&w(nm)?.to_f32()) };
        let load_layer = |il: usize, dv: usize, recurrent: bool| -> Result<Layer, String> {
            let dev = &devs[dv];
            let p = |s: &str| format!("blk.{il}.{s}");
            let mixer = if recurrent && is_q4 {
                q4::delta_mixer(dev, g, il, &cfg, &up, &upf)?
            } else if recurrent {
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
            let ffn = if g.tensor(&p("ffn_gate_inp.weight")).is_some() {
                let on_gpu = exp_gpu.get(il).copied().unwrap_or(true);
                let (ge, ue, de) = (w(&p("ffn_gate_exps.weight"))?, w(&p("ffn_up_exps.weight"))?, w(&p("ffn_down_exps.weight"))?);
                Ffn::Moe {
                    router: up(dev, w(&p("ffn_gate_inp.weight"))?)?,
                    sh_inp: up(dev, w(&p("ffn_gate_inp_shexp.weight"))?)?,
                    sh_gate: up(dev, w(&p("ffn_gate_shexp.weight"))?)?,
                    sh_up: up(dev, w(&p("ffn_up_shexp.weight"))?)?,
                    sh_down: up(dev, w(&p("ffn_down_shexp.weight"))?)?,
                    gpu: if on_gpu { Some((up(dev, ge)?, up(dev, ue)?, up(dev, de)?)) } else { None },
                    cpu: if on_gpu { None } else {
                        for x in [&ge, &ue, &de] {
                            crate::gguf::prefetch(x.data);
                        }
                        Some((ge, ue, de))
                    },
                }
            } else {
                Ffn::Dense { gate: up(dev, w(&p("ffn_gate.weight"))?)?, up: up(dev, w(&p("ffn_up.weight"))?)?, down: up(dev, w(&p("ffn_down.weight"))?)? }
            };
            if is_q4 {
                return Ok(Layer { dev: dv, attn_norm: dev.upload_f32(&[0.0])?, post_norm: dev.upload_f32(&[0.0])?, mixer, ffn,
                                  q4: Some(q4::load_layer(dev, g, il, recurrent, &up, &upf)?) });
            }
            Ok(Layer {
                dev: dv,
                attn_norm: upf(dev, &p("attn_norm.weight"))?,
                post_norm: upf(dev, &p("post_attention_norm.weight"))?,
                mixer,
                ffn,
                q4: None,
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
        let mut q4m = if is_q4 { Some(q4::load_model(g, &devs[0], chunk, &up, &upf, kv_vram, max_ctx)?) } else { None };
        if let (Some(gm), Some(m)) = (q4_mtp, q4m.as_mut()) {
            let rw = m.d.hc * cfg.n_embd;
            let (layer, mtp) = q4::load_mtp(&devs[0], gm, cfg.n_layer, q4_mtp_exp_gpu, &up, chunk, rw)?;
            layers.push(layer);
            m.mtp = Some(mtp);
        }
        let c = chunk;
        let ff = cfg.n_ff.max(cfg.n_ff_shexp);
        let maxcols = ff.max(cfg.conv_ch()).max(2 * cfg.n_embd);
        let scratch = devs.iter().map(|d| -> Result<Scratch, String> {
            let f = |n: usize| d.alloc(n * 4);
            Ok(Scratch {
                x: f(c * cfg.n_embd * q4m.as_ref().map_or(1, |m| m.d.hc))?, h: f(c * cfg.n_embd)?, mix: f(c * cfg.n_embd)?, q8: d.alloc(c * maxcols / 32 * 40)?,
                g: f(c * ff)?, u: f(c * ff)?, qkv: f(c * cfg.conv_ch())?, conv: f(c * cfg.conv_ch())?,
                z: f(c * cfg.d_inner)?, beta: f(c * cfg.v_heads)?, alpha: f(c * cfg.v_heads)?, o: f(c * cfg.d_inner)?,
                qg: f(c * cfg.n_head * cfg.head_dim * 2)?, k: f(c * cfg.n_head_kv * cfg.head_dim)?, v: f(c * cfg.n_head_kv * cfg.head_dim)?,
                q: f(c * cfg.n_head * cfg.head_dim)?, gate: f(c * cfg.n_head * cfg.head_dim)?,
                apart: f(MAX_LOGITS * cfg.n_head * AD_SPLITS * cfg.head_dim)?, aml: f(MAX_LOGITS * cfg.n_head * AD_SPLITS * 2)?, pos3: f(c * 3)?,
                moe: if moe {
                    let (nk, e, fe, dd) = (c * cfg.n_expert_used, cfg.n_expert, cfg.n_ff_exp, cfg.n_embd);
                    Some(MoeScratch { logits: f(c * e)?, sg: f(c)?, ids: f(nk)?, wts: f(nk)?, seg: f(e + 1)?, tok_of: f(nk)?, e_of: f(nk)?, pos_of: f(nk)?,
                                      xq: d.alloc(c * dd / 32 * 40)?, g: f(nk * fe)?, u: f(nk * fe)?, hq: d.alloc(nk * fe / 32 * 40)?, d: f(nk * dd)? })
                } else { None },
                q4: match &q4m { Some(m) => Some(q4::scratch(d, m, &cfg, c, max_ctx)?), None => None },
            })
        }).collect::<Result<Vec<_>, _>>()?;
        let d0 = &devs[0];
        let output = up(d0, w("output.weight").or_else(|_| w("token_embd.weight"))?)?;
        let out_norm = if is_q4 { d0.upload_f32(&[0.0])? } else { d0.upload_f32(&w("output_norm.weight")?.to_f32())? };
        let logits = d0.alloc(MAX_LOGITS * cfg.n_vocab * 4)?;
        let rows = (c + 1) * cfg.n_embd * 4;
        let (hn, me, mh, mc) = (d0.alloc(rows)?, d0.alloc(rows)?, d0.alloc(rows)?, d0.alloc(2 * rows)?);
        if std::env::var("NORMANDY_VERBOSE").is_ok() {
            for (i, d) in devs.iter().enumerate() {
                eprintln!("[normandy] {} after load: {:.2} GB free", d.name, d.mem_info().0 as f64 / 1e9);
                let _ = i;
            }
        }
        let split: Vec<String> = (0..devs.len()).map(|d| format!("{}: {} layers", devs[d].name, assign.iter().filter(|&&a| a == d).count())).collect();
        eprintln!("[normandy] GPU split: {}{}", split.join(", "), if mtp.is_some() { " + MTP head" } else { "" });
        // large-shared-memory kernels: opt in now, not on their first launch (which could wait for a running kernel)
        let mut big_smem: Vec<String> = vec![];
        for q in ["q8", "f16"] {
            for gg in [2, 4, 6, 8] {
                big_smem.push(format!("attn_dec2_{q}_g{gg}"));
                big_smem.push(format!("attn_mma_{q}_g{gg}"));
            }
            big_smem.push(format!("attn_flash_{q}"));
        }
        for t in g.tensors.iter().map(|t| t.ty).collect::<std::collections::HashSet<_>>() {
            if let Ok(k) = kname(t) {
                for p in ["mmv4_", "mmvq1_", "mmvq2_", "mmvq3_", "mmvq4_"] {
                    big_smem.push(k.replacen("mmvq_", p, 1));
                }
            }
        }
        big_smem.extend(q4::big_smem());
        let mut devs = devs;
        for d in devs.iter_mut() {
            d.preset_smem(&big_smem);
        }
        let vision = match mmproj {
            Some(mm) => {
                let v = crate::models::vision::Vision::load(mm, &devs[0])?;
                eprintln!("[normandy] vision encoder: {} layers, up to {} image tokens", v.cfg.n_layer, v.cfg.max_tokens);
                Some(v)
            }
            None => None,
        };
        let mut model = GpuModel { embd: w("token_embd.weight")?, cfg, devs, layers, mtp, scratch, out_norm, output, logits, hn, me, mh, mc, max_ctx, kv_q8, max_draft, snap_n: 0, chunk, rope_delta: 0, use_pos3: false, vision, draft_vocab: None,
                      taps: None, pending: false, spec: true, q4: q4m, cur_toks: vec![] };
        if model.q4.is_some() {
            model.fit_q4_state()?;
        }
        Ok(model)
    }

    pub fn encode_image(&mut self, img: &crate::image::Rgb) -> Result<crate::models::vision::ImageEmb, String> {
        let v: *const crate::models::vision::Vision = self.vision.as_ref().ok_or("this model was loaded without a vision encoder (mmproj)")?;
        unsafe { &*v }.encode(&mut self.devs[0], img)
    }

    pub fn has_mtp(&self) -> bool {
        (self.mtp.is_some() || self.q4_has_mtp()) && self.spec
    }

    pub fn new_state(&self) -> Result<GpuState, String> {
        let c = &self.cfg;
        let mut st = GpuState { pos: 0, kv: vec![], conv: vec![], ssm: vec![], conv_snap: vec![], ssm_snap: vec![], mtp_kv: None, mtp_pos: 0,
                                h_last: None, h_pending: false, rope_delta: 0, conv_ps: vec![], ssm_ps: vec![], h_last_ps: None, ps_meta: [None; PS_SLOTS],
                                q4: None };
        if self.q4.is_some() {
            st.q4 = Some(self.new_state_q4()?);
        }
        let kvb = self.q4.as_ref().map_or(self.max_ctx, |m| m.kv_vram) * c.n_head_kv * kv_row_bytes(self.kv_q8, c.head_dim);
        for l in self.layers.iter() {
            let d = &self.devs[l.dev];
            if matches!(l.mixer, Mixer::Delta { .. }) {
                let cb = (c.d_conv - 1) * c.conv_ch() * 4;
                let sb = c.v_heads * c.k_dim * c.v_dim() * 4;
                let (b1, b2) = (d.alloc(cb)?, d.alloc(sb)?);
                d.zero(&b1)?;
                d.zero(&b2)?;
                st.conv.push(Some(b1));
                st.ssm.push(Some(b2));
                let spec = self.mtp.is_some() || self.q4_has_mtp();
                st.conv_snap.push(if spec { Some(d.alloc(cb * self.max_draft)?) } else { None });
                st.ssm_snap.push(if spec { Some(d.alloc(sb * self.max_draft)?) } else { None });
                st.conv_ps.push(Some(d.alloc(cb * PS_SLOTS)?));
                st.ssm_ps.push(Some(d.alloc(sb * PS_SLOTS)?));
                st.kv.push(None);
            } else {
                st.kv.push(Some((d.alloc(kvb)?, d.alloc(kvb)?)));
                st.conv.push(None);
                st.ssm.push(None);
                st.conv_snap.push(None);
                st.ssm_snap.push(None);
                st.conv_ps.push(None);
                st.ssm_ps.push(None);
            }
        }
        if self.mtp.is_some() {
            st.mtp_kv = Some((self.devs[0].alloc(kvb)?, self.devs[0].alloc(kvb)?));
            st.h_last = Some(self.devs[0].alloc(c.n_embd * 4)?);
            st.h_last_ps = Some(self.devs[0].alloc(c.n_embd * 4 * PS_SLOTS)?);
        }
        if self.q4_has_mtp() {
            // Qwen4: the pending row is a whole hyper-connection residual
            let rw = c.n_embd * self.q4.as_ref().unwrap().d.hc;
            st.h_last = Some(self.devs[0].alloc(rw * 4)?);
            st.h_last_ps = Some(self.devs[0].alloc(rw * 4 * PS_SLOTS)?);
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
                 k_dim: c.k_dim, k_heads: c.k_heads, v_heads: c.v_heads, n_vocab: c.n_vocab, rope_sections: c.rope_sections,
                 n_expert: c.n_expert, n_expert_used: c.n_expert_used, n_ff_exp: c.n_ff_exp, n_ff_shexp: c.n_ff_shexp }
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
        self.mv_v(dev, WV { ptr: w.buf.ptr, ty: w.ty, rows: w.rows, cols: w.cols }, x, n, y)
    }

    fn mv_v(&mut self, dev: usize, w: WV, x: u64, n: usize, y: u64) -> Result<(), String> {
        let name = kname(w.ty)?;
        let q8 = self.scratch[dev].q8.ptr;
        let d = &mut self.devs[dev];
        let args = [Arg::P(w.ptr), Arg::I(w.rows as i32), Arg::I((w.cols / 256) as i32), Arg::P(q8), Arg::P(y), Arg::I(n as i32)];
        let fargs = [Arg::P(w.ptr), Arg::I(w.rows as i32), Arg::I(w.cols as i32), Arg::P(x), Arg::P(y), Arg::I(n as i32)];
        match w.ty {
            // Qwen4 (hyper-connection / indexer / beta-alpha weights in BF16): tensor-core GEMM for prompts
            GType::BF16 if n > 4 && self.q4.is_some() && w.cols % 32 == 0 && std::env::var("NORMANDY_OLD_BF16").is_err() =>
                d.launch2("gemm_bf16_tc", ((w.rows as u32).div_ceil(128), (n as u32).div_ceil(64)), 256, 0, &fargs),
            GType::BF16 if n >= 8 && w.rows <= 64 && w.cols % 256 == 0 && std::env::var("NORMANDY_OLD_BF16").is_err() => d.launch("mv_bf16_t2", (n as u32).div_ceil(4), 256, 0, &fargs),
            GType::BF16 if n > 1 => d.launch("mv_bf16_b", ((w.rows * n) as u32).div_ceil(8), 256, 0, &fargs),
            GType::F32 if n >= 16 => d.launch2("gemm_f32", ((w.rows as u32).div_ceil(64), (n as u32).div_ceil(64)), 256, 0, &fargs),
            GType::BF16 | GType::F32 => d.launch(name, (w.rows as u32).div_ceil(4), 128, 0, &fargs),
            _ if n <= 4 && std::env::var("NORMANDY_OLD_MMVQ").is_err() => {
                // 2 rows per warp, activations of each sub-block in registers (see mmvq_r)
                let nm = name.replacen("mmvq_", ["mmvr1_", "mmvr2_", "mmvr3_", "mmvr4_"][n - 1], 1);
                d.launch2(&nm, ((w.rows as u32).div_ceil(16), 1), 256, 0, &args)
            }
            _ if (2..=4).contains(&n) && w.cols >= 10240 => {
                // long rows: activations through L1 (staging them would cost the occupancy)
                let nm = name.replacen("mmvq_", ["", "mmvg2_", "mmvg3_", "mmvg4_"][n - 1], 1);
                d.launch2(&nm, (crate::cuda::mmvq_grid(w.rows), 1), 256, 0, &args)
            }
            _ if n <= 4 && n * w.cols / 32 * 40 + tab_bytes(w.ty) <= 96 * 1024 => {
                let nm = name.replacen("mmvq_", ["mmvq1_", "mmvq2_", "mmvq3_", "mmvq4_"][n - 1], 1);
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
        let cs = self.chunk;
        let nc = toks.len().div_ceil(cs);
        for (ci, chunk) in toks.chunks(cs).enumerate() {
            if ci > 0 && crate::engine::CANCEL.load(std::sync::atomic::Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let k = if ci + 1 == nc { n_logits.min(chunk.len()) } else { 0 };
            last = self.forward_chunk(st, chunk, k, snap && ci == 0)?;
        }
        Ok(last)
    }

    fn forward_chunk(&mut self, st: &mut GpuState, toks: &[u32], n_logits: usize, snap: bool) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        self.cur_toks = toks.to_vec();
        let mut x = vec![0f32; toks.len() * d];
        for (i, &t) in toks.iter().enumerate() {
            self.embd.row(t as usize, &mut x[i * d..(i + 1) * d]);
        }
        self.forward_rows(st, x, None, n_logits, snap)
    }

    /// Input embedding rows (e.g. an image's), optionally with M-RoPE positions (t, h, w) per row; at most CHUNK rows.
    pub fn forward_embd(&mut self, st: &mut GpuState, rows: &[f32], pos3: Option<&[i32]>, n_logits: usize) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        let n = rows.len() / d;
        if st.pos + n > self.max_ctx {
            return Err(format!("context full ({} tokens)", self.max_ctx));
        }
        let mut last = vec![];
        let cs = self.chunk;
        for c0 in (0..n).step_by(cs) {
            let c1 = (c0 + cs).min(n);
            let k = if c1 == n { n_logits.min(c1 - c0) } else { 0 };
            last = self.forward_rows(st, rows[c0 * d..c1 * d].to_vec(), pos3.map(|p| &p[c0 * 3..c1 * 3]), k, false)?;
        }
        Ok(last)
    }

    fn forward_rows(&mut self, st: &mut GpuState, mut x: Vec<f32>, pos3: Option<&[i32]>, n_logits: usize, snap: bool) -> Result<Vec<f32>, String> {
        if self.q4.is_some() {
            return self.forward_rows_q4(st, x, pos3, n_logits, snap);
        }
        let c = self.cfg_clone();
        let d = c.n_embd;
        let n = x.len() / d;
        let e_rows = if self.mtp.is_some() && self.spec { Some(x.clone()) } else { None };
        self.rope_delta = st.rope_delta;
        self.use_pos3 = pos3.is_some();
        if let Some(p3) = pos3 {
            let pf: Vec<f32> = p3.iter().map(|&v| f32::from_bits(v as u32)).collect();
            for dv in 0..self.devs.len() {
                let b: *const Buf = &self.scratch[dv].pos3;
                self.devs[dv].write_f32(unsafe { &*b }, &pf)?;
            }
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
            self.snap_n = n - 1;
            let tl = std::time::Instant::now();
            self.layer(unsafe { &*l }, n, st.pos, kv, cs.zip(ss), snaps)?;
            if trace() {
                self.devs[ld].sync()?;
            }
            if trace() && tl.elapsed().as_millis() > 100 {
                eprintln!("[trace] layer {il} (n={n}, pos={}) took {:.0?}", st.pos, tl.elapsed());
            }
            if self.taps.is_some() {
                self.flush(cur, n)?;
                let mut v = vec![0f32; n * d];
                self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut v)?;
                self.taps.as_mut().unwrap().push((il, v));
            }
        }
        self.use_pos3 = false;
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
            let tl = std::time::Instant::now();
            self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
            if trace() && tl.elapsed().as_millis() > 100 {
                eprintln!("[trace] logits download (n={n}) took {:.0?}", tl.elapsed());
            }
        }
        // MTP catch-up: every hidden row whose next input is known fills the MTP KV cache
        if let Some(e) = e_rows {
            self.mtp_catch_up(st, &e)?;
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
        self.attn_kv_x(dv, k, v, k_norm, n, pos, kc, vc, true)
    }

    /// `store`: false leaves the K/V rows (f32, normed, rotated) in scratch k / v for the caller to store
    fn attn_kv_x(&mut self, dv: usize, k: &DW, v: &DW, k_norm: u64, n: usize, pos: usize, kc: u64, vc: u64, store: bool) -> Result<(), String> {
        let c = self.cfg_clone();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        self.mv(dv, k, s.h.ptr, n, s.k.ptr)?;
        self.mv(dv, v, s.h.ptr, n, s.v.ptr)?;
        let (nkv, hd) = (c.n_head_kv, c.head_dim);
        let kv_q8 = self.kv_q8;
        let rp = (pos as i64 + self.rope_delta) as i32;
        let p3 = if self.use_pos3 { s.pos3.ptr } else { 0 };
        let sec = c.rope_sections;
        let dev = &mut self.devs[dv];
        dev.launch("attn_prep_k", (n * nkv) as u32, 128, 0, &[Arg::P(s.k.ptr), Arg::P(k_norm), Arg::I(nkv as i32), Arg::I(hd as i32),
            Arg::I(rp), Arg::I(c.n_rot as i32), Arg::F(c.rope_base), Arg::F(c.eps), Arg::P(p3), Arg::I(sec[0]), Arg::I(sec[1]), Arg::I(sec[2])])?;
        if !store {
            return Ok(());
        }
        let row = (nkv * kv_row_bytes(kv_q8, hd)) as u64;
        let rows = n * nkv;
        dev.launch(if kv_q8 { "kv_store_q8" } else { "kv_store_f16" }, (rows as u32).div_ceil(8), 256, 0, &[Arg::P(s.k.ptr), Arg::P(s.v.ptr),
            Arg::P(kc + pos as u64 * row), Arg::P(vc + pos as u64 * row), Arg::I(rows as i32)])
    }

    /// one transformer block on scratch.x (n rows at positions pos..); the FFN output is left pending
    fn layer(&mut self, l: &Layer, n: usize, pos: usize, kv: Option<(u64, u64)>, rec: Option<(u64, u64)>, snaps: (u64, u64)) -> Result<(), String> {
        let c = self.cfg_clone();
        let dv = l.dev;
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q8k = Arg::I(big(n) as i32);
        let pend = self.pending;
        self.pending = false;
        let self_snap_n = if snaps.0 != 0 { self.snap_n.min(n.saturating_sub(1)).min(self.max_draft) as i32 } else { 0 };
        self.add_norm_q(dv, n, pend, l.attn_norm.ptr, matches!(l.mixer, Mixer::Delta { .. }))?;
        match &l.mixer {
            Mixer::Delta { .. } => self.delta_block(dv, &l.mixer, n, rec.unwrap(), snaps, self_snap_n, false)?,
            Mixer::Attn { .. } => {
                let (kc, vc) = kv.unwrap();
                self.attn_qkv(dv, &l.mixer, n, pos, kc, vc)?;
                self.attn_dense(dv, n, pos, kc, vc)?;
                self.attn_out(dv, &l.mixer, n)?;
            }
        }
        match &l.ffn {
            Ffn::Dense { gate, up, down } => {
                self.add_norm_q(dv, n, true, l.post_norm.ptr, false)?;
                self.mv(dv, gate, s.h.ptr, n, s.g.ptr)?;
                self.mv(dv, up, s.h.ptr, n, s.u.ptr)?;
                let nf = (n * c.n_ff) as u32;
                self.devs[dv].launch("silu_mul_q", (nf / 256).div_ceil(8), 256, 0, &[Arg::P(s.g.ptr), Arg::P(s.u.ptr), Arg::P(s.q8.ptr), Arg::I(nf as i32), q8k])?;
                self.mv(dv, down, s.g.ptr, n, s.mix.ptr)?;
            }
            Ffn::Moe { .. } => self.moe_ffn(l, n)?,
        }
        self.pending = true;
        Ok(())
    }

    /// Gated DeltaNet on the normalized input (s.h f32 + its quantized form) -> s.mix. `sig`: sigmoid output gate
    /// (Qwen4) instead of silu.
    fn delta_block(&mut self, dv: usize, mixer: &Mixer, n: usize, rec: (u64, u64), snaps: (u64, u64), self_snap_n: i32, sig: bool) -> Result<(), String> {
        let Mixer::Delta { qkv, z, beta, alpha, dt_bias, a, conv, norm, out } = mixer else { unreachable!() };
        let c = self.cfg_clone();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let eps = Arg::F(c.eps);
        let q8k = Arg::I(big(n) as i32);
        let ch = c.conv_ch();
        let (cs, ss) = rec;
        self.mv(dv, qkv, s.h.ptr, n, s.qkv.ptr)?;
        self.mv(dv, z, s.h.ptr, n, s.z.ptr)?;
        self.mv(dv, beta, s.h.ptr, n, s.beta.ptr)?;
        self.mv(dv, alpha, s.h.ptr, n, s.alpha.ptr)?;
        let dev = &mut self.devs[dv];
        dev.launch("conv_silu", (ch as u32).div_ceil(256), 256, 0,
            &[Arg::P(s.qkv.ptr), Arg::P(s.conv.ptr), Arg::P(cs), Arg::P(conv.ptr), Arg::I(n as i32), Arg::I(ch as i32), Arg::I(c.d_conv as i32),
              Arg::P(snaps.0), Arg::I(self_snap_n)])?;
        dev.launch("delta_net32", (c.v_heads * c.k_dim / 32) as u32 / 4, 128, 0,
            &[Arg::P(s.conv.ptr), Arg::P(s.o.ptr), Arg::P(ss), Arg::P(s.alpha.ptr), Arg::P(s.beta.ptr), Arg::P(dt_bias.ptr), Arg::P(a.ptr),
              Arg::I(n as i32), Arg::I(ch as i32), Arg::I(c.k_heads as i32), Arg::I(c.v_heads as i32), eps, Arg::P(snaps.1), Arg::I(self_snap_n)])?;
        let nrows = (n * c.v_heads) as u32;
        dev.launch("gated_norm_q", (nrows / 2).div_ceil(8), 256, 0,
            &[Arg::P(s.o.ptr), Arg::P(s.z.ptr), Arg::P(norm.ptr), Arg::P(s.q8.ptr), Arg::I(nrows as i32), eps, q8k, Arg::I(sig as i32)])?;
        self.mv(dv, out, s.o.ptr, n, s.mix.ptr)
    }

    /// attention, part 1: q (+ gate) of n rows of normalized input, K/V into the cache at positions pos..
    fn attn_qkv(&mut self, dv: usize, mixer: &Mixer, n: usize, pos: usize, kc: u64, vc: u64) -> Result<(), String> {
        self.attn_qkv_x(dv, mixer, n, pos, kc, vc, true)
    }

    fn attn_qkv_x(&mut self, dv: usize, mixer: &Mixer, n: usize, pos: usize, kc: u64, vc: u64, store: bool) -> Result<(), String> {
        let Mixer::Attn { q, k, v, q_norm, k_norm, .. } = mixer else { unreachable!() };
        let c = self.cfg_clone();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let nh = c.n_head;
        self.mv(dv, q, s.h.ptr, n, s.qg.ptr)?;
        self.attn_kv_x(dv, k, v, k_norm.ptr, n, pos, kc, vc, store)?;
        let rp = (pos as i64 + self.rope_delta) as i32;
        let p3 = if self.use_pos3 { s.pos3.ptr } else { 0 };
        self.devs[dv].launch("attn_prep_q", (n * nh) as u32, 128, 0, &[Arg::P(s.qg.ptr), Arg::P(s.q.ptr), Arg::P(s.gate.ptr), Arg::P(q_norm.ptr),
            Arg::I(nh as i32), Arg::I(c.head_dim as i32), Arg::I(rp), Arg::I(c.n_rot as i32), Arg::F(c.rope_base), Arg::F(c.eps),
            Arg::P(p3), Arg::I(c.rope_sections[0]), Arg::I(c.rope_sections[1]), Arg::I(c.rope_sections[2])])
    }

    /// attention, part 2: causal attention over all cache rows -> s.o (gated)
    fn attn_dense(&mut self, dv: usize, n: usize, pos: usize, kc: u64, vc: u64) -> Result<(), String> {
        let c = self.cfg_clone();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let kv_q8 = self.kv_q8;
        let dev = &mut self.devs[dv];
        let g = nh / nkv;
        if n > MAX_LOGITS && hd == 256 && matches!(g, 4 | 6 | 8) && std::env::var("NORMANDY_OLD_FA").is_err() {
            let bq = if g == 8 { 8 } else { 16 };
            let smem = (((bq * g + 32) * 264 + 256 * 40) * 2) as u32;
            let name = format!("attn_mma_{}_g{g}", if kv_q8 { "q8" } else { "f16" });
            dev.launch2(&name, (nkv as u32, (n as u32).div_ceil(bq as u32)), (2 * bq * g) as u32, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.gate.ptr),
                Arg::P(s.o.ptr), Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(n as i32), Arg::I(pos as i32), Arg::F(1.0 / (hd as f32).sqrt())])
        } else if n > MAX_LOGITS && hd == 256 && g == 6 {
            let smem = ((48 * 256 + 32 * 257 + 48 * 32 + 3 * 48) * 4) as u32;
            dev.launch2(if kv_q8 { "attn_flash_q8" } else { "attn_flash_f16" }, (nkv as u32, (n as u32).div_ceil(8)), 256, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.gate.ptr),
                Arg::P(s.o.ptr), Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(n as i32), Arg::I(pos as i32), Arg::F(1.0 / (hd as f32).sqrt())])
        } else if hd == 256 && matches!(g, 2 | 4 | 6 | 8) && n <= MAX_LOGITS {
            let npos = pos + n;
            let nsplit = npos.div_ceil(128).clamp(1, AD_SPLITS);
            let chunk = npos.div_ceil(nsplit).div_ceil(16) * 16;
            let nsplit = npos.div_ceil(chunk);
            let name = format!("attn_dec2_{}_g{g}", if kv_q8 { "q8" } else { "f16" });
            let smem = ((8 * g * 256 + 16 * g) * 4) as u32;
            dev.launch3(&name, (nkv as u32, nsplit as u32, n as u32), 256, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.apart.ptr),
                Arg::P(s.aml.ptr), Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(pos as i32), Arg::I(chunk as i32), Arg::I(nsplit as i32),
                Arg::F(1.0 / (hd as f32).sqrt())])?;
            dev.launch("attn_comb", (n * nh) as u32, 256, 0, &[Arg::P(s.apart.ptr), Arg::P(s.aml.ptr), Arg::P(s.gate.ptr), Arg::P(s.o.ptr),
                Arg::I(nsplit as i32)])
        } else {
            let smem = ((pos + n) * 4) as u32;
            dev.launch("attention", (n * nh) as u32, 256, smem, &[Arg::P(s.q.ptr), Arg::P(kc), Arg::P(vc), Arg::P(s.gate.ptr), Arg::P(s.o.ptr),
                Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(hd as i32), Arg::I(pos as i32), Arg::F(1.0 / (hd as f32).sqrt())])
        }
    }

    /// attention, part 3: W_o of the gated attention output -> s.mix
    fn attn_out(&mut self, dv: usize, mixer: &Mixer, n: usize) -> Result<(), String> {
        let Mixer::Attn { o, .. } = mixer else { unreachable!() };
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        self.quant(dv, s.o.ptr, n, self.cfg.n_head * self.cfg.head_dim)?;
        self.mv(dv, o, s.o.ptr, n, s.mix.ptr)
    }

    /// MoE FFN on the post-attention norm of x (n rows): routed experts (GPU or CPU) + gated shared expert -> mix
    fn moe_ffn(&mut self, l: &Layer, n: usize) -> Result<(), String> {
        self.moe_ffn_x(l, n, true)
    }

    /// `norm`: input = post-attention RMSNorm of x; else s.h (f32) + s.q8 already hold the input (Qwen4)
    fn moe_ffn_x(&mut self, l: &Layer, n: usize, norm: bool) -> Result<(), String> {
        let Ffn::Moe { router, sh_inp, sh_gate, sh_up, sh_down, gpu, cpu } = &l.ffn else { unreachable!() };
        let c = self.cfg_clone();
        let dv = l.dev;
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let ms = s.moe.as_ref().unwrap();
        let (d, k, e, fe) = (c.n_embd, c.n_expert_used, c.n_expert, c.n_ff_exp);
        let nk = n * k;
        let q8k = Arg::I(big(n) as i32);
        // h = RMSNorm(x) (f32, kept) + its quantized form for the shared expert
        if norm {
            self.add_norm_q(dv, n, true, l.post_norm.ptr, true)?;
        }
        self.mv(dv, router, s.h.ptr, n, ms.logits.ptr)?;
        self.mv(dv, sh_inp, s.h.ptr, n, ms.sg.ptr)?;
        // shared expert -> mix
        self.mv(dv, sh_gate, s.h.ptr, n, s.g.ptr)?;
        self.mv(dv, sh_up, s.h.ptr, n, s.u.ptr)?;
        let nf = (n * c.n_ff_shexp) as u32;
        self.devs[dv].launch("silu_mul_q", (nf / 256).div_ceil(8), 256, 0, &[Arg::P(s.g.ptr), Arg::P(s.u.ptr), Arg::P(s.q8.ptr), Arg::I(nf as i32), q8k])?;
        self.mv(dv, sh_down, s.g.ptr, n, s.mix.ptr)?;
        // routing
        let dev = &mut self.devs[dv];
        dev.launch("moe_route", n as u32, (e as u32).div_ceil(32) * 32, 0, &[Arg::P(ms.logits.ptr), Arg::I(e as i32), Arg::I(k as i32), Arg::P(ms.ids.ptr), Arg::P(ms.wts.ptr)])?;
        if let Some((ge, ue, de)) = gpu {
            dev.launch("moe_sort", 1, 1024, 0, &[Arg::P(ms.ids.ptr), Arg::I(nk as i32), Arg::I(k as i32), Arg::I(e as i32), Arg::P(ms.seg.ptr),
                Arg::P(ms.tok_of.ptr), Arg::P(ms.e_of.ptr), Arg::P(ms.pos_of.ptr)])?;
            let nbx = (n * d / 32) as u32;
            dev.launch("quantize_q8", nbx.div_ceil(8), 256, 0, &[Arg::P(s.h.ptr), Arg::P(ms.xq.ptr), Arg::I(nbx as i32)])?;
            let mmv = |dev: &mut Device, w: &DW, rows_e: usize, xmap: u64, x: u64, y: u64| -> Result<(), String> {
                let name = kname(w.ty)?.replacen("mmvq_", "moe_mv_", 1);
                let estride = (rows_e * w.cols / w.ty.block_elems() * crate::cuda::padded_block_bytes(w.ty)) as u64;
                dev.launch2(&name, ((rows_e as u32).div_ceil(16), nk as u32), 256, 0, &[Arg::P(w.buf.ptr), Arg::I(rows_e as i32), Arg::I((w.cols / 256) as i32),
                    Arg::P(estride), Arg::P(ms.seg.ptr), Arg::P(ms.e_of.ptr), Arg::P(xmap), Arg::P(x), Arg::P(y)])
            };
            mmv(dev, ge, fe, ms.tok_of.ptr, ms.xq.ptr, ms.g.ptr)?;
            mmv(dev, ue, fe, ms.tok_of.ptr, ms.xq.ptr, ms.u.ptr)?;
            let nf = (nk * fe) as u32;
            dev.launch("silu_mul_q", (nf / 256).div_ceil(8), 256, 0, &[Arg::P(ms.g.ptr), Arg::P(ms.u.ptr), Arg::P(ms.hq.ptr), Arg::I(nf as i32), Arg::I(0)])?;
            mmv(dev, de, d, 0, ms.hq.ptr, ms.d.ptr)?;
            dev.launch("moe_combine", n as u32, 256, 0, &[Arg::P(ms.d.ptr), Arg::P(ms.wts.ptr), Arg::P(ms.pos_of.ptr), Arg::P(s.mix.ptr), Arg::P(ms.sg.ptr),
                Arg::P(s.mix.ptr), Arg::I(k as i32), Arg::I(d as i32)])?;
        } else if let Some((ge, ue, de)) = cpu {
            // experts in host memory: h and the routing to the CPU, the combined expert output back
            let mut h = vec![0f32; n * d];
            let mut idf = vec![0f32; nk];
            let mut wts = vec![0f32; nk];
            {
                let _p = crate::prof::scope("moe: wait for GPU + h to host");
                let b = |v: &mut Vec<f32>| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };
                let (hb, ib, wb) = (b(&mut h), b(&mut idf), b(&mut wts));
                dev.read_many(&mut [(s.h.ptr, hb), (ms.ids.ptr, ib), (ms.wts.ptr, wb)])?;
            }
            let ids: Vec<usize> = idf.iter().map(|v| v.to_bits() as usize).collect();
            let t1 = std::time::Instant::now();
            let out = crate::cpu::moe_experts(ge, ue, de, &h, n, d, fe, &ids, &wts, k);
            let t2 = std::time::Instant::now();
            dev.write_f32(&ms.d, &out)?;
            if trace() && t2.elapsed().as_millis() + (t2 - t1).as_millis() > 50 {
                eprintln!("[trace]   moe cpu {:.0?}, upload {:.0?}", t2 - t1, t2.elapsed());
            }
            dev.launch("moe_combine", n as u32, 256, 0, &[Arg::P(ms.d.ptr), Arg::P(ms.wts.ptr), Arg::P(0), Arg::P(s.mix.ptr), Arg::P(ms.sg.ptr),
                Arg::P(s.mix.ptr), Arg::I(k as i32), Arg::I(d as i32)])?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------- MTP

    /// MTP input rows: [RMSNorm(emb(tok_j)) | RMSNorm(h_j)] -> eh_proj -> device-0 scratch.x ; h rows at `hrows`
    fn mtp_input(&mut self, toks: &[u32], hrows: u64) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let mut e = vec![0f32; toks.len() * d];
        for (i, &t) in toks.iter().enumerate() {
            self.embd.row(t as usize, &mut e[i * d..(i + 1) * d]);
        }
        self.mtp_input_rows(&e, hrows)
    }

    fn mtp_input_rows(&mut self, e: &[f32], hrows: u64) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let n = e.len() / d;
        self.devs[0].write_f32(&self.me, e)?;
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
    fn mtp_catch_up(&mut self, st: &mut GpuState, e: &[f32]) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let n = e.len() / d;
        let rowb = (d * 4) as u64;
        let mh = self.mh.ptr;
        // pairs (hidden row, next input row): (pending h_last, e[0]), (hn[0], e[1]), .., (hn[n-2], e[n-1])
        let (mut r, e0) = (0u64, if st.h_pending { 0 } else { 1 });
        if st.h_pending {
            self.devs[0].copy(mh, st.h_last.as_ref().unwrap().ptr, d * 4)?;
            r = 1;
        }
        if n > 1 {
            self.devs[0].copy(mh + r * rowb, self.hn.ptr, (n - 1) * d * 4)?;
        }
        self.devs[0].copy(st.h_last.as_ref().unwrap().ptr, self.hn.ptr + (n as u64 - 1) * rowb, d * 4)?;
        st.h_pending = true;
        let np = n - e0;
        if np == 0 {
            return Ok(());
        }
        self.rope_delta = st.rope_delta;
        let cs = self.chunk;
        for c0 in (0..np).step_by(cs) {
            let k = (np - c0).min(cs);
            self.mtp_input_rows(&e[(e0 + c0) * d..(e0 + c0 + k) * d], mh + c0 as u64 * rowb)?;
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
        self.rope_delta = st.rope_delta;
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

    /// After a verify pass over n tokens [t, d1, .., d_{n-1}] of which only the first `keep` are right: recurrent
    /// state back to "after token keep-1" (snapshot slot keep-1), positions back by n - keep; MTP: the catch-up
    /// entries of the rejected tokens are dropped (overwritten later) and the row of token keep-1 is pending again.
    pub fn rollback_to(&mut self, st: &mut GpuState, keep: usize, n: usize) -> Result<(), String> {
        if keep >= n {
            return Ok(());
        }
        assert!(keep >= 1 && keep - 1 < self.max_draft);
        let c = self.cfg_clone();
        let slot = keep - 1;
        for il in 0..c.n_layer {
            if let (Some(cs), Some(csn), Some(ss), Some(ssn)) = (&st.conv[il], &st.conv_snap[il], &st.ssm[il], &st.ssm_snap[il]) {
                let dv = self.layers[il].dev;
                self.devs[dv].copy(cs.ptr, csn.ptr + (slot * cs.bytes) as u64, cs.bytes)?;
                self.devs[dv].copy(ss.ptr, ssn.ptr + (slot * ss.bytes) as u64, ss.bytes)?;
            }
        }
        st.pos -= n - keep;
        if self.q4_has_mtp() {
            self.mtp_rollback_q4(st, keep, n)?;
        }
        if self.mtp.is_some() {
            st.mtp_pos -= n - keep;
            let d = self.cfg.n_embd;
            self.devs[0].copy(st.h_last.as_ref().unwrap().ptr, self.hn.ptr + (slot * d * 4) as u64, d * 4)?;
            st.h_pending = true;
        }
        Ok(())
    }

    pub fn rollback(&mut self, st: &mut GpuState) -> Result<(), String> {
        self.rollback_to(st, 1, 2)
    }

    /// Chain of up to `k` MTP drafts after `next`: the MTP block runs on (h_last, next), then on its own output
    /// hidden state and the previous draft, ... Stops early when the draft's probability drops below `pmin`.
    /// Only the first MTP KV entry (made from the true hidden state) is kept; catch-up rewrites the others.
    pub fn mtp_draft_chain(&mut self, st: &mut GpuState, next: u32, k: usize, pmin: f32) -> Result<Vec<u32>, String> {
        if self.q4_has_mtp() {
            return self.mtp_draft_chain_q4(st, next, k, pmin);
        }
        let d = self.cfg.n_embd;
        let m0 = st.mtp_pos;
        let mut drafts = vec![];
        let mut tok = next;
        let k = k.min(self.max_draft);
        for i in 0..k {
            let hrows = if i == 0 { st.h_last.as_ref().unwrap().ptr } else { self.mh.ptr };
            self.mtp_input(&[tok], hrows)?;
            let m: *const Mtp = self.mtp.as_ref().unwrap();
            let m = unsafe { &*m };
            let kv = st.mtp_kv.as_ref().map(|(a, b)| (a.ptr, b.ptr));
            self.pending = false;
            self.rope_delta = st.rope_delta;
            self.layer(&m.layer, 1, st.mtp_pos, kv, None, (0, 0))?;
            self.flush(0, 1)?;
            st.mtp_pos += 1;
            let (x0, h0) = (self.scratch[0].x.ptr, self.scratch[0].h.ptr);
            if i + 1 < k {
                self.devs[0].copy(self.mh.ptr, x0, d * 4)?;
            }
            self.devs[0].launch("rmsnorm", 1, 256, 0, &[Arg::P(x0), Arg::P(m.head_norm.ptr), Arg::P(h0), Arg::I(d as i32), Arg::F(self.cfg.eps)])?;
            self.quant(0, h0, 1, d)?;
            let (best, p) = match self.draft_vocab {
                Some((k, st)) => {
                    let o = WV { ptr: self.output.buf.ptr, ty: self.output.ty, rows: k, cols: self.output.cols };
                    let rb = (o.cols / o.ty.block_elems() * crate::cuda::padded_block_bytes(o.ty)) as u64;
                    let lg = self.logits.ptr;
                    self.mv_v(0, o, h0, 1, lg)?;
                    let tail = self.cfg.n_vocab - st;
                    self.mv_v(0, WV { ptr: o.ptr + st as u64 * rb, rows: tail, ..o }, h0, 1, lg + (k * 4) as u64)?;
                    let mut logits = vec![0f32; k + tail];
                    self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
                    let (b, p) = top1_prob(&logits);
                    (if (b as usize) < k { b } else { (st + b as usize - k) as u32 }, p)
                }
                None => {
                    let (outw, lg) = (&self.output as *const DW, self.logits.ptr);
                    self.mv(0, unsafe { &*outw }, h0, 1, lg)?;
                    let mut logits = vec![0f32; self.cfg.n_vocab];
                    self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
                    top1_prob(&logits)
                }
            };
            if i > 0 && p < pmin {
                break;
            }
            drafts.push(best);
            tok = best;
            if i + 1 < k && p < pmin {
                break;
            }
        }
        st.mtp_pos = m0 + 1;
        st.h_pending = false;
        Ok(drafts)
    }

    /// empty context (keeps the allocations)
    pub fn reset(&mut self, st: &mut GpuState) -> Result<(), String> {
        for il in 0..self.cfg.n_layer {
            let d = &self.devs[self.layers[il].dev];
            if let Some(b) = &st.conv[il] {
                d.zero(b)?;
            }
            if let Some(b) = &st.ssm[il] {
                d.zero(b)?;
            }
        }
        st.pos = 0;
        st.mtp_pos = 0;
        st.h_pending = false;
        st.rope_delta = 0;
        if let Some(q) = st.q4.as_mut() {
            q.toks.clear();
        }
        for d in &self.devs {
            d.sync()?;
        }
        Ok(())
    }

    /// prompt cache: remember the state as it is now in checkpoint `slot`
    pub fn save_prompt(&mut self, st: &mut GpuState, slot: usize) -> Result<(), String> {
        for il in 0..self.cfg.n_layer {
            let d = &self.devs[self.layers[il].dev];
            if let (Some(a), Some(b)) = (&st.conv[il], &st.conv_ps[il]) {
                d.copy(b.ptr + (slot * a.bytes) as u64, a.ptr, a.bytes)?;
            }
            if let (Some(a), Some(b)) = (&st.ssm[il], &st.ssm_ps[il]) {
                d.copy(b.ptr + (slot * a.bytes) as u64, a.ptr, a.bytes)?;
            }
        }
        if let (Some(a), Some(b)) = (&st.h_last, &st.h_last_ps) {
            self.devs[0].copy(b.ptr + (slot * a.bytes) as u64, a.ptr, a.bytes)?;
        }
        st.ps_meta[slot] = Some((st.pos, st.mtp_pos, st.h_pending, st.rope_delta));
        self.q4_save(st, slot)
    }

    /// checkpoint `slot` with the KV rows below it -> host memory
    pub fn ckpt_to_host(&mut self, st: &GpuState, slot: usize) -> Result<Option<HostState>, String> {
        let Some(meta) = st.ps_meta[slot] else { return Ok(None) };
        let (pos, mpos) = (meta.0, meta.1);
        let c = self.cfg_clone();
        let row = c.n_head_kv * kv_row_bytes(self.kv_q8, c.head_dim);
        let rd = |d: &Device, ptr: u64, n: usize| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; n];
            d.read_raw(ptr, &mut v)?;
            Ok(v)
        };
        let mut h = HostState { meta, conv: vec![], ssm: vec![], kv: vec![], mtp_kv: None, h_last: None, q4: self.q4_to_host(st, slot, pos, mpos)? };
        for il in 0..c.n_layer {
            let d = &self.devs[self.layers[il].dev];
            match (&st.conv[il], &st.conv_ps[il], &st.ssm[il], &st.ssm_ps[il]) {
                (Some(cs), Some(cp), Some(ss), Some(sp)) => {
                    h.conv.push(Some(rd(d, cp.ptr + (slot * cs.bytes) as u64, cs.bytes)?));
                    h.ssm.push(Some(rd(d, sp.ptr + (slot * ss.bytes) as u64, ss.bytes)?));
                }
                _ => {
                    h.conv.push(None);
                    h.ssm.push(None);
                }
            }
            h.kv.push(match &st.kv[il] {
                Some(_) if pos > 0 && self.q4.is_some() => Some(self.q4_kv_read(st, il, pos)?),
                Some((k, v)) if pos > 0 => Some((rd(d, k.ptr, pos * row)?, rd(d, v.ptr, pos * row)?)),
                _ => None,
            });
        }
        if let Some((k, v)) = &st.mtp_kv {
            if mpos > 0 {
                h.mtp_kv = Some((rd(&self.devs[0], k.ptr, mpos * row)?, rd(&self.devs[0], v.ptr, mpos * row)?));
            }
        } else if self.q4.is_some() && mpos > 0 && st.kv.len() > c.n_layer && st.kv[c.n_layer].is_some() {
            h.mtp_kv = Some(self.q4_kv_read(st, c.n_layer, mpos)?);
        }
        if let (Some(a), Some(b)) = (&st.h_last, &st.h_last_ps) {
            h.h_last = Some(rd(&self.devs[0], b.ptr + (slot * a.bytes) as u64, a.bytes)?);
        }
        Ok(Some(h))
    }

    /// host checkpoint -> the live state (KV rows, recurrent state, MTP state, positions)
    pub fn host_to_state(&mut self, st: &mut GpuState, h: &HostState) -> Result<(), String> {
        for il in 0..self.cfg.n_layer {
            let d = &self.devs[self.layers[il].dev];
            if let (Some(cs), Some(hc)) = (&st.conv[il], &h.conv[il]) {
                d.write_raw(cs.ptr, hc)?;
            }
            if let (Some(ss), Some(hs)) = (&st.ssm[il], &h.ssm[il]) {
                d.write_raw(ss.ptr, hs)?;
            }
            if let (Some((k, v)), Some((hk, hv))) = (&st.kv[il], &h.kv[il]) {
                if self.q4.is_none() {
                    d.write_raw(k.ptr, hk)?;
                    d.write_raw(v.ptr, hv)?;
                }
            }
        }
        if self.q4.is_some() {
            for il in 0..self.cfg.n_layer {
                if let Some((hk, hv)) = &h.kv[il] {
                    self.q4_kv_write(st, il, hk, hv)?;
                }
            }
        }
        if let (Some((k, v)), Some((hk, hv))) = (&st.mtp_kv, &h.mtp_kv) {
            self.devs[0].write_raw(k.ptr, hk)?;
            self.devs[0].write_raw(v.ptr, hv)?;
        } else if self.q4.is_some() && st.kv.len() > self.cfg.n_layer {
            if let Some((hk, hv)) = &h.mtp_kv {
                self.q4_kv_write(st, self.cfg.n_layer, hk, hv)?;
            }
        }
        if let (Some(a), Some(hl)) = (&st.h_last, &h.h_last) {
            self.devs[0].write_raw(a.ptr, hl)?;
        }
        if let Some(qh) = &h.q4 {
            self.q4_from_host(st, qh, h.meta.0, h.meta.1)?;
        }
        (st.pos, st.mtp_pos, st.h_pending, st.rope_delta) = h.meta;
        st.ps_meta = [None; PS_SLOTS];
        Ok(())
    }

    /// prompt cache: back to checkpoint `slot` (KV rows beyond it are simply overwritten later)
    pub fn restore_prompt(&mut self, st: &mut GpuState, slot: usize) -> Result<bool, String> {
        let Some((pos, mpos, hp, rd)) = st.ps_meta[slot] else { return Ok(false) };
        for il in 0..self.cfg.n_layer {
            let d = &self.devs[self.layers[il].dev];
            if let (Some(a), Some(b)) = (&st.conv[il], &st.conv_ps[il]) {
                d.copy(a.ptr, b.ptr + (slot * a.bytes) as u64, a.bytes)?;
            }
            if let (Some(a), Some(b)) = (&st.ssm[il], &st.ssm_ps[il]) {
                d.copy(a.ptr, b.ptr + (slot * a.bytes) as u64, a.bytes)?;
            }
        }
        if let (Some(a), Some(b)) = (&st.h_last, &st.h_last_ps) {
            self.devs[0].copy(a.ptr, b.ptr + (slot * a.bytes) as u64, a.bytes)?;
        }
        self.q4_restore(st, slot, pos, mpos)?;
        st.pos = pos;
        st.mtp_pos = mpos;
        st.h_pending = hp;
        st.rope_delta = rd;
        Ok(true)
    }

}

/// host -> device copy throughput per GPU (pinned staging path), GB/s
pub fn pcie_test() -> String {
    let n = crate::cuda::device_count();
    let data = vec![1u8; 512 << 20];
    let mut out = String::new();
    for i in 0..n as i32 {
        let d = Device::open(i).unwrap();
        let b = d.alloc(data.len()).unwrap();
        d.write_raw(b.ptr, &data).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..3 {
            d.write_raw(b.ptr, &data).unwrap();
        }
        out += &format!("{}: {:.1} GB/s  ", d.name, 3.0 * data.len() as f64 / t.elapsed().as_secs_f64() / 1e9);
        // page-locked source (registered), direct DMA
        let leak: &'static [u8] = Box::leak(vec![2u8; 512 << 20].into_boxed_slice());
        if d.register_host(leak) {
            let t = std::time::Instant::now();
            for _ in 0..3 {
                d.h2d_async_locked(b.ptr, leak).unwrap();
            }
            d.sync().unwrap();
            out += &format!("(registered: {:.1} GB/s)  ", 3.0 * leak.len() as f64 / t.elapsed().as_secs_f64() / 1e9);
        } else {
            out += "(register failed)  ";
        }
    }
    out
}
