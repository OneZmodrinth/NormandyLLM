//! Qwen4 35B-A3B ("qwen4exp") on the `qwen35_gpu` engine: the Gated DeltaNet, gated attention, MoE, multi-GPU split,
//! CPU experts, prompt cache and sampling are shared with Qwen3.5. What Qwen4 adds lives here:
//!
//! * hyper-connections: the residual is 4 streams [n][4][d]; every sublayer reads a learned mix of them and writes
//!   back with a learned per-stream weight (kernels q4_hc_*); the final mix is the output norm
//! * QSA: the attention layers read only the top 512 blocks of 4 cells (scored by an indexer on mean-pooled,
//!   normed, rotated keys) plus the incomplete tail. Raw indexer keys go through a small position ring, pooled keys
//!   stay for the whole context (f16, 64 B per token and layer). Up to 2051 cells everything is visible, so the
//!   dense kernels run; beyond that q4_idx_score / q4_idx_topk pick the cells and attn_sel_* reads only those.
//! * PLE (layer 1): 16 hashed n-gram rows of a 160M-row table (host, Q5_0) -> key / value on the GPU, a per-stream
//!   gate and a dilated causal conv whose input rows live in a position ring.
//!
//! Rings are indexed by position, so a rollback (rejected drafts) needs no copy; checkpoints save the few rows
//! below their position. Same math as `qwen4.rs` (the CPU reference, validated against llama.cpp).

use super::{Ffn, GpuModel, GpuState, Layer, Mixer, Scratch, DW, MAX_LOGITS, PS_SLOTS, WV};
use crate::cuda::{Arg, Buf, Device};
use crate::gguf::Gguf;
use crate::linalg::Weight;

pub(super) struct HcW {
    pub norm: Buf,
    pub down: DW,
    pub up: DW,
    pub inject: bool,
}

pub(super) struct Qsa {
    pub iq: DW,
    pub ik: DW,
    pub iq_norm: Buf,
    pub ik_norm: Buf,
}

pub(super) struct PleW {
    pub key: DW,
    pub value: DW,
    pub norm_key: Buf,
    pub norm_query: Buf,
    pub norm_conv: Buf,
    pub conv: Buf,
}

pub(super) struct Q4L {
    pub hc_attn: HcW,
    pub hc_ffn: HcW,
    pub qsa: Option<Qsa>,
    pub ple: Option<PleW>,
}

#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub hc: usize,
    pub lr: usize,
    pub ih: usize,
    pub id: usize,
    pub ntop: usize,
    pub kp: usize,
    pub ple_in: usize,
    pub ple_k: usize,
    pub ple_dil: usize,
    pub ring: usize,
    /// pooled indexer keys as int8 + scale (contexts > 128k: 44 % fewer bytes to score every token) or f16
    pub pool_i8: bool,
    pub prow: usize,
}

impl Dims {
    /// most cells a token attends to: the top blocks + the tail
    fn max_cells(&self) -> usize {
        self.ntop * self.kp + self.kp - 1
    }
    fn ple_hist(&self) -> usize {
        (self.ple_k.max(1) - 1) * self.ple_dil
    }
}

/// the MTP block of Qwen4 (separate GGUF next to the model): [enorm(emb(t+1)) | hnorm(h_s)] -> eh_proj per stream ->
/// one full layer (hyper-connections, QSA attention, MoE) -> its own head mixer -> the model's LM head
pub(super) struct Mtp4 {
    pub il: usize,
    pub eh: DW,
    pub enorm: Buf,
    pub hnorm: Buf,
    pub head: HcW,
    /// residual rows of the last trunk forward (rollback, catch-up), the MTP input h rows, the draft chain's residual
    pub res_last: Buf,
    pub mh: Buf,
    pub mres: Buf,
}

pub(super) struct Q4M {
    pub mtp: Option<Mtp4>,
    pub d: Dims,
    /// KV cache rows on the GPU; positions beyond live in host-mapped segments of seg() rows
    pub kv_vram: usize,
    pub cfg: super::super::qwen4::Config,
    pub head: HcW,
    pub ple_table: Option<Weight>,
    pub ple_layer: Option<usize>,
}

/// per-device scratch
pub(super) struct Q4S {
    rn: Buf,
    xn: Buf,
    lo: Buf,
    act: Buf,
    inj_a: Buf,
    inj_f: Buf,
    gate: Buf,
    pkey: Buf,
    pval: Buf,
    pgated: Buf,
    pemb: Buf,
    ikr: Buf,
    iq: Buf,
    scores: Buf,
    sstride: usize,
    cells: Buf,
    ncell: Buf,
    apart: Buf,
    aml: Buf,
    /// KV cache partly in host memory: union of a token group's host cells, staged on the device
    uni: Option<Uni>,
}

struct Uni {
    bits: Buf,
    nwords: usize,
    list: Buf,
    count: Buf,
    cap: usize,
    stk: Buf,
    stv: Buf,
}

/// host KV segment: cells per segment (NORMANDY_Q4_seg() for tests)
/// staging capacity (host cells per token group) for prompts with KV cells in host memory; 0 = read host memory directly
fn stage_cap() -> usize {
    std::env::var("NORMANDY_Q4_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(16384).min(1 << 20)
}

fn seg() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("NORMANDY_Q4_SEG").ok().and_then(|v| v.parse().ok()).unwrap_or(65536))
}

/// per-sequence state
pub(super) struct Q4St {
    pub toks: Vec<u32>,
    /// per attention layer: host segments (K, V) and their device-pointer tables
    kv_host: Vec<Vec<(crate::cuda::HostBuf, crate::cuda::HostBuf)>>,
    segk: Vec<Option<Buf>>,
    segv: Vec<Option<Buf>>,
    ple_ring: Option<Buf>,
    idx_ring: Vec<Option<Buf>>,
    pooled: Vec<Option<Buf>>,
    ple_ps: Option<Buf>,
    idx_ps: Vec<Option<Buf>>,
}

/// host copy of a checkpoint's Qwen4 parts
pub(super) struct Q4Host {
    toks: Vec<u32>,
    ple: Option<Vec<u8>>,
    idx: Vec<Option<(Vec<u8>, Vec<u8>)>>,
}

impl Q4Host {
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        use super::pc;
        pc::u32s(w, &self.toks)?;
        pc::opt(w, &self.ple)?;
        pc::u(w, self.idx.len() as u64)?;
        for x in &self.idx { pc::pair(w, x)?; }
        Ok(())
    }

    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Q4Host> {
        use super::pc;
        let toks = pc::ru32s(r)?;
        let ple = pc::ropt(r)?;
        let n = pc::ru(r)? as usize;
        let idx = (0..n).map(|_| pc::rpair(r)).collect::<std::io::Result<Vec<_>>>()?;
        Ok(Q4Host { toks, ple, idx })
    }

    pub fn bytes(&self) -> usize {
        self.toks.len() * 4 + self.ple.as_ref().map_or(0, |v| v.len()) + self.idx.iter().flatten().map(|(a, b)| a.len() + b.len()).sum::<usize>()
    }
}

/// attention token groups (partials buffer) and indexer scoring groups
const SEL_TG: usize = 32;
const SCORE_TG: usize = 32;

pub(super) fn is_q4(g: &Gguf) -> bool {
    g.str("general.architecture").map(|a| a.starts_with("qwen4")).unwrap_or(false)
}

/// pooled indexer keys as int8 (+ scale) above 128k context; NORMANDY_Q4_POOL_F16 keeps f16, NORMANDY_Q4_POOL_I8 forces int8
fn pool_i8(max_ctx: usize) -> bool {
    std::env::var("NORMANDY_Q4_POOL_I8").is_ok() || (max_ctx > 131072 && std::env::var("NORMANDY_Q4_POOL_F16").is_err())
}

/// GPU bytes of one attention layer's pooled indexer keys for a context of max_ctx tokens
pub(super) fn pooled_bytes(g: &Gguf, max_ctx: usize) -> usize {
    match super::super::qwen4::Config::from_gguf(g) {
        Ok(c) if c.kpool > 0 => (max_ctx / c.kpool + 1) * if pool_i8(max_ctx) { c.idx_dim + 16 } else { c.idx_dim * 2 },
        _ => 0,
    }
}

pub(super) fn dims(c: &super::super::qwen4::Config, chunk: usize, max_ctx: usize) -> Dims {
    let ple_dil = c.ple_ngram.max(1);
    let i8 = pool_i8(max_ctx);
    Dims {
        hc: c.hc, lr: c.hc_lr, ih: c.idx_heads, id: c.idx_dim, ntop: if c.kpool > 0 { c.idx_topk / c.kpool } else { 0 }, kp: c.kpool,
        ple_in: c.ple_heads() * c.ple_dim, ple_k: c.ple_kernel, ple_dil,
        // rows behind the current chunk that are still read: the PLE conv history / the tail of the last block (+ drafts)
        ring: chunk + (c.ple_kernel.max(1) - 1) * ple_dil + c.kpool + 16,
        pool_i8: i8,
        prow: if i8 { c.idx_dim + 16 } else { c.idx_dim * 2 },
    }
}

type Up<'a> = &'a dyn Fn(&Device, Weight) -> Result<DW, String>;
type UpF<'a> = &'a dyn Fn(&Device, &str) -> Result<Buf, String>;

/// NORMANDY_HC_Q6K=1: a BF16 matrix requantized to Q6_K at load (2.4x fewer bytes; measured cost on text: perplexity
/// +0.9 %, KL 0.023 vs the file's BF16, so it is off by default)
fn up_q6k(dev: &Device, g: &'static Gguf, w: Weight, up: Up) -> Result<DW, String> {
    if w.ty != crate::quant::GType::BF16 || w.cols % 256 != 0 || std::env::var("NORMANDY_HC_Q6K").is_err() {
        return up(dev, w);
    }
    let q = crate::quant::quantize_q6_k(&w.to_f32());
    let t = crate::quant::GType::Q6_K;
    let dw = DW { buf: dev.upload(&crate::cuda::repack(t, &q))?, ty: t, rows: w.rows, cols: w.cols };
    g.release(w.data);
    Ok(dw)
}

fn hcw(dev: &Device, g: &'static Gguf, pre: &str, inject: bool, up: Up) -> Result<HcW, String> {
    let w = |nm: String| g.tensor(&nm).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {nm}"));
    Ok(HcW {
        norm: dev.upload_f32(&w(format!("{pre}_norm.weight"))?.to_f32())?,
        down: up_q6k(dev, g, w(format!("{pre}_down{}.weight", if inject { "_inject" } else { "" }))?, up)?,
        up: up_q6k(dev, g, w(format!("{pre}_up.weight"))?, up)?,
        inject,
    })
}

pub(super) fn load_layer(dev: &Device, g: &'static Gguf, il: usize, recurrent: bool, up: Up, upf: UpF) -> Result<Q4L, String> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let w = |nm: String| g.tensor(&nm).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {nm}"));
    Ok(Q4L {
        hc_attn: hcw(dev, g, &p("hc_attn"), true, up)?,
        hc_ffn: hcw(dev, g, &p("hc_ffn"), true, up)?,
        qsa: if recurrent || g.tensor(&p("indexer.k_proj.weight")).is_none() {
            None
        } else {
            Some(Qsa {
                iq: up(dev, w(p("indexer.q_proj.weight"))?)?,
                ik: up(dev, w(p("indexer.k_proj.weight"))?)?,
                iq_norm: upf(dev, &p("indexer.q_norm.weight"))?,
                ik_norm: upf(dev, &p("indexer.k_norm.weight"))?,
            })
        },
        ple: if g.tensor(&p("ple_key.weight")).is_some() && g.tensor("per_layer_token_embd.weight").is_some() {
            Some(PleW {
                key: up(dev, w(p("ple_key.weight"))?)?,
                value: up(dev, w(p("ple_value.weight"))?)?,
                norm_key: upf(dev, &p("ple_norm_key.weight"))?,
                norm_query: upf(dev, &p("ple_norm_query.weight"))?,
                norm_conv: upf(dev, &p("ple_norm_conv.weight"))?,
                conv: upf(dev, &p("ple_conv1d.weight"))?,
            })
        } else {
            None
        },
    })
}

/// the Delta mixer from Qwen4's merged tensors (qkv | z rows, beta | alpha rows)
pub(super) fn delta_mixer(dev: &Device, g: &'static Gguf, il: usize, cfg: &super::super::qwen35::Config, up: Up, upf: UpF) -> Result<Mixer, String> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let w = |nm: String| g.tensor(&nm).map(|t| Weight::from(g, t)).ok_or_else(|| format!("missing tensor {nm}"));
    let qkvz = w(p("attn_qkv_gate.weight"))?;
    let rb = qkvz.row_bytes();
    let nqkv = cfg.conv_ch();
    let ba = w(p("ssm_beta_alpha.weight"))?;
    let rb2 = ba.row_bytes();
    let vh = cfg.v_heads;
    Ok(Mixer::Delta {
        qkv: up(dev, Weight { rows: nqkv, data: &qkvz.data[..nqkv * rb], ..qkvz })?,
        z: up(dev, Weight { rows: qkvz.rows - nqkv, data: &qkvz.data[nqkv * rb..], ..qkvz })?,
        beta: up(dev, Weight { rows: vh, data: &ba.data[..vh * rb2], ..ba })?,
        alpha: up(dev, Weight { rows: vh, data: &ba.data[vh * rb2..2 * vh * rb2], ..ba })?,
        dt_bias: upf(dev, &p("ssm_dt.bias"))?,
        a: upf(dev, &p("ssm_a"))?,
        conv: upf(dev, &p("ssm_conv1d.weight"))?,
        norm: upf(dev, &p("ssm_norm.weight"))?,
        out: up(dev, w(p("ssm_out.weight"))?)?,
    })
}

pub(super) fn load_model(g: &'static Gguf, dev0: &Device, chunk: usize, up: Up, upf: UpF, kv_vram: usize, max_ctx: usize) -> Result<Q4M, String> {
    let cfg = super::super::qwen4::Config::from_gguf(g)?;
    let ple_table = g.tensor("per_layer_token_embd.weight").map(|t| Weight::from(g, t));
    let ple_layer = if ple_table.is_some() { cfg.ple_layer } else { None };
    // NORMANDY_Q4_KV_VRAM: fewer GPU rows (tests of the host part)
    let kv_vram = std::env::var("NORMANDY_Q4_KV_VRAM").ok().and_then(|v| v.parse::<usize>().ok()).map_or(kv_vram, |x| x.min(kv_vram).max(4096));
    Ok(Q4M { mtp: None, d: dims(&cfg, chunk, max_ctx), kv_vram, head: hcw(dev0, g, "output_hc", false, up)?, ple_table, ple_layer, cfg })
}

/// the MTP GGUF of a Qwen4 model: NORMANDY_MTP=path, else an "mtp-*.gguf" next to the model (NORMANDY_NO_MTP=1: none)
pub(super) fn find_mtp(g: &Gguf, n_layer: usize) -> Option<&'static Gguf> {
    if std::env::var("NORMANDY_NO_MTP").is_ok() {
        return None;
    }
    let cand: Vec<std::path::PathBuf> = match std::env::var("NORMANDY_MTP") {
        Ok(p) => vec![p.into()],
        Err(_) => {
            let dir = g.path.parent()?;
            let mut v: Vec<std::path::PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
                .filter(|p| p.file_name().and_then(|f| f.to_str()).map(|f| f.to_lowercase().starts_with("mtp-") && f.ends_with(".gguf")).unwrap_or(false))
                .collect();
            v.sort();
            v
        }
    };
    for p in cand {
        if let Ok(m) = Gguf::open(&p) {
            if m.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some() {
                eprintln!("[normandy] MTP block: {}", p.display());
                return Some(Box::leak(Box::new(m)));
            }
        }
    }
    None
}

/// device bytes of the MTP block (dense part, experts)
pub(super) fn mtp_bytes(gm: &Gguf, il: usize) -> (usize, usize) {
    let p = format!("blk.{il}.");
    let (mut d, mut e) = (0, 0);
    for t in gm.tensors.iter().filter(|t| t.name.starts_with(&p)) {
        if t.name.ends_with("_exps.weight") { e += t.nbytes() } else { d += t.nbytes() }
    }
    (d + d / 50, e + e / 100)
}

/// the MTP layer (index n_layer, on device 0) and its extra weights
pub(super) fn load_mtp(dev: &Device, gm: &'static Gguf, il: usize, exp_gpu: bool, up: Up, chunk: usize, rw: usize) -> Result<(Layer, Mtp4), String> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let w = |nm: String| gm.tensor(&nm).map(|t| Weight::from(gm, t)).ok_or_else(|| format!("MTP: missing tensor {nm}"));
    let f = |nm: String| -> Result<Buf, String> { dev.upload_f32(&w(nm)?.to_f32()) };
    let (ge, ue, de) = (w(p("ffn_gate_exps.weight"))?, w(p("ffn_up_exps.weight"))?, w(p("ffn_down_exps.weight"))?);
    let layer = Layer {
        dev: 0,
        attn_norm: dev.upload_f32(&[0.0])?,
        post_norm: dev.upload_f32(&[0.0])?,
        mixer: Mixer::Attn {
            q: up(dev, w(p("attn_q.weight"))?)?, k: up(dev, w(p("attn_k.weight"))?)?, v: up(dev, w(p("attn_v.weight"))?)?,
            q_norm: f(p("attn_q_norm.weight"))?, k_norm: f(p("attn_k_norm.weight"))?, o: up(dev, w(p("attn_output.weight"))?)?,
        },
        ffn: Ffn::Moe {
            router: up(dev, w(p("ffn_gate_inp.weight"))?)?,
            sh_inp: up(dev, w(p("ffn_gate_inp_shexp.weight"))?)?,
            sh_gate: up(dev, w(p("ffn_gate_shexp.weight"))?)?,
            sh_up: up(dev, w(p("ffn_up_shexp.weight"))?)?,
            sh_down: up(dev, w(p("ffn_down_shexp.weight"))?)?,
            gpu: if exp_gpu { Some((up(dev, ge)?, up(dev, ue)?, up(dev, de)?)) } else { None },
            cpu: if exp_gpu { None } else { Some((ge, ue, de)) },
        },
        q4: Some(Q4L {
            hc_attn: hcw(dev, gm, &p("hc_attn"), true, up)?,
            hc_ffn: hcw(dev, gm, &p("hc_ffn"), true, up)?,
            qsa: Some(Qsa {
                iq: up(dev, w(p("indexer.q_proj.weight"))?)?,
                ik: up(dev, w(p("indexer.k_proj.weight"))?)?,
                iq_norm: f(p("indexer.q_norm.weight"))?,
                ik_norm: f(p("indexer.k_norm.weight"))?,
            }),
            ple: None,
        }),
    };
    let m = Mtp4 {
        il,
        eh: up(dev, w(p("nextn.eh_proj.weight"))?)?,
        enorm: f(p("nextn.enorm.weight"))?,
        hnorm: f(p("nextn.hnorm.weight"))?,
        head: hcw(dev, gm, &p("nextn.hc_head"), false, up)?,
        res_last: dev.alloc((chunk + 1) * rw * 4)?,
        mh: dev.alloc((chunk + 1) * rw * 4)?,
        mres: dev.alloc(rw * 4)?,
    };
    Ok((layer, m))
}

pub(super) fn scratch(dev: &Device, m: &Q4M, c: &super::super::qwen35::Config, chunk: usize, max_ctx: usize) -> Result<Q4S, String> {
    let d = &m.d;
    let f = |n: usize| dev.alloc(n.max(1) * 4);
    let rw = d.hc * c.n_embd;
    let sstride = (max_ctx / d.kp.max(1) + 1).div_ceil(64) * 64;
    let mc = d.max_cells();
    let nsplit = mc.div_ceil(128).max(1);
    Ok(Q4S {
        rn: f(chunk * d.hc)?, xn: f(chunk * rw)?, lo: f(chunk * (d.lr + d.hc))?, act: f(chunk * d.lr)?, inj_a: f(chunk * d.hc)?, inj_f: f(chunk * d.hc)?,
        gate: f(chunk * rw)?, pkey: f(chunk * rw)?, pval: f(chunk * c.n_embd)?, pgated: f(chunk * rw)?, pemb: f(chunk * d.ple_in)?,
        ikr: f(chunk * d.id)?, iq: f(chunk * d.ih * d.id)?, scores: f(SCORE_TG * sstride)?, sstride, cells: f(chunk * mc)?, ncell: f(chunk)?,
        apart: f(SEL_TG.max(MAX_LOGITS) * c.n_head * nsplit * c.head_dim)?, aml: f(SEL_TG.max(MAX_LOGITS) * c.n_head * nsplit * 2)?,
        uni: if let (true, cap @ 1..) = (max_ctx > m.kv_vram, stage_cap()) {
            let nwords = max_ctx / 32 + 1;   // max_ctx, not kv_vram: fit_q4_state may still lower kv_vram
            let row = c.n_head_kv * super::kv_row_bytes(c.head_dim == 256 && std::env::var("NORMANDY_KV").map(|v| v != "f16").unwrap_or(true), c.head_dim);
            let bits = dev.alloc(nwords * 4)?;
            dev.zero(&bits)?;
            Some(Uni { bits, nwords, list: f(cap)?, count: f(1)?, cap, stk: dev.alloc(cap * row)?, stv: dev.alloc(cap * row)? })
        } else {
            None
        },
    })
}

impl GpuModel {
    fn q4d(&self) -> Dims {
        self.q4.as_ref().unwrap().d
    }

    /// The placement estimates; this measures. After the weights, scratch and vision encoder are on the GPUs, allocate a
    /// state once: if it does not fit, or leaves less than the margin free on a GPU (kernels load later, the desktop
    /// grows), keep fewer KV rows on the GPUs (the rest lives in host memory anyway) and try again.
    pub(super) fn fit_q4_state(&mut self) -> Result<(), String> {
        let margin: u64 = std::env::var("NORMANDY_VRAM_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(250) << 20;
        let planned = self.q4.as_ref().map_or(0, |m| m.kv_vram);
        loop {
            let kv = self.q4.as_ref().unwrap().kv_vram;
            let short = match self.new_state() {
                Ok(st) => {
                    let lack = self.devs.iter().map(|d| margin.saturating_sub(d.mem_info().0 as u64)).max().unwrap_or(0);
                    drop(st);
                    lack
                }
                Err(e) if e.contains("out of memory") => u64::MAX,
                Err(e) => return Err(e),
            };
            if short == 0 {
                if kv < planned {
                    eprintln!("[normandy] measured: {kv} KV rows on the GPUs instead of {planned} (keeps {} MB free per GPU)", margin >> 20);
                }
                // If fit_q4_state lowered kv_vram below max_ctx, ensure prefill union-staging buffers exist
                // (otherwise prefill past kv_vram falls back to unbatched random PCIe reads per token).
                if let (true, cap @ 1..) = (self.max_ctx > kv, stage_cap()) {
                    let nwords = self.max_ctx / 32 + 1;
                    let row = self.cfg.n_head_kv * super::kv_row_bytes(self.kv_q8, self.cfg.head_dim);
                    for dv in 0..self.devs.len() {
                        if let Some(q) = self.scratch[dv].q4.as_mut() {
                            if q.uni.is_none() {
                                let d = &self.devs[dv];
                                if let (Ok(bits), Ok(list), Ok(count), Ok(stk), Ok(stv)) =
                                    (d.alloc(nwords * 4), d.alloc(cap * 4), d.alloc(4), d.alloc(cap * row), d.alloc(cap * row))
                                {
                                    let _ = d.zero(&bits);
                                    q.uni = Some(Uni { bits, nwords, list, count, cap, stk, stv });
                                }
                            }
                        }
                    }
                }
                return Ok(());
            }
            // rows of KV on the busiest GPU: K + V of every attention layer there
            let c = &self.cfg;
            let row = 2 * c.n_head_kv * super::kv_row_bytes(self.kv_q8, c.head_dim);
            let per_dev = (0..self.devs.len()).map(|d| self.layers.iter().filter(|l| l.dev == d && !matches!(l.mixer, Mixer::Delta { .. })).count()).max().unwrap_or(1).max(1);
            let drop_rows = if short == u64::MAX { kv / 8 } else { (short as usize).div_ceil(row * per_dev) };
            let next = kv.saturating_sub(drop_rows.max(1024)) / 1024 * 1024;
            if next < 4096 {
                return Err("not enough GPU memory for 4096 cached tokens next to the model".into());
            }
            self.q4.as_mut().unwrap().kv_vram = next;
        }
    }

    pub(super) fn new_state_q4(&self) -> Result<Q4St, String> {
        let m = self.q4.as_ref().unwrap();
        let (dm, c) = (m.d, &self.cfg);
        let rw = dm.hc * c.n_embd;
        let mut s = Q4St { toks: vec![], kv_host: vec![], segk: vec![], segv: vec![], ple_ring: None, idx_ring: vec![], pooled: vec![], ple_ps: None, idx_ps: vec![] };
        let nseg = self.max_ctx.saturating_sub(m.kv_vram).div_ceil(seg()).max(1);
        for (il, l) in self.layers.iter().enumerate() {
            let dev = &self.devs[l.dev];
            let q = l.q4.as_ref().unwrap();
            if q.ple.is_some() {
                s.ple_ring = Some(dev.alloc(dm.ring * rw * 4)?);
                s.ple_ps = Some(dev.alloc(PS_SLOTS * dm.ple_hist().max(1) * rw * 4)?);
            }
            let qsa = q.qsa.is_some();
            s.idx_ring.push(if qsa { Some(dev.alloc(dm.ring * dm.id * 4)?) } else { None });
            s.pooled.push(if qsa { Some(dev.alloc((self.max_ctx / dm.kp + 1) * dm.prow)?) } else { None });
            s.idx_ps.push(if qsa { Some(dev.alloc(PS_SLOTS * dm.kp.max(2) * dm.id * 4)?) } else { None });
            let attn = matches!(l.mixer, Mixer::Attn { .. });
            s.kv_host.push(vec![]);
            s.segk.push(if attn { Some(dev.alloc(nseg * 8)?) } else { None });
            s.segv.push(if attn { Some(dev.alloc(nseg * 8)?) } else { None });
            let _ = il;
        }
        Ok(s)
    }

    /// PLE input rows of tokens [pos, pos + n) (host: hash + table rows), [n][heads * dim]
    fn ple_emb(&self, toks: &[u32], pos: usize, n: usize) -> Vec<f32> {
        let m = self.q4.as_ref().unwrap();
        let (table, c) = (m.ple_table.as_ref().unwrap(), &m.cfg);
        let pd = c.ple_dim;
        let w = m.d.ple_in;
        let mut out = vec![0f32; n * w];
        for t in 0..n {
            for (h, r) in c.ple_rows(toks, pos + t).into_iter().enumerate() {
                table.row(r, &mut out[t * w + h * pd..t * w + (h + 1) * pd]);
            }
        }
        out
    }

    /// hyper-connection mixer of the residual (scratch.x, n rows) -> `out` [n][d] (+ quantized into scratch.q8);
    /// the stream weights of the combine go to `inj`
    fn hc_mix(&mut self, dv: usize, w: &HcW, n: usize, out: u64, inj: u64, quant: bool) -> Result<(), String> {
        let (d, eps) = (self.cfg.n_embd, self.cfg.eps);
        let dm = self.q4d();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q = s.q4.as_ref().unwrap();
        let (q6, bf) = (crate::quant::GType::Q6_K, crate::quant::GType::BF16);
        let fmt = if w.down.ty == q6 && w.up.ty == q6 { Some("") } else if w.down.ty == bf && w.up.ty == bf { Some("_bf") } else { None };
        if let (true, Some(fmt)) = (n <= 4 && dm.hc == 4 && dm.lr == 256 && d % 256 == 0 && std::env::var("NORMANDY_Q4_NOFUSE").is_err(), fmt) {
            let nd = w.down.rows;
            let dev = &mut self.devs[dv];
            let smem = if fmt.is_empty() { (n * 4 * (d / 32) * 40) as u32 } else { 0 };
            dev.launch(&format!("q4_hca{fmt}{n}"), nd.div_ceil(2) as u32, 256, smem, &[Arg::P(s.x.ptr), Arg::P(w.norm.ptr),
                Arg::P(w.down.buf.ptr), Arg::I(nd as i32), Arg::I(d as i32), Arg::F(eps), Arg::F(1.0 / dm.hc as f32), Arg::P(q.lo.ptr), Arg::P(q.rn.ptr)])?;
            return dev.launch(&format!("q4_hcb{fmt}{n}"), (d / 32) as u32, 256, 0, &[Arg::P(q.lo.ptr), Arg::I(nd as i32), Arg::P(w.up.buf.ptr),
                Arg::P(s.x.ptr), Arg::P(w.norm.ptr), Arg::P(q.rn.ptr), Arg::I(d as i32), Arg::F(1.0 / dm.hc as f32),
                Arg::P(if w.inject { inj } else { 0 }), Arg::P(out), Arg::P(if quant { s.q8.ptr } else { 0 })]);
        }
        self.devs[dv].launch("q4_hc_norm", (n * dm.hc) as u32, 256, 0, &[Arg::P(s.x.ptr), Arg::P(w.norm.ptr), Arg::P(q.xn.ptr), Arg::I(d as i32),
            Arg::I(dm.hc as i32), Arg::F(eps)])?;
        if w.down.ty != crate::quant::GType::BF16 {
            self.quant(dv, q.xn.ptr, n, dm.hc * d)?;
        }
        self.mv(dv, &w.down, q.xn.ptr, n, q.lo.ptr)?;
        self.devs[dv].launch("q4_hc_act", ((n * dm.lr) as u32).div_ceil(256), 256, 0, &[Arg::P(q.lo.ptr), Arg::P(q.act.ptr), Arg::P(inj),
            Arg::I(n as i32), Arg::I(w.down.rows as i32), Arg::I(dm.lr as i32), Arg::I(dm.hc as i32), Arg::I(w.inject as i32)])?;
        if w.up.ty != crate::quant::GType::BF16 {
            self.quant(dv, q.act.ptr, n, dm.lr)?;
        }
        self.mv(dv, &w.up, q.act.ptr, n, q.gate.ptr)?;
        self.devs[dv].launch("q4_hc_pre", ((n * d) as u32).div_ceil(256), 256, 0, &[Arg::P(q.xn.ptr), Arg::P(q.gate.ptr), Arg::P(out),
            Arg::I(n as i32), Arg::I(d as i32), Arg::I(dm.hc as i32)])?;
        if quant {
            self.quant(dv, out, n, d)?;
        }
        Ok(())
    }

    fn hc_post(&mut self, dv: usize, n: usize, y: u64, inj: u64) -> Result<(), String> {
        let (d, hc) = (self.cfg.n_embd, self.q4d().hc);
        let x = self.scratch[dv].x.ptr;
        self.devs[dv].launch("q4_hc_post", ((n * hc * d) as u32).div_ceil(256), 256, 0, &[Arg::P(x), Arg::P(y), Arg::P(inj), Arg::I(n as i32),
            Arg::I(d as i32), Arg::I(hc as i32)])
    }

    fn ple(&mut self, dv: usize, p: &PleW, n: usize, pos: usize, toks: &[u32], ring: u64) -> Result<(), String> {
        let (d, eps) = (self.cfg.n_embd, self.cfg.eps);
        let dm = self.q4d();
        let rw = dm.hc * d;
        let emb = self.ple_emb(toks, pos, n);
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q = s.q4.as_ref().unwrap();
        self.devs[dv].write_f32(&q.pemb, &emb)?;
        self.quant(dv, q.pemb.ptr, n, dm.ple_in)?;
        self.mv(dv, &p.key, q.pemb.ptr, n, q.pkey.ptr)?;
        self.mv(dv, &p.value, q.pemb.ptr, n, q.pval.ptr)?;
        let dev = &mut self.devs[dv];
        dev.launch("q4_ple_gate", (n * dm.hc) as u32, 256, 0, &[Arg::P(q.pkey.ptr), Arg::P(s.x.ptr), Arg::P(q.pval.ptr), Arg::P(p.norm_key.ptr),
            Arg::P(p.norm_query.ptr), Arg::P(q.pgated.ptr), Arg::I(d as i32), Arg::I(dm.hc as i32), Arg::F(eps)])?;
        dev.launch("q4_ple_norm_ring", (n * dm.hc) as u32, 256, 0, &[Arg::P(q.pgated.ptr), Arg::P(p.norm_conv.ptr), Arg::P(ring), Arg::I(pos as i32),
            Arg::I(dm.ring as i32), Arg::I(d as i32), Arg::I(dm.hc as i32), Arg::F(eps)])?;
        dev.launch("q4_ple_conv", ((n * rw) as u32).div_ceil(256), 256, 0, &[Arg::P(q.pgated.ptr), Arg::P(ring), Arg::P(p.conv.ptr), Arg::P(s.x.ptr),
            Arg::I(pos as i32), Arg::I(n as i32), Arg::I(dm.ring as i32), Arg::I(rw as i32), Arg::I(dm.ple_k as i32), Arg::I(dm.ple_dil as i32)])
    }

    /// QSA indexer of an attention layer: raw keys -> ring, completed blocks -> pooled keys; when some token of the
    /// chunk sees more than the top blocks, scores + top-k -> per-token cell lists (returns true: sparse attention)
    fn qsa(&mut self, dv: usize, w: &Qsa, n: usize, pos: usize, ring: u64, pooled: u64) -> Result<bool, String> {
        self.qsa_keys(dv, w, n, pos, ring, pooled)?;
        self.qsa_select(dv, w, n, pos, pooled)
    }

    /// raw indexer keys of n rows -> ring; blocks completed by them -> pooled keys
    fn qsa_keys(&mut self, dv: usize, w: &Qsa, n: usize, pos: usize, ring: u64, pooled: u64) -> Result<(), String> {
        let c = self.cfg_clone();
        let dm = self.q4d();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q = s.q4.as_ref().unwrap();
        let (id, kp) = (dm.id, dm.kp);
        self.mv(dv, &w.ik, s.h.ptr, n, q.ikr.ptr)?;
        let dev = &mut self.devs[dv];
        dev.launch("q4_ring_store", ((n * id) as u32).div_ceil(256), 256, 0, &[Arg::P(q.ikr.ptr), Arg::P(ring), Arg::I(pos as i32), Arg::I(n as i32),
            Arg::I(dm.ring as i32), Arg::I(id as i32)])?;
        let (b0, b1) = (pos / kp, (pos + n) / kp);
        if b1 > b0 {
            dev.launch("q4_idx_pool", (b1 - b0) as u32, 128, 0, &[Arg::P(ring), Arg::P(w.ik_norm.ptr), Arg::P(pooled), Arg::I(b0 as i32),
                Arg::I(dm.ring as i32), Arg::I(kp as i32), Arg::I(id as i32), Arg::I(c.n_rot as i32), Arg::F(c.rope_base), Arg::F(c.eps),
                Arg::I(self.rope_delta as i32), Arg::I(dm.pool_i8 as i32)])?;
        }
        Ok(())
    }

    /// when some token of the chunk sees more than the top blocks: scores + top-k -> per-token cell lists (true)
    fn qsa_select(&mut self, dv: usize, w: &Qsa, n: usize, pos: usize, pooled: u64) -> Result<bool, String> {
        let c = self.cfg_clone();
        let dm = self.q4d();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q = s.q4.as_ref().unwrap();
        let (id, ih, kp) = (dm.id, dm.ih, dm.kp);
        // dense while the last token sees at most the top blocks
        if (pos + n) / kp <= dm.ntop && std::env::var("NORMANDY_QSA_FORCE").is_err() {
            return Ok(false);
        }
        self.mv(dv, &w.iq, s.h.ptr, n, q.iq.ptr)?;
        let rp = (pos as i64 + self.rope_delta) as i32;
        let dev = &mut self.devs[dv];
        dev.launch("attn_prep_k", (n * ih) as u32, 128, 0, &[Arg::P(q.iq.ptr), Arg::P(w.iq_norm.ptr), Arg::I(ih as i32), Arg::I(id as i32), Arg::I(rp),
            Arg::I(c.n_rot as i32), Arg::F(c.rope_base), Arg::F(c.eps), Arg::P(0), Arg::I(c.rope_sections[0]), Arg::I(c.rope_sections[1]),
            Arg::I(c.rope_sections[2])])?;
        let nvmax = (pos + n) / kp;
        let mc = dm.max_cells();
        let scale = 1.0 / (id as f32).sqrt();
        for g0 in (0..n).step_by(SCORE_TG) {
            let nt = SCORE_TG.min(n - g0);
            // the score kernel takes up to 8 query tokens per launch
            for s0 in (0..nt).step_by(8) {
                let ns = 8.min(nt - s0);
                dev.launch("q4_idx_score", (nvmax as u32).div_ceil(256).max(1), 256, 0, &[Arg::P(q.iq.ptr + ((g0 + s0) * ih * id * 4) as u64),
                    Arg::P(pooled), Arg::P(q.scores.ptr + (s0 * q.sstride * 4) as u64), Arg::I(ns as i32), Arg::I((pos + g0 + s0) as i32),
                    Arg::I(kp as i32), Arg::I(nvmax as i32), Arg::I(q.sstride as i32), Arg::F(scale), Arg::I(dm.pool_i8 as i32)])?;
            }
            dev.launch("q4_idx_topk", nt as u32, 1024, 0, &[Arg::P(q.scores.ptr), Arg::I(q.sstride as i32), Arg::I((pos + g0) as i32), Arg::I(kp as i32),
                Arg::I(dm.ntop as i32), Arg::P(q.cells.ptr + (g0 * mc * 4) as u64), Arg::P(q.ncell.ptr + (g0 * 4) as u64), Arg::I(mc as i32)])?;
        }
        Ok(true)
    }

    fn kv_row(&self) -> usize {
        self.cfg.n_head_kv * super::kv_row_bytes(self.kv_q8, self.cfg.head_dim)
    }

    /// host segment `sg` of attention layer il exists (allocated on first use, its device pointers in the tables)
    fn ensure_seg(&mut self, il: usize, sg: usize, st: &mut GpuState) -> Result<(), String> {
        let row = self.kv_row();
        let dev = &self.devs[self.layers[il].dev];
        let q = st.q4.as_mut().unwrap();
        while q.kv_host[il].len() <= sg {
            let i = q.kv_host[il].len();
            let k = dev.alloc_host_mapped(seg() * row).map_err(|e| format!("KV cache in host memory: {e}"))?;
            let v = dev.alloc_host_mapped(seg() * row).map_err(|e| format!("KV cache in host memory: {e}"))?;
            dev.write_raw(q.segk[il].as_ref().unwrap().ptr + (i * 8) as u64, &k.dptr.to_le_bytes())?;
            dev.write_raw(q.segv[il].as_ref().unwrap().ptr + (i * 8) as u64, &v.dptr.to_le_bytes())?;
            q.kv_host[il].push((k, v));
        }
        Ok(())
    }

    /// K/V rows of n tokens (scratch k / v) -> cache rows pos.. (GPU rows, then host segments)
    fn kv_store_q4(&mut self, dv: usize, il: usize, n: usize, pos: usize, st: &mut GpuState) -> Result<(), String> {
        let (nkv, hd) = (self.cfg.n_head_kv, self.cfg.head_dim);
        let row = self.kv_row();
        let kvv = self.q4.as_ref().unwrap().kv_vram;
        let (kc, vc) = st.kv[il].as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
        let (sk, sv) = (self.scratch[dv].k.ptr, self.scratch[dv].v.ptr);
        let name = if self.kv_q8 { "kv_store_q8" } else { "kv_store_f16" };
        let mut p = pos;
        while p < pos + n {
            let (end, kd, vd) = if p < kvv {
                ((pos + n).min(kvv), kc + (p * row) as u64, vc + (p * row) as u64)
            } else {
                let h = p - kvv;
                let sg = h / seg();
                self.ensure_seg(il, sg, st)?;
                let (k, v) = &st.q4.as_ref().unwrap().kv_host[il][sg];
                ((pos + n).min(kvv + (sg + 1) * seg()), k.dptr + ((h % seg()) * row) as u64, v.dptr + ((h % seg()) * row) as u64)
            };
            let rows = (end - p) * nkv;
            let off = ((p - pos) * nkv * hd * 4) as u64;
            self.devs[dv].launch(name, (rows as u32).div_ceil(8), 256, 0, &[Arg::P(sk + off), Arg::P(sv + off), Arg::P(kd), Arg::P(vd), Arg::I(rows as i32)])?;
            p = end;
        }
        Ok(())
    }

    /// cache rows [0, pos) of attention layer il -> host vectors (checkpoints)
    pub(super) fn q4_kv_read(&self, st: &GpuState, il: usize, pos: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
        let row = self.kv_row();
        let kvv = self.q4.as_ref().unwrap().kv_vram;
        let dev = &self.devs[self.layers[il].dev];
        let (k, v) = st.kv[il].as_ref().unwrap();
        let nv = pos.min(kvv);
        let mut hk = vec![0u8; pos * row];
        let mut hv = vec![0u8; pos * row];
        dev.read_raw(k.ptr, &mut hk[..nv * row])?;
        dev.read_raw(v.ptr, &mut hv[..nv * row])?;
        dev.sync()?;
        let q = st.q4.as_ref().unwrap();
        let mut p = nv;
        while p < pos {
            let h = p - kvv;
            let (sg, o) = (h / seg(), h % seg());
            let end = pos.min(kvv + (sg + 1) * seg());
            let (ks, vs) = &q.kv_host[il][sg];
            hk[p * row..end * row].copy_from_slice(&ks.slice()[o * row..(o + end - p) * row]);
            hv[p * row..end * row].copy_from_slice(&vs.slice()[o * row..(o + end - p) * row]);
            p = end;
        }
        Ok((hk, hv))
    }

    pub(super) fn q4_kv_write(&mut self, st: &mut GpuState, il: usize, hk: &[u8], hv: &[u8]) -> Result<(), String> {
        let row = self.kv_row();
        let kvv = self.q4.as_ref().unwrap().kv_vram;
        let pos = hk.len() / row;
        let nv = pos.min(kvv);
        {
            let dev = &self.devs[self.layers[il].dev];
            let (k, v) = st.kv[il].as_ref().unwrap();
            dev.write_raw(k.ptr, &hk[..nv * row])?;
            dev.write_raw(v.ptr, &hv[..nv * row])?;
        }
        let mut p = nv;
        while p < pos {
            let h = p - kvv;
            let (sg, o) = (h / seg(), h % seg());
            self.ensure_seg(il, sg, st)?;
            let end = pos.min(kvv + (sg + 1) * seg());
            let (ks, vs) = &mut st.q4.as_mut().unwrap().kv_host[il][sg];
            ks.slice_mut()[o * row..(o + end - p) * row].copy_from_slice(&hk[p * row..end * row]);
            vs.slice_mut()[o * row..(o + end - p) * row].copy_from_slice(&hv[p * row..end * row]);
            p = end;
        }
        Ok(())
    }

    /// attention over each token's selected cells -> s.o (gated)
    fn attn_sparse(&mut self, dv: usize, n: usize, kc: u64, vc: u64, segt: (u64, u64)) -> Result<(), String> {
        let c = self.cfg_clone();
        let dm = self.q4d();
        let s: *const Scratch = &self.scratch[dv];
        let s = unsafe { &*s };
        let q = s.q4.as_ref().unwrap();
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let g = nh / nkv;
        let mc = dm.max_cells();
        let nsplit = mc.div_ceil(128).max(1);
        let chunk = mc.div_ceil(nsplit).div_ceil(16) * 16;
        let nsplit = mc.div_ceil(chunk);
        let name = format!("attn_sel_{}_g{g}", if self.kv_q8 { "q8" } else { "f16" });
        let kvv = self.q4.as_ref().unwrap().kv_vram;
        let rowb = self.kv_row();
        let smem = ((8 * g * 256 + 16 * g) * 4) as u32;
        let row = (nh * hd * 4) as u64;
        for t0 in (0..n).step_by(SEL_TG) {
            let nt = SEL_TG.min(n - t0);
            let dev = &mut self.devs[dv];
            let (cl, nc) = (q.cells.ptr + (t0 * mc * 4) as u64, q.ncell.ptr + (t0 * 4) as u64);
            // a group of prompt tokens with cells in host memory: fetch each host cell once (neighbouring tokens
            // pick mostly the same blocks), then the attention reads device memory only
            let (mut stk, mut stv) = (0u64, 0u64);
            if let (Some(u), true) = (&q.uni, nt >= 8) {
                dev.launch2("q4_union_mark", (8, nt as u32), 256, 0, &[Arg::P(cl), Arg::P(nc), Arg::I(mc as i32), Arg::I(kvv as i32), Arg::P(u.bits.ptr)])?;
                dev.launch("q4_union_list", 1, 1024, 0, &[Arg::P(u.bits.ptr), Arg::I(u.nwords as i32), Arg::P(u.list.ptr), Arg::P(u.count.ptr), Arg::I(u.cap as i32)])?;
                dev.launch("q4_union_gather", u.cap as u32, 64, 0, &[Arg::P(u.list.ptr), Arg::P(u.count.ptr), Arg::P(segt.0), Arg::P(segt.1),
                    Arg::I(seg() as i32), Arg::I(rowb as i32), Arg::P(u.stk.ptr), Arg::P(u.stv.ptr)])?;
                dev.launch2("q4_union_remap", (8, nt as u32), 256, 0, &[Arg::P(cl), Arg::P(nc), Arg::I(mc as i32), Arg::I(kvv as i32), Arg::P(u.list.ptr), Arg::P(u.count.ptr)])?;
                (stk, stv) = (u.stk.ptr, u.stv.ptr);
            }
            dev.launch3(&name, (nkv as u32, nsplit as u32, nt as u32), 256, smem, &[Arg::P(s.q.ptr + t0 as u64 * row), Arg::P(kc), Arg::P(vc),
                Arg::P(q.apart.ptr), Arg::P(q.aml.ptr), Arg::I(nh as i32), Arg::I(nkv as i32), Arg::I(chunk as i32), Arg::I(nsplit as i32),
                Arg::F(1.0 / (hd as f32).sqrt()), Arg::P(q.cells.ptr + (t0 * mc * 4) as u64), Arg::P(q.ncell.ptr + (t0 * 4) as u64), Arg::I(mc as i32),
                Arg::P(segt.0), Arg::P(segt.1), Arg::I(kvv as i32), Arg::I(seg() as i32), Arg::P(stk), Arg::P(stv)])?;
            dev.launch("attn_comb", (nt * nh) as u32, 256, 0, &[Arg::P(q.apart.ptr), Arg::P(q.aml.ptr), Arg::P(s.gate.ptr + t0 as u64 * row),
                Arg::P(s.o.ptr + t0 as u64 * row), Arg::I(nsplit as i32)])?;
        }
        Ok(())
    }

    fn dump_dev(&self, name: &str, dv: usize, ptr: u64, off: usize, len: usize) {
        if std::env::var("NORMANDY_DUMP").is_err() {
            return;
        }
        let mut v = vec![0u8; len * 4];
        if self.devs[dv].read_raw(ptr + (off * 4) as u64, &mut v).is_ok() {
            let f: Vec<f32> = v.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            super::super::deepseek41::dump(name, &f);
        }
    }

    fn layer_q4(&mut self, il: usize, n: usize, pos: usize, st: &mut GpuState, snap: bool) -> Result<(), String> {
        let l: *const Layer = &self.layers[il];
        let l = unsafe { &*l };
        let q = l.q4.as_ref().unwrap();
        let dv = l.dev;
        let d = self.cfg.n_embd;
        let rw = self.q4d().hc * d;
        let (sh, smix, sx) = (self.scratch[dv].h.ptr, self.scratch[dv].mix.ptr, self.scratch[dv].x.ptr);
        let (inj_a, inj_f) = { let q = self.scratch[dv].q4.as_ref().unwrap(); (q.inj_a.ptr, q.inj_f.ptr) };
        let last = (n - 1) * d;
        if let Some(p) = &q.ple {
            let q4s = st.q4.as_ref().unwrap();
            let ring = q4s.ple_ring.as_ref().unwrap().ptr;
            let toks: *const Vec<u32> = &q4s.toks;
            self.ple(dv, p, n, pos, unsafe { &*toks }, ring)?;
            self.dump_dev(&format!("ple_out-{il}"), dv, sx, (n - 1) * rw, rw);
        }
        self.hc_mix(dv, &q.hc_attn, n, sh, inj_a, true)?;
        self.dump_dev(&format!("hc_mixed-{il}"), dv, sh, last, d);
        match &l.mixer {
            Mixer::Delta { .. } => {
                let rec = (st.conv[il].as_ref().unwrap().ptr, st.ssm[il].as_ref().unwrap().ptr);
                let snaps = if snap {
                    (st.conv_snap[il].as_ref().map(|b| b.ptr).unwrap_or(0), st.ssm_snap[il].as_ref().map(|b| b.ptr).unwrap_or(0))
                } else {
                    (0, 0)
                };
                let sn = if snaps.0 != 0 { (n.saturating_sub(1)).min(self.max_draft) as i32 } else { 0 };
                self.delta_block(dv, &l.mixer, n, rec, snaps, sn, true)?;
                self.dump_dev(&format!("linear_attn_out-{il}"), dv, smix, last, d);
            }
            Mixer::Attn { .. } => {
                let (kc, vc) = st.kv[il].as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
                self.attn_qkv_x(dv, &l.mixer, n, pos, kc, vc, false)?;
                self.kv_store_q4(dv, il, n, pos, st)?;
                let sparse = match &q.qsa {
                    Some(w) => {
                        let q4s = st.q4.as_ref().unwrap();
                        let (ring, pooled) = (q4s.idx_ring[il].as_ref().unwrap().ptr, q4s.pooled[il].as_ref().unwrap().ptr);
                        self.qsa(dv, w, n, pos, ring, pooled)?
                    }
                    None => false,
                };
                if sparse {
                    let q4s = st.q4.as_ref().unwrap();
                    let seg = (q4s.segk[il].as_ref().unwrap().ptr, q4s.segv[il].as_ref().unwrap().ptr);
                    self.attn_sparse(dv, n, kc, vc, seg)?;
                } else {
                    self.attn_dense(dv, n, pos, kc, vc)?;
                }
                let so = self.scratch[dv].o.ptr;
                self.dump_dev(&format!("attn_gated-{il}"), dv, so, (n - 1) * self.cfg.n_head * self.cfg.head_dim, self.cfg.n_head * self.cfg.head_dim);
                self.attn_out(dv, &l.mixer, n)?;
            }
        }
        self.hc_post(dv, n, smix, inj_a)?;
        self.dump_dev(&format!("hc_combine-{il}"), dv, sx, (n - 1) * rw, rw);
        self.hc_mix(dv, &q.hc_ffn, n, sh, inj_f, true)?;
        self.dump_dev(&format!("hc_mixed-{il}"), dv, sh, last, d);
        self.moe_ffn_x(l, n, false)?;
        self.dump_dev(&format!("ffn_out-{il}"), dv, smix, last, d);
        self.hc_post(dv, n, smix, inj_f)?;
        self.dump_dev(&format!("l_last-{il}"), dv, sx, (n - 1) * rw, rw);
        Ok(())
    }

    /// forward of n input rows (embeddings) at st.pos; tokens of the rows in self.cur_toks (PLE)
    pub(super) fn forward_rows_q4(&mut self, st: &mut GpuState, x: Vec<f32>, pos3: Option<&[i32]>, n_logits: usize, snap: bool) -> Result<Vec<f32>, String> {
        let c = self.cfg_clone();
        let dm = self.q4d();
        let d = c.n_embd;
        let rw = dm.hc * d;
        let n = x.len() / d;
        super::super::deepseek41::dump_pos(st.pos + n - 1);
        self.rope_delta = st.rope_delta;
        self.use_pos3 = pos3.is_some();
        if let Some(p3) = pos3 {
            let pf: Vec<f32> = p3.iter().map(|&v| f32::from_bits(v as u32)).collect();
            for dv in 0..self.devs.len() {
                let b: *const Buf = &self.scratch[dv].pos3;
                self.devs[dv].write_f32(unsafe { &*b }, &pf)?;
            }
        }
        let image = self.q4.as_ref().unwrap().cfg.ple_image;
        let mut toks = std::mem::take(&mut self.cur_toks);
        toks.resize(n, image);
        {
            let q4s = st.q4.as_mut().unwrap();
            q4s.toks.truncate(st.pos);
            q4s.toks.resize(st.pos, 0);
            q4s.toks.extend_from_slice(&toks);
        }
        let mut cur = self.layers[0].dev;
        {
            let (mx, xx) = (self.scratch[cur].mix.ptr, self.scratch[cur].x.ptr);
            let b: *const Buf = &self.scratch[cur].mix;
            self.devs[cur].write_f32(unsafe { &*b }, &x)?;
            self.devs[cur].launch("q4_hc_init", ((n * rw) as u32).div_ceil(256), 256, 0, &[Arg::P(mx), Arg::P(xx), Arg::I(n as i32), Arg::I(d as i32),
                Arg::I(dm.hc as i32)])?;
        }
        let mut res = vec![0f32; n * rw];
        for il in 0..c.n_layer {
            let ld = self.layers[il].dev;
            if ld != cur {
                self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut res)?;
                let b: *const Buf = &self.scratch[ld].x;
                self.devs[ld].write_f32(unsafe { &*b }, &res)?;
                cur = ld;
            }
            let tl = crate::prof::enabled().then(std::time::Instant::now);
            self.layer_q4(il, n, st.pos, st, snap)?;
            if let Some(t) = tl {
                self.devs[ld].sync()?;
                let l = &self.layers[il];
                let cpu_exp = matches!(&l.ffn, super::Ffn::Moe { cpu: Some(_), .. });
                let kind = match (&l.mixer, cpu_exp, n > 8) {
                    (Mixer::Delta { .. }, false, false) => "decode: delta layer, experts on GPU",
                    (Mixer::Delta { .. }, true, false) => "decode: delta layer, experts on CPU",
                    (Mixer::Attn { .. }, false, false) => "decode: attn layer, experts on GPU",
                    (Mixer::Attn { .. }, true, false) => "decode: attn layer, experts on CPU",
                    (_, false, true) => "prefill: layer, experts on GPU",
                    (_, true, true) => "prefill: layer, experts on CPU",
                };
                crate::prof::add(kind, t.elapsed().as_nanos() as u64);
            }
        }
        self.use_pos3 = false;
        if cur != 0 {
            self.devs[cur].read_f32(&self.scratch[cur].x, 0, &mut res)?;
            let b: *const Buf = &self.scratch[0].x;
            self.devs[0].write_f32(unsafe { &*b }, &res)?;
        }
        if let Some(m) = self.q4.as_ref().unwrap().mtp.as_ref() {
            let (dst, src) = (m.res_last.ptr, self.scratch[0].x.ptr);
            self.devs[0].copy(dst, src, n * rw * 4)?;
        }
        // the final mixer is the output norm: all rows -> hn
        let head: *const HcW = &self.q4.as_ref().unwrap().head;
        let hn = self.hn.ptr;
        let inj = self.scratch[0].q4.as_ref().unwrap().inj_a.ptr;
        self.hc_mix(0, unsafe { &*head }, n, hn, inj, false)?;
        self.dump_dev("result_norm", 0, hn, (n - 1) * d, d);
        let th = crate::prof::enabled().then(std::time::Instant::now);
        let mut logits = vec![];
        if n_logits > 0 {
            let row0 = hn + ((n - n_logits) * d * 4) as u64;
            self.quant(0, row0, n_logits, d)?;
            let (outw, lg) = (&self.output as *const DW, self.logits.ptr);
            self.mv(0, unsafe { &*outw }, row0, n_logits, lg)?;
            logits = vec![0f32; n_logits * c.n_vocab];
            self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
        }
        if let Some(t) = th {
            crate::prof::add(if n > 8 { "prefill: head" } else { "decode: head + logits" }, t.elapsed().as_nanos() as u64);
        }
        if self.q4_has_mtp() && self.spec && st.h_last.is_some() {
            self.mtp_catch_up_q4(st, &x, n)?;
        }
        st.pos += n;
        Ok(logits)
    }

    // ------------------------------------------------------------------ MTP (speculative decoding)

    pub(super) fn q4_has_mtp(&self) -> bool {
        self.q4.as_ref().map_or(false, |q| q.mtp.is_some())
    }

    /// MTP residual rows on device 0 (scratch x) for k inputs: embeddings `e` (k x d, host) and h rows at `hrows`
    fn mtp_input_q4(&mut self, e: &[f32], hrows: u64) -> Result<(), String> {
        let (d, eps) = (self.cfg.n_embd, self.cfg.eps);
        let hc = self.q4d().hc;
        let k = e.len() / d;
        let m: *const Mtp4 = self.q4.as_ref().unwrap().mtp.as_ref().unwrap();
        let m = unsafe { &*m };
        let me: *const Buf = &self.me;
        self.devs[0].write_f32(unsafe { &*me }, e)?;
        let (xn, x) = (self.scratch[0].q4.as_ref().unwrap().xn.ptr, self.scratch[0].x.ptr);
        self.devs[0].launch("q4_mtp_in", (k * hc) as u32, 256, 0, &[Arg::P(self.me.ptr), Arg::P(hrows), Arg::P(m.enorm.ptr), Arg::P(m.hnorm.ptr),
            Arg::P(xn), Arg::I(d as i32), Arg::I(hc as i32), Arg::F(eps)])?;
        self.quant(0, xn, k * hc, 2 * d)?;
        self.mv(0, &m.eh, xn, k * hc, x)
    }

    /// after a trunk forward of n rows (embeddings e): the MTP layer's cache (KV + indexer keys) for every row whose
    /// next token is known; the last residual row stays pending (st.h_last)
    fn mtp_catch_up_q4(&mut self, st: &mut GpuState, e: &[f32], n: usize) -> Result<(), String> {
        let d = self.cfg.n_embd;
        let rw = self.q4d().hc * d;
        let rowb = (rw * 4) as u64;
        let (il, res, mh) = { let m = self.q4.as_ref().unwrap().mtp.as_ref().unwrap(); (m.il, m.res_last.ptr, m.mh.ptr) };
        let hl = st.h_last.as_ref().unwrap().ptr;
        let (mut r0, e0) = (0u64, if st.h_pending { 0 } else { 1 });
        if st.h_pending {
            self.devs[0].copy(mh, hl, rw * 4)?;
            r0 = 1;
        }
        if n > 1 {
            self.devs[0].copy(mh + r0 * rowb, res, (n - 1) * rw * 4)?;
        }
        self.devs[0].copy(hl, res + (n as u64 - 1) * rowb, rw * 4)?;
        st.h_pending = true;
        let np = n - e0;
        let sub = (self.chunk / 2).max(1);
        let l: *const Layer = &self.layers[il];
        let l = unsafe { &*l };
        let q = l.q4.as_ref().unwrap();
        for c0 in (0..np).step_by(sub) {
            let k = (np - c0).min(sub);
            self.mtp_input_q4(&e[(e0 + c0) * d..(e0 + c0 + k) * d], mh + c0 as u64 * rowb)?;
            let (sh, inj) = (self.scratch[0].h.ptr, self.scratch[0].q4.as_ref().unwrap().inj_a.ptr);
            self.hc_mix(0, &q.hc_attn, k, sh, inj, true)?;
            let pos = st.mtp_pos;
            let (kc, vc) = st.kv[il].as_ref().map(|(a, b)| (a.ptr, b.ptr)).unwrap();
            self.attn_qkv_x(0, &l.mixer, k, pos, kc, vc, false)?;
            self.kv_store_q4(0, il, k, pos, st)?;
            if let Some(w) = &q.qsa {
                let q4s = st.q4.as_ref().unwrap();
                let (ring, pooled) = (q4s.idx_ring[il].as_ref().unwrap().ptr, q4s.pooled[il].as_ref().unwrap().ptr);
                self.qsa_keys(0, w, k, pos, ring, pooled)?;
            }
            st.mtp_pos += k;
        }
        Ok(())
    }

    /// up to k drafts after `next`: the MTP layer on (pending h, next), then on its own residual and the previous
    /// draft; stops when a draft's probability falls below pmin. Only the first MTP cache entry (made from the true
    /// residual) is kept, the catch-up of the verify pass rewrites the others.
    pub(super) fn mtp_draft_chain_q4(&mut self, st: &mut GpuState, next: u32, k: usize, pmin: f32) -> Result<Vec<u32>, String> {
        let d = self.cfg.n_embd;
        let rw = self.q4d().hc * d;
        let m0 = st.mtp_pos;
        let k = k.min(self.max_draft);
        let (il, mres) = { let m = self.q4.as_ref().unwrap().mtp.as_ref().unwrap(); (m.il, m.mres.ptr) };
        let hl = st.h_last.as_ref().unwrap().ptr;
        let mut drafts = vec![];
        let mut tok = next;
        let mut e = vec![0f32; d];
        for i in 0..k {
            self.embd.row(tok as usize, &mut e);
            self.mtp_input_q4(&e, if i == 0 { hl } else { mres })?;
            let pos = st.mtp_pos;
            self.layer_q4(il, 1, pos, st, false)?;
            st.mtp_pos += 1;
            let x0 = self.scratch[0].x.ptr;
            if i + 1 < k {
                self.devs[0].copy(mres, x0, rw * 4)?;
            }
            let head: *const HcW = &self.q4.as_ref().unwrap().mtp.as_ref().unwrap().head;
            let (h0, inj) = (self.scratch[0].h.ptr, self.scratch[0].q4.as_ref().unwrap().inj_a.ptr);
            self.hc_mix(0, unsafe { &*head }, 1, h0, inj, true)?;
            let (best, p) = self.top1_head(h0)?;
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

    /// argmax token and its probability of the LM head on one normalized row (already quantized in scratch q8)
    fn top1_head(&mut self, h0: u64) -> Result<(u32, f32), String> {
        match self.draft_vocab {
            Some((k, st)) => {
                let o = WV { ptr: self.output.buf.ptr, ty: self.output.ty, rows: k, cols: self.output.cols };
                let rb = (o.cols / o.ty.block_elems() * crate::cuda::padded_block_bytes(o.ty)) as u64;
                let lg = self.logits.ptr;
                self.mv_v(0, o, h0, 1, lg)?;
                let tail = self.cfg.n_vocab - st;
                self.mv_v(0, WV { ptr: o.ptr + st as u64 * rb, rows: tail, ..o }, h0, 1, lg + (k * 4) as u64)?;
                let mut logits = vec![0f32; k + tail];
                self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
                let (b, p) = super::top1_prob(&logits);
                Ok((if (b as usize) < k { b } else { (st + b as usize - k) as u32 }, p))
            }
            None => {
                let (outw, lg) = (&self.output as *const DW, self.logits.ptr);
                self.mv(0, unsafe { &*outw }, h0, 1, lg)?;
                let mut logits = vec![0f32; self.cfg.n_vocab];
                self.devs[0].read_f32(&self.logits, 0, &mut logits)?;
                Ok(super::top1_prob(&logits))
            }
        }
    }

    /// rollback of the MTP state after a verify pass of n tokens of which `keep` were right
    pub(super) fn mtp_rollback_q4(&mut self, st: &mut GpuState, keep: usize, n: usize) -> Result<(), String> {
        let rw = self.q4d().hc * self.cfg.n_embd;
        st.mtp_pos -= n - keep;
        let res = self.q4.as_ref().unwrap().mtp.as_ref().unwrap().res_last.ptr;
        self.devs[0].copy(st.h_last.as_ref().unwrap().ptr, res + ((keep - 1) * rw * 4) as u64, rw * 4)?;
        st.h_pending = true;
        Ok(())
    }

    // ------------------------------------------------------------------ checkpoints of the rings

    /// copy ring rows of positions [p0, p1) to / from a contiguous buffer
    fn ring_copy(dev: &Device, ring: u64, other: u64, row: usize, r: usize, p0: usize, p1: usize, to_other: bool) -> Result<(), String> {
        for (j, p) in (p0..p1).enumerate() {
            let a = ring + ((p % r) * row) as u64;
            let b = other + (j * row) as u64;
            if to_other { dev.copy(b, a, row)? } else { dev.copy(a, b, row)? }
        }
        Ok(())
    }

    pub(super) fn q4_save(&mut self, st: &GpuState, slot: usize) -> Result<(), String> {
        let Some(q4s) = st.q4.as_ref() else { return Ok(()) };
        let dm = self.q4d();
        let rw = dm.hc * self.cfg.n_embd;
        for (il, l) in self.layers.iter().enumerate() {
            let dev = &self.devs[l.dev];
            let pos = if il < self.cfg.n_layer { st.pos } else { st.mtp_pos };
            if let (Some(ring), Some(ps)) = (&q4s.idx_ring[il], &q4s.idx_ps[il]) {
                let k = dm.kp.max(2);
                let p0 = pos.saturating_sub(k);
                Self::ring_copy(dev, ring.ptr, ps.ptr + (slot * k * dm.id * 4) as u64, dm.id * 4, dm.ring, p0, pos, true)?;
            }
            if l.q4.as_ref().unwrap().ple.is_some() {
                let (ring, ps) = (q4s.ple_ring.as_ref().unwrap(), q4s.ple_ps.as_ref().unwrap());
                let h = dm.ple_hist();
                let p0 = st.pos.saturating_sub(h);
                Self::ring_copy(dev, ring.ptr, ps.ptr + (slot * h * rw * 4) as u64, rw * 4, dm.ring, p0, st.pos, true)?;
            }
        }
        Ok(())
    }

    pub(super) fn q4_restore(&mut self, st: &GpuState, slot: usize, pos: usize, mpos: usize) -> Result<(), String> {
        let Some(q4s) = st.q4.as_ref() else { return Ok(()) };
        let dm = self.q4d();
        let rw = dm.hc * self.cfg.n_embd;
        for (il, l) in self.layers.iter().enumerate() {
            let dev = &self.devs[l.dev];
            let lpos = if il < self.cfg.n_layer { pos } else { mpos };
            if let (Some(ring), Some(ps)) = (&q4s.idx_ring[il], &q4s.idx_ps[il]) {
                let k = dm.kp.max(2);
                Self::ring_copy(dev, ring.ptr, ps.ptr + (slot * k * dm.id * 4) as u64, dm.id * 4, dm.ring, lpos.saturating_sub(k), lpos, false)?;
            }
            if l.q4.as_ref().unwrap().ple.is_some() {
                let (ring, ps) = (q4s.ple_ring.as_ref().unwrap(), q4s.ple_ps.as_ref().unwrap());
                let h = dm.ple_hist();
                Self::ring_copy(dev, ring.ptr, ps.ptr + (slot * h * rw * 4) as u64, rw * 4, dm.ring, pos.saturating_sub(h), pos, false)?;
            }
        }
        Ok(())
    }

    pub(super) fn q4_to_host(&self, st: &GpuState, slot: usize, pos: usize, mpos: usize) -> Result<Option<Q4Host>, String> {
        let Some(q4s) = st.q4.as_ref() else { return Ok(None) };
        let dm = self.q4d();
        let rw = dm.hc * self.cfg.n_embd;
        let rd = |d: &Device, ptr: u64, n: usize| -> Result<Vec<u8>, String> {
            let mut v = vec![0u8; n];
            d.read_raw(ptr, &mut v)?;
            Ok(v)
        };
        let mut h = Q4Host { toks: q4s.toks[..pos.min(q4s.toks.len())].to_vec(), ple: None, idx: vec![] };
        for (il, l) in self.layers.iter().enumerate() {
            let dev = &self.devs[l.dev];
            let lpos = if il < self.cfg.n_layer { pos } else { mpos };
            h.idx.push(match (&q4s.idx_ps[il], &q4s.pooled[il]) {
                (Some(ps), Some(pooled)) => {
                    let k = dm.kp.max(2);
                    Some((rd(dev, ps.ptr + (slot * k * dm.id * 4) as u64, k * dm.id * 4)?, rd(dev, pooled.ptr, lpos / dm.kp * dm.prow)?))
                }
                _ => None,
            });
            if l.q4.as_ref().unwrap().ple.is_some() {
                let hh = dm.ple_hist();
                h.ple = Some(rd(dev, q4s.ple_ps.as_ref().unwrap().ptr + (slot * hh * rw * 4) as u64, hh * rw * 4)?);
            }
        }
        Ok(Some(h))
    }

    pub(super) fn q4_from_host(&mut self, st: &mut GpuState, h: &Q4Host, pos: usize, mpos: usize) -> Result<(), String> {
        let Some(q4s) = st.q4.as_mut() else { return Ok(()) };
        let dm = self.q4d();
        let rw = dm.hc * self.cfg.n_embd;
        q4s.toks = h.toks.clone();
        for (il, l) in self.layers.iter().enumerate() {
            let dev = &self.devs[l.dev];
            let lpos = if il < self.cfg.n_layer { pos } else { mpos };
            if let (Some(ring), Some(pooled), Some((raw, pk))) = (&q4s.idx_ring[il], &q4s.pooled[il], &h.idx[il]) {
                let k = dm.kp.max(2);
                let row = dm.id * 4;
                let p0 = lpos.saturating_sub(k);
                for (j, p) in (p0..lpos).enumerate() {
                    dev.write_raw(ring.ptr + ((p % dm.ring) * row) as u64, &raw[j * row..(j + 1) * row])?;
                }
                if !pk.is_empty() {
                    dev.write_raw(pooled.ptr, pk)?;
                }
            }
            if let (true, Some(ple)) = (l.q4.as_ref().unwrap().ple.is_some(), &h.ple) {
                let ring = q4s.ple_ring.as_ref().unwrap();
                let hh = dm.ple_hist();
                let row = rw * 4;
                let p0 = pos.saturating_sub(hh);
                for (j, p) in (p0..pos).enumerate() {
                    dev.write_raw(ring.ptr + ((p % dm.ring) * row) as u64, &ple[j * row..(j + 1) * row])?;
                }
            }
        }
        Ok(())
    }
}

/// kernel names with large shared memory (opted in at load)
pub(super) fn big_smem() -> Vec<String> {
    let mut v = vec![];
    for q in ["q8", "f16"] {
        for g in [2, 4, 8] {
            v.push(format!("attn_sel_{q}_g{g}"));
        }
    }
    v
}
