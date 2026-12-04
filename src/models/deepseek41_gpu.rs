//! DeepSeek-V4.1 on the GPU: dense weights, hyper-connections, attention (window + compressed rows), compressor,
//! indexer and the shared expert run on one GPU; the routed experts are computed on the CPU from the tiered expert
//! store (RAM LRU + every disk copy), Engram (2 layers) on the CPU. The compressed KV cache and the index keys are
//! kept in f16 for the whole context (1M tokens: ~3.2 GB).
//!
//! Same math as `deepseek41.rs` (the CPU reference, validated against llama.cpp); `normandy ds41 --gpu` compares.

use super::deepseek41::{dump, dump_pos, Model, State};
use crate::cuda::{Arg, Buf, Device};
use crate::gguf::Gguf;
use crate::linalg::Weight;
use crate::quant::GType;

const Q8B: usize = 40; // bytes of one Q8 block (32 values)

struct DW {
    buf: Buf,
    ty: GType,
    rows: usize,
    cols: usize,
    rb: usize, // device row bytes
}

impl DW {
    fn view(&self, row0: usize, rows: usize, cols: usize) -> (u64, GType, usize, usize) {
        (self.buf.ptr + (row0 * self.rb) as u64, self.ty, rows, cols)
    }
}

struct GL {
    attn_norm: Buf,
    ffn_norm: Buf,
    sinks: Buf,
    wq_a: DW,
    q_norm: Buf,
    wq_b: DW,
    wkv: DW,
    kv_norm: Buf,
    wo_a: DW,
    wo_b: DW,
    hc_attn: (DW, Buf, Buf),
    hc_ffn: (DW, Buf, Buf),
    comp: Option<(DW, Option<DW>, Buf)>,
    idx_k: Option<(DW, Buf)>,
    idx_q: Option<(DW, DW)>,
    router: DW,
    sh: (DW, DW, DW),
    lora_wo_b: Option<DLora>,
    lora_sh_down: Option<DLora>,
}

struct DLora {
    a: Buf,
    b: Buf,
    rank: usize,
    n_in: usize,
    n_out: usize,
    scale: f32,
}

fn upload_lora(dev: &Device, l: &Option<super::deepseek41::Lora>) -> Result<Option<DLora>, String> {
    Ok(match l {
        Some(l) => Some(DLora { a: dev.upload_f32(&l.a)?, b: dev.upload_f32(&l.b)?, rank: l.rank, n_in: l.n_in, n_out: l.n_out, scale: l.scale }),
        None => None,
    })
}

struct Scratch {
    h: Buf,
    h2: Buf,
    x: Buf,
    xq: Buf,  // Q8 of the sublayer input (shared by several weights)
    q8: Buf,  // Q8 of everything else
    qr: Buf,
    q: Buf,
    kv: Buf,
    o: Buf,
    oa: Buf,
    a: Buf,
    mix: Buf,
    mixa: Buf,
    mixf: Buf,
    z: Buf,
    ik: Buf,
    iq: Buf,
    iw: Buf,
    scores: Buf,
    rows: Buf,
    g: Buf,
    u: Buf,
    act: Buf,
    y: Buf,
    tmp: Buf,
    router: Buf,
    logits: Buf,
}

pub struct GpuModel {
    pub cpu: Model,
    pub dev: Device,
    layers: Vec<GL>,
    head: DW,
    out_norm: Buf,
    fr_base: Buf,
    fr_comp: Buf,
    s: Scratch,
    pub max_ctx: usize,
    /// time spent on the CPU experts / engram (diagnostics)
    pub t_experts: std::time::Duration,
    /// NORMANDY_TIMING=1: per-stage wall times (syncs the GPU after each stage)
    pub timing: Option<std::collections::BTreeMap<&'static str, std::time::Duration>>,
}

pub struct GpuState {
    pub pos: usize,
    cpu: State,
    window: Vec<Buf>,
    comp_kv: Vec<Option<Buf>>,
    comp_ik: Vec<Option<Buf>>,
    n_comp: Vec<usize>,
    cstate: Vec<Option<(Buf, Buf)>>,
    sel: Vec<Option<Buf>>,   // selected compressed rows of an index source (device, i32)
    n_sel: Vec<usize>,
    cand: Option<Vec<bool>>,
}

fn upload_w(dev: &Device, w: &Weight) -> Result<DW, String> {
    let (data, rb) = match w.ty {
        GType::BF16 | GType::F32 | GType::F16 => (std::borrow::Cow::Borrowed(w.data), w.row_bytes()),
        t => (crate::cuda::repack(t, w.data), w.cols / 256 * crate::cuda::padded_block_bytes(t)),
    };
    Ok(DW { buf: dev.upload(&data)?, ty: w.ty, rows: w.rows, cols: w.cols, rb })
}

fn kname(t: GType) -> Result<&'static str, String> {
    use GType::*;
    Ok(match t {
        Q2_K => "mmvr1_q2_k", Q3_K => "mmvr1_q3_k", Q4_K => "mmvr1_q4_k", Q5_K => "mmvr1_q5_k", Q6_K => "mmvr1_q6_k",
        IQ2_XXS => "mmvr1_iq2_xxs", IQ2_XS => "mmvr1_iq2_xs", IQ2_S => "mmvr1_iq2_s", IQ3_XXS => "mmvr1_iq3_xxs", IQ3_S => "mmvr1_iq3_s",
        IQ4_XS => "mmvr1_iq4_xs", IQ1_S => "mmvr1_iq1_s", IQ1_M => "mmvr1_iq1_m", BF16 => "mv_bf16", F32 => "mv_f32",
        t => return Err(format!("no GPU kernel for {}", t.name())),
    })
}

fn grid(n: usize, b: usize) -> u32 {
    n.div_ceil(b).max(1) as u32
}

impl GpuModel {
    pub fn load(g: &'static Gguf, max_ctx: usize) -> Result<GpuModel, String> {
        let cpu = Model::load(g)?;
        let dev_idx: i32 = std::env::var("NORMANDY_DEVICES").ok().and_then(|v| v.split(',').next().and_then(|x| x.trim().parse().ok())).unwrap_or(0);
        let mut dev = Device::open(dev_idx)?;
        let c = &cpu.cfg;
        let v = |x: &[f32]| dev.upload_f32(x);
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &cpu.layers {
            layers.push(GL {
                attn_norm: v(&l.attn_norm)?, ffn_norm: v(&l.ffn_norm)?, sinks: v(&l.sinks)?,
                wq_a: upload_w(&dev, &l.wq_a)?, q_norm: v(&l.q_norm)?, wq_b: upload_w(&dev, &l.wq_b)?,
                wkv: upload_w(&dev, &l.wkv)?, kv_norm: v(&l.kv_norm)?, wo_a: upload_w(&dev, &l.wo_a)?, wo_b: upload_w(&dev, &l.wo_b)?,
                hc_attn: (upload_w(&dev, &l.hc_attn.0)?, v(&l.hc_attn.1)?, v(&l.hc_attn.2)?),
                hc_ffn: (upload_w(&dev, &l.hc_ffn.0)?, v(&l.hc_ffn.1)?, v(&l.hc_ffn.2)?),
                comp: match &l.comp {
                    Some((kv, gate, norm)) => Some((upload_w(&dev, kv)?, match gate { Some(gw) => Some(upload_w(&dev, gw)?), None => None }, v(norm)?)),
                    None => None,
                },
                idx_k: match &l.idx_k { Some((w, n)) => Some((upload_w(&dev, w)?, v(n)?)), None => None },
                idx_q: match &l.idx_q { Some((a, b)) => Some((upload_w(&dev, a)?, upload_w(&dev, b)?)), None => None },
                router: upload_w(&dev, &l.router)?,
                sh: (upload_w(&dev, &l.sh.0)?, upload_w(&dev, &l.sh.1)?, upload_w(&dev, &l.sh.2)?),
                lora_wo_b: upload_lora(&dev, &l.lora_wo_b)?,
                lora_sh_down: upload_lora(&dev, &l.lora_sh_down)?,
            });
        }
        let head = upload_w(&dev, &cpu.head)?;
        let out_norm = dev.upload_f32(&cpu.out_norm)?;
        let fr = |f: &[f64]| f.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let fr_base = dev.upload_f32(&fr(&cpu.fr_base))?;
        let fr_comp = dev.upload_f32(&fr(&cpu.fr_comp))?;
        let (d, hc, hd) = (c.n_embd, c.hc, c.head_dim);
        let big = (c.n_head * hd).max(hc * d);
        let f = |n: usize| dev.alloc(n * 4);
        let s = Scratch {
            h: f(hc * d)?, h2: f(hc * d)?, x: f(d)?, xq: dev.alloc(big / 32 * Q8B)?, q8: dev.alloc(big / 32 * Q8B)?,
            qr: f(c.q_lora)?, q: f(c.n_head * hd)?, kv: f(hd)?, o: f(c.n_head * hd)?, oa: f(c.o_groups * c.o_lora)?, a: f(d)?,
            mix: f(64)?, mixa: f(64)?, mixf: f(64)?, z: f(hd)?, ik: f(c.idx_dim)?, iq: f(c.idx_heads * c.idx_dim)?,
            iw: f(c.idx_heads)?, scores: f(max_ctx + 1)?, rows: f(max_ctx + 1)?, g: f(c.n_ff)?, u: f(c.n_ff)?,
            act: f(c.n_ff)?, y: f(d)?, tmp: f(d)?, router: f(c.n_expert)?, logits: f(c.n_vocab)?,
        };
        let (free, total) = dev.mem_info();
        eprintln!("[ds41 gpu] {} ({:.1} of {:.1} GB free after the dense weights)", dev.name, free as f64 / 1e9, total as f64 / 1e9);
        let timing = std::env::var("NORMANDY_TIMING").is_ok().then(Default::default);
        Ok(GpuModel { cpu, dev, layers, head, out_norm, fr_base, fr_comp, s, max_ctx, t_experts: Default::default(), timing })
    }

    pub fn new_state(&self) -> Result<GpuState, String> {
        let c = &self.cpu.cfg;
        let (hd, n) = (c.head_dim, c.n_layer);
        let mut st = GpuState {
            pos: 0, cpu: self.cpu.new_state(),
            window: Vec::new(), comp_kv: Vec::new(), comp_ik: Vec::new(), n_comp: vec![0; n], cstate: Vec::new(),
            sel: Vec::new(), n_sel: vec![0; n], cand: None,
        };
        for il in 0..n {
            st.window.push(self.dev.alloc(c.window * hd * 4)?);
            let src = c.kv_src[il] == il as i32;
            let r = c.ratios[il].max(1);
            let cap = self.max_ctx / r + 1;
            st.comp_kv.push(if src { Some(self.dev.alloc(cap * hd * 2)?) } else { None });
            st.comp_ik.push(if src { Some(self.dev.alloc(cap * c.idx_dim * 2)?) } else { None });
            st.cstate.push(if src && r > 1 { Some((self.dev.alloc(r * hd * 4)?, self.dev.alloc(r * hd * 4)?)) } else { None });
            st.sel.push(if c.idx_src[il] == il as i32 { Some(self.dev.alloc(c.topk * 4)?) } else { None });
        }
        let (free, _) = self.dev.mem_info();
        eprintln!("[ds41 gpu] state for {} tokens allocated, {:.1} GB VRAM left", self.max_ctx, free as f64 / 1e9);
        Ok(st)
    }

    fn mark(&mut self, name: &'static str, t: &mut std::time::Instant) {
        if self.timing.is_some() {
            let _ = self.dev.sync();
            let e = t.elapsed();
            *self.timing.as_mut().unwrap().entry(name).or_default() += e;
            *t = std::time::Instant::now();
        }
    }

    fn lora(&mut self, il: usize, which: u8, x: u64, y: u64) -> Result<(), String> {
        let l = &self.layers[il];
        let Some(lo) = (if which == 0 { &l.lora_wo_b } else { &l.lora_sh_down }) else { return Ok(()) };
        let args = [Arg::P(x), Arg::P(lo.a.ptr), Arg::P(lo.b.ptr), Arg::P(y), Arg::I(lo.n_in as i32), Arg::I(lo.n_out as i32),
                    Arg::I(lo.rank as i32), Arg::F(lo.scale)];
        self.dev.launch("ds_lora", 1, 256, 0, &args)
    }

    // ------------------------------------------------------------------ primitives
    fn quant(&mut self, x: u64, cols: usize, q: u64) -> Result<(), String> {
        let nb = cols / 32;
        self.dev.launch("quantize_q8", grid(nb, 8), 256, 0, &[Arg::P(x), Arg::P(q), Arg::I(nb as i32)])
    }

    /// y = W x (one vector); quantized weights read the Q8 activations at q, float weights the f32 vector at x
    fn mvw(&mut self, w: (u64, GType, usize, usize), x: u64, q: u64, y: u64) -> Result<(), String> {
        let (ptr, ty, rows, cols) = w;
        let name = kname(ty)?;
        match ty {
            GType::BF16 | GType::F32 => self.dev.launch(name, grid(rows, 4), 128, 0,
                &[Arg::P(ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::P(x), Arg::P(y), Arg::I(1)]),
            _ => self.dev.launch2(name, (grid(rows, 16), 1), 256, 0,
                &[Arg::P(ptr), Arg::I(rows as i32), Arg::I((cols / 256) as i32), Arg::P(q), Arg::P(y), Arg::I(1)]),
        }
    }

    fn mv(&mut self, w: &DW, x: u64, q: u64, y: u64) -> Result<(), String> {
        let v = (w.buf.ptr, w.ty, w.rows, w.cols);
        self.mvw(v, x, q, y)
    }

    fn rms(&mut self, x: u64, w: Option<u64>, y: u64, d: usize) -> Result<(), String> {
        let eps = self.cpu.cfg.eps;
        self.dev.launch("ds_rmsnorm", 1, 256, 0, &[Arg::P(x), Arg::P(w.unwrap_or(0)), Arg::P(y), Arg::I(d as i32), Arg::F(eps)])
    }

    fn rope(&mut self, x: u64, comp: bool, nvec: usize, dim: usize, pos: usize, inverse: bool) -> Result<(), String> {
        let np = self.cpu.cfg.rope_dim / 2;
        let fr = if comp { self.fr_comp.ptr } else { self.fr_base.ptr };
        self.dev.launch("ds_rope", grid(nvec * np, 128), 128, 0, &[Arg::P(x), Arg::P(fr), Arg::I(nvec as i32), Arg::I(dim as i32),
            Arg::I(dim as i32), Arg::I(np as i32), Arg::I(pos as i32), Arg::I(inverse as i32)])
    }

    fn read(&self, b: &Buf, n: usize) -> Result<Vec<f32>, String> {
        let mut v = vec![0f32; n];
        self.dev.read_f32(b, 0, &mut v)?;
        Ok(v)
    }

    fn dumpb(&self, name: &str, b: &Buf, n: usize) {
        if std::env::var("NORMANDY_DUMP").is_ok() {
            if let Ok(v) = self.read(b, n) {
                dump(name, &v);
            }
        }
    }

    /// pre / post / comb of a sublayer into `out` (64 floats)
    fn hc_mix(&mut self, il: usize, attn: bool, out: u64) -> Result<(), String> {
        let c = &self.cpu.cfg;
        let (hc, d, iters, hc_eps, eps) = (c.hc, c.n_embd, c.sinkhorn, c.hc_eps, c.eps);
        let (h, q8, mix) = (self.s.h.ptr, self.s.q8.ptr, self.s.mix.ptr);
        self.quant(h, hc * d, q8)?;
        let l = &self.layers[il];
        let (w, base, sc) = if attn { (&l.hc_attn.0, l.hc_attn.1.ptr, l.hc_attn.2.ptr) } else { (&l.hc_ffn.0, l.hc_ffn.1.ptr, l.hc_ffn.2.ptr) };
        let wv = (w.buf.ptr, w.ty, w.rows, w.cols);
        self.mvw(wv, h, q8, mix)?;
        self.dev.launch("ds_hc_mix", 1, 32, 0, &[Arg::P(mix), Arg::P(h), Arg::I((hc * d) as i32), Arg::P(base), Arg::P(sc), Arg::P(out),
            Arg::I(hc as i32), Arg::I(iters as i32), Arg::F(hc_eps), Arg::F(eps)])
    }

    fn hc_pre(&mut self, pre: u64, x: u64) -> Result<(), String> {
        let (d, hc) = (self.cpu.cfg.n_embd, self.cpu.cfg.hc);
        self.dev.launch("ds_hc_pre", grid(d, 256), 256, 0, &[Arg::P(self.s.h.ptr), Arg::P(pre), Arg::P(x), Arg::I(d as i32), Arg::I(hc as i32)])
    }

    /// h <- hc_post(x, h, mix)
    fn hc_post(&mut self, x: u64, mix: u64) -> Result<(), String> {
        let (d, hc) = (self.cpu.cfg.n_embd, self.cpu.cfg.hc);
        self.dev.launch("ds_hc_post", grid(d, 256), 256, 0, &[Arg::P(x), Arg::P(self.s.h.ptr), Arg::P(mix), Arg::P(self.s.h2.ptr),
            Arg::I(d as i32), Arg::I(hc as i32)])?;
        std::mem::swap(&mut self.s.h, &mut self.s.h2);
        Ok(())
    }

    // ------------------------------------------------------------------ attention
    fn attention(&mut self, il: usize, st: &mut GpuState) -> Result<(), String> {
        let c = self.cpu.cfg.clone_dims();
        let (hd, pos, ratio) = (c.head_dim, st.pos, c.ratios[il]);
        let comp = ratio > 0;
        let (x, xq, q8) = (self.s.x.ptr, self.s.xq.ptr, self.s.q8.ptr);
        self.quant(x, c.n_embd, xq)?;
        // q
        let (qr, q) = (self.s.qr.ptr, self.s.q.ptr);
        let w = self.layers[il].wq_a.view(0, c.q_lora, c.n_embd);
        self.mvw(w, x, xq, qr)?;
        let qn = self.layers[il].q_norm.ptr;
        self.rms(qr, Some(qn), qr, c.q_lora)?;
        self.quant(qr, c.q_lora, q8)?;
        let w = self.layers[il].wq_b.view(0, c.n_head * hd, c.q_lora);
        self.mvw(w, qr, q8, q)?;
        self.rope(q, comp, c.n_head, hd, pos, false)?;
        // kv -> window ring
        let kv = self.s.kv.ptr;
        let w = self.layers[il].wkv.view(0, hd, c.n_embd);
        self.mvw(w, x, xq, kv)?;
        let kn = self.layers[il].kv_norm.ptr;
        self.rms(kv, Some(kn), kv, hd)?;
        self.rope(kv, comp, 1, hd, pos, false)?;
        let slot = pos % c.window;
        self.dev.copy(st.window[il].ptr + (slot * hd * 4) as u64, kv, hd * 4)?;
        let nwin = (pos + 1).min(c.window);
        let mut nsel = 0;
        let mut sel_ptr = 0u64;
        let mut ckv_ptr = 0u64;
        if comp {
            if c.kv_src[il] == il as i32 {
                self.compress(il, st, &c)?;
            }
            let src = c.kv_src[il] as usize;
            let n_comp = (pos + 1) / ratio;
            debug_assert_eq!(st.n_comp[src], n_comp);
            if c.idx_src[il] == il as i32 && n_comp > 0 {
                self.index(il, st, &c, n_comp)?;
            }
            let isrc = c.idx_src[il] as usize;
            nsel = st.n_sel[isrc];
            sel_ptr = st.sel[isrc].as_ref().map(|b| b.ptr).unwrap_or(0);
            ckv_ptr = st.comp_kv[src].as_ref().unwrap().ptr;
        }
        let o = self.s.o.ptr;
        let scale = 1.0 / (hd as f32).sqrt();
        let sinks = self.layers[il].sinks.ptr;
        self.dev.launch("ds_attn", c.n_head as u32, 256, ((nwin + nsel) * 4) as u32, &[Arg::P(q), Arg::P(st.window[il].ptr), Arg::I(nwin as i32),
            Arg::P(ckv_ptr), Arg::P(sel_ptr), Arg::I(nsel as i32), Arg::P(sinks), Arg::P(o), Arg::I(hd as i32), Arg::F(scale)])?;
        self.rope(o, comp, c.n_head, hd, pos, true)?;
        // grouped Wo_a, then Wo_b
        self.quant(o, c.n_head * hd, q8)?;
        let gin = c.n_head / c.o_groups * hd;
        let oa = self.s.oa.ptr;
        for g in 0..c.o_groups {
            let w = self.layers[il].wo_a.view(g * c.o_lora, c.o_lora, gin);
            self.mvw(w, 0, q8 + ((g * gin / 32) * Q8B) as u64, oa + (g * c.o_lora * 4) as u64)?;
        }
        self.quant(oa, c.o_groups * c.o_lora, q8)?;
        let a = self.s.a.ptr;
        let w = self.layers[il].wo_b.view(0, c.n_embd, c.o_groups * c.o_lora);
        self.mvw(w, oa, q8, a)?;
        self.lora(il, 0, oa, a)
    }

    /// compressor of a kv source layer: maybe writes one compressed row (kv + index key)
    fn compress(&mut self, il: usize, st: &mut GpuState, c: &Dims) -> Result<(), String> {
        let (hd, pos, ratio) = (c.head_dim, st.pos, c.ratios[il]);
        let (x, xq, q8, z) = (self.s.x.ptr, self.s.xq.ptr, self.s.q8.ptr, self.s.z.ptr);
        let (wkv, wgate, norm) = {
            let (a, b, n) = self.layers[il].comp.as_ref().unwrap();
            (a.view(0, hd, c.n_embd), b.as_ref().map(|g| g.view(0, hd, c.n_embd)), n.ptr)
        };
        if ratio == 1 {
            self.mvw(wkv, x, xq, z)?;
        } else {
            let s = pos % ratio;
            let (ks, ss) = { let (a, b) = st.cstate[il].as_ref().unwrap(); (a.ptr, b.ptr) };
            self.mvw(wkv, x, xq, ks + (s * hd * 4) as u64)?;
            self.mvw(wgate.unwrap(), x, xq, ss + (s * hd * 4) as u64)?;
            if (pos + 1) % ratio != 0 {
                return Ok(());
            }
            self.dev.launch("ds_comp", grid(hd, 128), 128, 0, &[Arg::P(ks), Arg::P(ss), Arg::P(z), Arg::I(hd as i32), Arg::I(ratio as i32)])?;
        }
        self.rms(z, Some(norm), z, hd)?;
        let gpos = pos + 1 - ratio;
        let n = st.n_comp[il];
        // index key
        let ik = self.s.ik.ptr;
        let (wk, kn) = { let (w, k) = self.layers[il].idx_k.as_ref().unwrap(); (w.view(0, c.idx_dim, hd), k.ptr) };
        self.quant(z, hd, q8)?;
        self.mvw(wk, z, q8, ik)?;
        self.rms(ik, Some(kn), ik, c.idx_dim)?;
        self.rope(ik, true, 1, c.idx_dim, gpos, false)?;
        let dst = st.comp_ik[il].as_ref().unwrap().ptr + (n * c.idx_dim * 2) as u64;
        self.dev.launch("ds_store_h", grid(c.idx_dim, 128), 128, 0, &[Arg::P(ik), Arg::P(dst), Arg::I(c.idx_dim as i32)])?;
        // compressed kv row
        self.rope(z, true, 1, hd, gpos, false)?;
        let dst = st.comp_kv[il].as_ref().unwrap().ptr + (n * hd * 2) as u64;
        self.dev.launch("ds_store_h", grid(hd, 128), 128, 0, &[Arg::P(z), Arg::P(dst), Arg::I(hd as i32)])?;
        st.n_comp[il] = n + 1;
        Ok(())
    }

    /// indexer of an index source layer: scores the compressed rows, keeps the top-k (host selection for now)
    fn index(&mut self, il: usize, st: &mut GpuState, c: &Dims, n_comp: usize) -> Result<(), String> {
        let (ih, id) = (c.idx_heads, c.idx_dim);
        let (x, xq, q8, qr, iq, iw) = (self.s.x.ptr, self.s.xq.ptr, self.s.q8.ptr, self.s.qr.ptr, self.s.iq.ptr, self.s.iw.ptr);
        let (wqb, wproj) = { let (a, b) = self.layers[il].idx_q.as_ref().unwrap(); (a.view(0, ih * id, c.q_lora), b.view(0, ih, c.n_embd)) };
        self.quant(qr, c.q_lora, q8)?;
        self.mvw(wqb, qr, q8, iq)?;
        self.rope(iq, true, ih, id, st.pos, false)?;
        self.mvw(wproj, x, xq, iw)?;
        let src = c.kv_src[il] as usize;
        let keys = st.comp_ik[src].as_ref().unwrap().ptr;
        let wsc = 1.0 / ((id as f32).sqrt() * (ih as f32).sqrt());
        // later index layers only look at the candidate rows the candidate source picked
        let rows: Option<Vec<i32>> = if c.cand_src >= 0 && (c.cand_src as usize) < il {
            st.cand.as_ref().map(|keep| (0..n_comp).filter(|&t| keep.get(t).copied().unwrap_or(true)).map(|t| t as i32).collect())
        } else {
            None
        };
        let n = rows.as_ref().map(|r| r.len()).unwrap_or(n_comp);
        if let Some(r) = &rows {
            self.dev.write_raw(self.s.rows.ptr, unsafe { std::slice::from_raw_parts(r.as_ptr() as *const u8, r.len() * 4) })?;
        }
        let rows_ptr = if rows.is_some() { self.s.rows.ptr } else { 0 };
        self.dev.launch("ds_idx_score", grid(n * 32, 256).min(4096), 256, (ih * id * 4) as u32, &[Arg::P(iq), Arg::P(keys), Arg::P(iw),
            Arg::P(rows_ptr), Arg::I(n as i32), Arg::I(ih as i32), Arg::I(id as i32), Arg::P(self.s.scores.ptr), Arg::F(wsc)])?;
        let mut score = vec![0f32; n];
        self.dev.read_f32(&self.s.scores, 0, &mut score)?;
        let ids: Vec<usize> = match &rows { Some(r) => r.iter().map(|&t| t as usize).collect(), None => (0..n).collect() };
        if il as i32 == c.cand_src {
            let bs = c.cand_block;
            let nb = n_comp.div_ceil(bs);
            let mut bsc: Vec<(f32, usize)> = (0..nb).map(|b| (score[b * bs..((b + 1) * bs).min(n_comp)].iter().cloned().fold(f32::NEG_INFINITY, f32::max), b)).collect();
            bsc[(n_comp - 1) / bs].0 = f32::INFINITY;
            if bsc.len() > c.cand_blocks {
                bsc.select_nth_unstable_by(c.cand_blocks - 1, |a, b| b.0.total_cmp(&a.0));
                bsc.truncate(c.cand_blocks);
            }
            let mut keep = vec![false; n_comp];
            for &(s, b) in &bsc {
                if s > f32::NEG_INFINITY {
                    (b * bs..((b + 1) * bs).min(n_comp)).for_each(|t| keep[t] = true);
                }
            }
            st.cand = Some(keep);
        }
        let k = c.topk.min(n);
        let mut ord: Vec<usize> = (0..n).collect();
        if n > k {
            ord.select_nth_unstable_by(k - 1, |&a, &b| score[b].total_cmp(&score[a]));
            ord.truncate(k);
        }
        let mut sel: Vec<i32> = ord.iter().filter(|&&i| score[i] > f32::NEG_INFINITY).map(|&i| ids[i] as i32).collect();
        sel.sort();
        let buf = st.sel[il].as_ref().unwrap().ptr;
        self.dev.write_raw(buf, unsafe { std::slice::from_raw_parts(sel.as_ptr() as *const u8, sel.len() * 4) })?;
        st.n_sel[il] = sel.len();
        Ok(())
    }

    // ------------------------------------------------------------------ MoE
    fn moe(&mut self, il: usize) -> Result<(), String> {
        let c = self.cpu.cfg.clone_dims();
        let (d, x, xq, q8) = (c.n_embd, self.s.x.ptr, self.s.xq.ptr, self.s.q8.ptr);
        self.quant(x, d, xq)?;
        // router (BF16) -> host routing
        let rw = self.layers[il].router.view(0, c.n_expert, d);
        self.mvw(rw, x, xq, self.s.router.ptr)?;
        // shared expert on the GPU
        let (g, u, act, y) = (self.s.g.ptr, self.s.u.ptr, self.s.act.ptr, self.s.y.ptr);
        let (wg, wu, wd) = { let (a, b, dd) = &self.layers[il].sh; (a.view(0, c.n_ff, d), b.view(0, c.n_ff, d), dd.view(0, d, c.n_ff)) };
        self.mvw(wg, x, xq, g)?;
        self.mvw(wu, x, xq, u)?;
        self.dev.launch("ds_swiglu", grid(c.n_ff, 256), 256, 0, &[Arg::P(g), Arg::P(u), Arg::P(act), Arg::I(c.n_ff as i32), Arg::F(c.swiglu_limit), Arg::F(1.0)])?;
        self.quant(act, c.n_ff, q8)?;
        self.mvw(wd, act, q8, y)?;
        self.lora(il, 1, act, y)?;
        // routed experts on the CPU (store), added to y
        let lg = self.read(&self.s.router, c.n_expert)?;
        let xv = self.read(&self.s.x, d)?;
        let t0 = std::time::Instant::now();
        let (ids, wts) = self.cpu.route_logits(il, &lg);
        self.cpu.prefetch_guess(il + 1, &xv);
        let r = self.cpu.routed(il, &xv, &ids, &wts);
        self.t_experts += t0.elapsed();
        self.dev.write_f32(&self.s.tmp, &r)?;
        self.dev.launch("ds_axpy", grid(d, 256), 256, 0, &[Arg::P(self.s.tmp.ptr), Arg::P(y), Arg::I(d as i32), Arg::F(1.0)])
    }

    // ------------------------------------------------------------------ forward
    /// one token at position st.pos -> logits
    pub fn forward(&mut self, tok: u32, st: &mut GpuState) -> Result<Vec<f32>, String> {
        let c = self.cpu.cfg.clone_dims();
        let (d, hc) = (c.n_embd, c.hc);
        if st.pos >= self.max_ctx {
            return Err(format!("context full ({} tokens)", self.max_ctx));
        }
        st.cpu.toks.push(self.cpu.cfg.engram_map.get(tok as usize).copied().unwrap_or(u32::MAX));
        st.cpu.pos = st.pos;
        dump_pos(st.pos);
        let mut e0 = vec![0f32; d];
        self.cpu.embd.row(tok as usize, &mut e0);
        let h0: Vec<f32> = (0..hc).flat_map(|_| e0.iter().cloned()).collect();
        self.dev.write_f32(&self.s.h, &h0)?;
        let (x, mixa, mixf) = (self.s.x.ptr, self.s.mixa.ptr, self.s.mixf.ptr);
        for il in 0..c.n_layer {
            if let Some(e) = c.engram_layers.iter().position(|&l| l == il) {
                let t0 = std::time::Instant::now();
                let mut hv = self.read(&self.s.h, hc * d)?;
                self.cpu.engram(il, e, &st.cpu, &mut hv);
                self.dev.write_f32(&self.s.h, &hv)?;
                self.t_experts += t0.elapsed();
            }
            let mut tm = std::time::Instant::now();
            self.hc_mix(il, true, mixa)?;
            self.mark("hc_mix", &mut tm);
            if il == 0 {
                self.dev.copy(x, self.s.h.ptr, d * 4)?;
            } else {
                self.hc_pre(mixf, x)?;
            }
            let an = self.layers[il].attn_norm.ptr;
            self.rms(x, Some(an), x, d)?;
            self.dumpb(&format!("attn_norm-{il}"), &self.s.x, d);
            self.mark("hc_pre+norm", &mut tm);
            self.attention(il, st)?;
            self.mark("attention", &mut tm);
            self.dumpb(&format!("attn_out-{il}"), &self.s.a, d);
            let a = self.s.a.ptr;
            self.hc_post(a, mixa)?;
            self.hc_mix(il, false, mixf)?;
            self.hc_pre(mixa, x)?;
            let fnm = self.layers[il].ffn_norm.ptr;
            self.rms(x, Some(fnm), x, d)?;
            self.mark("hc_post+mix+pre", &mut tm);
            self.moe(il)?;
            self.mark("moe", &mut tm);
            self.dumpb(&format!("ffn_out-{il}"), &self.s.y, d);
            let y = self.s.y.ptr;
            self.hc_post(y, mixf)?;
        }
        self.hc_pre(mixf, x)?;
        let on = self.out_norm.ptr;
        self.rms(x, Some(on), x, d)?;
        let q8 = self.s.q8.ptr;
        self.quant(x, d, q8)?;
        let hw = self.head.view(0, c.n_vocab, d);
        self.mvw(hw, x, q8, self.s.logits.ptr)?;
        st.pos += 1;
        self.read(&self.s.logits, c.n_vocab)
    }
}

/// the plain sizes of the config (copied so the GPU code can borrow self mutably)
pub struct Dims {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub q_lora: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    pub window: usize,
    pub ratios: Vec<usize>,
    pub kv_src: Vec<i32>,
    pub idx_src: Vec<i32>,
    pub cand_src: i32,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub topk: usize,
    pub n_expert: usize,
    pub n_ff: usize,
    pub swiglu_limit: f32,
    pub hc: usize,
    pub n_vocab: usize,
    pub engram_layers: Vec<usize>,
}

impl super::deepseek41::Config {
    pub fn clone_dims(&self) -> Dims {
        Dims {
            n_layer: self.n_layer, n_embd: self.n_embd, n_head: self.n_head, head_dim: self.head_dim, q_lora: self.q_lora,
            o_groups: self.o_groups, o_lora: self.o_lora, window: self.window, ratios: self.ratios.clone(), kv_src: self.kv_src.clone(),
            idx_src: self.idx_src.clone(), cand_src: self.cand_src, cand_blocks: self.cand_blocks, cand_block: self.cand_block,
            idx_heads: self.idx_heads, idx_dim: self.idx_dim, topk: self.topk, n_expert: self.n_expert, n_ff: self.n_ff,
            swiglu_limit: self.swiglu_limit, hc: self.hc, n_vocab: self.n_vocab, engram_layers: self.engram_layers.clone(),
        }
    }
}
