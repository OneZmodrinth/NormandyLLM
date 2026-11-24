//! Qwen3-VL / Qwen3.5 vision encoder (mmproj "qwen3vl_merger"): ViT with learned (interpolated) position embeddings
//! and 2D RoPE, 2x2 patch merger into the LLM's embedding space. Runs on one GPU (BF16 weights, tensor-core GEMMs).
//! Reference: llama.cpp tools/mtmd (qwen3vl graph, Qwen-VL smart_resize preprocessing).

use crate::cuda::{Arg, Buf, Device};
use crate::gguf::Gguf;
use crate::image::{resize_bicubic, smart_resize, Rgb};
use crate::quant::GType;

pub struct VisionCfg {
    pub n_layer: usize,
    pub d: usize,
    pub n_head: usize,
    pub hd: usize,
    pub ff: usize,
    pub patch: usize,
    pub merge: usize,
    pub out_dim: usize,
    pub eps: f32,
    pub pos_side: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_tokens: usize,
    pub max_tokens: usize,
}

struct VLayer {
    ln1_w: Buf,
    ln1_b: Buf,
    qkv_w: Buf,
    qkv_b: Buf,
    out_w: Buf,
    out_b: Buf,
    ln2_w: Buf,
    ln2_b: Buf,
    up_w: Buf,
    up_b: Buf,
    down_w: Buf,
    down_b: Buf,
}

pub struct Vision {
    pub cfg: VisionCfg,
    layers: Vec<VLayer>,
    patch_w: Buf,
    patch_b: Buf,
    pos_embd: Vec<f32>, // [pos_side * pos_side][d]
    post_w: Buf,
    post_b: Buf,
    mm0_w: Buf,
    mm0_b: Buf,
    mm2_w: Buf,
    mm2_b: Buf,
    // activations, sized for max_tokens * merge^2 patches
    x: Buf,
    h: Buf,
    qkv: Buf,
    a: Buf,
    f: Buf,
    pos2: Buf,
}

/// output of the encoder: rows of LLM input embeddings for a grid of nx x ny merged patches
pub struct ImageEmb {
    pub rows: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
}

const FF_CHUNK: usize = 4096;

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

/// bytes of the encoder on the GPU for a given image token limit (weights + activations)
pub fn vram_bytes(g: &Gguf, max_tokens: usize) -> usize {
    let w: usize = g.tensors.iter().map(|t| t.nbytes()).sum::<usize>();
    let np = max_tokens * 4;
    let d = 1152;
    w + np * d * 4 * 3 + np * 3 * d * 4 + (FF_CHUNK.min(np) * 4304 * 4).max(16 * (np + 32) * 168 * 2) + np * 8 + (64 << 20)
}

impl Vision {
    pub fn load(g: &'static Gguf, dev: &Device) -> Result<Vision, String> {
        let pt = g.str("clip.projector_type").unwrap_or("");
        if pt != "qwen3vl_merger" {
            return Err(format!("vision projector {pt} is not supported (qwen3vl_merger is)"));
        }
        let u = |k: &str| g.u64(k).ok_or_else(|| format!("mmproj: missing {k}"));
        let arr3 = |k: &str, dflt: [f32; 3]| -> [f32; 3] {
            let mut o = dflt;
            if let Some(crate::gguf::Value::Arr(v)) = g.kv.get(k) {
                for (i, x) in v.iter().take(3).enumerate() {
                    if let crate::gguf::Value::F32(f) = x {
                        o[i] = *f;
                    }
                }
            }
            o
        };
        let d = u("clip.vision.embedding_length")? as usize;
        let n_head = u("clip.vision.attention.head_count")? as usize;
        let pos_n = g.tensor("v.position_embd.weight").ok_or("mmproj: no position embeddings")?.dims[1] as usize;
        let max_tokens: usize = std::env::var("NORMANDY_IMAGE_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let cfg = VisionCfg {
            n_layer: u("clip.vision.block_count")? as usize,
            d,
            n_head,
            hd: d / n_head,
            ff: u("clip.vision.feed_forward_length")? as usize,
            patch: u("clip.vision.patch_size")? as usize,
            merge: g.u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize,
            out_dim: u("clip.vision.projection_dim")? as usize,
            eps: g.f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6),
            pos_side: (pos_n as f64).sqrt() as usize,
            mean: arr3("clip.vision.image_mean", [0.5; 3]),
            std: arr3("clip.vision.image_std", [0.5; 3]),
            min_tokens: 8,
            max_tokens,
        };
        if cfg.merge != 2 || cfg.hd > 80 || cfg.d % 16 != 0 {
            return Err("mmproj: unsupported vision geometry".into());
        }
        if let Some(crate::gguf::Value::Arr(v)) = g.kv.get("clip.vision.is_deepstack_layers") {
            if v.iter().any(|x| matches!(x, crate::gguf::Value::Bool(true))) {
                return Err("mmproj: deepstack layers are not supported yet".into());
            }
        }
        let f32s = |name: &str| -> Result<Vec<f32>, String> {
            let t = g.tensor(name).ok_or_else(|| format!("mmproj: missing {name}"))?;
            Ok(crate::linalg::Weight::from(g, t).to_f32())
        };
        let upf = |name: &str| -> Result<Buf, String> { dev.upload_f32(&f32s(name)?) };
        // matrices as BF16 [out][in]
        let upm = |name: &str| -> Result<Buf, String> {
            let t = g.tensor(name).ok_or_else(|| format!("mmproj: missing {name}"))?;
            if t.ty == GType::BF16 {
                dev.upload(g.data(t))
            } else {
                let v = crate::linalg::Weight::from(g, t).to_f32();
                let b: Vec<u8> = v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect();
                dev.upload(&b)
            }
        };
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("v.blk.{il}.{s}");
            layers.push(VLayer {
                ln1_w: upf(&p("ln1.weight"))?,
                ln1_b: upf(&p("ln1.bias"))?,
                qkv_w: upm(&p("attn_qkv.weight"))?,
                qkv_b: upf(&p("attn_qkv.bias"))?,
                out_w: upm(&p("attn_out.weight"))?,
                out_b: upf(&p("attn_out.bias"))?,
                ln2_w: upf(&p("ln2.weight"))?,
                ln2_b: upf(&p("ln2.bias"))?,
                up_w: upm(&p("ffn_up.weight"))?,
                up_b: upf(&p("ffn_up.bias"))?,
                down_w: upm(&p("ffn_down.weight"))?,
                down_b: upf(&p("ffn_down.bias"))?,
            });
        }
        // the two temporal halves of the 3D patch convolution see the same (still) image: add them
        let mut pw = f32s("v.patch_embd.weight")?;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let p1 = f32s("v.patch_embd.weight.1")?;
            for (a, b) in pw.iter_mut().zip(p1) {
                *a += b;
            }
        }
        let pwb: Vec<u8> = pw.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect();
        let np = cfg.max_tokens * 4;
        let ffc = FF_CHUNK.min(np);
        Ok(Vision {
            layers,
            patch_w: dev.upload(&pwb)?,
            patch_b: upf("v.patch_embd.bias")?,
            pos_embd: f32s("v.position_embd.weight")?,
            post_w: upf("v.post_ln.weight")?,
            post_b: upf("v.post_ln.bias")?,
            mm0_w: upm("mm.0.weight")?,
            mm0_b: upf("mm.0.bias")?,
            mm2_w: upm("mm.2.weight")?,
            mm2_b: upf("mm.2.bias")?,
            x: dev.alloc(np * cfg.d * 4)?,
            h: dev.alloc(np * cfg.d * 4)?,
            qkv: dev.alloc(np * 3 * cfg.d * 4)?,
            a: dev.alloc((np * cfg.d).max(np / 4 * cfg.out_dim) * 4)?,
            f: dev.alloc(((ffc * cfg.ff).max(np * 3 * cfg.patch * cfg.patch) * 4).max(cfg.n_head * (np + 32) * (88 + 80) * 2))?,
            pos2: dev.alloc(np * 2 * 4)?,
            cfg,
        })
    }

    /// target size of an image (sides multiples of patch * merge, token count within limits)
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let f = self.cfg.patch * self.cfg.merge;
        smart_resize(w, h, f, self.cfg.min_tokens * f * f, self.cfg.max_tokens * f * f)
    }

    fn gemm(dev: &mut Device, x: u64, w: &Buf, b: Option<&Buf>, y: u64, n: usize, inp: usize, out: usize, gelu: bool, accum: bool) -> Result<(), String> {
        dev.launch2("gemm_bf16", ((out as u32).div_ceil(64), (n as u32).div_ceil(64)), 128, 0,
                    &[Arg::P(x), Arg::P(w.ptr), Arg::P(b.map(|b| b.ptr).unwrap_or(0)), Arg::P(y), Arg::I(n as i32), Arg::I(inp as i32), Arg::I(out as i32),
                      Arg::I(gelu as i32), Arg::I(accum as i32)])
    }

    pub fn encode(&self, dev: &mut Device, img: &Rgb) -> Result<ImageEmb, String> {
        let c = &self.cfg;
        let (tw, th) = self.target_size(img.w, img.h);
        let img = resize_bicubic(img, tw, th);
        let (npx, npy) = (tw / c.patch, th / c.patch);
        let np = npx * npy;
        let (d, ps) = (c.d, c.patch);
        let pdim = 3 * ps * ps;
        // patches in 2x2-merge order, normalized; their (y, x) and interpolated position embeddings
        let mut patches = vec![0f32; np * pdim];
        let mut pos2 = vec![0i32; np * 2];
        let mut pos_rows = vec![0f32; np * d];
        let side = c.pos_side;
        let interp = |o: usize, n_out: usize| -> f32 { if n_out > 1 { o as f32 * (side - 1) as f32 / (n_out - 1) as f32 } else { 0.0 } };
        let mut k = 0;
        for by in 0..npy / 2 {
            for bx in 0..npx / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (y, x) = (2 * by + dy, 2 * bx + dx);
                        let pr = &mut patches[k * pdim..(k + 1) * pdim];
                        for ch in 0..3 {
                            for ky in 0..ps {
                                for kx in 0..ps {
                                    let v = img.px[((y * ps + ky) * tw + x * ps + kx) * 3 + ch] as f32 / 255.0;
                                    pr[(ch * ps + ky) * ps + kx] = (v - c.mean[ch]) / c.std[ch];
                                }
                            }
                        }
                        pos2[2 * k] = y as i32;
                        pos2[2 * k + 1] = x as i32;
                        // bilinear, align corners
                        let (sy, sx) = (interp(y, npy), interp(x, npx));
                        let (y0, x0) = (sy.floor() as usize, sx.floor() as usize);
                        let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
                        let (fy, fx) = (sy - y0 as f32, sx - x0 as f32);
                        let pe = &self.pos_embd;
                        let row = |yy: usize, xx: usize| &pe[(yy * side + xx) * d..(yy * side + xx + 1) * d];
                        let (a, b, cc, dd) = (row(y0, x0), row(y0, x1), row(y1, x0), row(y1, x1));
                        let dst = &mut pos_rows[k * d..(k + 1) * d];
                        for i in 0..d {
                            dst[i] = (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (cc[i] * (1.0 - fx) + dd[i] * fx) * fy;
                        }
                        k += 1;
                    }
                }
            }
        }
        // GPU: patch embedding (+ position embeddings), ViT layers, post norm, merger
        dev.write_f32(&self.f, &patches)?;
        Self::gemm(dev, self.f.ptr, &self.patch_w, Some(&self.patch_b), self.x.ptr, np, pdim, d, false, false)?;
        dev.write_f32(&self.h, &pos_rows)?;
        dev.launch("add_inplace", ((np * d) as u32).div_ceil(256), 256, 0, &[Arg::P(self.x.ptr), Arg::P(self.h.ptr), Arg::I((np * d) as i32)])?;
        let pf: Vec<f32> = pos2.iter().map(|&v| f32::from_bits(v as u32)).collect();
        dev.write_f32(&self.pos2, &pf)?;
        let scale = 1.0 / (c.hd as f32).sqrt();
        for l in &self.layers {
            dev.launch("layernorm", np as u32, 256, 0, &[Arg::P(self.x.ptr), Arg::P(l.ln1_w.ptr), Arg::P(l.ln1_b.ptr), Arg::P(self.h.ptr), Arg::I(d as i32), Arg::F(c.eps)])?;
            Self::gemm(dev, self.h.ptr, &l.qkv_w, Some(&l.qkv_b), self.qkv.ptr, np, d, 3 * d, false, false)?;
            dev.launch("vit_rope", np as u32, 256, 0, &[Arg::P(self.qkv.ptr), Arg::P(self.pos2.ptr), Arg::I(c.n_head as i32), Arg::I(c.hd as i32), Arg::F(10000.0)])?;
            if std::env::var("NORMANDY_VIT_SCALAR").is_ok() {
                dev.launch2("vit_attn", (c.n_head as u32, (np as u32).div_ceil(32)), 256, 0,
                            &[Arg::P(self.qkv.ptr), Arg::P(self.a.ptr), Arg::I(np as i32), Arg::I(c.n_head as i32), Arg::I(c.hd as i32), Arg::F(scale)])?;
            } else {
                // K / V as f16 per head (V transposed) in the FFN scratch, then tensor-core attention
                let npad = np.div_ceil(32) * 32;
                let kh = self.f.ptr;
                let vt = kh + (c.n_head * npad * 88 * 2) as u64;
                dev.launch2("vit_kv_prep", (npad as u32, c.n_head as u32), 128, 0,
                            &[Arg::P(self.qkv.ptr), Arg::P(kh), Arg::P(vt), Arg::I(np as i32), Arg::I(npad as i32), Arg::I(c.n_head as i32), Arg::I(c.hd as i32)])?;
                dev.launch2("vit_attn_mma2", (c.n_head as u32, (np as u32).div_ceil(128)), 256, 0,
                            &[Arg::P(self.qkv.ptr), Arg::P(kh), Arg::P(vt), Arg::P(self.a.ptr), Arg::I(np as i32), Arg::I(npad as i32), Arg::I(c.n_head as i32),
                              Arg::I(c.hd as i32), Arg::F(scale)])?;
            }
            Self::gemm(dev, self.a.ptr, &l.out_w, Some(&l.out_b), self.x.ptr, np, d, d, false, true)?;
            dev.launch("layernorm", np as u32, 256, 0, &[Arg::P(self.x.ptr), Arg::P(l.ln2_w.ptr), Arg::P(l.ln2_b.ptr), Arg::P(self.h.ptr), Arg::I(d as i32), Arg::F(c.eps)])?;
            for r0 in (0..np).step_by(FF_CHUNK) {
                let m = (np - r0).min(FF_CHUNK);
                let off = (r0 * d * 4) as u64;
                Self::gemm(dev, self.h.ptr + off, &l.up_w, Some(&l.up_b), self.f.ptr, m, d, c.ff, true, false)?;
                Self::gemm(dev, self.f.ptr, &l.down_w, Some(&l.down_b), self.x.ptr + off, m, c.ff, d, false, true)?;
            }
        }
        dev.launch("layernorm", np as u32, 256, 0, &[Arg::P(self.x.ptr), Arg::P(self.post_w.ptr), Arg::P(self.post_b.ptr), Arg::P(self.h.ptr), Arg::I(d as i32), Arg::F(c.eps)])?;
        let nt = np / 4;
        Self::gemm(dev, self.h.ptr, &self.mm0_w, Some(&self.mm0_b), self.a.ptr, nt, 4 * d, 4 * d, true, false)?;
        Self::gemm(dev, self.a.ptr, &self.mm2_w, Some(&self.mm2_b), self.qkv.ptr, nt, 4 * d, c.out_dim, false, false)?;
        let mut rows = vec![0f32; nt * c.out_dim];
        dev.read_f32(&self.qkv, 0, &mut rows)?;
        Ok(ImageEmb { rows, nx: npx / 2, ny: npy / 2 })
    }
}
