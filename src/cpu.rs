//! CPU fast path: integer dot products on the quantized weights.
//!
//! Activations are quantized per 256 values to int8 (like ggml's Q8_K). Every weight block is decoded into 256
//! int8 values + one scale (and min) per 16 values, then multiplied with AVX2 integer instructions:
//!   y = dx * sum_g ( sc[g] * <q_g, xq_g>  -  mn[g] * sum(xq_g) )        (g = 16 groups of 16 values)
//! Types whose values do not fit this form (F16, ...) use the exact reference path (IQ1_* only have the AVX2 form).

use crate::linalg::{dot, Weight};
use crate::quant::tables::*;
use crate::quant::{f16_to_f32, GType, QK_K};

/// Activations quantized per 256-block: scale, int8 values, sums per 16 values.
#[derive(Clone)]
pub struct Q8 {
    pub n: usize,
    pub d: Vec<f32>,
    pub qs: Vec<i8>,
    pub bsum: Vec<i32>,
    pub bsum16: Vec<i16>,
}

pub fn quantize_q8(x: &[f32]) -> Q8 {
    let nb = x.len() / QK_K;
    let mut q = Q8 { n: x.len(), d: vec![0.0; nb], qs: vec![0; x.len()], bsum: vec![0; nb * 16], bsum16: vec![0; nb * 16] };
    for b in 0..nb {
        let xs = &x[b * QK_K..(b + 1) * QK_K];
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let id = 127.0 / amax;
        q.d[b] = amax / 127.0;
        for (i, v) in xs.iter().enumerate() {
            q.qs[b * QK_K + i] = (v * id).round().clamp(-127.0, 127.0) as i8;
        }
        for g in 0..16 {
            q.bsum[b * 16 + g] = q.qs[b * QK_K + g * 16..b * QK_K + g * 16 + 16].iter().map(|&v| v as i32).sum();
            q.bsum16[b * 16 + g] = q.bsum[b * 16 + g] as i16;
        }
    }
    q
}

/// One decoded weight block.
pub struct Dec {
    pub q: [i8; 256],
    pub sc: [f32; 16],
    pub mn: [f32; 16],
    pub has_min: bool,
}

impl Dec {
    pub fn new() -> Dec {
        Dec { q: [0; 256], sc: [0.0; 16], mn: [0.0; 16], has_min: false }
    }
}

impl Default for Dec {
    fn default() -> Self {
        Self::new()
    }
}

pub fn supported(t: GType) -> bool {
    use GType::*;
    matches!(t, Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ4_XS)
}

#[inline(always)]
fn rd16(b: &[u8], o: usize) -> f32 {
    let h = u16::from_le_bytes([b[o], b[o + 1]]);
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    unsafe {
        use std::arch::x86_64::*;
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
    }
    #[allow(unreachable_code)]
    f16_to_f32(h)
}
#[inline]
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// 8 grid bytes with the 8 signs of `s` applied (byte-wise negation; grid values are never 0, so no carries).
#[inline(always)]
fn signed8(g: u64, s: u8) -> u64 {
    let m = SIGN_MASK[s as usize];
    (g ^ m).wrapping_add(m & 0x0101_0101_0101_0101)
}

static SIGN_MASK: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 0;
    while s < 256 {
        let mut m = 0u64;
        let mut j = 0;
        while j < 8 {
            if s & (1 << j) != 0 {
                m |= 0xFFu64 << (8 * j);
            }
            j += 1;
        }
        t[s] = m;
        s += 1;
    }
    t
};

#[inline(always)]
fn put8(q: &mut [i8; 256], at: usize, v: u64) {
    q[at..at + 8].copy_from_slice(&(v.to_le_bytes().map(|b| b as i8)));
}

/// 16 packed nibbles -> 32 values of the IQ4_NL table (low nibbles first)
#[inline(always)]
fn iq4_lookup(qs: &[u8], out: &mut [i8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe {
                use std::arch::x86_64::*;
                let tbl = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
                let v = _mm_loadu_si128(qs.as_ptr() as *const __m128i);
                let m = _mm_set1_epi8(0x0f);
                let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(v, m));
                let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(v, 4), m));
                _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, lo);
                _mm_storeu_si128(out.as_mut_ptr().add(16) as *mut __m128i, hi);
            }
            return;
        }
    }
    for j in 0..16 {
        out[j] = KVALUES_IQ4NL[(qs[j] & 0xf) as usize];
        out[j + 16] = KVALUES_IQ4NL[(qs[j] >> 4) as usize];
    }
}

pub fn decode(t: GType, b: &[u8], o: &mut Dec) {
    use GType::*;
    o.has_min = false;
    match t {
        IQ2_XXS => {
            let d = rd16(b, 0);
            for ib in 0..8 {
                let a0 = u32le(b, 2 + 8 * ib);
                let a1 = u32le(b, 2 + 8 * ib + 4);
                let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                o.sc[2 * ib] = db;
                o.sc[2 * ib + 1] = db;
                let idx = a0.to_le_bytes();
                for l in 0..4 {
                    let s = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    put8(&mut o.q, 32 * ib + 8 * l, signed8(IQ2XXS_GRID[idx[l] as usize], s));
                }
            }
        }
        IQ2_XS => {
            let d = rd16(b, 0);
            for ib in 0..8 {
                let sc = b[66 + ib];
                o.sc[2 * ib] = d * (0.5 + (sc & 0xf) as f32) * 0.25;
                o.sc[2 * ib + 1] = d * (0.5 + (sc >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let qv = u16::from_le_bytes([b[2 + 2 * (4 * ib + l)], b[3 + 2 * (4 * ib + l)]]);
                    put8(&mut o.q, 32 * ib + 8 * l, signed8(IQ2XS_GRID[(qv & 511) as usize], KSIGNS_IQ2XS[(qv >> 9) as usize]));
                }
            }
        }
        IQ2_S => {
            let d = rd16(b, 0);
            let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
            for ib in 0..8 {
                o.sc[2 * ib] = d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25;
                o.sc[2 * ib + 1] = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                    put8(&mut o.q, 32 * ib + 8 * l, signed8(IQ2S_GRID[idx], signs[4 * ib + l]));
                }
            }
        }
        IQ3_XXS => {
            let d = rd16(b, 0);
            let (qs, ss) = (&b[2..66], &b[66..98]);
            for ib in 0..8 {
                let aux = u32le(ss, 4 * ib);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                o.sc[2 * ib] = db;
                o.sc[2 * ib + 1] = db;
                for l in 0..4 {
                    let s = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize] as u64 | ((IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize] as u64) << 32);
                    put8(&mut o.q, 32 * ib + 8 * l, signed8(g, s));
                }
            }
        }
        IQ3_S => {
            let d = rd16(b, 0);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for ib in 0..8 {
                let s4 = if ib % 2 == 0 { scales[ib / 2] & 0xf } else { scales[ib / 2] >> 4 };
                let db = d * (1 + 2 * s4 as i32) as f32;
                o.sc[2 * ib] = db;
                o.sc[2 * ib + 1] = db;
                let h = qh[ib] as usize;
                for l in 0..4 {
                    let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                    let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                    put8(&mut o.q, 32 * ib + 8 * l, signed8(g1 as u64 | ((g2 as u64) << 32), signs[4 * ib + l]));
                }
            }
        }
        IQ4_XS => {
            let d = rd16(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]) as i32;
            let (sl, qs) = (&b[4..8], &b[8..136]);
            for ib in 0..8 {
                let ls = ((sl[ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                let dl = d * (ls - 32) as f32;
                o.sc[2 * ib] = dl;
                o.sc[2 * ib + 1] = dl;
                iq4_lookup(&qs[16 * ib..16 * ib + 16], &mut o.q[32 * ib..32 * ib + 32]);
            }
        }
        Q2_K => {
            o.has_min = true;
            let (scales, qs) = (&b[0..16], &b[16..80]);
            let (d, dmin) = (rd16(b, 80), rd16(b, 82));
            // value order matches dequantize_row_q2_K: per 128 half, 4 shifts x (16 + 16)
            let mut y = 0;
            let mut is = 0;
            for n in 0..2 {
                for shift in [0, 2, 4, 6] {
                    for half in 0..2 {
                        let sc = scales[is];
                        o.sc[is] = d * (sc & 0xF) as f32;
                        o.mn[is] = dmin * (sc >> 4) as f32;
                        is += 1;
                        for l in 0..16 {
                            o.q[y] = ((qs[32 * n + l + 16 * half] >> shift) & 3) as i8;
                            y += 1;
                        }
                    }
                }
            }
        }
        Q4_K => {
            o.has_min = true;
            let (d, dmin) = (rd16(b, 0), rd16(b, 2));
            let (scales, qs) = (&b[4..16], &b[16..144]);
            let k4 = |j: usize| -> (u8, u8) {
                if j < 4 { (scales[j] & 63, scales[j + 4] & 63) } else {
                    ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
                }
            };
            for j in 0..4 {
                let (s1, m1) = k4(2 * j);
                let (s2, m2) = k4(2 * j + 1);
                for g in 0..2 {
                    o.sc[4 * j + g] = d * s1 as f32;
                    o.mn[4 * j + g] = dmin * m1 as f32;
                    o.sc[4 * j + 2 + g] = d * s2 as f32;
                    o.mn[4 * j + 2 + g] = dmin * m2 as f32;
                }
                for l in 0..32 {
                    o.q[64 * j + l] = (qs[32 * j + l] & 0xF) as i8;
                    o.q[64 * j + 32 + l] = (qs[32 * j + l] >> 4) as i8;
                }
            }
        }
        Q5_K => {
            o.has_min = true;
            let (d, dmin) = (rd16(b, 0), rd16(b, 2));
            let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
            let k4 = |j: usize| -> (u8, u8) {
                if j < 4 { (scales[j] & 63, scales[j + 4] & 63) } else {
                    ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
                }
            };
            let (mut u1, mut u2) = (1u8, 2u8);
            for j in 0..4 {
                let (s1, m1) = k4(2 * j);
                let (s2, m2) = k4(2 * j + 1);
                for g in 0..2 {
                    o.sc[4 * j + g] = d * s1 as f32;
                    o.mn[4 * j + g] = dmin * m1 as f32;
                    o.sc[4 * j + 2 + g] = d * s2 as f32;
                    o.mn[4 * j + 2 + g] = dmin * m2 as f32;
                }
                for l in 0..32 {
                    o.q[64 * j + l] = ((qs[32 * j + l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as i8;
                    o.q[64 * j + 32 + l] = ((qs[32 * j + l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as i8;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        Q6_K => {
            let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
            let d = rd16(b, 208);
            for n in 0..2 {
                let (qlo, qho, sco, yo) = (64 * n, 32 * n, 8 * n, 128 * n);
                for l in 0..32 {
                    o.q[yo + l] = (((ql[qlo + l] & 0xF) | ((qh[qho + l] & 3) << 4)) as i32 - 32) as i8;
                    o.q[yo + l + 32] = (((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) as i32 - 32) as i8;
                    o.q[yo + l + 64] = (((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32) as i8;
                    o.q[yo + l + 96] = (((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32 - 32) as i8;
                }
                // 16-groups of this half: (yo + 16*k) uses sc[sco + k]
                for k in 0..8 {
                    o.sc[8 * n + k] = d * (sc[sco + k] as i8) as f32;
                }
            }
            // groups are laid out by l/16 within each 32-row: reorder scales to value order
            let mut s2 = [0f32; 16];
            for n in 0..2 {
                for part in 0..4 {
                    for half in 0..2 {
                        // values yo + 32*part + 16*half use sc[sco + half + 2*part]
                        s2[8 * n + 2 * part + half] = o.sc[8 * n + half + 2 * part];
                    }
                }
            }
            o.sc = s2;
        }
        Q3_K => {
            let (hm, qs, sr) = (&b[0..32], &b[32..96], &b[96..108]);
            let d_all = rd16(b, 108);
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            let mut aux = [u32le(sr, 0), u32le(sr, 4), u32le(sr, 8), 0];
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
            aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
            let mut scales = [0i8; 16];
            for i in 0..4 {
                for (k, v) in aux[i].to_le_bytes().iter().enumerate() {
                    scales[4 * i + k] = *v as i8;
                }
            }
            let (mut y, mut is, mut m) = (0, 0, 1u8);
            for n in 0..2 {
                for shift in [0, 2, 4, 6] {
                    for half in 0..2 {
                        o.sc[is] = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let li = l + 16 * half;
                            o.q[y] = (((qs[32 * n + li] >> shift) & 3) as i32 - if hm[li] & m != 0 { 0 } else { 4 }) as i8;
                            y += 1;
                        }
                    }
                    m <<= 1;
                }
            }
        }
        _ => unreachable!("decode: {t:?} has no integer path"),
    }
}

/// acc[i] += dx_i * sum_g sc[g] * <q_g, xq_i,g>  for one decoded block and all n activation rows.
#[inline(always)]
fn block_dots(dec: &Dec, xq: &[Q8], b: usize, acc: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            unsafe { block_dots_avx2(dec, xq, b, acc) };
            return;
        }
    }
    for (i, q) in xq.iter().enumerate() {
        let x = &q.qs[b * QK_K..(b + 1) * QK_K];
        let mut s = 0f32;
        for g in 0..16 {
            let mut t = 0i32;
            for j in 0..16 {
                t += dec.q[16 * g + j] as i32 * x[16 * g + j] as i32;
            }
            s += dec.sc[g] * t as f32;
            if dec.has_min {
                s -= dec.mn[g] * q.bsum[b * 16 + g] as f32;
            }
        }
        acc[i] += s * q.d[b];
    }
}

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_dots_avx2(dec: &Dec, xq: &[Q8], b: usize, acc: &mut [f32]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    // per 32 values (groups 2c, 2c+1): lanes 0..3 belong to group 2c, lanes 4..7 to group 2c+1
    let mut scv = [_mm256_setzero_ps(); 8];
    let mut qa = [_mm256_setzero_si256(); 8];
    let mut qsg = [_mm256_setzero_si256(); 8];
    for c in 0..8 {
        scv[c] = _mm256_setr_ps(dec.sc[2 * c], dec.sc[2 * c], dec.sc[2 * c], dec.sc[2 * c],
                                dec.sc[2 * c + 1], dec.sc[2 * c + 1], dec.sc[2 * c + 1], dec.sc[2 * c + 1]);
        let qv = _mm256_loadu_si256(dec.q.as_ptr().add(32 * c) as *const __m256i);
        qa[c] = _mm256_sign_epi8(qv, qv); // |q|
        qsg[c] = qv;
    }
    for (i, q) in xq.iter().enumerate() {
        let x = q.qs.as_ptr().add(b * QK_K);
        let mut a = _mm256_setzero_ps();
        for c in 0..8 {
            let xv = _mm256_loadu_si256(x.add(32 * c) as *const __m256i);
            let sy = _mm256_sign_epi8(xv, qsg[c]); // x * sign(q)
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qa[c], sy), ones);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), scv[c], a);
        }
        // horizontal sum
        let h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        let mut s = _mm_cvtss_f32(h);
        if dec.has_min {
            let bs = &q.bsum[b * 16..b * 16 + 16];
            for g in 0..16 {
                s -= dec.mn[g] * bs[g] as f32;
            }
        }
        acc[i] += s * q.d[b];
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// NORMANDY_F32_ACT=1: exact f32 activations everywhere (slow; to measure the 8-bit activation noise floor)
fn f32_activations() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("NORMANDY_F32_ACT").is_ok())
}

/// y (n x rows) = x (n x cols) * W^T on the CPU. Integer path where the type allows it.
pub fn matmul(w: &Weight, x: &[f32], n: usize, y: &mut [f32]) {
    let _p = crate::prof::scope(w.ty.name());
    #[cfg(target_arch = "x86_64")]
    let iq1_avx = matches!(w.ty, GType::IQ1_S | GType::IQ1_M) && has_avx2() && std::env::var("NORMANDY_NO_AVX").is_err();
    #[cfg(not(target_arch = "x86_64"))]
    let iq1_avx = false;
    if !(supported(w.ty) || iq1_avx) || w.cols % QK_K != 0 || f32_activations() {
        return crate::linalg::matmul_ref(w, x, n, y);
    }
    let xq: Vec<Q8> = (0..n).map(|i| quantize_q8(&x[i * w.cols..(i + 1) * w.cols])).collect();
    matmul_q8(w, &xq, y);
}

/// Same with already quantized activations (several weights sharing one input quantize it once).
pub fn matmul_q8(w: &Weight, xq: &[Q8], y: &mut [f32]) {
    let n = xq.len();
    let nb = w.cols / QK_K;
    let (bb, rb) = (w.ty.block_bytes(), w.row_bytes());
    let pool = crate::pool::pool();
    let chunk = (w.rows / (pool.threads() * 8)).clamp(4, 64);
    let n_items = w.rows.div_ceil(chunk);
    let yp = SendPtr(y.as_mut_ptr());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && std::env::var("NORMANDY_NO_AVX").is_err() {
            pool.run(n_items, &|it| {
                let yp = yp;
                unsafe { avx::rows(w, xq, it * chunk, ((it + 1) * chunk).min(w.rows), yp.0) };
            });
            return;
        }
    }
    pool.run(n_items, &|it| {
        let yp = yp;
        let mut dec = Dec::new();
        let mut acc = vec![0f32; n];
        for r in it * chunk..((it + 1) * chunk).min(w.rows) {
            let row = &w.data[r * rb..(r + 1) * rb];
            acc.iter_mut().for_each(|a| *a = 0.0);
            for b in 0..nb {
                decode(w.ty, &row[b * bb..(b + 1) * bb], &mut dec);
                block_dots(&dec, xq, b, &mut acc);
            }
            for i in 0..n {
                unsafe { *yp.0.add(i * w.rows + r) = acc[i] };
            }
        }
    });
}

/// exact f32 reference dot of a decoded block (tests)
pub fn dec_to_f32(d: &Dec, out: &mut [f32]) {
    for i in 0..256 {
        out[i] = d.sc[i / 16] * d.q[i] as f32 - if d.has_min { d.mn[i / 16] } else { 0.0 };
    }
    let _ = dot;
}

// ================================================================================================ AVX2 kernels
// Weights stay in registers. Per 32 values: magnitudes |q| (u8), signs (applied to the activations) and the integer
// sub-block scales as i16 lanes, so  sum_g s_g <q_g, x_g>  is maddubs + madd(scale) + add in int32; one float
// multiply-add per 256-block:  y += d * dx * isum  -  dmin * dx * sum_g m_g bsum_g.

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::*;
    use std::arch::x86_64::*;

    pub struct DecI {
        pub qa: [__m256i; 8],
        pub sg: [__m256i; 8],
        pub s16: [__m256i; 8],
        pub d: f32,
        pub mins: __m256i, // i16 x 16 (one per 16 values), only if has_min
        pub dmin: f32,
        pub has_min: bool,
    }

    /// i16 scales: values 0..15 of the 32 use a, 16..31 use b (two broadcasts + one blend)
    #[inline(always)]
    unsafe fn s2(a: i32, b: i32) -> __m256i {
        _mm256_blend_epi32::<0xF0>(_mm256_set1_epi16(a as i16), _mm256_set1_epi16(b as i16))
    }
    #[inline(always)]
    unsafe fn s1(a: i32) -> __m256i {
        _mm256_set1_epi16(a as i16)
    }

    /// 4 sign bytes (one per 8 values) -> 32 bytes of +1 / -1
    #[inline(always)]
    unsafe fn signs4(s: u32) -> __m256i {
        let v = _mm256_set1_epi32(s as i32);
        let idx = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                   2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let m = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(v, idx), bits), bits);
        _mm256_or_si256(m, _mm256_set1_epi8(1))
    }

    #[inline(always)]
    unsafe fn ksigns4(a: u32) -> u32 {
        *KSIGNS_IQ2XS.get_unchecked((a & 127) as usize) as u32
            | (*KSIGNS_IQ2XS.get_unchecked(((a >> 7) & 127) as usize) as u32) << 8
            | (*KSIGNS_IQ2XS.get_unchecked(((a >> 14) & 127) as usize) as u32) << 16
            | (*KSIGNS_IQ2XS.get_unchecked(((a >> 21) & 127) as usize) as u32) << 24
    }

    #[inline(always)]
    pub unsafe fn dec_iq2_xxs(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0) * 0.125;
        let p = b.as_ptr().add(2);
        for ib in 0..8 {
            let a0 = (p.add(8 * ib) as *const u32).read_unaligned();
            let a1 = (p.add(8 * ib + 4) as *const u32).read_unaligned();
            let sc = 2 * (a1 >> 28) as i32 + 1;
            o.s16[ib] = s1(sc);
            if nogather() {
                let t = IQ2XXS_GRID.as_ptr() as *const i64;
                let g = |k: u32| *t.add(((a0 >> (8 * k)) & 255) as usize);
                o.qa[ib] = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            } else {
                o.qa[ib] = _mm256_i32gather_epi64::<8>(IQ2XXS_GRID.as_ptr() as *const i64, _mm_cvtepu8_epi32(_mm_cvtsi32_si128(a0 as i32)));
            }
            o.sg[ib] = signs4(ksigns4(a1));
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq2_xs(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0) * 0.125;
        for ib in 0..8 {
            let sc = *b.get_unchecked(66 + ib) as i32;
            o.s16[ib] = s2(2 * (sc & 0xf) + 1, 2 * (sc >> 4) + 1);
            let q = (b.as_ptr().add(2 + 8 * ib) as *const u64).read_unaligned();
            if nogather() {
                let t = IQ2XS_GRID.as_ptr() as *const i64;
                let g = |k: u32| *t.add(((q >> (16 * k)) & 511) as usize);
                o.qa[ib] = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            } else {
                let qv = _mm_cvtepu16_epi32(_mm_loadl_epi64(b.as_ptr().add(2 + 8 * ib) as *const __m128i));
                o.qa[ib] = _mm256_i32gather_epi64::<8>(IQ2XS_GRID.as_ptr() as *const i64, _mm_and_si128(qv, _mm_set1_epi32(511)));
            }
            let sgn = |k: u32| *KSIGNS_IQ2XS.get_unchecked(((q >> (16 * k + 9)) & 127) as usize) as u32;
            o.sg[ib] = signs4(sgn(0) | sgn(1) << 8 | sgn(2) << 16 | sgn(3) << 24);
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq2_s(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0) * 0.125;
        let (qs, signs, qh, scales) = (b.as_ptr().add(2), b.as_ptr().add(34), b.as_ptr().add(66), b.as_ptr().add(74));
        for ib in 0..8 {
            let sc = *scales.add(ib) as i32;
            o.s16[ib] = s2(2 * (sc & 0xf) + 1, 2 * (sc >> 4) + 1);
            if nogather() {
                let t = IQ2S_GRID.as_ptr() as *const i64;
                let (l, h) = ((qs.add(4 * ib) as *const u32).read_unaligned(), *qh.add(ib) as u32);
                let g = |k: u32| *t.add((((l >> (8 * k)) & 255) | (((h >> (2 * k)) & 3) << 8)) as usize);
                o.qa[ib] = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
            } else {
                let lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((qs.add(4 * ib) as *const u32).read_unaligned() as i32));
                let hb = _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(*qh.add(ib) as i32), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300));
                o.qa[ib] = _mm256_i32gather_epi64::<8>(IQ2S_GRID.as_ptr() as *const i64, _mm_or_si128(lo, hb));
            }
            o.sg[ib] = signs4((signs.add(4 * ib) as *const u32).read_unaligned());
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq3_xxs(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0) * 0.25;
        let (qs, ss) = (b.as_ptr().add(2), b.as_ptr().add(66));
        for ib in 0..8 {
            let aux = (ss.add(4 * ib) as *const u32).read_unaligned();
            let sc = 2 * (aux >> 28) as i32 + 1;
            o.s16[ib] = s1(sc);
            if nogather() {
                let t = IQ3XXS_GRID.as_ptr() as *const i32;
                let q = qs.add(8 * ib);
                let g = |k: usize| *t.add(*q.add(k) as usize);
                o.qa[ib] = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            } else {
                let idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(8 * ib) as *const __m128i));
                o.qa[ib] = _mm256_i32gather_epi32::<4>(IQ3XXS_GRID.as_ptr() as *const i32, idx);
            }
            o.sg[ib] = signs4(ksigns4(aux));
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq3_s(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0);
        let (qs, qh, signs, scales) = (b.as_ptr().add(2), b.as_ptr().add(66), b.as_ptr().add(74), b.as_ptr().add(106));
        for ib in 0..8 {
            let s4 = (*scales.add(ib / 2) >> (4 * (ib % 2))) & 0xf;
            let sc = 1 + 2 * s4 as i32;
            o.s16[ib] = s1(sc);
            if nogather() {
                let t = IQ3S_GRID.as_ptr() as *const i32;
                let (q, h) = (qs.add(8 * ib), *qh.add(ib) as usize);
                let g = |k: usize| *t.add(*q.add(k) as usize | (((h >> k) & 1) << 8));
                o.qa[ib] = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
            } else {
                let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs.add(8 * ib) as *const __m128i));
                let hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(*qh.add(ib) as i32), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                          _mm256_set1_epi32(256));
                o.qa[ib] = _mm256_i32gather_epi32::<4>(IQ3S_GRID.as_ptr() as *const i32, _mm256_or_si256(lo, hb));
            }
            o.sg[ib] = signs4((signs.add(4 * ib) as *const u32).read_unaligned());
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq4_xs(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0);
        let sh = u16::from_le_bytes([b[2], b[3]]) as i32;
        let (sl, qs) = (b.as_ptr().add(4), b.as_ptr().add(8));
        let tbl = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m = _mm_set1_epi8(0x0f);
        for ib in 0..8 {
            let ls = ((*sl.add(ib / 2) as i32 >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            o.s16[ib] = s1(ls - 32);
            let v = _mm_loadu_si128(qs.add(16 * ib) as *const __m128i);
            let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(v, m));
            let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(v, 4), m));
            let q = _mm256_set_m128i(hi, lo);
            o.qa[ib] = _mm256_sign_epi8(q, q);
            o.sg[ib] = q;
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_q2_k(b: &[u8], o: &mut DecI) {
        let (scales, qs) = (b.as_ptr(), b.as_ptr().add(16));
        o.d = rd16(b, 80);
        o.dmin = rd16(b, 82);
        let m3 = _mm256_set1_epi8(3);
        for n in 0..2 {
            let v = _mm256_loadu_si256(qs.add(32 * n) as *const __m256i);
            for k in 0..4 {
                let c = 4 * n + k;
                let q = _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * k as i32)), m3);
                o.qa[c] = q;
                o.sg[c] = q;
                o.s16[c] = s2((*scales.add(2 * c) & 0xF) as i32, (*scales.add(2 * c + 1) & 0xF) as i32);
            }
        }
        let sc = _mm_loadu_si128(scales as *const __m128i);
        o.mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sc, 4), _mm_set1_epi8(0x0f)));
        o.has_min = true;
    }

    #[inline(always)]
    pub unsafe fn dec_q4_k(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0);
        o.dmin = rd16(b, 2);
        let scales = &b[4..16];
        let k4 = |j: usize| -> (u8, u8) {
            if j < 4 { (scales[j] & 63, scales[j + 4] & 63) } else {
                ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
            }
        };
        let qs = b.as_ptr().add(16);
        let m = _mm256_set1_epi8(0x0f);
        let mut mn = [0i16; 16];
        for j in 0..4 {
            let (sc1, m1) = k4(2 * j);
            let (sc2, m2) = k4(2 * j + 1);
            let v = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
            let lo = _mm256_and_si256(v, m);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
            o.qa[2 * j] = lo;
            o.sg[2 * j] = lo;
            o.qa[2 * j + 1] = hi;
            o.sg[2 * j + 1] = hi;
            o.s16[2 * j] = s1(sc1 as i32);
            o.s16[2 * j + 1] = s1(sc2 as i32);
            mn[4 * j] = m1 as i16;
            mn[4 * j + 1] = m1 as i16;
            mn[4 * j + 2] = m2 as i16;
            mn[4 * j + 3] = m2 as i16;
        }
        o.mins = _mm256_loadu_si256(mn.as_ptr() as *const __m256i);
        o.has_min = true;
    }

    /// Q5_K: Q4_K layout + qh[32] (bit ib of byte l = 5th bit of value l of sub-block ib), qs at 48
    #[inline(always)]
    pub unsafe fn dec_q5_k(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0);
        o.dmin = rd16(b, 2);
        let scales = &b[4..16];
        let k4 = |j: usize| -> (u8, u8) {
            if j < 4 { (scales[j] & 63, scales[j + 4] & 63) } else {
                ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
            }
        };
        let qh = _mm256_loadu_si256(b.as_ptr().add(16) as *const __m256i);
        let qs = b.as_ptr().add(48);
        let m = _mm256_set1_epi8(0x0f);
        let sixteen = _mm256_set1_epi8(16);
        let hb = |ib: i32| -> __m256i {
            let bit = _mm256_set1_epi8((1u8 << ib) as i8);
            _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bit), bit), sixteen)
        };
        let mut mn = [0i16; 16];
        for j in 0..4 {
            let (sc1, m1) = k4(2 * j);
            let (sc2, m2) = k4(2 * j + 1);
            let v = _mm256_loadu_si256(qs.add(32 * j) as *const __m256i);
            let lo = _mm256_or_si256(_mm256_and_si256(v, m), hb(2 * j as i32));
            let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m), hb(2 * j as i32 + 1));
            o.qa[2 * j] = lo;
            o.sg[2 * j] = lo;
            o.qa[2 * j + 1] = hi;
            o.sg[2 * j + 1] = hi;
            o.s16[2 * j] = s1(sc1 as i32);
            o.s16[2 * j + 1] = s1(sc2 as i32);
            mn[4 * j] = m1 as i16;
            mn[4 * j + 1] = m1 as i16;
            mn[4 * j + 2] = m2 as i16;
            mn[4 * j + 3] = m2 as i16;
        }
        o.mins = _mm256_loadu_si256(mn.as_ptr() as *const __m256i);
        o.has_min = true;
    }

    /// other types: scalar decode, integer scales recovered from the float ones
    #[inline(always)]
    /// IQ1: values 8 * grid (-1 / 0 / 1) + delta (+-1), block scale d / 8; qa = |v|, sg = v
    #[inline(always)]
    unsafe fn iq1_vals(g: __m256i, delta: __m256i, o: &mut DecI, ib: usize) {
        let g2 = _mm256_add_epi8(g, g);
        let g4 = _mm256_add_epi8(g2, g2);
        let v = _mm256_add_epi8(_mm256_add_epi8(g4, g4), delta);
        o.qa[ib] = _mm256_sign_epi8(v, v);
        o.sg[ib] = v;
    }

    #[inline(always)]
    pub unsafe fn dec_iq1_s(b: &[u8], o: &mut DecI) {
        o.d = rd16(b, 0) * 0.125;
        let (qs, qh) = (b.as_ptr().add(2), b.as_ptr().add(34));
        let t = IQ1S_GRID.as_ptr() as *const i64;
        for ib in 0..8 {
            let h = (qh.add(2 * ib) as *const u16).read_unaligned() as u32;
            let q = (qs.add(4 * ib) as *const u32).read_unaligned();
            let gi = |l: u32| *t.add((((q >> (8 * l)) & 255) | (((h >> (3 * l)) & 7) << 8)) as usize);
            let g = _mm256_set_epi64x(gi(3), gi(2), gi(1), gi(0));
            let delta = _mm256_set1_epi8(if h & 0x8000 != 0 { -1 } else { 1 });
            iq1_vals(g, delta, o, ib);
            o.s16[ib] = s1(2 * ((h >> 12) & 7) as i32 + 1);
        }
        o.has_min = false;
    }

    #[inline(always)]
    pub unsafe fn dec_iq1_m(b: &[u8], o: &mut DecI) {
        let sc = |i: usize| (b.as_ptr().add(48 + 2 * i) as *const u16).read_unaligned() as u32;
        let dh = (sc(0) >> 12) | ((sc(1) >> 8) & 0xf0) | ((sc(2) >> 4) & 0xf00) | (sc(3) & 0xf000);
        o.d = f16_to_f32(dh as u16) * 0.125;
        let (qs, qh) = (b.as_ptr(), b.as_ptr().add(32));
        let t = IQ1S_GRID.as_ptr() as *const i64;
        for ib in 0..8 {
            let q = (qs.add(4 * ib) as *const u32).read_unaligned();
            let (h0, h1) = (*qh.add(2 * ib) as u32, *qh.add(2 * ib + 1) as u32);
            let hb = |l: u32| if l < 2 { h0 } else { h1 };
            let gi = |l: u32| *t.add((((q >> (8 * l)) & 255) | (((hb(l) >> (4 * (l & 1))) & 7) << 8)) as usize);
            let g = _mm256_set_epi64x(gi(3), gi(2), gi(1), gi(0));
            let dl = |l: u32| -> i64 { if hb(l) & (if l & 1 == 1 { 0x80 } else { 0x08 }) != 0 { -1 } else { 0x0101010101010101 } };
            let delta = _mm256_set_epi64x(dl(3), dl(2), dl(1), dl(0));
            iq1_vals(g, delta, o, ib);
            let sv = sc(ib / 2);
            let sh = 6 * (ib as u32 & 1);
            o.s16[ib] = s2(2 * ((sv >> sh) & 7) as i32 + 1, 2 * ((sv >> (sh + 3)) & 7) as i32 + 1);
        }
        o.has_min = false;
    }

    pub unsafe fn dec_generic(t: GType, b: &[u8], o: &mut DecI, tmp: &mut Dec) {
        decode(t, b, tmp);
        let (d, dmin) = match t {
            GType::Q6_K => (rd16(b, 208), 0.0),
            GType::Q3_K => (rd16(b, 108), 0.0),
            GType::Q5_K => (rd16(b, 0), rd16(b, 2)),
            _ => unreachable!(),
        };
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        for c in 0..8 {
            let q = _mm256_loadu_si256(tmp.q.as_ptr().add(32 * c) as *const __m256i);
            o.qa[c] = _mm256_sign_epi8(q, q);
            o.sg[c] = q;
            o.s16[c] = s2((tmp.sc[2 * c] * inv).round() as i32, (tmp.sc[2 * c + 1] * inv).round() as i32);
        }
        o.d = d;
        o.dmin = dmin;
        o.has_min = tmp.has_min;
        if tmp.has_min {
            let invm = if dmin != 0.0 { 1.0 / dmin } else { 0.0 };
            let mut mn = [0i16; 16];
            for g in 0..16 {
                mn[g] = (tmp.mn[g] * invm).round() as i16;
            }
            o.mins = _mm256_loadu_si256(mn.as_ptr() as *const __m256i);
        }
    }

    #[inline(always)]
    unsafe fn hsum_i32(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }

    #[inline(always)]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// several tokens: decoded weights stay in registers for 4 tokens at a time, accumulation as float vectors
    /// (one horizontal sum per row instead of per block)
    #[inline(always)]
    pub unsafe fn dots_v(o: &DecI, xq: &[Q8], b: usize, acc: &mut [__m256]) {
        let n = xq.len();
        let mut t0 = 0;
        while t0 + 4 <= n {
            let x: [*const i8; 4] = [0, 1, 2, 3].map(|j| xq[t0 + j].qs.as_ptr().add(b * QK_K));
            let mut a = [_mm256_setzero_si256(); 4];
            for c in 0..8 {
                let (qa, sg, sc) = (o.qa[c], o.sg[c], o.s16[c]);
                for j in 0..4 {
                    let xv = _mm256_loadu_si256(x[j].add(32 * c) as *const __m256i);
                    a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(xv, sg)), sc));
                }
            }
            for j in 0..4 {
                let q = &xq[t0 + j];
                let dx = *q.d.get_unchecked(b);
                let mut v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a[j]), _mm256_set1_ps(o.d * dx), acc[t0 + j]);
                if o.has_min {
                    let bs = _mm256_loadu_si256(q.bsum16.as_ptr().add(b * 16) as *const __m256i);
                    v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(o.mins, bs)), _mm256_set1_ps(o.dmin * dx), v);
                }
                acc[t0 + j] = v;
            }
            t0 += 4;
        }
        for t in t0..n {
            let q = &xq[t];
            let x = q.qs.as_ptr().add(b * QK_K);
            let mut a = _mm256_setzero_si256();
            for c in 0..8 {
                let xv = _mm256_loadu_si256(x.add(32 * c) as *const __m256i);
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(o.qa[c], _mm256_sign_epi8(xv, o.sg[c])), o.s16[c]));
            }
            let dx = *q.d.get_unchecked(b);
            let mut v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(o.d * dx), acc[t]);
            if o.has_min {
                let bs = _mm256_loadu_si256(q.bsum16.as_ptr().add(b * 16) as *const __m256i);
                v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(o.mins, bs)), _mm256_set1_ps(o.dmin * dx), v);
            }
            acc[t] = v;
        }
    }

    #[inline(always)]
    pub unsafe fn dots(o: &DecI, xq: &[Q8], b: usize, acc: &mut [f32]) {
        for (i, q) in xq.iter().enumerate() {
            let x = q.qs.as_ptr().add(b * QK_K);
            let mut a = _mm256_setzero_si256();
            for c in 0..8 {
                let xv = _mm256_loadu_si256(x.add(32 * c) as *const __m256i);
                let p16 = _mm256_maddubs_epi16(o.qa[c], _mm256_sign_epi8(xv, o.sg[c]));
                a = _mm256_add_epi32(a, _mm256_madd_epi16(p16, o.s16[c]));
            }
            let dx = *q.d.get_unchecked(b);
            let mut s = o.d * hsum_i32(a) as f32;
            if o.has_min {
                let bs = _mm256_loadu_si256(q.bsum16.as_ptr().add(b * 16) as *const __m256i);
                s -= o.dmin * hsum_i32(_mm256_madd_epi16(o.mins, bs)) as f32;
            }
            *acc.get_unchecked_mut(i) += s * dx;
        }
    }

    /// grid lookups by scalar loads instead of AVX2 gathers (slow on AMD Zen)
    #[inline(always)]
    fn nogather() -> bool {
        static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *M.get_or_init(|| std::env::var("NORMANDY_GATHER").map(|v| v == "0").unwrap_or(true))
    }

    /// microbenchmark switch (NORMANDY_KB_MODE): 0 normal, 1 decode only, 2 dot only
    fn kb_mode() -> u8 {
        static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *M.get_or_init(|| std::env::var("NORMANDY_KB_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
    }

    /// rows r0..r1 of one weight for all activation rows; the decoder is specialised per quant type
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows(w: &Weight, xq: &[Q8], r0: usize, r1: usize, y: *mut f32) {
        let n = xq.len();
        let nb = w.cols / QK_K;
        let (bb, rb) = (w.ty.block_bytes(), w.row_bytes());
        let mut o = DecI { qa: [_mm256_setzero_si256(); 8], sg: [_mm256_setzero_si256(); 8], s16: [_mm256_setzero_si256(); 8],
                           d: 0.0, mins: _mm256_setzero_si256(), dmin: 0.0, has_min: false };
        let mut tmp = Dec::new();
        let mut acc = vec![0f32; n];
        let mut vacc = vec![_mm256_setzero_ps(); n];
        let mode = kb_mode();
        macro_rules! go {
            ($dec:expr) => {
                for r in r0..r1 {
                    let row = w.data.as_ptr().add(r * rb);
                    if n >= 4 {
                        vacc.iter_mut().for_each(|a| *a = _mm256_setzero_ps());
                        for b in 0..nb {
                            $dec(std::slice::from_raw_parts(row.add(b * bb), bb), &mut o);
                            dots_v(&o, xq, b, &mut vacc);
                        }
                        for i in 0..n {
                            *y.add(i * w.rows + r) = hsum_ps(vacc[i]);
                        }
                        continue;
                    }
                    acc.iter_mut().for_each(|a| *a = 0.0);
                    for b in 0..nb {
                        if mode != 2 || b == 0 {
                            $dec(std::slice::from_raw_parts(row.add(b * bb), bb), &mut o);
                        }
                        if mode != 1 {
                            dots(&o, xq, b, &mut acc);
                        }
                    }
                    for i in 0..n {
                        *y.add(i * w.rows + r) = acc[i];
                    }
                }
            };
        }
        match w.ty {
            GType::IQ2_XXS => go!(|b, o| dec_iq2_xxs(b, o)),
            GType::IQ2_XS => go!(|b, o| dec_iq2_xs(b, o)),
            GType::IQ2_S => go!(|b, o| dec_iq2_s(b, o)),
            GType::IQ3_XXS => go!(|b, o| dec_iq3_xxs(b, o)),
            GType::IQ3_S => go!(|b, o| dec_iq3_s(b, o)),
            GType::IQ4_XS => go!(|b, o| dec_iq4_xs(b, o)),
            GType::Q2_K => go!(|b, o| dec_q2_k(b, o)),
            GType::Q4_K => go!(|b, o| dec_q4_k(b, o)),
            GType::Q5_K => go!(|b, o| dec_q5_k(b, o)),
            GType::IQ1_S => go!(|b, o| dec_iq1_s(b, o)),
            GType::IQ1_M => go!(|b, o| dec_iq1_m(b, o)),
            t => go!(|b, o| dec_generic(t, b, o, &mut tmp)),
        }
    }
}

/// Routed MoE experts on the CPU (expert weights in host memory): for every token t the sum over its k experts of
/// w * down(silu(gate(h_t)) * up(h_t)). ge / ue: [E * fe rows, d cols], de: [E * d rows, fe cols].
/// All experts of a layer run in two thread-pool jobs (gate + up rows, then down rows).
pub fn moe_experts(ge: &Weight, ue: &Weight, de: &Weight, h: &[f32], n: usize, d: usize, fe: usize, ids: &[usize], wts: &[f32], k: usize) -> Vec<f32> {
    let _p = crate::prof::scope("moe experts (CPU)");
    let n_exp = ge.rows / fe;
    let mut toks: Vec<Vec<(usize, f32)>> = vec![vec![]; n_exp];
    for t in 0..n {
        for j in 0..k {
            toks[ids[t * k + j]].push((t, wts[t * k + j]));
        }
    }
    let active: Vec<usize> = (0..n_exp).filter(|&e| !toks[e].is_empty()).collect();
    let view = |w: &Weight, e: usize, rows: usize| -> Weight {
        let rb = w.row_bytes();
        Weight { ty: w.ty, rows, cols: w.cols, data: &w.data[e * rows * rb..(e + 1) * rows * rb] }
    };
    #[cfg(target_arch = "x86_64")]
    let fast = has_avx2() && std::env::var("NORMANDY_NO_AVX").is_err() && supported_avx(ge.ty) && supported_avx(de.ty) && d % QK_K == 0 && fe % QK_K == 0;
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    let mut out = vec![0f32; n * d];
    if !fast {
        for &e in &active {
            let tl = &toks[e];
            let m = tl.len();
            let mut x = vec![0f32; m * d];
            for (i, &(t, _)) in tl.iter().enumerate() {
                x[i * d..(i + 1) * d].copy_from_slice(&h[t * d..(t + 1) * d]);
            }
            let (mut g, mut u) = (vec![0f32; m * fe], vec![0f32; m * fe]);
            matmul(&view(ge, e, fe), &x, m, &mut g);
            matmul(&view(ue, e, fe), &x, m, &mut u);
            for i in 0..m * fe {
                g[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
            }
            let mut y = vec![0f32; m * d];
            matmul(&view(de, e, d), &g, m, &mut y);
            for (i, &(t, w)) in tl.iter().enumerate() {
                for c in 0..d {
                    out[t * d + c] += w * y[i * d + c];
                }
            }
        }
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let tr = std::env::var("NORMANDY_TRACE").is_ok();
        let t0 = std::time::Instant::now();
        let hq: Vec<Q8> = (0..n).map(|t| quantize_q8(&h[t * d..(t + 1) * d])).collect();
        let xq: Vec<Vec<Q8>> = active.iter().map(|&e| toks[e].iter().map(|&(t, _)| hq[t].clone()).collect()).collect();
        let gv: Vec<Weight> = active.iter().map(|&e| view(ge, e, fe)).collect();
        let uv: Vec<Weight> = active.iter().map(|&e| view(ue, e, fe)).collect();
        let dvw: Vec<Weight> = active.iter().map(|&e| view(de, e, d)).collect();
        // gate + up: items (expert index, which, row chunk)
        const CH: usize = 64;
        let mut g: Vec<Vec<f32>> = active.iter().map(|&e| vec![0f32; toks[e].len() * fe]).collect();
        let mut u: Vec<Vec<f32>> = active.iter().map(|&e| vec![0f32; toks[e].len() * fe]).collect();
        let gp: Vec<SendPtr> = g.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let up: Vec<SendPtr> = u.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let per = fe.div_ceil(CH);
        let pool = crate::pool::pool();
        if n <= 4 && std::env::var("NORMANDY_MOE_OLD").is_err() {
            // decode (1-4 tokens): two passes instead of four. Pass 1: gate + up; the thread that finishes an expert's
            // last chunk computes its activation. Pass 2: by slices of output rows, every expert's down rows, weighted
            // straight into the output (the slices are disjoint, so no combine pass and no per-expert buffers).
            use std::sync::atomic::{AtomicUsize, Ordering};
            let done: Vec<AtomicUsize> = (0..active.len()).map(|_| AtomicUsize::new(0)).collect();
            let aq: Vec<std::sync::OnceLock<Vec<Q8>>> = (0..active.len()).map(|_| std::sync::OnceLock::new()).collect();
            pool.run(active.len() * 2 * per, &|it| {
                let (ai, rest) = (it / (2 * per), it % (2 * per));
                let (which, c) = (rest / per, rest % per);
                let (w, y) = if which == 0 { (&gv[ai], gp[ai].0) } else { (&uv[ai], up[ai].0) };
                unsafe { avx::rows(w, &xq[ai], c * CH, ((c + 1) * CH).min(fe), y) };
                if done[ai].fetch_add(1, Ordering::AcqRel) + 1 == 2 * per {
                    let m = xq[ai].len();
                    let (gg, uu) = unsafe { (std::slice::from_raw_parts(gp[ai].0, m * fe), std::slice::from_raw_parts(up[ai].0, m * fe)) };
                    let v: Vec<Q8> = (0..m).map(|i| {
                        let a: Vec<f32> = (0..fe).map(|c| { let x = gg[i * fe + c]; x / (1.0 + (-x).exp()) * uu[i * fe + c] }).collect();
                        quantize_q8(&a)
                    }).collect();
                    let _ = aq[ai].set(v);
                }
            });
            const CD: usize = 32;
            let op = SendPtr(out.as_mut_ptr());
            pool.run(d.div_ceil(CD), &|c| {
                let op = op;
                let (r0, r1) = (c * CD, ((c + 1) * CD).min(d));
                let mut y = vec![0f32; 4 * d];
                for (ai, &e) in active.iter().enumerate() {
                    let q = aq[ai].get().expect("expert activation");
                    unsafe { avx::rows(&dvw[ai], q, r0, r1, y.as_mut_ptr()) };
                    for (i, &(t, w)) in toks[e].iter().enumerate() {
                        let o = unsafe { std::slice::from_raw_parts_mut(op.0.add(t * d), d) };
                        for r in r0..r1 {
                            o[r] += w * y[i * d + r];
                        }
                    }
                }
            });
            if tr {
                eprintln!("[trace] moe_experts n={n} (2-pass): {:.1?}", t0.elapsed());
            }
            return out;
        }
        pool.run(active.len() * 2 * per, &|it| {
            let (ai, rest) = (it / (2 * per), it % (2 * per));
            let (which, c) = (rest / per, rest % per);
            let (w, y) = if which == 0 { (&gv[ai], gp[ai].0) } else { (&uv[ai], up[ai].0) };
            unsafe { avx::rows(w, &xq[ai], c * CH, ((c + 1) * CH).min(fe), y) };
        });
        let t1 = std::time::Instant::now();
        // silu(gate) * up, quantized per token row
        let aq: Vec<Vec<Q8>> = {
            let slots: Vec<std::sync::Mutex<Vec<Q8>>> = (0..active.len()).map(|_| std::sync::Mutex::new(vec![])).collect();
            pool.run(active.len(), &|ai| {
                let m = xq[ai].len();
                let v: Vec<Q8> = (0..m).map(|i| {
                    let a: Vec<f32> = (0..fe).map(|c| { let x = g[ai][i * fe + c]; x / (1.0 + (-x).exp()) * u[ai][i * fe + c] }).collect();
                    quantize_q8(&a)
                }).collect();
                *slots[ai].lock().unwrap() = v;
            });
            slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
        };
        let t2 = std::time::Instant::now();
        // down
        let mut y: Vec<Vec<f32>> = active.iter().map(|&e| vec![0f32; toks[e].len() * d]).collect();
        let yp: Vec<SendPtr> = y.iter_mut().map(|v| SendPtr(v.as_mut_ptr())).collect();
        let perd = d.div_ceil(CH);
        pool.run(active.len() * perd, &|it| {
            let (ai, c) = (it / perd, it % perd);
            unsafe { avx::rows(&dvw[ai], &aq[ai], c * CH, ((c + 1) * CH).min(d), yp[ai].0) };
        });
        let t3 = std::time::Instant::now();
        // combine: token t's experts (in column slices, so the threads write disjoint ranges)
        let mut slot_of: Vec<Vec<(usize, usize, f32)>> = vec![vec![]; n]; // per token: (active index, row, weight)
        for (ai, &e) in active.iter().enumerate() {
            for (i, &(t, w)) in toks[e].iter().enumerate() {
                slot_of[t].push((ai, i, w));
            }
        }
        let op = SendPtr(out.as_mut_ptr());
        pool.run(n, &|t| {
            let op = op;
            let o = unsafe { std::slice::from_raw_parts_mut(op.0.add(t * d), d) };
            for &(ai, i, w) in &slot_of[t] {
                let yr = &y[ai][i * d..(i + 1) * d];
                for c in 0..d {
                    o[c] += w * yr[c];
                }
            }
        });
        if tr && n > 1 {
            eprintln!("[trace] moe_experts n={n}: gate/up {:.1?}, act {:.1?}, down {:.1?}, combine {:.1?}", t1 - t0, t2 - t1, t3 - t2, t3.elapsed());
        }
    }
    out
}

fn supported_avx(t: GType) -> bool {
    supported(t) || matches!(t, GType::IQ1_S | GType::IQ1_M)
}
