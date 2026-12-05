//! GGUF tensor types and exact reference dequantization (bit-identical to ggml's `dequantize_row_*`).
//!
//! The fast paths (fused dot products, GPU kernels) are checked against these functions.

pub mod tables;

use tables::*;

pub const QK_K: usize = 256;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GType {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q5_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
}

impl GType {
    pub fn from_id(id: u32) -> Option<GType> {
        use GType::*;
        Some(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            6 => Q5_0,
            8 => Q8_0,
            10 => Q2_K,
            11 => Q3_K,
            12 => Q4_K,
            13 => Q5_K,
            14 => Q6_K,
            16 => IQ2_XXS,
            17 => IQ2_XS,
            18 => IQ3_XXS,
            19 => IQ1_S,
            20 => IQ4_NL,
            21 => IQ3_S,
            22 => IQ2_S,
            23 => IQ4_XS,
            29 => IQ1_M,
            30 => BF16,
            _ => return None,
        })
    }

    /// values per block
    pub fn block_elems(self) -> usize {
        use GType::*;
        match self {
            F32 | F16 | BF16 => 1,
            Q8_0 | Q4_0 | Q5_0 | IQ4_NL => 32,
            _ => QK_K,
        }
    }

    /// bytes per block
    pub fn block_bytes(self) -> usize {
        use GType::*;
        match self {
            F32 => 4,
            F16 | BF16 => 2,
            Q8_0 => 34,
            Q4_0 => 18,
            Q5_0 => 22,
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            IQ1_S => 50,
            IQ1_M => 56,
            IQ2_XXS => 66,
            IQ2_XS => 74,
            IQ2_S => 82,
            IQ3_XXS => 98,
            IQ3_S => 110,
            IQ4_NL => 18,
            IQ4_XS => 136,
        }
    }

    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_elems() * self.block_bytes()
    }

    pub fn bits_per_weight(self) -> f32 {
        self.block_bytes() as f32 * 8.0 / self.block_elems() as f32
    }

    pub fn name(self) -> &'static str {
        use GType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            BF16 => "BF16",
            Q8_0 => "Q8_0",
            Q4_0 => "Q4_0",
            Q5_0 => "Q5_0",
            Q2_K => "Q2_K",
            Q3_K => "Q3_K",
            Q4_K => "Q4_K",
            Q5_K => "Q5_K",
            Q6_K => "Q6_K",
            IQ1_S => "IQ1_S",
            IQ1_M => "IQ1_M",
            IQ2_XXS => "IQ2_XXS",
            IQ2_XS => "IQ2_XS",
            IQ2_S => "IQ2_S",
            IQ3_XXS => "IQ3_XXS",
            IQ3_S => "IQ3_S",
            IQ4_NL => "IQ4_NL",
            IQ4_XS => "IQ4_XS",
        }
    }
}

// ---------------------------------------------------------------------------------------------- f16 / bf16

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2: u32 = 113;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn rd16(b: &[u8], o: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]))
}

#[inline]
fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn grid8(g: u64, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

#[inline]
fn grid4(g: u32, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

#[inline]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------------------------- k-quants

fn dq_q8_0(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    for j in 0..32 {
        out[j] = (b[2 + j] as i8) as f32 * d;
    }
}

fn dq_q4_0(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    for j in 0..16 {
        out[j] = ((b[2 + j] & 0x0f) as i32 - 8) as f32 * d;
        out[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
    }
}

fn dq_q5_0(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    for j in 0..16 {
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        out[j] = ((((b[6 + j] & 0x0f) as u32) | xh0) as i32 - 16) as f32 * d;
        out[j + 16] = ((((b[6 + j] >> 4) as u32) | xh1) as i32 - 16) as f32 * d;
    }
}

fn dq_q2_k(b: &[u8], out: &mut [f32]) {
    let scales = &b[0..16];
    let qs = &b[16..80];
    let d = rd16(b, 80);
    let min = rd16(b, 82);
    let (mut y, mut is, mut qo) = (0, 0, 0);
    for _n in 0..2 {
        let mut shift = 0;
        for _j in 0..4 {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = min * (sc >> 4) as f32;
                for l in 0..16 {
                    out[y] = dl * ((qs[qo + l + 16 * half] >> shift) & 3) as f32 - ml;
                    y += 1;
                }
            }
            shift += 2;
        }
        qo += 32;
    }
}

fn dq_q3_k(b: &[u8], out: &mut [f32]) {
    let hm = &b[0..32];
    let qs = &b[32..96];
    let sc_raw = &b[96..108];
    let d_all = rd16(b, 108);
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let mut aux = [u32le(sc_raw, 0), u32le(sc_raw, 4), u32le(sc_raw, 8), 0];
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
    let (mut y, mut is, mut qo, mut m) = (0, 0, 0, 1u8);
    for _n in 0..2 {
        let mut shift = 0;
        for _j in 0..4 {
            for half in 0..2 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let li = l + 16 * half;
                    let q = ((qs[qo + li] >> shift) & 3) as i32 - if hm[li] & m != 0 { 0 } else { 4 };
                    out[y] = dl * q as f32;
                    y += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
        qo += 32;
    }
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn dq_q4_k(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let min = rd16(b, 2);
    let scales = &b[4..16];
    let qs = &b[16..144];
    for j in 0..4 {
        let (sc, m) = scale_min_k4(2 * j, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = scale_min_k4(2 * j + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            out[64 * j + l] = d1 * (qs[32 * j + l] & 0xF) as f32 - m1;
            out[64 * j + 32 + l] = d2 * (qs[32 * j + l] >> 4) as f32 - m2;
        }
    }
}

fn dq_q5_k(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let min = rd16(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in 0..4 {
        let (sc, m) = scale_min_k4(2 * j, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        let (sc, m) = scale_min_k4(2 * j + 1, scales);
        let (d2, m2) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
            let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
            out[64 * j + l] = d1 * ((qs[32 * j + l] & 0xF) as i32 + h1) as f32 - m1;
            out[64 * j + 32 + l] = d2 * ((qs[32 * j + l] >> 4) as i32 + h2) as f32 - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn dq_q6_k(b: &[u8], out: &mut [f32]) {
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = rd16(b, 208);
    for n in 0..2 {
        let (qlo, qho, sco, yo) = (64 * n, 32 * n, 8 * n, 128 * n);
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[qlo + l] & 0xF) | ((qh[qho + l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) as i32 - 32;
            out[yo + l] = d * (sc[sco + is] as i8) as f32 * q1 as f32;
            out[yo + l + 32] = d * (sc[sco + is + 2] as i8) as f32 * q2 as f32;
            out[yo + l + 64] = d * (sc[sco + is + 4] as i8) as f32 * q3 as f32;
            out[yo + l + 96] = d * (sc[sco + is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

// ---------------------------------------------------------------------------------------------- i-quants

fn dq_iq2_xxs(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qs = &b[2..66];
    for ib in 0..8 {
        let a0 = u32le(qs, 8 * ib);
        let a1 = u32le(qs, 8 * ib + 4);
        let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
        let idx = a0.to_le_bytes();
        for l in 0..4 {
            let g = IQ2XXS_GRID[idx[l] as usize];
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                out[32 * ib + 8 * l + j] = db * grid8(g, j) as f32 * sign(signs, j);
            }
        }
    }
}

fn dq_iq2_xs(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let scales = &b[66..74];
    for ib in 0..8 {
        let db = [d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
        for l in 0..4 {
            let q = u16le(b, 2 + 2 * (4 * ib + l));
            let g = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            for j in 0..8 {
                out[32 * ib + 8 * l + j] = db[l / 2] * grid8(g, j) as f32 * sign(signs, j);
            }
        }
    }
}

fn dq_iq2_s(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qs = &b[2..34];
    let signs = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib in 0..8 {
        let db = [d * (0.5 + (scales[ib] & 0xf) as f32) * 0.25, d * (0.5 + (scales[ib] >> 4) as f32) * 0.25];
        for l in 0..4 {
            let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
            let g = IQ2S_GRID[idx];
            let s = signs[4 * ib + l];
            for j in 0..8 {
                out[32 * ib + 8 * l + j] = db[l / 2] * grid8(g, j) as f32 * sign(s, j);
            }
        }
    }
}

fn dq_iq3_xxs(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qs = &b[2..66];
    let ss = &b[66..98];
    for ib in 0..8 {
        let aux = u32le(ss, 4 * ib);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize];
            let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize];
            for j in 0..4 {
                out[32 * ib + 8 * l + j] = db * grid4(g1, j) as f32 * sign(signs, j);
                out[32 * ib + 8 * l + j + 4] = db * grid4(g2, j) as f32 * sign(signs, j + 4);
            }
        }
    }
}

fn dq_iq3_s(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    let mut y = 0;
    for ib2 in 0..4 {
        let dbs = [d * (1 + 2 * (scales[ib2] & 0xf) as i32) as f32, d * (1 + 2 * (scales[ib2] >> 4) as i32) as f32];
        for half in 0..2 {
            let ib = 2 * ib2 + half;
            let h = qh[ib] as usize;
            for l in 0..4 {
                let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                let s = signs[4 * ib + l];
                for j in 0..4 {
                    out[y + j] = dbs[half] * grid4(g1, j) as f32 * sign(s, j);
                    out[y + j + 4] = dbs[half] * grid4(g2, j) as f32 * sign(s, j + 4);
                }
                y += 8;
            }
        }
    }
}

fn dq_iq1_s(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let qs = &b[2..34];
    for ib in 0..8 {
        let qh = u16le(b, 34 + 2 * ib) as usize;
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let g = IQ1S_GRID[qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8)];
            for j in 0..8 {
                out[32 * ib + 8 * l + j] = dl * (grid8(g, j) as i8 as f32 + delta);
            }
        }
    }
}

fn dq_iq1_m(b: &[u8], out: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
    let scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16_to_f32(scale);
    for ib in 0..8 {
        let s = sc[ib / 2] as usize;
        let dl1 = d * (2 * ((s >> (6 * (ib % 2))) & 7) + 1) as f32;
        let dl2 = d * (2 * ((s >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
        let (h0, h1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
        let q = &qs[4 * ib..4 * ib + 4];
        let idx = [q[0] as usize | ((h0 << 8) & 0x700), q[1] as usize | ((h0 << 4) & 0x700),
                   q[2] as usize | ((h1 << 8) & 0x700), q[3] as usize | ((h1 << 4) & 0x700)];
        let delta = [if h0 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA }, if h0 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                     if h1 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA }, if h1 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA }];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let g = IQ1S_GRID[idx[l]];
            for j in 0..8 {
                out[32 * ib + 8 * l + j] = dl * (grid8(g, j) as i8 as f32 + delta[l]);
            }
        }
    }
}

fn dq_iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    for j in 0..16 {
        out[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
        out[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
    }
}

fn dq_iq4_xs(b: &[u8], out: &mut [f32]) {
    let d = rd16(b, 0);
    let scales_h = u16le(b, 2) as i32;
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] as i32 >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            out[32 * ib + j] = dl * KVALUES_IQ4NL[(qs[16 * ib + j] & 0xf) as usize] as f32;
            out[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(qs[16 * ib + j] >> 4) as usize] as f32;
        }
    }
}

/// Dequantizes exactly one block (`block_elems()` values).
pub fn dequant_block(t: GType, b: &[u8], out: &mut [f32]) {
    use GType::*;
    match t {
        F32 => out[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        F16 => out[0] = rd16(b, 0),
        BF16 => out[0] = bf16_to_f32(u16le(b, 0)),
        Q8_0 => dq_q8_0(b, out),
        Q4_0 => dq_q4_0(b, out),
        Q5_0 => dq_q5_0(b, out),
        Q2_K => dq_q2_k(b, out),
        Q3_K => dq_q3_k(b, out),
        Q4_K => dq_q4_k(b, out),
        Q5_K => dq_q5_k(b, out),
        Q6_K => dq_q6_k(b, out),
        IQ1_S => dq_iq1_s(b, out),
        IQ1_M => dq_iq1_m(b, out),
        IQ2_XXS => dq_iq2_xxs(b, out),
        IQ2_XS => dq_iq2_xs(b, out),
        IQ2_S => dq_iq2_s(b, out),
        IQ3_XXS => dq_iq3_xxs(b, out),
        IQ3_S => dq_iq3_s(b, out),
        IQ4_NL => dq_iq4_nl(b, out),
        IQ4_XS => dq_iq4_xs(b, out),
    }
}

/// Dequantizes `out.len()` values (a multiple of the block size) from `src`.
pub fn dequant_row(t: GType, src: &[u8], out: &mut [f32]) {
    match t {
        GType::F32 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GType::BF16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        _ => {
            let (be, bb) = (t.block_elems(), t.block_bytes());
            for (blk, o) in src.chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
                dequant_block(t, blk, o);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ quantization

fn f32_to_f16_bits(f: f32) -> u16 {
    // round to nearest even (normal range; tiny values flush to zero, which a scale never needs)
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        // subnormal: k * 2^-24
        let k = (f.abs() as f64 * 16777216.0).round_ties_even() as u32;
        return sign | k.min(0x400) as u16;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut h = (sign as u32) | ((exp as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    h as u16
}

fn nearest_int(f: f32) -> i32 {
    f.round_ties_even() as i32
}

/// ggml make_qx_quants (rmse_type 1: weights x^2): scale of a group and its levels L (+nmax offset)
fn make_qx_quants(x: &[f32], nmax: i32, l: &mut [i8]) -> f32 {
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax < 1e-15 {
        l.iter_mut().for_each(|v| *v = 0);
        return 0.0;
    }
    let lv = |iscale: f32, v: f32| nearest_int(iscale * v).clamp(-nmax, nmax - 1);
    let mut iscale = -(nmax as f32) / max;
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for (i, &v) in x.iter().enumerate() {
        let q = lv(iscale, v);
        l[i] = (q + nmax) as i8;
        let w = v * v;
        sumlx += w * v * q as f32;
        suml2 += w * (q * q) as f32;
    }
    let mut scale = if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        let (mut sx, mut s2) = (0f32, 0f32);
        for &v in x {
            let q = lv(iscale, v);
            let w = v * v;
            sx += w * v * q as f32;
            s2 += w * (q * q) as f32;
        }
        if s2 > 0.0 && sx * sx > best * s2 {
            for (i, &v) in x.iter().enumerate() {
                l[i] = (lv(iscale, v) + nmax) as i8;
            }
            scale = sx / s2;
            best = scale * sx;
        }
    }
    scale
}

/// f32 row(s) (a multiple of 256 values) -> Q6_K blocks (ggml quantize_row_q6_K_ref)
pub fn quantize_q6_k(x: &[f32]) -> Vec<u8> {
    assert!(x.len() % 256 == 0);
    let mut out = Vec::with_capacity(x.len() / 256 * 210);
    let mut l = [0i8; 256];
    for xb in x.chunks_exact(256) {
        let mut scales = [0f32; 16];
        let (mut max_scale, mut max_abs) = (0f32, 0f32);
        for ib in 0..16 {
            let s = make_qx_quants(&xb[16 * ib..16 * ib + 16], 32, &mut l[16 * ib..16 * ib + 16]);
            scales[ib] = s;
            if s.abs() > max_abs {
                max_abs = s.abs();
                max_scale = s;
            }
        }
        let mut blk = [0u8; 210];
        if max_abs < 1e-15 {
            out.extend_from_slice(&blk);
            continue;
        }
        let iscale = -128.0 / max_scale;
        let dh = f32_to_f16_bits(1.0 / iscale);
        let d = f16_to_f32(dh);
        let mut sc = [0i8; 16];
        for ib in 0..16 {
            sc[ib] = nearest_int(iscale * scales[ib]).min(127) as i8;
        }
        let mut lq = [0u8; 256];
        for j in 0..16 {
            let dj = d * sc[j] as f32;
            if dj == 0.0 {
                for ii in 0..16 {
                    lq[16 * j + ii] = l[16 * j + ii] as u8;
                }
                continue;
            }
            for ii in 0..16 {
                let q = nearest_int(xb[16 * j + ii] / dj).clamp(-32, 31);
                lq[16 * j + ii] = (q + 32) as u8;
            }
        }
        let (ql, rest) = blk.split_at_mut(128);
        let (qh, rest) = rest.split_at_mut(64);
        for (h, j) in (0..256).step_by(128).enumerate() {
            for li in 0..32 {
                let (q1, q2, q3, q4) = (lq[j + li], lq[j + li + 32], lq[j + li + 64], lq[j + li + 96]);
                ql[h * 64 + li] = (q1 & 0xf) | ((q3 & 0xf) << 4);
                ql[h * 64 + li + 32] = (q2 & 0xf) | ((q4 & 0xf) << 4);
                qh[h * 32 + li] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        for ib in 0..16 {
            rest[ib] = sc[ib] as u8;
        }
        rest[16..18].copy_from_slice(&dh.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

#[cfg(test)]
mod qtest {
    use super::*;
    #[test]
    fn q6k_roundtrip() {
        let mut s = 12345u64;
        let x: Vec<f32> = (0..1024).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2 }).collect();
        let q = quantize_q6_k(&x);
        assert_eq!(q.len(), 4 * 210);
        let mut y = vec![0f32; 1024];
        dequant_row(GType::Q6_K, &q, &mut y);
        let err: f32 = x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / x.iter().map(|a| a * a).sum::<f32>();
        assert!(err.sqrt() < 0.02, "relative rms error {}", err.sqrt());
    }
}
