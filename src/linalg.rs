//! Weight matrices (borrowed from the GGUF mapping) and the CPU matmul.

use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{self, GType};

/// A weight matrix `rows x cols` (ggml: ne0 = cols is contiguous) in its GGUF type.
#[derive(Clone, Copy)]
pub struct Weight {
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'static [u8],
}

impl Weight {
    pub fn from(g: &'static Gguf, t: &TensorInfo) -> Weight {
        Weight { ty: t.ty, rows: t.rows(), cols: t.cols(), data: g.data(t) }
    }
    pub fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols)
    }
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        quant::dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], &mut out[..self.cols]);
    }
    /// whole tensor as f32 (small tensors: norms, biases, conv kernels)
    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.row(r, &mut v[r * self.cols..(r + 1) * self.cols]);
        }
        v
    }
}

pub fn n_threads() -> usize {
    std::env::var("NORMANDY_THREADS").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let ca = a.chunks_exact(16);
    let cb = b.chunks_exact(16);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..16 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// y[t][r] = sum_c W[r][c] * x[t][c] for `n` input vectors x (n x cols, row-major) -> y (n x rows).
/// Rows are split over threads; every weight row is dequantized once and applied to all n vectors.
pub fn matmul_ref(w: &Weight, x: &[f32], n: usize, y: &mut [f32]) {
    assert_eq!(x.len(), n * w.cols);
    assert_eq!(y.len(), n * w.rows);
    let pool = crate::pool::pool();
    let chunk = (w.rows / (pool.threads() * 4)).clamp(1, 64);
    let items = w.rows.div_ceil(chunk);
    let yp = SendPtr(y.as_mut_ptr());
    pool.run(items, &|it| {
        let yp = yp;
        let mut buf = vec![0f32; w.cols];
        for r in it * chunk..((it + 1) * chunk).min(w.rows) {
            w.row(r, &mut buf);
            for i in 0..n {
                let v = dot(&buf, &x[i * w.cols..(i + 1) * w.cols]);
                unsafe { *yp.0.add(i * w.rows + r) = v };
            }
        }
    });
}

/// Runs `f(i)` for i in 0..n on the worker pool.
pub fn par_for(n: usize, f: impl Fn(usize) + Sync) {
    crate::pool::pool().run(n, &f);
}

/// y (n x rows) = x (n x cols) * W^T with the fastest CPU path for the weight type.
pub fn matmul(w: &Weight, x: &[f32], n: usize, y: &mut [f32]) {
    crate::cpu::matmul(w, x, n, y)
}
