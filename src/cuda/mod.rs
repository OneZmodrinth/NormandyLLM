//! CUDA backend: devices, memory, kernel launches. Kernels (kernels.cu) are compiled once per GPU architecture
//! with NVRTC at startup and cached as PTX next to the model cache (~/.cache/normandy).

pub mod ffi;

use ffi::*;
use std::collections::HashMap;
use std::ffi::{c_void, CString};

pub const KERNELS: &str = include_str!("kernels.cu");
pub const TABLES: &str = include_str!("tables.cuh");

pub struct Device {
    pub idx: i32,
    pub name: String,
    pub cc: i32,
    ctx: CUcontext,
    pub stream: CUstream,
    funcs: HashMap<String, CUfunction>,
    smem_set: HashMap<String, u32>,
    module: CUmodule,
}
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

/// device memory
pub struct Buf {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
}

#[derive(Clone, Copy)]
pub enum Arg {
    P(CUdeviceptr),
    I(i32),
    F(f32),
}

fn drv() -> &'static Driver {
    &cuda().expect("CUDA not available").drv
}

pub fn device_count() -> usize {
    match cuda() {
        Ok(c) => {
            let mut n = 0;
            unsafe { (c.drv.cuDeviceGetCount)(&mut n) };
            n.max(0) as usize
        }
        Err(_) => 0,
    }
}

fn ptx_for(cc: i32) -> Result<Vec<u8>, String> {
    // cache by source hash + arch
    let mut h: u64 = 1469598103934665603;
    let fm = if std::env::var("NORMANDY_FASTMATH").map(|v| v == "1").unwrap_or(false) { "fast" } else { "precise" };
    let defs: Vec<String> = std::env::var("NORMANDY_CU_DEFINES").map(|v| v.split(',').filter(|x| !x.is_empty()).map(String::from).collect()).unwrap_or_default();
    for b in KERNELS.bytes().chain(TABLES.bytes()).chain(fm.bytes()).chain(defs.join(",").bytes()) {
        h = (h ^ b as u64).wrapping_mul(1099511628211);
    }
    let dir = std::env::var("NORMANDY_CACHE").ok()
        .or_else(|| std::env::var("HOME").ok().map(|d| format!("{d}/.cache/normandy")))
        .unwrap_or_else(|| "/tmp/normandy".into());
    let path = format!("{dir}/kernels-sm{cc}-{h:016x}.ptx");
    if let Ok(p) = std::fs::read(&path) {
        return Ok(p);
    }
    let src = KERNELS.replace("#include \"tables.cuh\"", TABLES);
    let t = std::time::Instant::now();
    let ptx = compile(&src, "normandy.cu", cc, &defs)?;
    eprintln!("[normandy] CUDA kernels compiled for sm_{cc} in {:.1?}", t.elapsed());
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(&path, &ptx);
    Ok(ptx)
}

impl Device {
    pub fn open(idx: i32) -> Result<Device, String> {
        let c = cuda()?;
        let d = &c.drv;
        unsafe {
            let mut dev = 0;
            chk(d, (d.cuDeviceGet)(&mut dev, idx), "cuDeviceGet")?;
            let mut name = [0i8; 128];
            (d.cuDeviceGetName)(name.as_mut_ptr(), 128, dev);
            let name = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let (mut maj, mut min) = (0, 0);
            (d.cuDeviceGetAttribute)(&mut maj, 75, dev); // COMPUTE_CAPABILITY_MAJOR
            (d.cuDeviceGetAttribute)(&mut min, 76, dev);
            let cc = maj * 10 + min;
            let mut ctx = std::ptr::null_mut();
            chk(d, (d.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            chk(d, (d.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let mut stream = std::ptr::null_mut();
            chk(d, (d.cuStreamCreate)(&mut stream, 1), "cuStreamCreate")?;
            let mut ptx = ptx_for(cc)?;
            ptx.push(0);
            let mut module = std::ptr::null_mut();
            chk(d, (d.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData")?;
            Ok(Device { idx, name, cc, ctx, stream, funcs: HashMap::new(), smem_set: HashMap::new(), module })
        }
    }

    /// peak memory bandwidth estimate in GB/s (memory clock x bus width), used to balance the layer split
    pub fn bandwidth(&self) -> f64 {
        let c = match cuda() { Ok(c) => c, Err(_) => return 1.0 };
        let (mut clk, mut bus, mut dev) = (0, 0, 0);
        unsafe {
            (c.drv.cuDeviceGet)(&mut dev, self.idx);
            (c.drv.cuDeviceGetAttribute)(&mut clk, 36, dev); // memory clock rate, kHz
            (c.drv.cuDeviceGetAttribute)(&mut bus, 37, dev); // global memory bus width, bits
        }
        (clk as f64 * 1e3 * 2.0 * bus as f64 / 8.0 / 1e9).max(1.0)
    }

    pub fn bind(&self) {
        unsafe { (drv().cuCtxSetCurrent)(self.ctx) };
    }

    pub fn mem_info(&self) -> (usize, usize) {
        self.bind();
        let (mut f, mut t) = (0usize, 0usize);
        unsafe { (drv().cuMemGetInfo_v2)(&mut f, &mut t) };
        (f, t)
    }

    pub fn func(&mut self, name: &str) -> Result<CUfunction, String> {
        if let Some(f) = self.funcs.get(name) {
            return Ok(*f);
        }
        let mut f = std::ptr::null_mut();
        let c = CString::new(name).unwrap();
        chk(drv(), unsafe { (drv().cuModuleGetFunction)(&mut f, self.module, c.as_ptr()) }, name)?;
        self.funcs.insert(name.to_string(), f);
        Ok(f)
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf, String> {
        self.bind();
        let mut p = 0;
        chk(drv(), unsafe { (drv().cuMemAlloc_v2)(&mut p, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(Buf { ptr: p, bytes })
    }

    /// copies go through our (non-blocking) stream: the legacy synchronous copy is not ordered with it
    pub fn upload(&self, data: &[u8]) -> Result<Buf, String> {
        let b = self.alloc(data.len())?;
        chk(drv(), unsafe { (drv().cuMemcpyHtoDAsync_v2)(b.ptr, data.as_ptr() as *const c_void, data.len(), self.stream) }, "upload")?;
        self.sync()?;
        Ok(b)
    }

    pub fn upload_f32(&self, v: &[f32]) -> Result<Buf, String> {
        self.upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }

    pub fn write_f32(&self, b: &Buf, v: &[f32]) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemcpyHtoDAsync_v2)(b.ptr, v.as_ptr() as *const c_void, v.len() * 4, self.stream) }, "write")?;
        self.sync()
    }

    pub fn read_f32(&self, b: &Buf, off: usize, out: &mut [f32]) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemcpyDtoHAsync_v2)(out.as_mut_ptr() as *mut c_void, b.ptr + (off * 4) as u64, out.len() * 4, self.stream) }, "read")?;
        self.sync()
    }

    /// device bytes -> host (synchronous)
    pub fn read_raw(&self, src: CUdeviceptr, out: &mut [u8]) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemcpyDtoHAsync_v2)(out.as_mut_ptr() as *mut c_void, src, out.len(), self.stream) }, "read")?;
        self.sync()
    }

    /// host bytes -> device (synchronous)
    pub fn write_raw(&self, dst: CUdeviceptr, data: &[u8]) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemcpyHtoDAsync_v2)(dst, data.as_ptr() as *const c_void, data.len(), self.stream) }, "write")?;
        self.sync()
    }

    pub fn copy(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), String> {
        chk(drv(), unsafe { (drv().cuMemcpyDtoDAsync_v2)(dst, src, bytes, self.stream) }, "copy")
    }

    pub fn zero(&self, b: &Buf) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemsetD8Async)(b.ptr, 0, b.bytes, self.stream) }, "memset")
    }

    pub fn sync(&self) -> Result<(), String> {
        chk(drv(), unsafe { (drv().cuStreamSynchronize)(self.stream) }, "sync")
    }

    pub fn launch(&mut self, name: &str, grid: u32, block: u32, smem: u32, args: &[Arg]) -> Result<(), String> {
        self.launch2(name, (grid, 1), block, smem, args)
    }

    pub fn launch2(&mut self, name: &str, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<(), String> {
        self.launch3(name, (grid.0, grid.1, 1), block, smem, args)
    }

    pub fn launch3(&mut self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<(), String> {
        // timing experiments: NORMANDY_SKIP=prefix1,prefix2 leaves those kernels out (results are garbage)
        static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let skip = SKIP.get_or_init(|| std::env::var("NORMANDY_SKIP").map(|v| v.split(',').map(String::from).collect()).unwrap_or_default());
        if skip.iter().any(|p| !p.is_empty() && name.starts_with(p.as_str())) {
            return Ok(());
        }
        let f = self.func(name)?;
        if smem > 0 && self.smem_set.get(name).copied().unwrap_or(0) < smem {
            // static + dynamic shared memory above 48 KB needs an explicit opt-in per function
            chk(drv(), unsafe { (drv().cuFuncSetAttribute)(f, 8, smem as i32) }, &format!("{name}: {smem} bytes of shared memory"))?;
            self.smem_set.insert(name.to_string(), smem);
        }
        let mut vals: Vec<u64> = args.iter().map(|a| match a {
            Arg::P(p) => *p,
            Arg::I(i) => *i as u32 as u64,
            Arg::F(f) => f.to_bits() as u64,
        }).collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let prof = crate::prof::enabled() && std::env::var("NORMANDY_GPU_PROFILE").is_ok();
        let t = std::time::Instant::now();
        chk(drv(), unsafe {
            (drv().cuLaunchKernel)(f, grid.0, grid.1, grid.2, block, 1, 1, smem, self.stream, ptrs.as_mut_ptr(), std::ptr::null_mut())
        }, name)?;
        if prof {
            self.sync()?;
            crate::prof::add(&format!("gpu {name}"), t.elapsed().as_nanos() as u64);
        }
        Ok(())
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            if let Ok(c) = cuda() {
                unsafe { (c.drv.cuMemFree_v2)(self.ptr) };
            }
        }
    }
}

/// blocks for the persistent mmvq kernels (8 warps each): enough to fill the GPU, not more than rows / 8
pub fn mmvq_grid(rows: usize) -> u32 {
    let sms: u32 = std::env::var("NORMANDY_SM_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(28 * 8);
    (rows as u32).div_ceil(8).min(sms).max(1)
}

pub fn v4_smem(t: crate::quant::GType) -> u32 {
    use crate::quant::GType::*;
    let tab = match t { IQ2_XXS => 2048, IQ2_XS => 4096, IQ2_S => 8192, IQ3_XXS => 1024, IQ3_S => 2048, IQ1_S | IQ1_M => 16384, IQ4_XS => 16, _ => 0 };
    let tb = (tab + 15) / 16 * 16;
    let rw = (padded_block_bytes(t) + 31) / 32 * 32 + 16;
    (tb + 128 + 2 * 128 * rw + 2 * 64 * 76 * 4) as u32
}

/// (pad bytes before, after) each block in device memory: makes every 32-bit field 4-byte aligned (see kernels.cu Pad<T>)
pub fn block_pad(t: crate::quant::GType) -> (usize, usize) {
    use crate::quant::GType::*;
    match t {
        IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S => (2, 0),
        Q6_K => (0, 2),
        _ => (0, 0),
    }
}

pub fn padded_block_bytes(t: crate::quant::GType) -> usize {
    let (a, b) = block_pad(t);
    t.block_bytes() + a + b
}

/// GGUF tensor bytes -> device layout (padded blocks)
pub fn repack(t: crate::quant::GType, data: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    let (pre, post) = block_pad(t);
    if pre == 0 && post == 0 {
        return std::borrow::Cow::Borrowed(data);
    }
    let bb = t.block_bytes();
    let mut out = Vec::with_capacity(data.len() / bb * (bb + pre + post));
    for blk in data.chunks_exact(bb) {
        out.extend(std::iter::repeat(0u8).take(pre));
        out.extend_from_slice(blk);
        out.extend(std::iter::repeat(0u8).take(post));
    }
    std::borrow::Cow::Owned(out)
}
