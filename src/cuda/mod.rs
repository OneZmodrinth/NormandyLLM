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
    /// keep-alive: a sleeping one-block kernel on its own stream while we generate, so the driver does not clock the
    /// GPU down in the short idle gaps between layers (CPU experts, the other GPU's layers)
    ka_stream: CUstream,
    /// host-mapped flag: the keep-alive kernel with id k runs while *flag == k (written by the CPU, no stream order)
    ka_host: *mut u32,
    ka_flag: u64,
    ka_id: u32,
    /// page-locked staging buffer for host <-> device copies (pageable copies can stall behind other streams' kernels)
    pinned: *mut u8,
}

const PIN: usize = 8 << 20;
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
            let mut ka_stream = std::ptr::null_mut();
            chk(d, (d.cuStreamCreate)(&mut ka_stream, 1), "cuStreamCreate")?;
            let mut ka_host = std::ptr::null_mut();
            chk(d, (d.cuMemHostAlloc)(&mut ka_host, 64, 1 | 2), "cuMemHostAlloc")?; // PORTABLE | DEVICEMAP
            *(ka_host as *mut u32) = 0;
            let mut ka_flag = 0u64;
            chk(d, (d.cuMemHostGetDevicePointer_v2)(&mut ka_flag, ka_host, 0), "cuMemHostGetDevicePointer")?;
            let mut pinned = std::ptr::null_mut();
            chk(d, (d.cuMemAllocHost_v2)(&mut pinned, PIN), "cuMemAllocHost")?;
            Ok(Device { idx, name, cc, ctx, stream, funcs: HashMap::new(), smem_set: HashMap::new(), module, ka_stream, ka_host: ka_host as *mut u32, ka_flag, ka_id: 0, pinned: pinned as *mut u8 })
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
        self.h2d(b.ptr, data)?;
        Ok(b)
    }

    pub fn upload_f32(&self, v: &[f32]) -> Result<Buf, String> {
        self.upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }

    pub fn write_f32(&self, b: &Buf, v: &[f32]) -> Result<(), String> {
        self.h2d(b.ptr, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }

    pub fn read_f32(&self, b: &Buf, off: usize, out: &mut [f32]) -> Result<(), String> {
        self.d2h(b.ptr + (off * 4) as u64, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) })
    }

    /// host -> device through the pinned staging buffer: the data is copied out of `data` before this returns, the
    /// transfer itself runs in stream order (the staging buffer is only reused after a sync, see the start of the loop)
    fn h2d(&self, dst: CUdeviceptr, data: &[u8]) -> Result<(), String> {
        self.bind();
        for (i, c) in data.chunks(PIN).enumerate() {
            self.sync()?;
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), self.pinned, c.len()) };
            chk(drv(), unsafe { (drv().cuMemcpyHtoDAsync_v2)(dst + (i * PIN) as u64, self.pinned as *const c_void, c.len(), self.stream) }, "write")?;
        }
        Ok(())
    }

    /// several device ranges -> host with one wait (staging buffer, falls back to one read each when too large)
    pub fn read_many(&self, parts: &mut [(CUdeviceptr, &mut [u8])]) -> Result<(), String> {
        self.bind();
        let total: usize = parts.iter().map(|p| p.1.len()).sum();
        if total > PIN {
            for p in parts.iter_mut() {
                self.d2h(p.0, p.1)?;
            }
            return Ok(());
        }
        // (a pending upload from the staging buffer finishes first: same stream)
        let mut off = 0usize;
        for (src, buf) in parts.iter() {
            chk(drv(), unsafe { (drv().cuMemcpyDtoHAsync_v2)(self.pinned.add(off) as *mut c_void, *src, buf.len(), self.stream) }, "read")?;
            off += buf.len().div_ceil(16) * 16;
        }
        self.sync()?;
        off = 0;
        for (_, buf) in parts.iter_mut() {
            unsafe { std::ptr::copy_nonoverlapping(self.pinned.add(off), buf.as_mut_ptr(), buf.len()) };
            off += buf.len().div_ceil(16) * 16;
        }
        Ok(())
    }

    /// device -> host through the pinned staging buffer (synchronous)
    fn d2h(&self, src: CUdeviceptr, out: &mut [u8]) -> Result<(), String> {
        self.bind();
        for (i, c) in out.chunks_mut(PIN).enumerate() {
            chk(drv(), unsafe { (drv().cuMemcpyDtoHAsync_v2)(self.pinned as *mut c_void, src + (i * PIN) as u64, c.len(), self.stream) }, "read")?;
            self.sync()?;
            unsafe { std::ptr::copy_nonoverlapping(self.pinned, c.as_mut_ptr(), c.len()) };
        }
        Ok(())
    }

    /// device bytes -> host (synchronous)
    pub fn read_raw(&self, src: CUdeviceptr, out: &mut [u8]) -> Result<(), String> {
        self.d2h(src, out)
    }

    /// page-lock a host range (e.g. part of the mmapped model file) for direct DMA; returns false if not possible
    pub fn register_host(&self, data: &[u8]) -> bool {
        self.bind();
        let page = 4096usize;
        let start = data.as_ptr() as usize & !(page - 1);
        let end = (data.as_ptr() as usize + data.len() + page - 1) & !(page - 1);
        // PORTABLE | READ_ONLY
        unsafe { (drv().cuMemHostRegister_v2)(start as *mut c_void, end - start, 1 | 8) == 0 }
    }

    /// host -> device directly (the source must be page-locked, see register_host), asynchronous on our stream
    pub fn h2d_async_locked(&self, dst: CUdeviceptr, data: &[u8]) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemcpyHtoDAsync_v2)(dst, data.as_ptr() as *const c_void, data.len(), self.stream) }, "write")
    }

    /// host bytes -> device (synchronous)
    pub fn write_raw(&self, dst: CUdeviceptr, data: &[u8]) -> Result<(), String> {
        self.h2d(dst, data)
    }

    pub fn copy(&self, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), String> {
        chk(drv(), unsafe { (drv().cuMemcpyDtoDAsync_v2)(dst, src, bytes, self.stream) }, "copy")
    }

    pub fn zero(&self, b: &Buf) -> Result<(), String> {
        self.bind();
        chk(drv(), unsafe { (drv().cuMemsetD8Async)(b.ptr, 0, b.bytes, self.stream) }, "memset")
    }

    /// static + dynamic shared memory above 48 KB needs an explicit opt-in per function. Setting it can wait for the
    /// device to go idle, so the opt-in is the device maximum, done once (`preset_smem` at load time)
    fn smem_optin(&mut self, name: &str, f: CUfunction, smem: u32) -> Result<(), String> {
        let mut st = 0i32;
        unsafe { (drv().cuFuncGetAttribute)(&mut st, 1, f) }; // SHARED_SIZE_BYTES (static)
        if st as u32 + smem > 48 * 1024 {
            let mut max = 0i32;
            unsafe { (drv().cuDeviceGetAttribute)(&mut max, 97, self.idx) }; // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
            let want = ((max - st) as u32).max(smem);
            chk(drv(), unsafe { (drv().cuFuncSetAttribute)(f, 8, want as i32) }, &format!("{name}: {smem} bytes of shared memory"))?;
            self.smem_set.insert(name.to_string(), want);
        } else {
            self.smem_set.insert(name.to_string(), u32::MAX);
        }
        Ok(())
    }

    /// opt in to large dynamic shared memory up front (kernels that would otherwise do it on their first launch)
    pub fn preset_smem(&mut self, names: &[String]) {
        for n in names {
            if self.smem_set.contains_key(n.as_str()) {
                continue;
            }
            if let Ok(f) = self.func(n) {
                let _ = self.smem_optin(n, f, 48 * 1024 + 1);
            }
        }
    }

    /// start the keep-alive kernel (it stops by itself after `max_ms`, at keepalive_stop, or when a new one starts)
    pub fn keepalive_start(&mut self, max_ms: u32) -> Result<(), String> {
        if std::env::var("NORMANDY_NO_KEEPALIVE").is_ok() {
            return Ok(());
        }
        self.bind();
        let f = self.func("keepalive")?;
        self.ka_id = self.ka_id.wrapping_add(1).max(1);
        unsafe {
            std::ptr::write_volatile(self.ka_host, self.ka_id);
            let mut a0 = self.ka_flag;
            let mut a1 = self.ka_id as u64;
            let mut a2 = max_ms as u64;
            let mut ptrs = [&mut a0 as *mut u64 as *mut c_void, &mut a1 as *mut u64 as *mut c_void, &mut a2 as *mut u64 as *mut c_void];
            chk(drv(), (drv().cuLaunchKernel)(f, 1, 1, 1, 32, 1, 1, 0, self.ka_stream, ptrs.as_mut_ptr(), std::ptr::null_mut()), "keepalive")
        }
    }

    pub fn keepalive_stop(&self) -> Result<(), String> {
        unsafe { std::ptr::write_volatile(self.ka_host, 0) };
        Ok(())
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
            self.smem_optin(name, f, smem)?;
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

/// page-locked host memory mapped into the GPUs' address space: kernels read / write it over PCIe (`dptr`), the CPU
/// through `host`
pub struct HostBuf {
    pub host: *mut u8,
    pub dptr: CUdeviceptr,
    pub bytes: usize,
}
unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    pub fn slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.host, self.bytes) }
    }
    pub fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host, self.bytes) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            if let Ok(c) = cuda() {
                unsafe { (c.drv.cuMemFreeHost)(self.host as *mut c_void) };
            }
        }
    }
}

impl Device {
    pub fn alloc_host_mapped(&self, bytes: usize) -> Result<HostBuf, String> {
        self.bind();
        let mut p: *mut c_void = std::ptr::null_mut();
        // PORTABLE | DEVICEMAP
        chk(drv(), unsafe { (drv().cuMemHostAlloc)(&mut p, bytes, 0x01 | 0x02) }, "cuMemHostAlloc")?;
        let mut d: CUdeviceptr = 0;
        if let Err(e) = chk(drv(), unsafe { (drv().cuMemHostGetDevicePointer_v2)(&mut d, p, 0) }, "cuMemHostGetDevicePointer") {
            unsafe { (drv().cuMemFreeHost)(p) };
            return Err(e);
        }
        Ok(HostBuf { host: p as *mut u8, dptr: d, bytes })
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
        Q6_K | Q3_K => (0, 2),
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
