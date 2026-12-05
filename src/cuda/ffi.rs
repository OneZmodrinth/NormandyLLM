//! Minimal CUDA driver API + NVRTC bindings, loaded at runtime with dlopen (no CUDA toolkit needed:
//! libcuda comes with the driver, libnvrtc is a single shared library next to the binary or in NORMANDY_NVRTC).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;
pub type NvrtcProgram = *mut c_void;

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

fn open(paths: &[String]) -> Result<*mut c_void, String> {
    let mut errs = vec![];
    for p in paths {
        let c = CString::new(p.as_str()).unwrap();
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if !h.is_null() {
            return Ok(h);
        }
        let e = unsafe { dlerror() };
        errs.push(if e.is_null() { p.clone() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() });
    }
    Err(errs.join("; "))
}

macro_rules! api {
    ($name:ident { $($f:ident : fn($($a:ty),*) -> $r:ty;)* }) => {
        #[allow(non_snake_case)]
        pub struct $name { $(pub $f: unsafe extern "C" fn($($a),*) -> $r,)* }
        impl $name {
            unsafe fn load(h: *mut c_void) -> Result<$name, String> {
                Ok($name { $($f: {
                    let n = CString::new(stringify!($f)).unwrap();
                    let p = dlsym(h, n.as_ptr());
                    if p.is_null() { return Err(format!("symbol {} not found", stringify!($f))); }
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($a),*) -> $r>(p)
                },)* })
            }
        }
    };
}

api!(Driver {
    cuInit: fn(c_uint) -> CUresult;
    cuDeviceGetCount: fn(*mut c_int) -> CUresult;
    cuDeviceGet: fn(*mut CUdevice, c_int) -> CUresult;
    cuDeviceGetName: fn(*mut c_char, c_int, CUdevice) -> CUresult;
    cuDeviceGetAttribute: fn(*mut c_int, c_int, CUdevice) -> CUresult;
    cuDevicePrimaryCtxRetain: fn(*mut CUcontext, CUdevice) -> CUresult;
    cuCtxSetCurrent: fn(CUcontext) -> CUresult;
    cuCtxSynchronize: fn() -> CUresult;
    cuMemGetInfo_v2: fn(*mut usize, *mut usize) -> CUresult;
    cuMemAlloc_v2: fn(*mut CUdeviceptr, usize) -> CUresult;
    cuMemFree_v2: fn(CUdeviceptr) -> CUresult;
    cuMemAllocHost_v2: fn(*mut *mut c_void, usize) -> CUresult;
    cuMemHostAlloc: fn(*mut *mut c_void, usize, c_uint) -> CUresult;
    cuMemHostRegister_v2: fn(*mut c_void, usize, c_uint) -> CUresult;
    cuMemHostGetDevicePointer_v2: fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult;
    cuMemFreeHost: fn(*mut c_void) -> CUresult;
    cuMemcpyHtoD_v2: fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    cuMemcpyDtoH_v2: fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
    cuMemcpyHtoDAsync_v2: fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
    cuMemcpyDtoDAsync_v2: fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> CUresult;
    cuMemsetD8Async: fn(CUdeviceptr, u8, usize, CUstream) -> CUresult;
    cuModuleLoadData: fn(*mut CUmodule, *const c_void) -> CUresult;
    cuModuleGetFunction: fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
    cuModuleGetGlobal_v2: fn(*mut CUdeviceptr, *mut usize, CUmodule, *const c_char) -> CUresult;
    cuFuncSetAttribute: fn(CUfunction, c_int, c_int) -> CUresult;
    cuFuncGetAttribute: fn(*mut c_int, c_int, CUfunction) -> CUresult;
    cuLaunchKernel: fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void) -> CUresult;
    cuStreamCreate: fn(*mut CUstream, c_uint) -> CUresult;
    cuStreamSynchronize: fn(CUstream) -> CUresult;
    cuGetErrorString: fn(CUresult, *mut *const c_char) -> CUresult;
});

api!(Nvrtc {
    nvrtcCreateProgram: fn(*mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
    nvrtcCompileProgram: fn(NvrtcProgram, c_int, *const *const c_char) -> c_int;
    nvrtcGetPTXSize: fn(NvrtcProgram, *mut usize) -> c_int;
    nvrtcGetPTX: fn(NvrtcProgram, *mut c_char) -> c_int;
    nvrtcGetProgramLogSize: fn(NvrtcProgram, *mut usize) -> c_int;
    nvrtcGetProgramLog: fn(NvrtcProgram, *mut c_char) -> c_int;
    nvrtcDestroyProgram: fn(*mut NvrtcProgram) -> c_int;
});

pub struct Cuda {
    pub drv: Driver,
    pub rtc: Option<Nvrtc>,
}

static CUDA: std::sync::OnceLock<Result<Cuda, String>> = std::sync::OnceLock::new();

pub fn cuda() -> Result<&'static Cuda, String> {
    CUDA.get_or_init(|| unsafe {
        let drv = Driver::load(open(&["libcuda.so.1".into(), "libcuda.so".into()])?)?;
        chk(&drv, (drv.cuInit)(0), "cuInit")?;
        let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let mut cands: Vec<String> = vec![];
        if let Ok(p) = std::env::var("NORMANDY_NVRTC") {
            cands.push(p);
        }
        if let Some(d) = &exe_dir {
            for rel in ["libnvrtc.so.12", "../../runtime/cuda/libnvrtc.so.12", "runtime/cuda/libnvrtc.so.12"] {
                cands.push(d.join(rel).to_string_lossy().into_owned());
            }
        }
        cands.push("libnvrtc.so.12".into());
        cands.push("libnvrtc.so".into());
        let rtc = open(&cands).ok().map(|h| Nvrtc::load(h)).transpose()?;
        Ok(Cuda { drv, rtc })
    }).as_ref().map_err(|e| e.clone())
}

pub fn chk(drv: &Driver, r: CUresult, what: &str) -> Result<(), String> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    unsafe { (drv.cuGetErrorString)(r, &mut s) };
    let msg = if s.is_null() { format!("error {r}") } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() };
    Err(format!("{what}: {msg}"))
}

/// CUDA C source -> PTX for the given compute capability (e.g. 86).
pub fn compile(src: &str, name: &str, cc: i32, defines: &[String]) -> Result<Vec<u8>, String> {
    let c = cuda()?;
    let rtc = c.rtc.as_ref().ok_or("libnvrtc not found (set NORMANDY_NVRTC)")?;
    unsafe {
        let mut prog: NvrtcProgram = std::ptr::null_mut();
        let csrc = CString::new(src).unwrap();
        let cname = CString::new(name).unwrap();
        if (rtc.nvrtcCreateProgram)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != 0 {
            return Err("nvrtcCreateProgram failed".into());
        }
        let mut opts: Vec<CString> = vec![CString::new(format!("--gpu-architecture=compute_{cc}")).unwrap(),
                                          CString::new("-default-device").unwrap(),
                                          CString::new("-std=c++17").unwrap()];
        if std::env::var("NORMANDY_FASTMATH").map(|v| v == "1").unwrap_or(false) {
            opts.push(CString::new("--use_fast_math").unwrap());
        }
        for d in defines {
            opts.push(CString::new(format!("-D{d}")).unwrap());
        }
        let optp: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        let r = (rtc.nvrtcCompileProgram)(prog, optp.len() as c_int, optp.as_ptr());
        let mut ln = 0usize;
        (rtc.nvrtcGetProgramLogSize)(prog, &mut ln);
        let mut log = vec![0u8; ln];
        (rtc.nvrtcGetProgramLog)(prog, log.as_mut_ptr() as *mut c_char);
        if r != 0 {
            return Err(format!("CUDA compile error:\n{}", String::from_utf8_lossy(&log)));
        }
        let mut n = 0usize;
        (rtc.nvrtcGetPTXSize)(prog, &mut n);
        let mut ptx = vec![0u8; n];
        (rtc.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut c_char);
        (rtc.nvrtcDestroyProgram)(&mut prog);
        Ok(ptx)
    }
}
