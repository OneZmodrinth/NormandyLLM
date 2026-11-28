//! GGUF v3 reader. The file is memory-mapped; tensor data is borrowed straight from the mapping.

use crate::quant::GType;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            Value::U8(v) => *v as u64,
            Value::U16(v) => *v as u64,
            Value::U32(v) => *v as u64,
            Value::U64(v) => *v,
            Value::I8(v) if *v >= 0 => *v as u64,
            Value::I16(v) if *v >= 0 => *v as u64,
            Value::I32(v) if *v >= 0 => *v as u64,
            Value::I64(v) if *v >= 0 => *v as u64,
            Value::Bool(b) => *b as u64,
            _ => return None,
        })
    }
    pub fn as_i64(&self) -> Option<i64> {
        Some(match self {
            Value::I8(v) => *v as i64,
            Value::I16(v) => *v as i64,
            Value::I32(v) => *v as i64,
            Value::I64(v) => *v,
            _ => return self.as_u64().map(|v| v as i64),
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Value::F32(v) => Some(*v),
            Value::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the contiguous (row) dimension
    pub dims: Vec<u64>,
    pub ty: GType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn nbytes(&self) -> usize {
        self.ty.row_bytes(self.dims[0] as usize) * (self.n_elems() / self.dims[0]) as usize
    }
    pub fn rows(&self) -> usize {
        (self.n_elems() / self.dims[0]) as usize
    }
    pub fn cols(&self) -> usize {
        self.dims[0] as usize
    }
}

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
const MADV_WILLNEED: i32 = 3;

/// ask the kernel to read a range of the mapped file in the background (e.g. weights the CPU will use)
pub fn prefetch(data: &[u8]) {
    let page = 4096usize;
    let start = data.as_ptr() as usize & !(page - 1);
    let end = data.as_ptr() as usize + data.len();
    unsafe {
        madvise(start as *mut u8, end - start, MADV_WILLNEED);
    }
}

/// Read-only memory mapping of a whole file.
pub struct Mmap {
    ptr: *mut u8,
    len: usize,
    file: File,
}
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> std::io::Result<Mmap> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Mmap { ptr, len, file: f })
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    /// drop a range from our mapping and from the page cache (data already copied elsewhere, e.g. to the GPU):
    /// keeps the RAM for the parts that are still read from the mapping
    pub fn release(&self, data: &[u8]) {
        let page = 4096usize;
        let base = self.ptr as usize;
        let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        if a < base || b > base + self.len {
            return;
        }
        let start = (a + page - 1) & !(page - 1); // whole pages inside the range only
        let end = b & !(page - 1);
        if end <= start {
            return;
        }
        unsafe {
            madvise(start as *mut u8, end - start, 4); // MADV_DONTNEED
            posix_fadvise(self.file.as_raw_fd(), (start - base) as i64, (end - start) as i64, 4); // POSIX_FADV_DONTNEED
        }
    }

    pub fn will_need(&self) {
        unsafe {
            madvise(self.ptr, self.len, MADV_WILLNEED);
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe {
            munmap(self.ptr, self.len);
        }
    }
}

pub struct Gguf {
    pub map: Mmap,
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    pub data_offset: usize,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err("unexpected end of GGUF header".into());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            t => return Err(format!("unknown GGUF value type {t}")),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let map = Mmap::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let b = map.bytes();
        let mut c = Cur { b, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err(format!("{} is not a GGUF file", path.display()));
        }
        let version = c.u32()?;
        if version < 2 {
            return Err(format!("GGUF version {version} is not supported"));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..n_kv {
            let k = c.string()?;
            let t = c.u32()?;
            kv.insert(k, c.value(t)?);
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let tid = c.u32()?;
            let ty = GType::from_id(tid).ok_or_else(|| format!("tensor {name}: ggml type {tid} is not supported"))?;
            let offset = c.u64()?;
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let data_offset = c.p.div_ceil(align) * align;
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { map, kv, tensors, by_name, data_offset })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }
    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }
    pub fn f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(|v| v.as_f32())
    }
    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }
    /// raw bytes of a tensor inside the mapping
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        let s = self.data_offset + t.offset as usize;
        &self.map.bytes()[s..s + t.nbytes()]
    }
}
