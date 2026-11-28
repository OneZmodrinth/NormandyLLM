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
    /// which file of a split model (0 = the file that was opened)
    pub shard: u16,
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
    /// the other files of a split model (`-00002-of-00010.gguf` ...): mapping, data offset, path
    pub shards: Vec<(Mmap, usize, std::path::PathBuf)>,
    /// the file that was opened
    pub path: std::path::PathBuf,
}

/// One GGUF file: header parsed, data mapped.
struct Part {
    map: Mmap,
    kv: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
    data_offset: usize,
}

/// Directories searched for the files of a split model besides the first file's own directory:
/// NORMANDY_DATA_DIRS=/mnt/a:/mnt/b lets single shards live on other disks (move a file, done).
pub fn data_dirs(first: &Path) -> Vec<std::path::PathBuf> {
    let mut v = vec![first.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| ".".into())];
    if let Ok(s) = std::env::var("NORMANDY_DATA_DIRS") {
        v.extend(s.split(':').filter(|x| !x.is_empty()).map(std::path::PathBuf::from));
    }
    v
}

/// `name-00001-of-00010.gguf` -> (`name-`, 10)
fn split_pattern(path: &Path) -> Option<(String, String, usize)> {
    let f = path.file_name()?.to_str()?;
    let stem = f.strip_suffix(".gguf")?;
    let (head, tail) = stem.rsplit_once("-of-")?;
    let (prefix, no) = head.rsplit_once('-')?;
    if no.len() != 5 || tail.len() != 5 || !no.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((format!("{prefix}-"), format!("-of-{tail}.gguf"), tail.parse().ok()?))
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

impl Part {
    fn open(path: &Path, shard: u16) -> Result<Part, String> {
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
            tensors.push(TensorInfo { name, dims, ty, offset, shard });
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let data_offset = c.p.div_ceil(align) * align;
        Ok(Part { map, kv, tensors, data_offset })
    }
}

impl Gguf {
    /// Opens a GGUF file; for a split model (`...-00001-of-000NN.gguf`) also every other part, looked up in the
    /// first file's directory and in NORMANDY_DATA_DIRS, so parts can be spread over several disks.
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let first = Part::open(path, 0)?;
        let mut tensors = first.tensors;
        let mut shards = Vec::new();
        let count = first.kv.get("split.count").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        if count > 1 {
            let (prefix, suffix, n) = split_pattern(path).ok_or_else(|| {
                format!("{} is part of a {count}-file model but its name has no -00001-of-000NN pattern", path.display())
            })?;
            if n != count {
                return Err(format!("{}: file name says {n} parts, metadata says {count}", path.display()));
            }
            let dirs = data_dirs(path);
            let mut missing = Vec::new();
            for i in 2..=count {
                let fname = format!("{prefix}{i:05}{suffix}");
                let Some(p) = dirs.iter().map(|d| d.join(&fname)).find(|p| p.exists()) else {
                    missing.push(fname);
                    continue;
                };
                let part = Part::open(&p, (i - 1) as u16)?;
                tensors.extend(part.tensors);
                shards.push((part.map, part.data_offset, p));
            }
            // tools that only need the metadata (tokenizer tests) may open an incomplete split model
            let header_only = std::env::var("NORMANDY_HEADER_ONLY").is_ok();
            if !missing.is_empty() && !header_only {
                return Err(format!("split model: missing {} (searched {})", missing.join(", "),
                    dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")));
            }
            let want = first.kv.get("split.tensors.count").and_then(|v| v.as_u64()).unwrap_or(tensors.len() as u64);
            if want as usize != tensors.len() && !header_only {
                return Err(format!("split model: {} tensors found, metadata says {want}", tensors.len()));
            }
        }
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { map: first.map, kv: first.kv, tensors, by_name, data_offset: first.data_offset, shards, path: path.to_path_buf() })
    }

    /// mapping and data offset of a shard
    fn part(&self, shard: u16) -> (&Mmap, usize) {
        if shard == 0 { (&self.map, self.data_offset) } else { let s = &self.shards[shard as usize - 1]; (&s.0, s.1) }
    }

    /// file path of shard i (0 = the opened file)
    pub fn shard_path_of(&self, i: u16) -> &Path {
        if i == 0 { &self.path } else { &self.shards[i as usize - 1].2 }
    }

    /// file path of a tensor's shard (None = the opened file)
    pub fn shard_path(&self, t: &TensorInfo) -> Option<&Path> {
        (t.shard > 0).then(|| self.shards[t.shard as usize - 1].2.as_path())
    }

    /// byte offset of a tensor inside its shard file (for direct reads that bypass the mapping)
    pub fn file_offset(&self, t: &TensorInfo) -> u64 {
        self.part(t.shard).1 as u64 + t.offset
    }

    /// drop tensor data from the mapping and the page cache (see Mmap::release), whichever shard holds it
    pub fn release(&self, data: &[u8]) {
        self.map.release(data);
        for s in &self.shards {
            s.0.release(data);
        }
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
        let (m, off) = self.part(t.shard);
        let s = off + t.offset as usize;
        &m.bytes()[s..s + t.nbytes()]
    }
}
