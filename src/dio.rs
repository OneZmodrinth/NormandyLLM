//! Direct (unbuffered) file reads for streaming weights from SSDs: O_DIRECT bypasses the page cache, so the RAM
//! goes to our own expert cache instead of being filled twice; several files on several disks are read in parallel.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

pub const ALIGN: usize = 4096;
const O_DIRECT: i32 = 0o40000;

/// A heap buffer aligned for O_DIRECT.
pub struct ABuf {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for ABuf {}
unsafe impl Sync for ABuf {}

impl ABuf {
    pub fn new(len: usize) -> ABuf {
        let len = len.div_ceil(ALIGN).max(1) * ALIGN;
        let ptr = unsafe { alloc_zeroed(Layout::from_size_align(len, ALIGN).unwrap()) };
        assert!(!ptr.is_null(), "out of memory ({len} bytes)");
        ABuf { ptr, len }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut(&self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for ABuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.len, ALIGN).unwrap()) }
    }
}

/// A file opened for direct reads (falls back to buffered reads where the filesystem refuses O_DIRECT).
pub struct DFile {
    f: File,
    pub direct: bool,
    pub len: u64,
}

impl DFile {
    pub fn open(p: &Path) -> std::io::Result<DFile> {
        match OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p) {
            Ok(f) => {
                let len = f.metadata()?.len();
                Ok(DFile { f, direct: true, len })
            }
            Err(_) => {
                let f = File::open(p)?;
                let len = f.metadata()?.len();
                Ok(DFile { f, direct: false, len })
            }
        }
    }

    /// Reads `len` bytes at `off` into `buf`; returns the position of the data inside `buf` (direct reads start
    /// at the aligned offset below `off`). `buf` must hold `len + 2 * ALIGN` bytes.
    pub fn read(&self, off: u64, len: usize, buf: &mut [u8]) -> std::io::Result<usize> {
        let (start, skip) = if self.direct { (off & !(ALIGN as u64 - 1), (off % ALIGN as u64) as usize) } else { (off, 0) };
        let mut want = if self.direct { (skip + len).div_ceil(ALIGN) * ALIGN } else { len };
        let end = start + want as u64;
        if end > self.len {
            // the file's tail: direct reads may come back short, that is fine as long as the data is complete
            want = if self.direct { ((self.len - start) as usize).div_ceil(ALIGN) * ALIGN } else { (self.len - start) as usize };
        }
        let mut got = 0;
        while got < skip + len {
            let n = self.f.read_at(&mut buf[got..want], start + got as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
            }
            got += n;
        }
        Ok(skip)
    }
}

/// Random-read benchmark of the expert access pattern: `threads` readers per file, blocks of `block` bytes at random
/// aligned offsets, all files at once. Returns GB/s per file and in total.
pub fn bench(paths: &[&Path], block: usize, threads: usize, secs: f64) -> Vec<(String, f64, bool)> {
    let files: Vec<DFile> = paths.iter().map(|p| DFile::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).collect();
    let bytes: Vec<std::sync::atomic::AtomicU64> = files.iter().map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for (fi, f) in files.iter().enumerate() {
            for th in 0..threads {
                let bytes = &bytes;
                s.spawn(move || {
                    let mut buf = ABuf::new(block + 2 * ALIGN);
                    let mut x = 0x9E3779B97F4A7C15u64 ^ ((fi as u64) << 32) ^ th as u64;
                    let span = f.len.saturating_sub(block as u64 + ALIGN as u64).max(1);
                    while t0.elapsed().as_secs_f64() < secs {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let off = (x % span) & !(ALIGN as u64 - 1);
                        if f.read(off, block, buf.as_mut()).is_ok() {
                            bytes[fi].fetch_add(block as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    drop(std::mem::replace(&mut buf, ABuf::new(1)));
                });
            }
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    paths.iter().zip(&bytes).zip(&files)
        .map(|((p, b), f)| (p.display().to_string(), b.load(std::sync::atomic::Ordering::Relaxed) as f64 / dt / 1e9, f.direct)).collect()
}
