//! Tiny built-in profiler: NORMANDY_PROFILE=1 prints time per category at exit of a run.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static TABLE: Mutex<Vec<(String, u64, u64)>> = Mutex::new(Vec::new());
pub static BYTES: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    *ON.get_or_init(|| std::env::var("NORMANDY_PROFILE").is_ok())
}

pub fn add(cat: &str, ns: u64) {
    let mut t = TABLE.lock().unwrap();
    match t.iter_mut().find(|e| e.0 == cat) {
        Some(e) => {
            e.1 += ns;
            e.2 += 1;
        }
        None => t.push((cat.to_string(), ns, 1)),
    }
}

pub struct Scope(&'static str, std::time::Instant, bool);
pub fn scope(cat: &'static str) -> Scope {
    Scope(cat, std::time::Instant::now(), enabled())
}
impl Drop for Scope {
    fn drop(&mut self) {
        if self.2 {
            add(self.0, self.1.elapsed().as_nanos() as u64);
        }
    }
}

pub fn report() {
    if !enabled() {
        return;
    }
    let mut t = TABLE.lock().unwrap().clone();
    t.sort_by(|a, b| b.1.cmp(&a.1));
    let total: u64 = t.iter().map(|e| e.1).sum();
    eprintln!("--- profile ---");
    for (c, ns, n) in t {
        eprintln!("{c:24} {:9.1} ms {:5.1} %  ({n} calls)", ns as f64 / 1e6, 100.0 * ns as f64 / total.max(1) as f64);
    }
    let _ = BYTES.load(Ordering::Relaxed);
}

pub fn reset() {
    TABLE.lock().unwrap().clear();
}
