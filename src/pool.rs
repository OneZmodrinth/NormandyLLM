//! Persistent worker pool: `run(n, f)` executes f(0..n) on all cores without spawning threads per call.
//! Workers spin briefly for new work (decode issues hundreds of small parallel jobs per token), then park.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

struct Job {
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
}
unsafe impl Send for Job {}

struct Shared {
    epoch: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    acks: AtomicUsize,
    job: Mutex<Option<Job>>,
    cv: Condvar,
    cv_lock: Mutex<()>,
}

pub struct Pool {
    sh: Arc<Shared>,
    threads: usize,
    lock: Mutex<()>,
}

static POOL: OnceLock<Pool> = OnceLock::new();

pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(crate::linalg::n_threads()))
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let sh = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            acks: AtomicUsize::new(0),
            job: Mutex::new(None),
            cv: Condvar::new(),
            cv_lock: Mutex::new(()),
        });
        for _ in 1..threads {
            let sh = sh.clone();
            std::thread::spawn(move || worker(sh));
        }
        Pool { sh, threads, lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// f(i) for all i in 0..n, distributed over the pool (the calling thread works too).
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if n == 1 || self.threads == 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let _g = self.lock.lock().unwrap(); // one job at a time
        let sh = &self.sh;
        // erase the lifetime: we do not return before every worker has left the job
        let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f as *const (dyn Fn(usize) + Sync)) };
        *sh.job.lock().unwrap() = Some(Job { f: fp, n });
        sh.next.store(0, Ordering::SeqCst);
        sh.done.store(0, Ordering::SeqCst);
        sh.acks.store(0, Ordering::SeqCst);
        sh.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _l = sh.cv_lock.lock().unwrap();
            sh.cv.notify_all();
        }
        loop {
            let i = sh.next.fetch_add(1, Ordering::AcqRel);
            if i >= n {
                break;
            }
            f(i);
            sh.done.fetch_add(1, Ordering::AcqRel);
        }
        // every worker acknowledges every job: none can still hold `f` (or pick up a stale one) after we return
        while sh.done.load(Ordering::Acquire) < n || sh.acks.load(Ordering::Acquire) < self.threads - 1 {
            std::hint::spin_loop();
        }
        *sh.job.lock().unwrap() = None;
    }
}

fn worker(sh: Arc<Shared>) {
    let mut seen = 0usize;
    loop {
        // spin a little, then sleep until the next job
        let mut spins = 0u32;
        while sh.epoch.load(Ordering::Acquire) == seen {
            if spins < 20_000 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let l = sh.cv_lock.lock().unwrap();
                if sh.epoch.load(Ordering::Acquire) == seen {
                    let _ = sh.cv.wait_timeout(l, std::time::Duration::from_millis(50)).unwrap();
                }
            }
        }
        seen = sh.epoch.load(Ordering::Acquire);
        let job = sh.job.lock().unwrap().as_ref().map(|j| (j.f, j.n));
        if let Some((fp, n)) = job {
            let f = unsafe { &*fp };
            loop {
                let i = sh.next.fetch_add(1, Ordering::AcqRel);
                if i >= n {
                    break;
                }
                f(i);
                sh.done.fetch_add(1, Ordering::AcqRel);
            }
        }
        sh.acks.fetch_add(1, Ordering::AcqRel);
    }
}
