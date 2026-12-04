//! Tiered store for MoE expert weights that do not fit in memory (DeepSeek-V4.1: 15360 experts x 12.8 MB = 197 GB).
//!
//!   VRAM   (owned by the GPU model)            hottest experts, resident
//!   RAM    this store: LRU of fixed slots       NORMANDY_EXPERT_RAM_GB (default: half of the free memory)
//!   disks  the GGUF shards, read with O_DIRECT  every copy of a shard found in NORMANDY_DATA_DIRS is used:
//!                                               each read goes to the replica with the shortest queue
//!
//! An expert = its rows of the gate, up and down tensors (three ranges in the file). `prefetch()` queues reads as soon
//! as the router has picked the experts (one layer ahead); `get()` waits only for what is still missing. Routing
//! statistics (count and summed gate weight per expert) are kept for profile-guided placement and pruning.

use crate::dio::{ABuf, DFile, ALIGN};
use crate::gguf::{Gguf, TensorInfo};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// where one part (gate | up | down) of an expert lives
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub shard: u16,
    pub off: u64,
    pub len: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Key {
    pub layer: u16,
    pub expert: u16,
}

/// file copies of one shard (replicas on several disks)
struct Shard {
    files: Vec<(DFile, usize)>, // file, disk index
}

struct Slot {
    key: Option<Key>,
    buf: ABuf,
    /// offsets of gate / up / down inside buf
    at: [usize; 3],
    state: SlotState,
    /// parts still being read (3 -> 0)
    pending: u8,
    /// users holding the data (get .. release)
    pins: u32,
    tick: u64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SlotState {
    Free,
    Loading,
    Ready,
}

struct Inner {
    slots: Vec<Slot>,
    map: HashMap<Key, usize>,
    tick: u64,
    /// per disk: queued jobs (slot, part)
    queues: Vec<VecDeque<(usize, usize)>>,
    busy: Vec<u32>,
    stop: bool,
}

pub struct Stats {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub waits: AtomicU64,
    pub wait_ns: AtomicU64,
    pub disk_bytes: Vec<AtomicU64>,
    pub disk_ns: Vec<AtomicU64>,
}

pub struct ExpertStore {
    parts: Vec<Vec<[Range; 3]>>, // [layer][expert]
    shards: Vec<Shard>,
    pub disks: Vec<PathBuf>,
    inner: Mutex<Inner>,
    ready: Condvar,
    work: Condvar,
    pub stats: Stats,
    slot_bytes: usize,
    /// routing statistics: [layer][expert] -> (count, summed weight)
    route: Mutex<Vec<Vec<(u32, f32)>>>,
}

/// MemAvailable from /proc/meminfo in bytes (0 if unknown)
pub fn available_ram() -> usize {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
        .map(|kb| kb * 1024).unwrap_or(0)
}

fn disk_of(p: &std::path::Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).map(|m| m.dev()).unwrap_or(0)
}

impl ExpertStore {
    /// `tensors(layer)` = the gate / up / down expert tensors of a layer (3D: [n_expert][rows][cols]); layers without
    /// routed experts return None.
    pub fn open(g: &'static Gguf, n_layer: usize, tensors: impl Fn(usize) -> Option<[&'static TensorInfo; 3]>,
                ram_bytes: usize) -> Result<Arc<ExpertStore>, String> {
        // replicas: every directory that holds a file with the shard's name
        let first = g.shard_path_of(0).to_path_buf();
        let dirs = crate::gguf::data_dirs(&first);
        let mut devs: Vec<u64> = Vec::new();
        let mut disks: Vec<PathBuf> = Vec::new();
        let mut shards = Vec::new();
        for s in 0..=g.shards.len() {
            let p = g.shard_path_of(s as u16).to_path_buf();
            let name = p.file_name().unwrap().to_owned();
            let mut files = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for d in std::iter::once(p.parent().unwrap().to_path_buf()).chain(dirs.iter().cloned()) {
                let c = d.join(&name);
                let Ok(canon) = c.canonicalize() else { continue };
                if !seen.insert(canon.clone()) {
                    continue;
                }
                let dev = disk_of(&canon);
                let di = match devs.iter().position(|&x| x == dev) {
                    Some(i) => i,
                    None => {
                        devs.push(dev);
                        disks.push(canon.parent().unwrap().to_path_buf());
                        devs.len() - 1
                    }
                };
                files.push((DFile::open(&canon).map_err(|e| format!("{}: {e}", canon.display()))?, di));
            }
            shards.push(Shard { files });
        }
        let mut parts = Vec::new();
        let mut max_part = [0usize; 3];
        for il in 0..n_layer {
            let Some(ts) = tensors(il) else {
                parts.push(Vec::new());
                continue;
            };
            let n_exp = ts[0].dims[2] as usize;
            let mut v = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let mut r = [Range { shard: 0, off: 0, len: 0 }; 3];
                for (k, t) in ts.iter().enumerate() {
                    let per = t.nbytes() / n_exp;
                    r[k] = Range { shard: t.shard, off: g.file_offset(t) + (e * per) as u64, len: per as u32 };
                    max_part[k] = max_part[k].max(per);
                }
                v.push(r);
            }
            parts.push(v);
        }
        // a slot holds the three parts, each with room for the alignment of direct reads
        let pad = |n: usize| (n + 2 * ALIGN).div_ceil(ALIGN) * ALIGN;
        let at = [0, pad(max_part[0]), pad(max_part[0]) + pad(max_part[1])];
        let slot_bytes = at[2] + pad(max_part[2]);
        let n_slots = (ram_bytes / slot_bytes.max(1)).max(8);
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(Slot { key: None, buf: ABuf::new(slot_bytes), at, state: SlotState::Free, pending: 0, pins: 0, tick: 0 });
        }
        let nd = disks.len();
        let n_exp = parts.iter().map(|v| v.len()).max().unwrap_or(0);
        let store = Arc::new(ExpertStore {
            route: Mutex::new((0..n_layer).map(|_| vec![(0u32, 0f32); n_exp]).collect()),
            parts,
            shards,
            disks,
            inner: Mutex::new(Inner { slots, map: HashMap::new(), tick: 0, queues: vec![VecDeque::new(); nd], busy: vec![0; nd], stop: false }),
            ready: Condvar::new(),
            work: Condvar::new(),
            stats: Stats {
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                waits: AtomicU64::new(0),
                wait_ns: AtomicU64::new(0),
                disk_bytes: (0..nd).map(|_| AtomicU64::new(0)).collect(),
                disk_ns: (0..nd).map(|_| AtomicU64::new(0)).collect(),
            },
            slot_bytes,
        });
        // readers: NORMANDY_DISK_READERS per disk (default 2: an NVMe is saturated with 2 x 12 MB in flight)
        let per: usize = std::env::var("NORMANDY_DISK_READERS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 16);
        for d in 0..nd {
            for _ in 0..per {
                let s = store.clone();
                std::thread::Builder::new().name(format!("expert-io-{d}")).spawn(move || s.reader(d)).unwrap();
            }
        }
        Ok(store)
    }

    pub fn n_slots(&self) -> usize {
        self.inner.lock().unwrap().slots.len()
    }
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }
    pub fn expert_bytes(&self, k: Key) -> usize {
        self.parts[k.layer as usize][k.expert as usize].iter().map(|r| r.len as usize).sum()
    }

    /// replica of a shard with the least work queued on its disk
    fn pick(&self, inner: &Inner, shard: u16) -> usize {
        let sh = &self.shards[shard as usize];
        sh.files.iter().map(|&(_, d)| d).min_by_key(|&d| inner.queues[d].len() as u32 + inner.busy[d]).unwrap()
    }

    /// slot for key (allocating and queueing its reads if absent); returns the slot index
    fn ensure(&self, inner: &mut Inner, k: Key, count_stats: bool) -> usize {
        inner.tick += 1;
        let t = inner.tick;
        if let Some(&s) = inner.map.get(&k) {
            inner.slots[s].tick = t;
            if count_stats {
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
            }
            return s;
        }
        if count_stats {
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
        }
        // least recently used unpinned ready (or free) slot
        let victim = (0..inner.slots.len())
            .filter(|&i| inner.slots[i].pins == 0 && inner.slots[i].state != SlotState::Loading)
            .min_by_key(|&i| if inner.slots[i].state == SlotState::Free { 0 } else { inner.slots[i].tick })
            .expect("expert store: all slots pinned or loading (raise NORMANDY_EXPERT_RAM_GB)");
        if let Some(old) = inner.slots[victim].key.take() {
            inner.map.remove(&old);
        }
        let sl = &mut inner.slots[victim];
        sl.key = Some(k);
        sl.state = SlotState::Loading;
        sl.pending = 3;
        sl.tick = t;
        inner.map.insert(k, victim);
        // three reads, each to the least busy copy of its shard; a slot is ready when all three are done
        let r = self.parts[k.layer as usize][k.expert as usize];
        for (p, rg) in r.iter().enumerate() {
            let d = self.pick(inner, rg.shard);
            inner.queues[d].push_back((victim, p));
        }
        self.work.notify_all();
        victim
    }

    /// queue reads for experts that will be needed soon (no waiting)
    pub fn prefetch(&self, keys: &[Key]) {
        let mut inner = self.inner.lock().unwrap();
        for &k in keys {
            self.ensure(&mut inner, k, false);
        }
    }

    /// pins and returns the three parts of each expert (waiting for reads still in flight); call `release` after use
    pub fn get(&self, keys: &[Key]) -> Vec<(usize, [&[u8]; 3])> {
        let mut inner = self.inner.lock().unwrap();
        let slots: Vec<usize> = keys.iter().map(|&k| {
            let s = self.ensure(&mut inner, k, true);
            inner.slots[s].pins += 1;
            s
        }).collect();
        let t0 = std::time::Instant::now();
        let mut waited = false;
        while slots.iter().any(|&s| inner.slots[s].state != SlotState::Ready) {
            waited = true;
            inner = self.ready.wait(inner).unwrap();
        }
        if waited {
            self.stats.waits.fetch_add(1, Ordering::Relaxed);
            self.stats.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        slots.iter().zip(keys).map(|(&s, &k)| {
            let sl = &inner.slots[s];
            let r = self.parts[k.layer as usize][k.expert as usize];
            let base = sl.buf.as_slice();
            // the slot buffer lives as long as the store; pinned slots are never reused
            let part = |p: usize| -> &[u8] {
                let skip = (r[p].off % ALIGN as u64) as usize;
                let b = &base[sl.at[p] + skip..sl.at[p] + skip + r[p].len as usize];
                unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }
            };
            (s, [part(0), part(1), part(2)])
        }).collect()
    }

    pub fn release(&self, slots: &[usize]) {
        let mut inner = self.inner.lock().unwrap();
        for &s in slots {
            inner.slots[s].pins -= 1;
        }
    }

    fn reader(&self, d: usize) {
        loop {
            let (slot, part, rg, file, buf_at) = {
                let mut inner = self.inner.lock().unwrap();
                loop {
                    if inner.stop {
                        return;
                    }
                    if let Some(j) = inner.queues[d].pop_front() {
                        inner.busy[d] += 1;
                        let k = inner.slots[j.0].key.unwrap();
                        let rg = self.parts[k.layer as usize][k.expert as usize][j.1];
                        let fi = self.shards[rg.shard as usize].files.iter().position(|&(_, dd)| dd == d).unwrap();
                        let at = inner.slots[j.0].at[j.1];
                        let ptr = inner.slots[j.0].buf.as_slice().as_ptr() as usize;
                        break (j.0, j.1, rg, (rg.shard, fi), (ptr, at));
                    }
                    inner = self.work.wait(inner).unwrap();
                }
            };
            let t0 = std::time::Instant::now();
            let f = &self.shards[file.0 as usize].files[file.1].0;
            // the slot is pinned while loading, so its buffer is ours until we mark it ready
            let dst = unsafe { std::slice::from_raw_parts_mut((buf_at.0 + buf_at.1) as *mut u8, self.slot_bytes - buf_at.1) };
            let res = f.read(rg.off, rg.len as usize, dst);
            self.stats.disk_bytes[d].fetch_add(rg.len as u64, Ordering::Relaxed);
            self.stats.disk_ns[d].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Err(e) = &res {
                eprintln!("[normandy] expert read failed (disk {d}, shard {}, offset {}): {e}", rg.shard, rg.off);
            }
            let mut inner = self.inner.lock().unwrap();
            inner.busy[d] -= 1;
            let _ = part;
            let sl = &mut inner.slots[slot];
            sl.pending -= 1;
            if sl.pending == 0 {
                // all three parts are in: ready (a failed read leaves zeros; it was reported above)
                sl.state = SlotState::Ready;
                self.ready.notify_all();
            }
        }
    }

    /// records the router's choice (count + weight) for profile-guided placement and pruning
    pub fn record(&self, layer: usize, ids: &[usize], w: &[f32]) {
        let mut r = self.route.lock().unwrap();
        for (&e, &x) in ids.iter().zip(w) {
            r[layer][e].0 += 1;
            r[layer][e].1 += x;
        }
    }

    /// writes the routing profile: one line per layer, "count:weight" per expert
    pub fn save_profile(&self, path: &std::path::Path) -> std::io::Result<()> {
        let r = self.route.lock().unwrap();
        let mut s = String::new();
        for l in r.iter() {
            s.push_str(&l.iter().map(|(c, w)| format!("{c}:{w:.3}")).collect::<Vec<_>>().join(" "));
            s.push('\n');
        }
        std::fs::write(path, s)
    }

    pub fn report(&self) -> String {
        let st = &self.stats;
        let (h, m) = (st.hits.load(Ordering::Relaxed), st.misses.load(Ordering::Relaxed));
        let mut out = format!("RAM tier: {} slots x {:.1} MB, hit rate {:.1}% ({h} hits, {m} misses), waited {:.2} s in {} gets",
            self.n_slots(), self.slot_bytes as f64 / 1e6, 100.0 * h as f64 / (h + m).max(1) as f64,
            st.wait_ns.load(Ordering::Relaxed) as f64 / 1e9, st.waits.load(Ordering::Relaxed));
        for (i, d) in self.disks.iter().enumerate() {
            let b = st.disk_bytes[i].load(Ordering::Relaxed) as f64;
            let ns = st.disk_ns[i].load(Ordering::Relaxed) as f64;
            out += &format!("\n  disk {i} {}: {:.2} GB read, {:.2} GB/s per reader thread", d.display(), b / 1e9, if ns > 0.0 { b / ns } else { 0.0 });
        }
        out
    }
}

impl Drop for ExpertStore {
    fn drop(&mut self) {
        if let Ok(mut i) = self.inner.lock() {
            i.stop = true;
        }
        self.work.notify_all();
    }
}
