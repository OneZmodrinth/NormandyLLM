//! Images: base64 / data URLs, PNG (own inflate) and JPEG (baseline + progressive) decoding to RGB8, and the
//! Pillow-compatible resampling the Qwen-VL preprocessors use. std only.

pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>, // w * h * 3
}

// ------------------------------------------------------------------------------------------------ base64 / data URL

pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0;
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err("invalid base64".into()),
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// "data:image/png;base64,...." (or plain base64) -> bytes
pub fn data_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or("malformed data URL")?;
        if !meta.ends_with(";base64") {
            return Err("only base64 data URLs are supported".into());
        }
        return base64_decode(data);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err("image URLs are not supported, send the image as a data URL".into());
    }
    base64_decode(url)
}

pub fn decode(bytes: &[u8]) -> Result<Rgb, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        jpeg(bytes)
    } else {
        Err("unsupported image format (PNG and JPEG are supported)".into())
    }
}

// ------------------------------------------------------------------------------------------------ inflate (RFC 1951)

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    fn need(&mut self, k: u32) -> Result<(), String> {
        while self.n < k {
            let b = *self.d.get(self.pos).ok_or("inflate: unexpected end of data")? as u64;
            self.pos += 1;
            self.acc |= b << self.n;
            self.n += 8;
        }
        Ok(())
    }
    fn get(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        self.need(k)?;
        let v = (self.acc & ((1u64 << k) - 1)) as u32;
        self.acc >>= k;
        self.n -= k;
        Ok(v)
    }
}

/// canonical Huffman decoding table: (count per length, symbols sorted by code)
struct Huff {
    count: [u16; 16],
    sym: Vec<u16>,
}

impl Huff {
    fn new(lens: &[u8]) -> Huff {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + count[i - 1];
        }
        let mut sym = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        Huff { count, sym }
    }
    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.get(1)? as i32;
            let c = self.count[len] as i32;
            if code - c < first {
                return Ok(self.sym[(index + (code - first)) as usize]);
            }
            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        Err("inflate: bad Huffman code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

pub fn inflate(d: &[u8], size_hint: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(size_hint);
    let mut b = Bits { d, pos: 0, acc: 0, n: 0 };
    loop {
        let last = b.get(1)?;
        let ty = b.get(2)?;
        match ty {
            0 => {
                b.acc = 0;
                b.n = 0; // to byte boundary (whole bytes were consumed into acc: rewind them)
                let p = b.pos;
                let len = u16::from_le_bytes([*d.get(p).ok_or("inflate: eof")?, *d.get(p + 1).ok_or("inflate: eof")?]) as usize;
                let start = p + 4;
                out.extend_from_slice(d.get(start..start + len).ok_or("inflate: stored block overruns")?);
                b.pos = start + len;
            }
            1 | 2 => {
                let (lit, dist) = if ty == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() {
                        *x = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                    }
                    (Huff::new(&l), Huff::new(&[5u8; 30]))
                } else {
                    let hlit = b.get(5)? as usize + 257;
                    let hdist = b.get(5)? as usize + 1;
                    let hclen = b.get(4)? as usize + 4;
                    const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORD.iter().take(hclen) {
                        cl[o] = b.get(3)? as u8;
                    }
                    let ch = Huff::new(&cl);
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = ch.decode(&mut b)?;
                        match s {
                            0..=15 => {
                                lens[i] = s as u8;
                                i += 1;
                            }
                            16 => {
                                let prev = *lens.get(i.wrapping_sub(1)).ok_or("inflate: repeat without previous")?;
                                for _ in 0..3 + b.get(2)? {
                                    *lens.get_mut(i).ok_or("inflate: too many lengths")? = prev;
                                    i += 1;
                                }
                            }
                            17 => i += 3 + b.get(3)? as usize,
                            _ => i += 11 + b.get(7)? as usize,
                        }
                    }
                    if i > hlit + hdist {
                        return Err("inflate: too many lengths".into());
                    }
                    (Huff::new(&lens[..hlit]), Huff::new(&lens[hlit..]))
                };
                loop {
                    let s = lit.decode(&mut b)? as usize;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let k = s - 257;
                        if k >= 29 {
                            return Err("inflate: bad length".into());
                        }
                        let len = LBASE[k] as usize + b.get(LEXT[k] as u32)? as usize;
                        let ds = dist.decode(&mut b)? as usize;
                        if ds >= 30 {
                            return Err("inflate: bad distance".into());
                        }
                        let dd = DBASE[ds] as usize + b.get(DEXT[ds] as u32)? as usize;
                        if dd > out.len() {
                            return Err("inflate: distance too far back".into());
                        }
                        let st = out.len() - dd;
                        for j in 0..len {
                            let v = out[st + j];
                            out.push(v);
                        }
                    }
                }
            }
            _ => return Err("inflate: bad block type".into()),
        }
        if last == 1 {
            return Ok(out);
        }
    }
}

// ------------------------------------------------------------------------------------------------ PNG

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]])
}

pub fn png(d: &[u8]) -> Result<Rgb, String> {
    let mut p = 8;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut pal: Vec<[u8; 3]> = vec![];
    let mut idat = vec![];
    while p + 8 <= d.len() {
        let len = be32(d, p) as usize;
        let ty = &d[p + 4..p + 8];
        let body = d.get(p + 8..p + 8 + len).ok_or("PNG: truncated chunk")?;
        match ty {
            b"IHDR" => {
                w = be32(body, 0) as usize;
                h = be32(body, 4) as usize;
                depth = body[8];
                ctype = body[9];
                interlace = body[12];
            }
            b"PLTE" => pal = body.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        p += 12 + len;
    }
    if w == 0 || h == 0 || w * h > 200_000_000 {
        return Err("PNG: bad size".into());
    }
    let ch = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("PNG: bad color type".into()),
    };
    let bits_pp = ch * depth as usize;
    let bpp = bits_pp.div_ceil(8).max(1);
    if idat.len() < 2 {
        return Err("PNG: no image data".into());
    }
    let raw = inflate(&idat[2..], (w * bits_pp).div_ceil(8) * h + h)?;
    let mut px = vec![0u8; w * h * 3];
    // one (sub)image: unfilter rows, write pixels at (x0 + i * dx, y0 + j * dy)
    let mut off = 0;
    let mut pass = |pw: usize, ph: usize, x0: usize, y0: usize, dx: usize, dy: usize, px: &mut [u8]| -> Result<(), String> {
        if pw == 0 || ph == 0 {
            return Ok(());
        }
        let stride = (pw * bits_pp).div_ceil(8);
        let mut prev = vec![0u8; stride];
        let mut cur = vec![0u8; stride];
        for j in 0..ph {
            let f = *raw.get(off).ok_or("PNG: truncated data")?;
            let row = raw.get(off + 1..off + 1 + stride).ok_or("PNG: truncated data")?;
            off += 1 + stride;
            for i in 0..stride {
                let a = if i >= bpp { cur[i - bpp] as i32 } else { 0 };
                let b = prev[i] as i32;
                let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                let x = row[i] as i32;
                cur[i] = (match f {
                    0 => x,
                    1 => x + a,
                    2 => x + b,
                    3 => x + (a + b) / 2,
                    4 => {
                        let pp = a + b - c;
                        let (pa, pb, pc) = ((pp - a).abs(), (pp - b).abs(), (pp - c).abs());
                        x + if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                    }
                    _ => return Err("PNG: bad filter".into()),
                } & 255) as u8;
            }
            let sample = |i: usize, c: usize| -> u32 {
                // sample c of pixel i, scaled to 8 bits
                match depth {
                    8 => cur[i * ch + c] as u32,
                    16 => cur[(i * ch + c) * 2] as u32,
                    _ => {
                        let bit = (i * ch + c) * depth as usize;
                        let v = (cur[bit / 8] >> (8 - depth as usize - bit % 8)) & ((1 << depth) - 1);
                        if ctype == 3 { v as u32 } else { v as u32 * 255 / ((1 << depth) - 1) }
                    }
                }
            };
            for i in 0..pw {
                let (r, g, b) = match ctype {
                    0 | 4 => {
                        let v = sample(i, 0) as u8;
                        (v, v, v)
                    }
                    3 => {
                        let idx = if depth == 8 { cur[i] as usize } else { sample(i, 0) as usize };
                        let c = pal.get(idx).copied().unwrap_or([0, 0, 0]);
                        (c[0], c[1], c[2])
                    }
                    _ => (sample(i, 0) as u8, sample(i, 1) as u8, sample(i, 2) as u8),
                };
                let o = ((y0 + j * dy) * w + x0 + i * dx) * 3;
                px[o] = r;
                px[o + 1] = g;
                px[o + 2] = b;
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        Ok(())
    };
    if interlace == 0 {
        pass(w, h, 0, 0, 1, 1, &mut px)?;
    } else {
        const A7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];
        for &(x0, y0, dx, dy) in &A7 {
            let pw = (w + dx - 1 - x0) / dx;
            let ph = (h + dy - 1 - y0) / dy;
            if x0 < w && y0 < h {
                pass(pw, ph, x0, y0, dx, dy, &mut px)?;
            }
        }
    }
    Ok(Rgb { w, h, px })
}

// ------------------------------------------------------------------------------------------------ JPEG

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50,
    43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct JHuff {
    // code lookup: (length, code) -> symbol via canonical tables
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl JHuff {
    fn new(counts: &[u8; 16], vals: Vec<u8>) -> JHuff {
        let mut h = JHuff { vals, ..Default::default() };
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 1..=16 {
            let c = counts[l - 1] as i32;
            if c > 0 {
                h.valptr[l] = k;
                h.mincode[l] = code;
                code += c;
                k += c;
                h.maxcode[l] = code - 1;
            } else {
                h.maxcode[l] = -1;
            }
            code <<= 1;
        }
        h.maxcode[17] = i32::MAX;
        h
    }
}

struct JBits<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
    marker_hit: bool,
}

impl<'a> JBits<'a> {
    fn fill(&mut self) {
        while self.n <= 24 {
            let mut b = 0u32;
            if !self.marker_hit && self.pos < self.d.len() {
                b = self.d[self.pos] as u32;
                if b == 0xFF {
                    let nx = *self.d.get(self.pos + 1).unwrap_or(&0);
                    if nx == 0 {
                        self.pos += 2;
                    } else {
                        self.marker_hit = true;
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.acc |= b << (24 - self.n);
            self.n += 8;
        }
    }
    fn bit(&mut self) -> u32 {
        self.fill();
        let v = self.acc >> 31;
        self.acc <<= 1;
        self.n -= 1;
        v
    }
    fn bits(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        self.fill();
        let v = self.acc >> (32 - k);
        self.acc <<= k;
        self.n -= k;
        v
    }
    fn huff(&mut self, h: &JHuff) -> Result<u8, String> {
        let mut code = 0i32;
        for l in 1..=16 {
            code = (code << 1) | self.bit() as i32;
            if code <= h.maxcode[l] {
                return h.vals.get((h.valptr[l] + code - h.mincode[l]) as usize).copied().ok_or_else(|| "JPEG: bad Huffman table".to_string());
            }
        }
        Err("JPEG: bad Huffman code".into())
    }
    fn receive_extend(&mut self, s: u32) -> i32 {
        if s == 0 {
            return 0;
        }
        let v = self.bits(s) as i32;
        if v < (1 << (s - 1)) { v - (1 << s) + 1 } else { v }
    }
    /// restart marker: drop the buffered bits, skip RSTn
    fn restart(&mut self) {
        self.acc = 0;
        self.n = 0;
        self.marker_hit = false;
        while self.pos + 1 < self.d.len() && !(self.d[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.d[self.pos + 1])) {
            self.pos += 1;
        }
        self.pos = (self.pos + 2).min(self.d.len());
    }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    bw: usize, // blocks per line (padded to the MCU grid)
    bh: usize,
    coef: Vec<i32>, // bw * bh * 64, natural order
    dc_pred: i32,
    td: usize,
    ta: usize,
}

fn idct_block(inp: &[i32], q: &[u16; 64], out: &mut [u8], stride: usize) {
    // straightforward separable float IDCT
    static mut COS: [[f32; 8]; 8] = [[0.0; 8]; 8];
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| unsafe {
        for x in 0..8 {
            for u in 0..8 {
                let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                COS[x][u] = cu * (((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI) / 16.0).cos() / 2.0;
            }
        }
    });
    let c = unsafe { &*std::ptr::addr_of!(COS) };
    let mut f = [0f32; 64];
    for i in 0..64 {
        f[i] = inp[i] as f32 * q[i] as f32;
    }
    let mut tmp = [0f32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0;
            for u in 0..8 {
                s += c[x][u] * f[y * 8 + u];
            }
            tmp[y * 8 + x] = s;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut s = 0.0;
            for v in 0..8 {
                s += c[y][v] * tmp[v * 8 + x];
            }
            out[y * stride + x] = (s + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
}

pub fn jpeg(d: &[u8]) -> Result<Rgb, String> {
    let mut qt = [[0u16; 64]; 4];
    let mut dc = vec![JHuff::default(); 4];
    let mut ac = vec![JHuff::default(); 4];
    let mut comps: Vec<Comp> = vec![];
    let (mut w, mut h, mut progressive) = (0usize, 0usize, false);
    let (mut hmax, mut vmax) = (1usize, 1usize);
    let (mut mcux, mut mcuy) = (0usize, 0usize);
    let mut restart = 0usize;
    let mut eobrun = 0u32;
    let mut adobe_transform: Option<u8> = None;
    let mut p = 2;
    let rd16 = |p: usize| -> usize { ((d[p] as usize) << 8) | d[p + 1] as usize };
    loop {
        while p < d.len() && d[p] != 0xFF {
            p += 1;
        }
        while p < d.len() && d[p] == 0xFF {
            p += 1;
        }
        if p >= d.len() {
            break;
        }
        let m = d[p];
        p += 1;
        if m == 0xD9 {
            break;
        }
        if (0xD0..=0xD7).contains(&m) || m == 0x01 {
            continue;
        }
        if p + 2 > d.len() {
            return Err("JPEG: truncated".into());
        }
        let len = rd16(p);
        let seg = d.get(p + 2..p + len).ok_or("JPEG: truncated segment")?;
        match m {
            0xDB => {
                let mut i = 0;
                while i < seg.len() {
                    let (pq, tq) = (seg[i] >> 4, (seg[i] & 15) as usize);
                    i += 1;
                    for k in 0..64 {
                        let v = if pq == 0 { seg[i + k] as u16 } else { ((seg[i + 2 * k] as u16) << 8) | seg[i + 2 * k + 1] as u16 };
                        qt[tq & 3][ZIGZAG[k]] = v;
                    }
                    i += if pq == 0 { 64 } else { 128 };
                }
            }
            0xC4 => {
                let mut i = 0;
                while i + 17 <= seg.len() {
                    let (tc, th) = (seg[i] >> 4, (seg[i] & 15) as usize & 3);
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i + 1..i + 17]);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let vals = seg.get(i + 17..i + 17 + n).ok_or("JPEG: bad DHT")?.to_vec();
                    let t = JHuff::new(&counts, vals);
                    if tc == 0 { dc[th] = t } else { ac[th] = t }
                    i += 17 + n;
                }
            }
            0xC0 | 0xC1 | 0xC2 => {
                progressive = m == 0xC2;
                h = rd16(p + 3);
                w = rd16(p + 5);
                let nc = seg[5] as usize;
                if w == 0 || h == 0 || w * h > 200_000_000 {
                    return Err("JPEG: bad size".into());
                }
                comps.clear();
                for i in 0..nc {
                    let b = &seg[6 + 3 * i..9 + 3 * i];
                    comps.push(Comp { id: b[0], h: (b[1] >> 4) as usize, v: (b[1] & 15) as usize, tq: (b[2] & 3) as usize, bw: 0, bh: 0, coef: vec![], dc_pred: 0, td: 0, ta: 0 });
                }
                hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
                vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
                mcux = w.div_ceil(8 * hmax);
                mcuy = h.div_ceil(8 * vmax);
                for c in comps.iter_mut() {
                    c.bw = mcux * c.h;
                    c.bh = mcuy * c.v;
                    c.coef = vec![0; c.bw * c.bh * 64];
                }
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return Err("JPEG: lossless / hierarchical / arithmetic coding is not supported".into()),
            0xDD => restart = rd16(p + 2),
            0xEE => {
                if seg.starts_with(b"Adobe") && seg.len() >= 12 {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDA => {
                let ns = seg[0] as usize;
                let mut sc: Vec<usize> = vec![];
                for i in 0..ns {
                    let id = seg[1 + 2 * i];
                    let ci = comps.iter().position(|c| c.id == id).ok_or("JPEG: bad scan component")?;
                    comps[ci].td = (seg[2 + 2 * i] >> 4) as usize & 3;
                    comps[ci].ta = (seg[2 + 2 * i] & 15) as usize & 3;
                    sc.push(ci);
                }
                let o = 1 + 2 * ns;
                let (ss, se, ah, al) = (seg[o] as usize, seg[o + 1] as usize, (seg[o + 2] >> 4) as u32, (seg[o + 2] & 15) as u32);
                let mut br = JBits { d, pos: p + len, acc: 0, n: 0, marker_hit: false };
                for c in comps.iter_mut() {
                    c.dc_pred = 0;
                }
                eobrun = 0;
                // blocks of one scan: interleaved (MCUs) or a single component (its blocks inside the image only)
                let single = sc.len() == 1;
                let (units_x, units_y) = if single {
                    let c = &comps[sc[0]];
                    ((w * c.h).div_ceil(8 * hmax), (h * c.v).div_ceil(8 * vmax))
                } else {
                    (mcux, mcuy)
                };
                let mut n_unit = 0usize;
                for uy in 0..units_y {
                    for ux in 0..units_x {
                        if restart > 0 && n_unit > 0 && n_unit % restart == 0 {
                            br.restart();
                            for c in comps.iter_mut() {
                                c.dc_pred = 0;
                            }
                            eobrun = 0;
                        }
                        n_unit += 1;
                        for &ci in &sc {
                            let (ch_, cv_) = if single { (1, 1) } else { (comps[ci].h, comps[ci].v) };
                            for by in 0..cv_ {
                                for bx in 0..ch_ {
                                    let (bxx, byy) = if single { (ux, uy) } else { (ux * comps[ci].h + bx, uy * comps[ci].v + by) };
                                    let c = &mut comps[ci];
                                    let off = (byy * c.bw + bxx) * 64;
                                    let blk = &mut c.coef[off..off + 64];
                                    if !progressive {
                                        let t = br.huff(&dc[c.td])? as u32;
                                        let diff = br.receive_extend(t);
                                        c.dc_pred += diff;
                                        blk[0] = c.dc_pred;
                                        let mut k = 1;
                                        while k < 64 {
                                            let rs = br.huff(&ac[c.ta])? as usize;
                                            let (r, s) = (rs >> 4, (rs & 15) as u32);
                                            if s == 0 {
                                                if r == 15 {
                                                    k += 16;
                                                    continue;
                                                }
                                                break;
                                            }
                                            k += r;
                                            if k > 63 {
                                                break;
                                            }
                                            blk[ZIGZAG[k]] = br.receive_extend(s);
                                            k += 1;
                                        }
                                    } else if ss == 0 {
                                        // DC scan (first / refinement)
                                        if ah == 0 {
                                            let t = br.huff(&dc[c.td])? as u32;
                                            let diff = br.receive_extend(t);
                                            c.dc_pred += diff;
                                            blk[0] = c.dc_pred << al;
                                        } else if br.bit() == 1 {
                                            blk[0] |= 1 << al;
                                        }
                                    } else if ah == 0 {
                                        // AC first pass
                                        if eobrun > 0 {
                                            eobrun -= 1;
                                            continue;
                                        }
                                        let mut k = ss;
                                        while k <= se {
                                            let rs = br.huff(&ac[c.ta])? as usize;
                                            let (r, s) = (rs >> 4, (rs & 15) as u32);
                                            if s == 0 {
                                                if r < 15 {
                                                    eobrun = (1 << r) - 1;
                                                    if r > 0 {
                                                        eobrun += br.bits(r as u32);
                                                    }
                                                    break;
                                                }
                                                k += 16;
                                                continue;
                                            }
                                            k += r;
                                            if k > 63 {
                                                break;
                                            }
                                            blk[ZIGZAG[k]] = br.receive_extend(s) * (1 << al);
                                            k += 1;
                                        }
                                    } else {
                                        // AC refinement
                                        let p1 = 1i32 << al;
                                        let m1 = -1i32 << al;
                                        let mut k = ss;
                                        if eobrun == 0 {
                                            while k <= se {
                                                let rs = br.huff(&ac[c.ta])? as usize;
                                                let (mut r, s) = ((rs >> 4) as i32, (rs & 15) as u32);
                                                let mut val = 0;
                                                if s == 0 {
                                                    if r < 15 {
                                                        eobrun = (1 << r) as u32;
                                                        if r > 0 {
                                                            eobrun += br.bits(r as u32);
                                                        }
                                                        break;
                                                    }
                                                } else {
                                                    val = if br.bit() == 1 { p1 } else { m1 };
                                                }
                                                while k <= se {
                                                    let z = ZIGZAG[k];
                                                    if blk[z] != 0 {
                                                        if br.bit() == 1 && (blk[z] & p1) == 0 {
                                                            blk[z] += if blk[z] >= 0 { p1 } else { m1 };
                                                        }
                                                    } else {
                                                        if r == 0 {
                                                            if val != 0 {
                                                                blk[z] = val;
                                                            }
                                                            k += 1;
                                                            break;
                                                        }
                                                        r -= 1;
                                                    }
                                                    k += 1;
                                                }
                                            }
                                        }
                                        if eobrun > 0 {
                                            while k <= se {
                                                let z = ZIGZAG[k];
                                                if blk[z] != 0 && br.bit() == 1 && (blk[z] & p1) == 0 {
                                                    blk[z] += if blk[z] >= 0 { p1 } else { m1 };
                                                }
                                                k += 1;
                                            }
                                            eobrun -= 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // continue after the scan's entropy-coded data
                p = br.pos;
                while p + 1 < d.len() && !(d[p] == 0xFF && d[p + 1] != 0 && !(0xD0..=0xD7).contains(&d[p + 1])) {
                    p += 1;
                }
                continue;
            }
            _ => {}
        }
        p += len;
    }
    if comps.is_empty() {
        return Err("JPEG: no frame".into());
    }
    // dequantize + IDCT into component planes
    let mut planes: Vec<(Vec<u8>, usize, usize)> = vec![];
    for c in &comps {
        let (pw, ph) = (c.bw * 8, c.bh * 8);
        let mut pl = vec![0u8; pw * ph];
        for by in 0..c.bh {
            for bx in 0..c.bw {
                let off = (by * c.bw + bx) * 64;
                idct_block(&c.coef[off..off + 64], &qt[c.tq], &mut pl[by * 8 * pw + bx * 8..], pw);
            }
        }
        planes.push((pl, pw, ph));
    }
    let mut px = vec![0u8; w * h * 3];
    let sample = |ci: usize, x: usize, y: usize| -> f32 {
        // upsample by pixel-center mapping (bilinear for subsampled chroma)
        let c = &comps[ci];
        let (pl, pw, ph) = (&planes[ci].0, planes[ci].1, planes[ci].2);
        if c.h == hmax && c.v == vmax {
            return pl[y * pw + x] as f32;
        }
        let fx = ((x as f32 + 0.5) * c.h as f32 / hmax as f32 - 0.5).max(0.0);
        let fy = ((y as f32 + 0.5) * c.v as f32 / vmax as f32 - 0.5).max(0.0);
        let (x0, y0) = (fx as usize, fy as usize);
        let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
        let (ax, ay) = (fx - x0 as f32, fy - y0 as f32);
        let g = |xx: usize, yy: usize| pl[yy * pw + xx] as f32;
        (g(x0, y0) * (1.0 - ax) + g(x1, y0) * ax) * (1.0 - ay) + (g(x0, y1) * (1.0 - ax) + g(x1, y1) * ax) * ay
    };
    let ycc = comps.len() == 3 && adobe_transform != Some(0);
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            if comps.len() == 1 {
                let v = sample(0, x, y).round().clamp(0.0, 255.0) as u8;
                px[o] = v;
                px[o + 1] = v;
                px[o + 2] = v;
            } else if comps.len() >= 3 {
                let (a, b, c) = (sample(0, x, y), sample(1, x, y), sample(2, x, y));
                let (r, g, bb) = if ycc {
                    (a + 1.402 * (c - 128.0), a - 0.344136 * (b - 128.0) - 0.714136 * (c - 128.0), a + 1.772 * (b - 128.0))
                } else {
                    (a, b, c)
                };
                px[o] = r.round().clamp(0.0, 255.0) as u8;
                px[o + 1] = g.round().clamp(0.0, 255.0) as u8;
                px[o + 2] = bb.round().clamp(0.0, 255.0) as u8;
            } else {
                return Err("JPEG: unsupported number of components".into());
            }
        }
    }
    if comps.len() == 4 {
        return Err("JPEG: CMYK is not supported".into());
    }
    Ok(Rgb { w, h, px })
}

// ------------------------------------------------------------------------------------------------ resampling

/// Pillow's separable bicubic resampling (a = -0.5, antialiased when shrinking, 22-bit fixed point), as llama.cpp's
/// mtmd uses for the Qwen-VL preprocessors
pub fn resize_bicubic(src: &Rgb, ow: usize, oh: usize) -> Rgb {
    if src.w == ow && src.h == oh {
        return Rgb { w: ow, h: oh, px: src.px.clone() };
    }
    const PB: i32 = 22;
    let filt = |x: f64| -> f64 {
        let x = x.abs();
        let a = -0.5;
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    let weights = |ins: usize, outs: usize| -> (usize, Vec<(usize, usize)>, Vec<i32>) {
        let scale = ins as f64 / outs as f64;
        let fs = scale.max(1.0);
        let support = 2.0 * fs;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = vec![(0, 0); outs];
        let mut w = vec![0i32; outs * ksize];
        for xx in 0..outs {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / fs;
            let xmin = ((center - support + 0.5) as isize).max(0) as usize;
            let xmax = ((center + support + 0.5) as isize).min(ins as isize) as usize;
            let cnt = xmax - xmin;
            let mut pre = vec![0f64; cnt];
            let mut ww = 0.0;
            for x in 0..cnt {
                pre[x] = filt((x as f64 + xmin as f64 - center + 0.5) * ss);
                ww += pre[x];
            }
            for x in 0..cnt {
                let v = if ww != 0.0 { pre[x] / ww } else { pre[x] };
                w[xx * ksize + x] = (v * (1u64 << PB) as f64 + if v < 0.0 { -0.5 } else { 0.5 }) as i32;
            }
            bounds[xx] = (xmin, cnt);
        }
        (ksize, bounds, w)
    };
    let clip = |v: i32| -> u8 { (v >> PB).clamp(0, 255) as u8 };
    // horizontal
    let (kx, bx, wx) = weights(src.w, ow);
    let mut tmp = vec![0u8; ow * src.h * 3];
    for y in 0..src.h {
        for xx in 0..ow {
            let (xmin, cnt) = bx[xx];
            let mut s = [1i32 << (PB - 1); 3];
            for x in 0..cnt {
                let k = wx[xx * kx + x];
                let p = (y * src.w + xmin + x) * 3;
                for c in 0..3 {
                    s[c] += src.px[p + c] as i32 * k;
                }
            }
            for c in 0..3 {
                tmp[(y * ow + xx) * 3 + c] = clip(s[c]);
            }
        }
    }
    // vertical
    let (ky, by, wy) = weights(src.h, oh);
    let mut out = vec![0u8; ow * oh * 3];
    for yy in 0..oh {
        let (ymin, cnt) = by[yy];
        for x in 0..ow * 3 {
            let mut s = 1i32 << (PB - 1);
            for y in 0..cnt {
                s += tmp[(ymin + y) * ow * 3 + x] as i32 * wy[yy * ky + y];
            }
            out[yy * ow * 3 + x] = clip(s);
        }
    }
    Rgb { w: ow, h: oh, px: out }
}

/// Qwen-VL smart_resize: sides rounded (half to even) to multiples of `factor`, pixel count within [min, max]
pub fn smart_resize(w: usize, h: usize, factor: usize, min_px: usize, max_px: usize) -> (usize, usize) {
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    let rnd = |v: f64| -> f64 {
        // round half to even (Python round / nearbyint)
        let r = v.round();
        if (v - v.trunc()).abs() == 0.5 { 2.0 * (v / 2.0).round() } else { r }
    };
    let mut hb = (rnd(hf / f) * f) as usize;
    let mut wb = (rnd(wf / f) * f) as usize;
    if hb * wb > max_px {
        let beta = (hf * wf / max_px as f64).sqrt();
        hb = ((hf / beta / f).floor() * f) as usize;
        wb = ((wf / beta / f).floor() * f) as usize;
    } else if hb * wb < min_px {
        let beta = (min_px as f64 / (hf * wf)).sqrt();
        hb = ((hf * beta / f).ceil() * f) as usize;
        wb = ((wf * beta / f).ceil() * f) as usize;
    }
    (wb.max(factor), hb.max(factor))
}
