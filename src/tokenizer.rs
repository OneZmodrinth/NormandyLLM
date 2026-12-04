//! Byte-level BPE tokenizer (GPT-2 family: Qwen, Llama 3, ...) read from the GGUF vocabulary.
//!
//! Pre-tokenization follows the model's split regex; it is implemented as a hand-written scanner (no regex engine).
//! Qwen3.5 ("qwen35"):
//!   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//!   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! Special tokens (control / user-defined) are matched in the raw text first, like llama.cpp with parse_special.

use crate::gguf::Gguf;
use std::collections::HashMap;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_type: Vec<i32>,
    ids: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // pair -> (rank, merged id)
    specials: Vec<(String, u32)>,            // longest first
    special_first: HashMap<u8, Vec<usize>>,  // first byte -> indices into specials
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub eot: Vec<u32>,
    pre: Pre,
    /// llama.cpp ignore_merges: a pre-token that is a whole vocabulary entry becomes that token directly
    ignore_merges: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Pre {
    Qwen35,
    Qwen2,
    /// DeepSeek-V3 family (deepseek-v3, joyai-llm, hunyuan-dense): three regexes applied one after another
    DeepSeek3,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

// ---- unicode classes (std has Alphabetic / Numeric / White_Space; marks are approximated by their main blocks)
fn is_mark(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0 | 0x07EB..=0x07F3 | 0x0816..=0x082D | 0x0859..=0x085B | 0x08D3..=0x0903
        | 0x093A..=0x093C | 0x093E..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963 | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09CD
        | 0x09D7 | 0x09E2..=0x09E3 | 0x0A01..=0x0A03 | 0x0A3C..=0x0A51 | 0x0A70..=0x0A71 | 0x0A75 | 0x0A81..=0x0A83
        | 0x0ABC | 0x0ABE..=0x0ACD | 0x0AE2..=0x0AE3 | 0x0B01..=0x0B03 | 0x0B3C | 0x0B3E..=0x0B57 | 0x0B62..=0x0B63
        | 0x0B82 | 0x0BBE..=0x0BCD | 0x0BD7 | 0x0C00..=0x0C04 | 0x0C3E..=0x0C56 | 0x0C62..=0x0C63 | 0x0C81..=0x0C83
        | 0x0CBC | 0x0CBE..=0x0CD6 | 0x0CE2..=0x0CE3 | 0x0D00..=0x0D03 | 0x0D3B..=0x0D3C | 0x0D3E..=0x0D4D | 0x0D57
        | 0x0D62..=0x0D63 | 0x0D82..=0x0D83 | 0x0DCA..=0x0DDF | 0x0DF2..=0x0DF3 | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECD | 0x0F18..=0x0F19 | 0x0F35 | 0x0F37 | 0x0F39 | 0x0F3E..=0x0F3F
        | 0x0F71..=0x0F84 | 0x0F86..=0x0F87 | 0x0F8D..=0x0FBC | 0x0FC6 | 0x102B..=0x103E | 0x1056..=0x1059 | 0x105E..=0x1060
        | 0x1062..=0x1064 | 0x1067..=0x106D | 0x1071..=0x1074 | 0x1082..=0x108D | 0x108F | 0x109A..=0x109D | 0x135D..=0x135F
        | 0x1712..=0x1714 | 0x1732..=0x1734 | 0x1752..=0x1753 | 0x1772..=0x1773 | 0x17B4..=0x17D3 | 0x17DD | 0x180B..=0x180D
        | 0x1885..=0x1886 | 0x18A9 | 0x1920..=0x193B | 0x1A17..=0x1A1B | 0x1A55..=0x1A7F | 0x1AB0..=0x1AFF | 0x1B00..=0x1B04
        | 0x1B34..=0x1B44 | 0x1B6B..=0x1B73 | 0x1B80..=0x1B82 | 0x1BA1..=0x1BAD | 0x1BE6..=0x1BF3 | 0x1C24..=0x1C37
        | 0x1CD0..=0x1CD2 | 0x1CD4..=0x1CE8 | 0x1CED | 0x1CF4 | 0x1CF7..=0x1CF9 | 0x1DC0..=0x1DFF | 0x20D0..=0x20F0
        | 0x2CEF..=0x2CF1 | 0x2D7F | 0x2DE0..=0x2DFF | 0x302A..=0x302F | 0x3099..=0x309A | 0xA66F..=0xA672 | 0xA674..=0xA67D
        | 0xA69E..=0xA69F | 0xA6F0..=0xA6F1 | 0xA802 | 0xA806 | 0xA80B | 0xA823..=0xA827 | 0xA880..=0xA881 | 0xA8B4..=0xA8C5
        | 0xA8E0..=0xA8F1 | 0xA8FF | 0xA926..=0xA92D | 0xA947..=0xA953 | 0xA980..=0xA983 | 0xA9B3..=0xA9C0 | 0xAA29..=0xAA36
        | 0xAA43 | 0xAA4C..=0xAA4D | 0xAAEB..=0xAAEF | 0xAAF5..=0xAAF6 | 0xABE3..=0xABEA | 0xABEC..=0xABED | 0xFB1E
        | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F | 0x1F3FB..=0x1F3FF | 0xE0100..=0xE01EF)
}
#[inline]
fn is_n(c: char) -> bool {
    c.is_numeric()
}
#[inline]
fn is_l(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric() && !is_mark(c)
}
#[inline]
fn is_lm(c: char) -> bool {
    (c.is_alphabetic() && !c.is_numeric()) || is_mark(c)
}
#[inline]
fn is_s(c: char) -> bool {
    c.is_whitespace()
}
#[inline]
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// Splits `s` into pre-tokens (byte ranges) following the Qwen regexes.
fn pre_split(s: &str, pre: Pre) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| if i < n { Some(cs[i].1) } else { None };
    let byte = |i: usize| if i < n { cs[i].0 } else { s.len() };
    let letter = |c: char| if pre == Pre::Qwen35 { is_lm(c) } else { is_l(c) };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i].1;
        let mut end = 0usize;
        // 1. contractions
        if c == '\'' {
            if let Some(c1) = at(i + 1) {
                let l1 = c1.to_ascii_lowercase();
                let l2 = at(i + 2).map(|x| x.to_ascii_lowercase());
                if matches!(l1, 's' | 't' | 'm' | 'd') {
                    end = i + 2;
                } else if (l1 == 'r' || l1 == 'v') && l2 == Some('e') || l1 == 'l' && l2 == Some('l') {
                    end = i + 3;
                }
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}(\p{M})]+
        if end == 0 {
            let prefix_ok = !is_nl(c) && !is_l(c) && !is_n(c);
            let mut j = if prefix_ok { i + 1 } else { i };
            let try_from = |mut j: usize| {
                let st = j;
                while let Some(x) = at(j) {
                    if letter(x) {
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j > st {
                    j
                } else {
                    0
                }
            };
            let mut e = if prefix_ok { try_from(j) } else { 0 };
            if e == 0 {
                j = i;
                e = try_from(j);
            }
            end = e;
        }
        // 3. \p{N} (single digit)
        if end == 0 && is_n(c) {
            end = i + 1;
        }
        // 4. ' ?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*'
        if end == 0 {
            let mut j = i;
            if c == ' ' {
                j += 1;
            }
            let st = j;
            while let Some(x) = at(j) {
                if !is_s(x) && !letter(x) && !is_n(x) {
                    j += 1;
                } else {
                    break;
                }
            }
            if j > st {
                while let Some(x) = at(j) {
                    if is_nl(x) {
                        j += 1;
                    } else {
                        break;
                    }
                }
                end = j;
            }
        }
        if end == 0 && is_s(c) {
            let mut j = i;
            while at(j).map(is_s).unwrap_or(false) {
                j += 1;
            }
            // 5. \s*[\r\n]+  -> up to and including the last newline of the whitespace run
            if let Some(last_nl) = (i..j).rev().find(|&k| is_nl(cs[k].1)) {
                end = last_nl + 1;
            } else if j == n {
                // 6. \s+(?!\S) at the end of the text: the whole run
                end = j;
            } else if j - i >= 2 {
                // 6. \s+(?!\S): leave the last whitespace for the next token
                end = j - 1;
            } else {
                // 7. \s+
                end = j;
            }
        }
        if end == 0 {
            end = i + 1; // cannot happen with the classes above; never stall
        }
        out.push((byte(i), byte(end)));
        i = end;
    }
    out
}

// ---- DeepSeek-V3 pre-tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM / JOYAI_LLM):
//   1. \p{N}{1,3}
//   2. [一-龥぀-ゟ゠-ヿ]+
//   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*
//      |\s*[\r\n]+|\s+(?!\S)|\s+
// Each regex splits the pieces of the previous one; text between matches stays a piece of its own.

/// \p{P} or \p{S}: all ASCII punctuation; elsewhere anything that is not a letter, mark, number, space or control
fn is_ps(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    !(c.is_alphabetic() || c.is_numeric() || c.is_whitespace() || c.is_control() || is_mark(c))
}
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

/// pieces of [a, b) (char indices) by a matcher: `m(i)` = end of a match starting at i, or 0
fn split_by(a: usize, b: usize, m: &dyn Fn(usize, usize) -> usize, out: &mut Vec<(usize, usize)>) {
    let (mut i, mut gap) = (a, a);
    while i < b {
        let e = m(i, b);
        if e > i {
            if gap < i {
                out.push((gap, i));
            }
            out.push((i, e));
            i = e;
            gap = e;
        } else {
            i += 1;
        }
    }
    if gap < b {
        out.push((gap, b));
    }
}

fn pre_split_ds3(s: &str) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let ch = |i: usize| cs[i].1;
    // 1. digits in runs of at most three
    let mut p1 = Vec::new();
    split_by(0, n, &|i, b| {
        let mut j = i;
        while j < b && j < i + 3 && is_n(ch(j)) {
            j += 1;
        }
        j
    }, &mut p1);
    // 2. CJK runs
    let mut p2 = Vec::new();
    for &(a, b) in &p1 {
        split_by(a, b, &|i, b| {
            let mut j = i;
            while j < b && is_cjk(ch(j)) {
                j += 1;
            }
            j
        }, &mut p2);
    }
    // 3. the main expression
    let lm = |c: char| (c.is_alphabetic() && !c.is_numeric()) || is_mark(c);
    let main = |i: usize, b: usize| -> usize {
        let c = ch(i);
        // [ASCII punct][A-Za-z]+
        if c.is_ascii_punctuation() && i + 1 < b && ch(i + 1).is_ascii_alphabetic() {
            let mut j = i + 1;
            while j < b && ch(j).is_ascii_alphabetic() {
                j += 1;
            }
            return j;
        }
        // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        let letters = |st: usize| {
            let mut j = st;
            while j < b && lm(ch(j)) {
                j += 1;
            }
            if j > st { j } else { 0 }
        };
        if !is_nl(c) && !is_l(c) && !is_ps(c) {
            let e = letters(i + 1);
            if e > 0 {
                return e;
            }
        }
        let e = letters(i);
        if e > 0 {
            return e;
        }
        //  ?[\p{P}\p{S}]+[\r\n]*
        let st = if c == ' ' { i + 1 } else { i };
        let mut j = st;
        while j < b && is_ps(ch(j)) {
            j += 1;
        }
        if j > st {
            while j < b && is_nl(ch(j)) {
                j += 1;
            }
            return j;
        }
        // whitespace alternatives
        if is_s(c) {
            let mut j = i;
            while j < b && is_s(ch(j)) {
                j += 1;
            }
            if let Some(last_nl) = (i..j).rev().find(|&k| is_nl(ch(k))) {
                return last_nl + 1; // \s*[\r\n]+
            }
            if j == b || j == n {
                return j; // \s+(?!\S) at the end of the piece
            }
            return if j - i >= 2 { j - 1 } else { j }; // \s+(?!\S) leaves the last space, else \s+
        }
        0
    };
    let mut p3 = Vec::new();
    for &(a, b) in &p2 {
        split_by(a, b, &main, &mut p3);
    }
    let byte = |i: usize| if i < n { cs[i].0 } else { s.len() };
    p3.into_iter().map(|(a, b)| (byte(a), byte(b))).collect()
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let model = g.str("tokenizer.ggml.model").unwrap_or("");
        if model != "gpt2" {
            return Err(format!("tokenizer model {model} is not supported yet (only byte-level BPE / gpt2)"));
        }
        let pre_name = g.str("tokenizer.ggml.pre").unwrap_or("");
        let ignore_merges = matches!(pre_name, "qwen4" | "llama3" | "llama-bpe");
        let pre = match pre_name {
            "qwen35" | "qwen4" => Pre::Qwen35,
            "deepseek-v3" | "joyai-llm" | "hunyuan-dense" => Pre::DeepSeek3,
            _ => Pre::Qwen2,
        };
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("no tokens")?
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let token_type: Vec<i32> = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect()).unwrap_or_else(|| vec![1; tokens.len()]);
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut merges = HashMap::new();
        if let Some(arr) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (rank, m) in arr.iter().enumerate() {
                let m = m.as_str().unwrap_or("");
                if let Some((a, b)) = m.split_once(' ') {
                    if let (Some(&ia), Some(&ib), Some(&im)) = (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                        merges.insert((ia, ib), (rank as u32, im));
                    }
                }
            }
        }
        let mut specials: Vec<(String, u32)> = tokens.iter().enumerate()
            .filter(|(i, t)| matches!(token_type[*i], 3 | 4) && !t.is_empty()).map(|(i, t)| (t.clone(), i as u32)).collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut special_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (k, (st, _)) in specials.iter().enumerate() {
            special_first.entry(st.as_bytes()[0]).or_default().push(k);
        }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let tid = |k: &str| g.u64(k).map(|v| v as u32);
        let mut eot: Vec<u32> = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"].iter().filter_map(|s| ids.get(*s).copied()).collect();
        if let Some(e) = tid("tokenizer.ggml.eos_token_id") {
            if !eot.contains(&e) {
                eot.push(e);
            }
        }
        Ok(Tokenizer { tokens, token_type, ids, merges, specials, special_first, byte_enc, byte_dec, bos: tid("tokenizer.ggml.bos_token_id"),
                       eos: tid("tokenizer.ggml.eos_token_id"), eot, pre, ignore_merges })
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        // plain BPE: only the merge rules count (a whole word can be in the vocabulary yet unreachable by merges)
        let enc: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
        if self.ignore_merges {
            if let Some(&id) = self.ids.get(&enc) {
                out.push(id);
                return;
            }
        }
        let mut sym: Vec<u32> = enc.chars().map(|c| {
            let mut b = [0u8; 4];
            self.ids.get(c.encode_utf8(&mut b) as &str).copied().unwrap_or(0)
        }).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(sym[i], sym[i + 1])) {
                    if best.map(|b| rank < b.0).unwrap_or(true) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            match best {
                Some((_, i, merged)) => {
                    sym[i] = merged;
                    sym.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend(sym);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let pieces = if self.pre == Pre::DeepSeek3 { pre_split_ds3(text) } else { pre_split(text, self.pre) };
        for (a, b) in pieces {
            self.bpe(&text[a..b], out);
        }
    }

    /// Text -> token ids; special tokens written in the text (e.g. `<|im_start|>`) become their single id.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !parse_special {
            self.encode_plain(text, &mut out);
            return out;
        }
        // one pass over the text; special tokens are only tried where their first byte occurs
        let bytes = text.as_bytes();
        let (mut start, mut i) = (0usize, 0usize);
        while i < bytes.len() {
            let mut hit = None;
            if let Some(cands) = self.special_first.get(&bytes[i]) {
                for &k in cands {
                    let (s, id) = (&self.specials[k].0, self.specials[k].1);
                    if bytes[i..].starts_with(s.as_bytes()) {
                        hit = Some((s.len(), id));
                        break; // candidates are sorted longest first
                    }
                }
            }
            match hit {
                Some((len, id)) => {
                    self.encode_plain(&text[start..i], &mut out);
                    out.push(id);
                    i += len;
                    start = i;
                }
                None => i += 1,
            }
        }
        self.encode_plain(&text[start..], &mut out);
        out
    }

    /// Bytes of one token (special tokens as their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        if matches!(self.token_type.get(id as usize), Some(3) | Some(4)) {
            return t.as_bytes().to_vec();
        }
        t.chars().map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?')).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}
