//! Zero-copy binary lexicon & bigram reader (`DMITLEX1` format).
//! Works identically over owned `Vec<u8>` or OS shared memory-mapped `&'static [u8]`.

use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;

pub const FLAG_CHINESE: u8 = 1 << 0;
pub const FLAG_ENGLISH: u8 = 1 << 1;
pub const FLAG_TECH_CLI: u8 = 1 << 2;
pub const FLAG_MULTI_CHAR: u8 = 1 << 3;

pub const TOK_BOS: u16 = 0;
pub const TOK_UNK_CN: u16 = 1;
pub const TOK_UNK_EN: u16 = 2;
pub const TOK_NUM: u16 = 3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct LexEntryRaw {
    pub key_off: u32,
    pub word_off: u32,
    pub key_len: u8,
    pub word_len: u8,
    pub flags: u8,
    pub syllable_count: u8,
    pub log_prob_q8: i16,
    pub token_id: u16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BigramEntryRaw {
    pub prev_tok: u16,
    pub next_tok: u16,
    pub bonus_q8: i16,
    pub _pad: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct LexItem<'a> {
    pub key: &'a str,
    pub word: &'a str,
    pub flags: u8,
    pub syllable_count: u8,
    pub log_prob: f32,
    pub token_id: u16,
}

impl<'a> LexItem<'a> {
    #[inline]
    pub fn is_chinese(&self) -> bool {
        (self.flags & FLAG_CHINESE) != 0
    }
    #[inline]
    pub fn is_english(&self) -> bool {
        (self.flags & FLAG_ENGLISH) != 0
    }
    #[inline]
    pub fn is_tech_cli(&self) -> bool {
        (self.flags & FLAG_TECH_CLI) != 0
    }
}

pub struct Lexicon {
    backing: Cow<'static, [u8]>,
    entries_off: usize,
    num_entries: usize,
    bigrams_off: usize,
    num_bigrams: usize,
    keys_off: usize,
    keys_len: usize,
    words_off: usize,
    words_len: usize,
    /// First-byte `[start, end)` entry index range for O(1) bucket narrowing before binary search.
    bucket1: [(u32, u32); 256],
}

impl Lexicon {
    pub fn from_bytes(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("lexicon file too short".into());
        }
        if &bytes[0..8] != b"DMITLEX1" {
            return Err("invalid lexicon magic (expected DMITLEX1)".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("unsupported lexicon version {version}"));
        }
        let num_entries = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_bigrams = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let keys_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let words_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;

        let entries_off = 32usize;
        let entries_bytes = num_entries
            .checked_mul(std::mem::size_of::<LexEntryRaw>())
            .ok_or("entry size overflow")?;
        let bigrams_off = entries_off + entries_bytes;
        let bigrams_bytes = num_bigrams
            .checked_mul(std::mem::size_of::<BigramEntryRaw>())
            .ok_or("bigram size overflow")?;
        let keys_off = bigrams_off + bigrams_bytes;
        let words_off = keys_off + keys_len;
        let expected_total = words_off + words_len;

        if bytes.len() < expected_total {
            return Err(format!(
                "truncated lexicon: got {} bytes, expected {}",
                bytes.len(),
                expected_total
            ));
        }

        let mut bucket1 = [(0u32, 0u32); 256];
        {
            let entries: &[LexEntryRaw] =
                bytemuck::cast_slice(&bytes[entries_off..entries_off + entries_bytes]);
            for (i, e) in entries.iter().enumerate() {
                if e.key_len == 0 {
                    continue;
                }
                let start = e.key_off as usize;
                if start < keys_len {
                    let b = bytes[keys_off + start] as usize;
                    if bucket1[b].1 == 0 {
                        bucket1[b].0 = i as u32;
                    }
                    bucket1[b].1 = (i + 1) as u32;
                }
            }
        }

        Ok(Self {
            backing: bytes,
            entries_off,
            num_entries,
            bigrams_off,
            num_bigrams,
            keys_off,
            keys_len,
            words_off,
            words_len,
            bucket1,
        })
    }

    pub fn num_entries(&self) -> usize {
        self.num_entries
    }

    pub fn num_bigrams(&self) -> usize {
        self.num_bigrams
    }

    #[inline]
    fn entries_slice(&self) -> &[LexEntryRaw] {
        let end = self.entries_off + self.num_entries * std::mem::size_of::<LexEntryRaw>();
        bytemuck::cast_slice(&self.backing[self.entries_off..end])
    }

    #[inline]
    fn bigrams_slice(&self) -> &[BigramEntryRaw] {
        let end = self.bigrams_off + self.num_bigrams * std::mem::size_of::<BigramEntryRaw>();
        bytemuck::cast_slice(&self.backing[self.bigrams_off..end])
    }

    #[inline]
    fn key_bytes(&self, e: &LexEntryRaw) -> &[u8] {
        let start = e.key_off as usize;
        let end = (start + e.key_len as usize).min(self.keys_len);
        &self.backing[self.keys_off + start..self.keys_off + end]
    }

    #[inline]
    fn decode_entry(&self, e: &LexEntryRaw) -> Option<LexItem<'_>> {
        let kb = self.key_bytes(e);
        let ws = e.word_off as usize;
        let we = (ws + e.word_len as usize).min(self.words_len);
        let wb = &self.backing[self.words_off + ws..self.words_off + we];
        let key = std::str::from_utf8(kb).ok()?;
        let word = std::str::from_utf8(wb).ok()?;
        Some(LexItem {
            key,
            word,
            flags: e.flags,
            syllable_count: e.syllable_count,
            log_prob: (e.log_prob_q8 as f32) / 256.0,
            token_id: e.token_id,
        })
    }

    #[inline]
    fn lower_bound_in_bucket(&self, entries: &[LexEntryRaw], target: &[u8]) -> (usize, usize) {
        let (b_lo, b_hi) = self.bucket1[target[0] as usize];
        let mut lo = b_lo as usize;
        let mut hi = b_hi as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.key_bytes(&entries[mid]) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo, b_hi as usize)
    }

    /// Binary search all exact entries matching lowercase ASCII `key` (already sorted by descending log_prob).
    pub fn lookup_exact<'a>(&'a self, key: &str, max_results: usize, out: &mut Vec<LexItem<'a>>) {
        let target = key.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.is_empty() {
            return;
        }
        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut count = 0usize;
        while idx < b_hi && count < max_results {
            let e = &entries[idx];
            if self.key_bytes(e) != target {
                break;
            }
            if let Some(item) = self.decode_entry(e) {
                out.push(item);
                count += 1;
            }
            idx += 1;
        }
    }

    /// Single binary search returning up to `max_results` exact matches AND whether
    /// any strictly longer key in the lexicon starts with `key`.
    pub fn lookup_exact_and_has_longer_prefix<'a>(
        &'a self,
        key: &str,
        max_results: usize,
        out: &mut Vec<LexItem<'a>>,
    ) -> bool {
        let target = key.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.is_empty() {
            return false;
        }
        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut count = 0usize;
        while idx < b_hi {
            let e = &entries[idx];
            let kb = self.key_bytes(e);
            if kb != target {
                return kb.starts_with(target);
            }
            if count < max_results {
                if let Some(item) = self.decode_entry(e) {
                    out.push(item);
                    count += 1;
                }
            }
            idx += 1;
        }
        false
    }

    /// Zero-allocation exact English lookup + check for whether any strictly longer key starts with `key`.
    #[inline]
    pub fn lookup_english_and_has_longer_prefix<'a>(
        &'a self,
        key: &str,
    ) -> (Option<LexItem<'a>>, bool) {
        let target = key.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.is_empty() {
            return (None, false);
        }
        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut found: Option<LexItem<'a>> = None;
        while idx < b_hi {
            let e = &entries[idx];
            let kb = self.key_bytes(e);
            if kb != target {
                return (found, kb.starts_with(target));
            }
            if found.is_none() && (e.flags & FLAG_ENGLISH) != 0 {
                found = self.decode_entry(e);
            }
            idx += 1;
        }
        (found, false)
    }

    /// Lookup exact English entry for a lowercase key (zero heap allocations).
    #[inline]
    pub fn lookup_english<'a>(&'a self, key: &str) -> Option<LexItem<'a>> {
        self.lookup_english_and_has_longer_prefix(key).0
    }

    /// Check whether any lexicon key starts with `prefix` (used for prefix completion / pruning).
    pub fn has_prefix(&self, prefix: &str) -> bool {
        let target = prefix.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.is_empty() {
            return false;
        }
        let (lo, b_hi) = self.lower_bound_in_bucket(entries, target);
        lo < b_hi && self.key_bytes(&entries[lo]).starts_with(target)
    }

    /// Look up prefix-matched English completions (e.g. `docume` -> `document`, `documents`),
    /// ranked by frequency and brevity rather than raw alphabetical order.
    pub fn lookup_english_prefix<'a>(
        &'a self,
        prefix: &str,
        max_results: usize,
        out: &mut Vec<LexItem<'a>>,
    ) {
        let target = prefix.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.len() < 3 {
            return;
        }
        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut scanned = 0usize;
        let mut candidates: Vec<(f32, LexItem<'a>)> = Vec::with_capacity(32);

        while idx < b_hi && scanned < 1024 {
            let e = &entries[idx];
            let kb = self.key_bytes(e);
            if !kb.starts_with(target) {
                break;
            }
            if kb.len() > target.len() && (e.flags & FLAG_ENGLISH) != 0 {
                if let Some(item) = self.decode_entry(e) {
                    let extra_len = (kb.len() - target.len()) as f32;
                    let rank_score = item.log_prob - 0.18 * extra_len;
                    if !candidates.iter().any(|(_, prev)| prev.key == item.key) {
                        candidates.push((rank_score, item));
                    }
                }
            }
            idx += 1;
            scanned += 1;
        }

        candidates.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.key.len().cmp(&b.1.key.len()))
                .then_with(|| a.1.key.cmp(b.1.key))
        });

        for (_, item) in candidates.into_iter().take(max_results) {
            out.push(item);
        }
    }

    /// O(log B) bigram transition bonus lookup in nats.
    #[inline]
    pub fn bigram_bonus(&self, prev_tok: u16, next_tok: u16) -> f32 {
        if prev_tok == TOK_UNK_CN
            || prev_tok == TOK_UNK_EN
            || next_tok == TOK_UNK_CN
            || next_tok == TOK_UNK_EN
        {
            return 0.0;
        }
        let bigrams = self.bigrams_slice();
        let target_key = ((prev_tok as u32) << 16) | (next_tok as u32);
        let res = bigrams.binary_search_by_key(&target_key, |b| {
            ((b.prev_tok as u32) << 16) | (b.next_tok as u32)
        });
        match res {
            Ok(i) => (bigrams[i].bonus_q8 as f32) / 256.0,
            Err(_) => 0.0,
        }
    }
}
