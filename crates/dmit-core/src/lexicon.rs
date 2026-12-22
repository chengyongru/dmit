//! Zero-copy binary lexicon & N-gram reader (`DMITLEX1` legacy & `DMITLEX2` Kneser-Ney CSR format).
//! Works identically over owned `Vec<u8>` or OS shared memory-mapped `&'static [u8]`.

use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::sync::OnceLock;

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

/// Legacy V1 bigram entry (8 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BigramEntryRaw {
    pub prev_tok: u16,
    pub next_tok: u16,
    pub bonus_q8: i16,
    pub _pad: u16,
}

/// V2 compact CSR Kneser-Ney bigram entry (4 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BigramCsrRaw {
    pub next_tok: u16,
    pub log_prob_q8: i16,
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
    version: u32,
    entries_off: usize,
    num_entries: usize,
    // V1 bigram fields
    bigrams_off: usize,
    num_bigrams: usize,
    // V2 CSR Kneser-Ney bigram + dedicated English index fields
    num_word_tokens: usize,
    bow_off: usize,
    bigram_offsets_off: usize,
    en_indices_off: usize,
    num_en_indices: usize,
    keys_off: usize,
    keys_len: usize,
    words_off: usize,
    words_len: usize,
    /// First-byte `[start, end)` entry index range for O(1) bucket narrowing before binary search.
    bucket1: [(u32, u32); 256],
    /// First-byte `[start, end)` range inside `en_indices` (V2 only).
    en_bucket1: [(u32, u32); 256],
    /// Dominant unigram log-prob per `word_id` (`V2`), used to extract polyphone
    /// pronunciation penalty `ln P(pinyin | word) = entry.log_prob - tok_max_lp[tok]`.
    tok_max_lp: Vec<f32>,
    /// First-class discourse punctuation (`，。？！、：；`) -> V2 word-LM `token_id`.
    punct_toks: Vec<(char, u16)>,
    /// Compact sorted initial-letter (简拼) index built automatically from multi-char Chinese entries:
    /// packed `(abbr_key_u64, entry_idx_u32)` with up to 8 top-frequency words per initial string.
    abbr_index: OnceLock<Vec<(u64, u32)>>,
}

impl Lexicon {
    pub fn from_bytes(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("lexicon file too short".into());
        }
        let magic = &bytes[0..8];
        if magic == b"DMITLEX2" {
            Self::from_bytes_v2(bytes)
        } else if magic == b"DMITLEX1" {
            Self::from_bytes_v1(bytes)
        } else {
            Err("invalid lexicon magic (expected DMITLEX1 or DMITLEX2)".into())
        }
    }

    fn from_bytes_v1(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("unsupported DMITLEX1 version {version}"));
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
                "truncated V1 lexicon: got {} bytes, expected {}",
                bytes.len(),
                expected_total
            ));
        }

        let bucket1 = Self::build_bucket1(&bytes, entries_off, entries_bytes, keys_off, keys_len);

        Ok(Self {
            backing: bytes,
            version: 1,
            entries_off,
            num_entries,
            bigrams_off,
            num_bigrams,
            num_word_tokens: 0,
            bow_off: 0,
            bigram_offsets_off: 0,
            en_indices_off: 0,
            num_en_indices: 0,
            keys_off,
            keys_len,
            words_off,
            words_len,
            bucket1,
            en_bucket1: [(0, 0); 256],
            tok_max_lp: Vec::new(),
            punct_toks: Vec::new(),
            abbr_index: OnceLock::new(),
        })
    }

    fn from_bytes_v2(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        if bytes.len() < 48 {
            return Err("DMITLEX2 header too short".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 2 {
            return Err(format!("unsupported DMITLEX2 version {version}"));
        }
        let num_entries = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_word_tokens = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let num_bigrams = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let num_en_indices = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let keys_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let words_len = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;

        let entries_off = 48usize;
        let entries_bytes = num_entries
            .checked_mul(std::mem::size_of::<LexEntryRaw>())
            .ok_or("entry size overflow")?;
        let bow_off = entries_off + entries_bytes;
        let bow_bytes = ((num_word_tokens * 2 + 3) / 4) * 4;
        let bigram_offsets_off = bow_off + bow_bytes;
        let bigram_offsets_bytes = (num_word_tokens + 1)
            .checked_mul(4)
            .ok_or("bigram offsets overflow")?;
        let bigrams_off = bigram_offsets_off + bigram_offsets_bytes;
        let bigrams_bytes = num_bigrams
            .checked_mul(std::mem::size_of::<BigramCsrRaw>())
            .ok_or("bigram csr size overflow")?;
        let en_indices_off = bigrams_off + bigrams_bytes;
        let en_indices_bytes = num_en_indices
            .checked_mul(4)
            .ok_or("en indices overflow")?;
        let keys_off = en_indices_off + en_indices_bytes;
        let words_off = keys_off + keys_len;
        let expected_total = words_off + words_len;

        if bytes.len() < expected_total {
            return Err(format!(
                "truncated V2 lexicon: got {} bytes, expected {}",
                bytes.len(),
                expected_total
            ));
        }

        let bucket1 = Self::build_bucket1(&bytes, entries_off, entries_bytes, keys_off, keys_len);

        let mut en_bucket1 = [(0u32, 0u32); 256];
        if num_en_indices > 0 {
            let entries: &[LexEntryRaw] =
                bytemuck::cast_slice(&bytes[entries_off..entries_off + entries_bytes]);
            let en_idx: &[u32] =
                bytemuck::cast_slice(&bytes[en_indices_off..en_indices_off + en_indices_bytes]);
            for (pos, &ei) in en_idx.iter().enumerate() {
                let ei_u = ei as usize;
                if ei_u >= entries.len() {
                    return Err("en_indices out of bounds".into());
                }
                let e = &entries[ei_u];
                let start = e.key_off as usize;
                if e.key_len > 0 && start < keys_len {
                    let b = bytes[keys_off + start] as usize;
                    if en_bucket1[b].1 == 0 {
                        en_bucket1[b].0 = pos as u32;
                    }
                    en_bucket1[b].1 = (pos + 1) as u32;
                }
            }
        }

        let mut tok_max_lp = vec![f32::NEG_INFINITY; num_word_tokens];
        let mut punct_toks: Vec<(char, u16)> = Vec::with_capacity(8);
        {
            let entries: &[LexEntryRaw] =
                bytemuck::cast_slice(&bytes[entries_off..entries_off + entries_bytes]);
            for e in entries {
                if (e.flags & FLAG_CHINESE) != 0 {
                    let tid = e.token_id as usize;
                    if tid >= 4 && tid < num_word_tokens {
                        let lp = (e.log_prob_q8 as f32) / 256.0;
                        if lp > tok_max_lp[tid] {
                            tok_max_lp[tid] = lp;
                        }
                    }
                } else if e.flags == 0 && e.word_len > 0 && e.token_id >= 4 {
                    let ws = e.word_off as usize;
                    let we = (ws + e.word_len as usize).min(words_len);
                    if let Ok(w) = std::str::from_utf8(&bytes[words_off + ws..words_off + we]) {
                        let mut chs = w.chars();
                        if let (Some(ch), None) = (chs.next(), chs.next()) {
                            if !punct_toks.iter().any(|&(c, _)| c == ch) {
                                punct_toks.push((ch, e.token_id));
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            backing: bytes,
            version: 2,
            entries_off,
            num_entries,
            bigrams_off,
            num_bigrams,
            num_word_tokens,
            bow_off,
            bigram_offsets_off,
            en_indices_off,
            num_en_indices,
            keys_off,
            keys_len,
            words_off,
            words_len,
            bucket1,
            en_bucket1,
            tok_max_lp,
            punct_toks,
            abbr_index: OnceLock::new(),
        })
    }

    fn build_bucket1(
        bytes: &[u8],
        entries_off: usize,
        entries_bytes: usize,
        keys_off: usize,
        keys_len: usize,
    ) -> [(u32, u32); 256] {
        let mut bucket1 = [(0u32, 0u32); 256];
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
        bucket1
    }

    #[inline]
    pub fn is_v2(&self) -> bool {
        self.version >= 2
    }

    pub fn num_entries(&self) -> usize {
        self.num_entries
    }

    pub fn num_bigrams(&self) -> usize {
        self.num_bigrams
    }

    /// Look up V2 Kneser-Ney word-LM token ID for a Chinese discourse punctuation mark (`，。！？、：；`).
    #[inline]
    pub fn lookup_punct_tok(&self, ch: char) -> Option<u16> {
        self.punct_toks.iter().find(|&&(c, _)| c == ch).map(|&(_, tid)| tid)
    }

    /// Look up Chinese multi-syllable dictionary words whose full pinyin starts with `prefix_key`,
    /// have exact `syllable_count == expected_syls`, and complete the trailing partial syllable
    /// `tail_prefix` into a single canonical Mandarin syllable (e.g. `woxianz` -> `woxianzai` = "我现在",
    /// `xianz` -> `xianzai` = "现在", `woxianza` -> `woxianzai` = "我现在", `wom` -> `women` = "我们").
    pub fn lookup_chinese_tail_completion<'a>(
        &'a self,
        prefix_key: &str,
        expected_syls: u8,
        tail_prefix: &str,
        syllables: &crate::syllable::SyllableAutomaton,
        max_results: usize,
        out: &mut Vec<LexItem<'a>>,
    ) {
        out.clear();
        let target = prefix_key.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty()
            || target.is_empty()
            || tail_prefix.is_empty()
            || target.len() < tail_prefix.len()
        {
            return;
        }
        let tail_offset = target.len() - tail_prefix.len();
        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut scanned = 0usize;

        while idx < b_hi && scanned < 128 {
            let e = &entries[idx];
            let kb = self.key_bytes(e);
            if !kb.starts_with(target) {
                break;
            }
            if (e.flags & FLAG_CHINESE) != 0
                && e.syllable_count == expected_syls
                && kb.len() > target.len()
                && kb.len() <= target.len() + 5
            {
                if let Some(item) = self.decode_entry(e) {
                    if item.key.len() > tail_offset
                        && syllables.is_canonical(&item.key[tail_offset..])
                    {
                        if let Some(prev) = out.iter_mut().find(|p| p.word == item.word) {
                            if item.log_prob > prev.log_prob {
                                *prev = item;
                            }
                        } else {
                            out.push(item);
                        }
                    }
                }
            }
            idx += 1;
            scanned += 1;
        }

        out.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        if out.len() > max_results {
            out.truncate(max_results);
        }
    }

    /// Look up Chinese multi-syllable dictionary words whose full pinyin starts with `canon_prefix`
    /// (`prefix_syls` exact syllables) followed by `tail_initials.len()` (`2..=3`) canonical
    /// syllables whose initial consonants match `tail_initials` (e.g. `woxz` -> `woxianzai` = "我现在").
    pub fn lookup_chinese_mixed_jianpin_tail<'a>(
        &'a self,
        canon_prefix: &str,
        prefix_syls: u8,
        tail_initials: &str,
        syllables: &crate::syllable::SyllableAutomaton,
        max_results: usize,
        out: &mut Vec<LexItem<'a>>,
    ) {
        fn matches_initials_seq(
            rem: &str,
            inits: &[u8],
            syllables: &crate::syllable::SyllableAutomaton,
        ) -> bool {
            if inits.is_empty() {
                return rem.is_empty();
            }
            let rb = rem.as_bytes();
            if rb.len() < inits.len() || rb.len() > inits.len() * 6 || rb[0] != inits[0] {
                return false;
            }
            let max_l = 6.min(rb.len() - (inits.len() - 1));
            for l in 1..=max_l {
                if syllables.is_canonical(&rem[..l])
                    && matches_initials_seq(&rem[l..], &inits[1..], syllables)
                {
                    return true;
                }
            }
            false
        }

        out.clear();
        let t_bytes = tail_initials.as_bytes();
        let c_bytes = canon_prefix.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty()
            || c_bytes.is_empty()
            || c_bytes.len() > 24
            || !(2..=3).contains(&t_bytes.len())
        {
            return;
        }
        let mut target_buf = [0u8; 26];
        target_buf[..c_bytes.len()].copy_from_slice(c_bytes);
        target_buf[c_bytes.len()] = t_bytes[0];
        let target = &target_buf[..c_bytes.len() + 1];
        let expected_syls = prefix_syls.saturating_add(t_bytes.len() as u8);

        let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
        let mut scanned = 0usize;
        while idx < b_hi && scanned < 256 {
            let e = &entries[idx];
            let kb = self.key_bytes(e);
            if !kb.starts_with(target) {
                break;
            }
            if (e.flags & FLAG_CHINESE) != 0
                && e.syllable_count == expected_syls
                && kb.len() >= c_bytes.len() + t_bytes.len()
                && kb.len() <= c_bytes.len() + t_bytes.len() * 6
            {
                if let Some(item) = self.decode_entry(e) {
                    if matches_initials_seq(&item.key[c_bytes.len()..], t_bytes, syllables) {
                        if let Some(prev) = out.iter_mut().find(|p| p.word == item.word) {
                            if item.log_prob > prev.log_prob {
                                *prev = item;
                            }
                        } else {
                            out.push(item);
                        }
                    }
                }
            }
            idx += 1;
            scanned += 1;
        }
        out.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        if out.len() > max_results {
            out.truncate(max_results);
        }
    }

    #[inline]
    fn entries_slice(&self) -> &[LexEntryRaw] {
        let end = self.entries_off + self.num_entries * std::mem::size_of::<LexEntryRaw>();
        bytemuck::cast_slice(&self.backing[self.entries_off..end])
    }

    #[inline]
    fn bigrams_v1_slice(&self) -> &[BigramEntryRaw] {
        let end = self.bigrams_off + self.num_bigrams * std::mem::size_of::<BigramEntryRaw>();
        bytemuck::cast_slice(&self.backing[self.bigrams_off..end])
    }

    #[inline]
    fn bigrams_v2_slice(&self) -> &[BigramCsrRaw] {
        let end = self.bigrams_off + self.num_bigrams * std::mem::size_of::<BigramCsrRaw>();
        bytemuck::cast_slice(&self.backing[self.bigrams_off..end])
    }

    #[inline]
    fn bow_v2_slice(&self) -> &[i16] {
        let end = self.bow_off + self.num_word_tokens * 2;
        bytemuck::cast_slice(&self.backing[self.bow_off..end])
    }

    #[inline]
    fn bigram_offsets_v2_slice(&self) -> &[u32] {
        let end = self.bigram_offsets_off + (self.num_word_tokens + 1) * 4;
        bytemuck::cast_slice(&self.backing[self.bigram_offsets_off..end])
    }

    #[inline]
    fn en_indices_slice(&self) -> &[u32] {
        let end = self.en_indices_off + self.num_en_indices * 4;
        bytemuck::cast_slice(&self.backing[self.en_indices_off..end])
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

    #[inline]
    fn lower_bound_en_bucket(
        &self,
        entries: &[LexEntryRaw],
        en_idx: &[u32],
        target: &[u8],
    ) -> (usize, usize) {
        let (b_lo, b_hi) = self.en_bucket1[target[0] as usize];
        let mut lo = b_lo as usize;
        let mut hi = b_hi as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.key_bytes(&entries[en_idx[mid] as usize]) < target {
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

    /// Zero-allocation exact English lookup + check for whether any strictly longer English key starts with `key`.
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

        if self.version >= 2 && self.num_en_indices > 0 {
            let en_idx = self.en_indices_slice();
            let (mut pos, b_hi) = self.lower_bound_en_bucket(entries, en_idx, target);
            let mut found: Option<LexItem<'a>> = None;
            while pos < b_hi {
                let e = &entries[en_idx[pos] as usize];
                let kb = self.key_bytes(e);
                if kb != target {
                    return (found, kb.starts_with(target));
                }
                if found.is_none() {
                    found = self.decode_entry(e);
                }
                pos += 1;
            }
            return (found, false);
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

    /// Zero-allocation check whether any strictly longer English word starts with `prefix`.
    #[inline]
    pub fn has_english_prefix(&self, prefix: &str) -> bool {
        self.lookup_english_and_has_longer_prefix(prefix).1
    }

    /// Check whether `prefix` (`len >= 3`) matches at least one genuinely common English word
    /// completion (`log_prob >= -10.8` and `extra_len <= 6`) so real English typing prefixes like
    /// `docume` (`document`), `progra` (`program`), `develo` (`develop`) stay protected without
    /// obscure words (`gcse`, `hklm`, `wgsl`, `hysterical`) blocking Chinese 简拼 (`gcs`, `hkl`, `hys`).
    pub fn has_common_english_prefix(&self, prefix: &str) -> bool {
        let target = prefix.as_bytes();
        let entries = self.entries_slice();
        if entries.is_empty() || target.len() < 3 {
            return false;
        }
        if self.version >= 2 && self.num_en_indices > 0 {
            let en_idx = self.en_indices_slice();
            let (mut pos, b_hi) = self.lower_bound_en_bucket(entries, en_idx, target);
            let mut scanned = 0usize;
            while pos < b_hi && scanned < 64 {
                let e = &entries[en_idx[pos] as usize];
                let kb = self.key_bytes(e);
                if !kb.starts_with(target) {
                    break;
                }
                if kb.len() > target.len() && kb.len() <= target.len() + 6 {
                    let lp = (e.log_prob_q8 as f32) / 256.0;
                    if lp >= -10.8 || (e.flags & FLAG_TECH_CLI) != 0 {
                        return true;
                    }
                }
                pos += 1;
                scanned += 1;
            }
            return false;
        }
        self.has_english_prefix(prefix)
    }

    /// Pre-warm the compact initial-letter (简拼) index during engine startup so the first
    /// keystroke or 200-char decode never pays index construction latency.
    pub fn warm_abbr_index(&self) {
        let _ = self.abbr_index.get_or_init(|| self.build_abbr_index());
    }

    #[inline]
    fn pack_abbr_key(bytes: &[u8]) -> u64 {
        let mut v = (bytes.len() as u64) << 56;
        for (i, &b) in bytes.iter().enumerate() {
            v |= (b as u64) << ((5 - i) * 8);
        }
        v
    }

    /// Build the compact sorted initial-letter (简拼) index once from all multi-syllable Chinese
    /// dictionary entries (e.g. `hahahaha -> hhhh`, `weishenme -> wsm`, `buzhidao -> bzd`).
    fn build_abbr_index(&self) -> Vec<(u64, u32)> {
        // Tiny array trie over CANONICAL_SYLLABLES for O(1) syllable prefix checks (~30 KB temp)
        #[derive(Clone)]
        struct Node {
            next: [u16; 26],
            terminal: bool,
        }
        let mut trie = vec![Node {
            next: [0; 26],
            terminal: false,
        }];
        for &syl in crate::syllable::CANONICAL_SYLLABLES {
            let mut cur = 0usize;
            let mut valid = true;
            for &b in syl.as_bytes() {
                if !b.is_ascii_lowercase() {
                    valid = false;
                    break;
                }
                let idx = (b - b'a') as usize;
                let nxt = trie[cur].next[idx] as usize;
                if nxt == 0 {
                    let new_id = trie.len() as u16;
                    trie.push(Node {
                        next: [0; 26],
                        terminal: false,
                    });
                    trie[cur].next[idx] = new_id;
                    cur = new_id as usize;
                } else {
                    cur = nxt;
                }
            }
            if valid {
                trie[cur].terminal = true;
            }
        }

        // Split full-pinyin `key` into exact `sc` canonical syllables, preferring splits with
        // maximum consonant-initial syllables so e.g. `bukeneng` splits as `bu+ke+neng` (`bkn`)
        // instead of `bu+ken+eng` (`bke`). Also records syllable start offsets so `zh`/`ch`/`sh`
        // digraph initials (`zhg`, `zhd`, `shm`, `wshm`, `shj`, `bsh`, `hsh`, `jsh`) are indexed.
        fn find_best_initials(
            trie: &[Node],
            key: &[u8],
            pos: usize,
            left: usize,
            cur_cons: u8,
            cur_buf: &mut [u8; 6],
            cur_starts: &mut [u8; 6],
            depth: usize,
            best_cons: &mut i8,
            best_buf: &mut [u8; 6],
            best_starts: &mut [u8; 6],
        ) {
            let n = key.len();
            if left == 0 {
                if pos == n && (cur_cons as i8) > *best_cons {
                    *best_cons = cur_cons as i8;
                    *best_buf = *cur_buf;
                    *best_starts = *cur_starts;
                }
                return;
            }
            let rem = n - pos;
            if rem < left || rem > left * 6 {
                return;
            }
            if (cur_cons as i8) + (left as i8) <= *best_cons {
                return;
            }

            let mut lens = [0usize; 6];
            let mut n_lens = 0usize;
            let mut node = 0usize;
            let max_l = 6.min(rem - (left - 1));
            for l in 1..=max_l {
                let b = key[pos + l - 1];
                if !b.is_ascii_lowercase() {
                    break;
                }
                let nxt = trie[node].next[(b - b'a') as usize] as usize;
                if nxt == 0 {
                    break;
                }
                node = nxt;
                if trie[node].terminal {
                    lens[n_lens] = l;
                    n_lens += 1;
                }
            }
            if n_lens == 0 {
                return;
            }

            let init_b = key[pos];
            let is_cons = !matches!(init_b, b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
            cur_buf[depth] = init_b;
            cur_starts[depth] = pos as u8;
            let next_cons = cur_cons + u8::from(is_cons);

            for i in (0..n_lens).rev() {
                let l = lens[i];
                find_best_initials(
                    trie,
                    key,
                    pos + l,
                    left - 1,
                    next_cons,
                    cur_buf,
                    cur_starts,
                    depth + 1,
                    best_cons,
                    best_buf,
                    best_starts,
                );
            }
        }

        let entries = self.entries_slice();
        let mut raw: Vec<(u64, i16, u32)> = Vec::with_capacity(entries.len());
        let mut cur_buf = [0u8; 6];
        let mut best_buf = [0u8; 6];
        let mut cur_starts = [0u8; 6];
        let mut best_starts = [0u8; 6];
        let mut digraph_buf = [0u8; 8];

        for (i, e) in entries.iter().enumerate() {
            if (e.flags & FLAG_CHINESE) == 0 || e.syllable_count < 2 || e.syllable_count > 6 {
                continue;
            }
            let sc = e.syllable_count as usize;
            let kb = self.key_bytes(e);
            if kb.len() < sc || kb.len() > sc * 6 {
                continue;
            }
            let mut best_cons = -1i8;
            find_best_initials(
                &trie,
                kb,
                0,
                sc,
                0,
                &mut cur_buf,
                &mut cur_starts,
                0,
                &mut best_cons,
                &mut best_buf,
                &mut best_starts,
            );
            if best_cons >= 0 {
                let packed = Self::pack_abbr_key(&best_buf[..sc]);
                raw.push((packed, e.log_prob_q8, i as u32));

                // Also index `zh`/`ch`/`sh` digraph initial form for 2..=4 syllable words
                // (e.g. `zhongguo -> zhg`, `zhidao -> zhd`, `shenme -> shm`, `weishenme -> wshm`,
                // `shijian -> shj`, `bushi -> bsh`, `haishi -> hsh`, `jiushi -> jsh`, `zheshi -> zhsh`)
                if sc <= 4 && e.log_prob_q8 >= (-14.5 * 256.0) as i16 {
                    let mut dlen = 0usize;
                    let mut has_digraph = false;
                    for s in 0..sc {
                        let st = best_starts[s] as usize;
                        let b0 = kb[st];
                        if dlen < digraph_buf.len() {
                            digraph_buf[dlen] = b0;
                            dlen += 1;
                        }
                        if matches!(b0, b'z' | b'c' | b's')
                            && st + 1 < kb.len()
                            && kb[st + 1] == b'h'
                            && dlen < digraph_buf.len()
                        {
                            digraph_buf[dlen] = b'h';
                            dlen += 1;
                            has_digraph = true;
                        }
                    }
                    if has_digraph && dlen >= 3 && dlen <= 6 {
                        let dpacked = Self::pack_abbr_key(&digraph_buf[..dlen]);
                        if dpacked != packed {
                            raw.push((dpacked, e.log_prob_q8, i as u32));
                        }
                    }
                }
            }
        }

        // Sort by (packed_key ASC, log_prob DESC, entry_idx ASC)
        raw.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));

        // Compact in-place: keep up to 24 distinct words for 2-char keys (`nh -> 你好`, `hh -> 哈哈`,
        // `nb -> 牛逼`, `xx -> 谢谢`, `hd -> 好的`) and up to 16 for 3..=6 char keys!
        const MAX_CAP: usize = 24;
        let mut compact: Vec<(u64, u32)> = Vec::with_capacity(raw.len() / 2);
        let mut cur_key = u64::MAX;
        let mut kept_words: [&[u8]; MAX_CAP] = [&[]; MAX_CAP];
        let mut kept_n = 0usize;

        for (pk, _lp, ei) in raw {
            if pk != cur_key {
                cur_key = pk;
                kept_n = 0;
            }
            let key_len = (pk >> 56) as usize;
            let limit = if key_len <= 2 { 24 } else { 16 };
            if kept_n >= limit {
                continue;
            }
            let e = &entries[ei as usize];
            let ws = e.word_off as usize;
            let we = (ws + e.word_len as usize).min(self.words_len);
            let wb = &self.backing[self.words_off + ws..self.words_off + we];
            if kept_words[..kept_n].contains(&wb) {
                continue;
            }
            kept_words[kept_n] = wb;
            kept_n += 1;
            compact.push((pk, ei));
        }
        compact.shrink_to_fit();
        compact
    }

    /// Look up multi-syllable Chinese words matching an initial-letter (简拼) string of length 2..=6
    /// (e.g. `hhhh -> 哈哈哈哈`, `wsm -> 为什么`, `bzd -> 不知道`), ranked by corpus frequency.
    pub fn lookup_abbr<'a>(&'a self, abbr: &str, max_results: usize, out: &mut Vec<LexItem<'a>>) {
        let ab = abbr.as_bytes();
        if ab.len() < 2 || ab.len() > 6 || !ab.iter().all(|b| b.is_ascii_lowercase()) {
            return;
        }
        let table = self.abbr_index.get_or_init(|| self.build_abbr_index());
        let target = Self::pack_abbr_key(ab);
        let mut idx = table.partition_point(|&(k, _)| k < target);
        let entries = self.entries_slice();
        let mut count = 0usize;
        while idx < table.len() && count < max_results {
            let (k, ei) = table[idx];
            if k != target {
                break;
            }
            if let Some(item) = self.decode_entry(&entries[ei as usize]) {
                out.push(item);
                count += 1;
            }
            idx += 1;
        }
    }

    /// Check whether any lexicon key starts with `prefix`.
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
        let mut candidates: Vec<(f32, LexItem<'a>)> = Vec::with_capacity(32);

        if self.version >= 2 && self.num_en_indices > 0 {
            let en_idx = self.en_indices_slice();
            let (mut pos, b_hi) = self.lower_bound_en_bucket(entries, en_idx, target);
            let mut scanned = 0usize;
            while pos < b_hi && scanned < 4096 {
                let e = &entries[en_idx[pos] as usize];
                let kb = self.key_bytes(e);
                if !kb.starts_with(target) {
                    break;
                }
                if kb.len() > target.len() {
                    if let Some(item) = self.decode_entry(e) {
                        let extra_len = (kb.len() - target.len()) as f32;
                        let rank_score = item.log_prob - 0.14 * extra_len;
                        if !candidates.iter().any(|(_, prev)| prev.key == item.key) {
                            candidates.push((rank_score, item));
                        }
                    }
                }
                pos += 1;
                scanned += 1;
            }
        } else {
            let (mut idx, b_hi) = self.lower_bound_in_bucket(entries, target);
            let mut scanned = 0usize;
            while idx < b_hi && scanned < 4096 {
                let e = &entries[idx];
                let kb = self.key_bytes(e);
                if !kb.starts_with(target) {
                    break;
                }
                if kb.len() > target.len() && (e.flags & FLAG_ENGLISH) != 0 {
                    if let Some(item) = self.decode_entry(e) {
                        let extra_len = (kb.len() - target.len()) as f32;
                        let rank_score = item.log_prob - 0.14 * extra_len;
                        if !candidates.iter().any(|(_, prev)| prev.key == item.key) {
                            candidates.push((rank_score, item));
                        }
                    }
                }
                idx += 1;
                scanned += 1;
            }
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

    /// Legacy V1 O(log B) bigram transition bonus lookup in nats.
    #[inline]
    pub fn bigram_bonus(&self, prev_tok: u16, next_tok: u16) -> f32 {
        if self.version >= 2 {
            return 0.0;
        }
        if prev_tok == TOK_UNK_CN
            || prev_tok == TOK_UNK_EN
            || next_tok == TOK_UNK_CN
            || next_tok == TOK_UNK_EN
        {
            return 0.0;
        }
        let bigrams = self.bigrams_v1_slice();
        let target_key = ((prev_tok as u32) << 16) | (next_tok as u32);
        let res = bigrams.binary_search_by_key(&target_key, |b| {
            ((b.prev_tok as u32) << 16) | (b.next_tok as u32)
        });
        match res {
            Ok(i) => (bigrams[i].bonus_q8 as f32) / 256.0,
            Err(_) => 0.0,
        }
    }

    /// Decompose a Chinese lexicon entry's `log_prob` into `(word_unigram_lp, reading_channel_pen)`
    /// where `reading_channel_pen <= 0.0` equals `ln P(pinyin | word)` for polyphone readings
    /// (e.g. `huo -> 和`, `di -> 的`, `la -> 落`, `mo -> 没`) so Bigram and Char-LM never let
    /// a rare reading steal the dominant reading's probability mass.
    #[inline]
    pub fn split_polyphone_lp(&self, token_id: u16, entry_lp: f32) -> (f32, f32) {
        let tid = token_id as usize;
        if tid >= 4 && tid < self.tok_max_lp.len() {
            let max_lp = self.tok_max_lp[tid];
            if max_lp.is_finite() && entry_lp < max_lp {
                return (max_lp, entry_lp - max_lp);
            }
        }
        (entry_lp, 0.0)
    }

    /// V2 O(log deg) CSR Kneser-Ney bigram log-probability `ln P_KN(next_tok | prev_tok)`.
    /// Falls back cleanly to `bow(prev_tok) + unigram_lp` when `(prev_tok, next_tok)` is unseen.
    #[inline]
    pub fn kn_bigram_log_prob(&self, prev_tok: u16, next_tok: u16, unigram_lp: f32) -> f32 {
        if self.version < 2 {
            return unigram_lp + 1.05 * self.bigram_bonus(prev_tok, next_tok);
        }
        let pt = prev_tok as usize;
        if pt >= self.num_word_tokens
            || prev_tok == TOK_UNK_CN
            || prev_tok == TOK_UNK_EN
        {
            return unigram_lp;
        }
        let bow = (self.bow_v2_slice()[pt] as f32) / 256.0;
        if next_tok == TOK_UNK_CN && prev_tok == TOK_BOS {
            // Standalone colloquial/multi-char Chinese entries outside the 65k bigram vocab
            // (`不知道`, `笑死我了`, `哈哈哈哈`) already carry their corpus unigram log-prob;
            // avoid crushing them with the `-3.91` BOS backoff weight while keeping mid-sentence
            // Kneser-Ney backoff weights 100% intact.
            return -0.35 + unigram_lp;
        }
        if next_tok == TOK_UNK_CN || next_tok == TOK_UNK_EN {
            return bow + unigram_lp;
        }
        let offsets = self.bigram_offsets_v2_slice();
        let lo = offsets[pt] as usize;
        let hi = offsets[pt + 1] as usize;
        if lo < hi {
            let slice = &self.bigrams_v2_slice()[lo..hi];
            if let Ok(idx) = slice.binary_search_by_key(&next_tok, |e| e.next_tok) {
                return (slice[idx].log_prob_q8 as f32) / 256.0;
            }
        }
        bow + unigram_lp
    }
}
