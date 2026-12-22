//! Pure-Rust INT8 Self-Normalized GRU Micro-LM (`DMITMLM1` legacy word-level,
//! `DMITMLM2` 0%-UNK CJK-char + English-word hybrid multi-layer GRU, and
//! `DMITMLM3` with embedded `DMITNLS1` Neural Lattice Scorer trailer).
//! Zero external runtime DLLs; runtime-dispatched 4-row unrolled AVX2+FMA SIMD kernel on x86/x86_64
//! with portable scalar fallback and Prefix-Trie batch rescoring.

use crate::lexicon::{TOK_BOS, TOK_NUM, TOK_UNK_CN, TOK_UNK_EN};
use crate::scorer::NeuralLatticeScorer;
use bytemuck::{cast_slice, Pod, Zeroable};
use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_simd;
#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_simd;

const MAX_DIM: usize = 256;
const MAX_LAYERS: usize = 2;
const CJK_BASE: u32 = 0x4E00;
const CJK_END: u32 = 0x9FFF;
const CJK_SPAN: usize = (CJK_END - CJK_BASE + 1) as usize;
const L0_CACHE_SLOTS: usize = 512;

static NEXT_MODEL_UID: AtomicU64 = AtomicU64::new(1);

struct L0CacheEntry {
    model_uid: u64,
    tok_id: u16,
    ih: [f32; MAX_DIM * 3],
}

struct L0IhCache {
    entries: Box<[L0CacheEntry]>,
}

impl L0IhCache {
    fn new() -> Self {
        let mut v = Vec::with_capacity(L0_CACHE_SLOTS);
        for _ in 0..L0_CACHE_SLOTS {
            v.push(L0CacheEntry {
                model_uid: 0,
                tok_id: u16::MAX,
                ih: [0.0f32; MAX_DIM * 3],
            });
        }
        Self {
            entries: v.into_boxed_slice(),
        }
    }
}

thread_local! {
    static TLS_L0_CACHE: RefCell<L0IhCache> = RefCell::new(L0IhCache::new());
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CharMapRaw {
    cp: u32,
    tok_id: u16,
    _pad: u16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct EnMapRaw {
    key_off: u32,
    key_len: u16,
    tok_id: u16,
}

#[derive(Clone, Copy, Debug)]
struct QMatRef {
    rows: usize,
    cols: usize,
    scales_off: usize,
    data_off: usize,
}

#[derive(Clone, Copy, Debug)]
struct GruLayerWeights {
    w_ih: QMatRef,
    b_ih_off: usize,
    w_hh: QMatRef,
    b_hh_off: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GruState {
    pub h: [[f32; MAX_DIM]; MAX_LAYERS],
    pub dim: usize,
    pub num_layers: usize,
}

/// Detailed sequence log-probability statistics collected at zero extra matrix cost along the Prefix Trie.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeqLmStats {
    pub sum_lp: f32,
    pub min_lp: f32,
    pub first_lp: f32,
    pub last_lp: f32,
    pub tok_len: u16,
}

pub struct MicroLm {
    backing: Cow<'static, [u8]>,
    version: u32,
    vocab_size: usize,
    dim: usize,
    num_layers: usize,
    // V2/V3 char+en vocabulary lookup tables
    char_map_off: usize,
    num_char_map: usize,
    cjk_lut: Vec<u16>,
    en_map_off: usize,
    num_en_map: usize,
    en_keys_off: usize,
    en_keys_len: usize,
    // Quantized network weights
    emb: QMatRef,
    layers: Vec<GruLayerWeights>,
    out_w: QMatRef,
    out_b_off: usize,
    // Optional embedded DMITNLS1 Neural Lattice Scorer (present in DMITMLM3)
    neural_scorer: Option<NeuralLatticeScorer>,
    bos_state: GruState,
    use_avx2: bool,
    model_uid: u64,
}

impl MicroLm {
    pub fn from_bytes(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("microlm file too short".into());
        }
        let magic = &bytes[0..8];
        if magic == b"DMITMLM3" {
            Self::from_bytes_v2_or_v3(bytes, true)
        } else if magic == b"DMITMLM2" {
            Self::from_bytes_v2_or_v3(bytes, false)
        } else if magic == b"DMITMLM1" {
            Self::from_bytes_v1(bytes)
        } else {
            Err("invalid microlm magic (expected DMITMLM1, DMITMLM2, or DMITMLM3)".into())
        }
    }

    fn take_qmat(
        bytes: &[u8],
        cursor: &mut usize,
        rows: usize,
        cols: usize,
    ) -> Result<QMatRef, String> {
        let scales_off = *cursor;
        let scales_bytes = rows * 4;
        let data_off = scales_off + scales_bytes;
        let data_bytes = rows * cols;
        *cursor = data_off + data_bytes;
        if *cursor > bytes.len() {
            return Err("truncated microlm quantized matrix".into());
        }
        Ok(QMatRef {
            rows,
            cols,
            scales_off,
            data_off,
        })
    }

    fn take_f32_vec(bytes: &[u8], cursor: &mut usize, len: usize) -> Result<usize, String> {
        let off = *cursor;
        *cursor += len * 4;
        if *cursor > bytes.len() {
            return Err("truncated microlm bias vector".into());
        }
        Ok(off)
    }

    fn from_bytes_v1(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("unsupported DMITMLM1 version {version}"));
        }
        let vocab_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if vocab_size == 0 || dim == 0 || dim > MAX_DIM {
            return Err(format!("invalid microlm shape V={vocab_size} D={dim}"));
        }

        let mut cursor = 32usize;
        let emb = Self::take_qmat(&bytes, &mut cursor, vocab_size, dim)?;
        let gru_w_ih = Self::take_qmat(&bytes, &mut cursor, 3 * dim, dim)?;
        let gru_b_ih_off = Self::take_f32_vec(&bytes, &mut cursor, 3 * dim)?;
        let gru_w_hh = Self::take_qmat(&bytes, &mut cursor, 3 * dim, dim)?;
        let gru_b_hh_off = Self::take_f32_vec(&bytes, &mut cursor, 3 * dim)?;
        let out_w = Self::take_qmat(&bytes, &mut cursor, vocab_size, dim)?;
        let out_b_off = Self::take_f32_vec(&bytes, &mut cursor, vocab_size)?;

        let layer0 = GruLayerWeights {
            w_ih: gru_w_ih,
            b_ih_off: gru_b_ih_off,
            w_hh: gru_w_hh,
            b_hh_off: gru_b_hh_off,
        };

        Self::finish_init(
            bytes,
            1,
            vocab_size,
            dim,
            1,
            0,
            0,
            Vec::new(),
            0,
            0,
            0,
            0,
            emb,
            vec![layer0],
            out_w,
            out_b_off,
            None,
        )
    }

    fn from_bytes_v2_or_v3(bytes: Cow<'static, [u8]>, expect_v3: bool) -> Result<Self, String> {
        if bytes.len() < 48 {
            return Err("DMITMLM2/3 header too short".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let expected_ver = if expect_v3 { 3 } else { 2 };
        if version != expected_ver {
            return Err(format!("unsupported DMITMLM{expected_ver} version {version}"));
        }
        let vocab_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let num_layers = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let num_char_map = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let num_en_map = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let en_keys_len = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;

        if vocab_size == 0 || dim == 0 || dim > MAX_DIM || num_layers == 0 || num_layers > MAX_LAYERS {
            return Err(format!(
                "invalid DMITMLM2 shape V={vocab_size} D={dim} L={num_layers}"
            ));
        }

        let mut cursor = 48usize;
        let char_map_off = cursor;
        let char_map_bytes = num_char_map * std::mem::size_of::<CharMapRaw>();
        cursor += char_map_bytes;
        if cursor > bytes.len() {
            return Err("truncated DMITMLM2 char_map".into());
        }

        let en_map_off = cursor;
        let en_map_bytes = num_en_map * std::mem::size_of::<EnMapRaw>();
        cursor += en_map_bytes;
        if cursor > bytes.len() {
            return Err("truncated DMITMLM2 en_map".into());
        }

        let en_keys_off = cursor;
        let en_keys_padded = ((en_keys_len + 3) / 4) * 4;
        cursor += en_keys_padded;
        if cursor > bytes.len() {
            return Err("truncated DMITMLM2 en_keys".into());
        }

        // Build O(1) direct LUT for U+4E00..=U+9FFF (only 42 KB)
        let mut cjk_lut = vec![TOK_UNK_CN; CJK_SPAN];
        {
            let cmap: &[CharMapRaw] =
                cast_slice(&bytes[char_map_off..char_map_off + char_map_bytes]);
            for e in cmap {
                if e.cp >= CJK_BASE && e.cp <= CJK_END {
                    cjk_lut[(e.cp - CJK_BASE) as usize] = e.tok_id;
                }
            }
        }

        let emb = Self::take_qmat(&bytes, &mut cursor, vocab_size, dim)?;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let w_ih = Self::take_qmat(&bytes, &mut cursor, 3 * dim, dim)?;
            let b_ih_off = Self::take_f32_vec(&bytes, &mut cursor, 3 * dim)?;
            let w_hh = Self::take_qmat(&bytes, &mut cursor, 3 * dim, dim)?;
            let b_hh_off = Self::take_f32_vec(&bytes, &mut cursor, 3 * dim)?;
            layers.push(GruLayerWeights {
                w_ih,
                b_ih_off,
                w_hh,
                b_hh_off,
            });
        }
        let out_w = Self::take_qmat(&bytes, &mut cursor, vocab_size, dim)?;
        let out_b_off = Self::take_f32_vec(&bytes, &mut cursor, vocab_size)?;

        let neural_scorer = if expect_v3 {
            Some(NeuralLatticeScorer::from_bytes_nls1(&bytes[cursor..])?)
        } else {
            None
        };

        Self::finish_init(
            bytes,
            version,
            vocab_size,
            dim,
            num_layers,
            char_map_off,
            num_char_map,
            cjk_lut,
            en_map_off,
            num_en_map,
            en_keys_off,
            en_keys_len,
            emb,
            layers,
            out_w,
            out_b_off,
            neural_scorer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        bytes: Cow<'static, [u8]>,
        version: u32,
        vocab_size: usize,
        dim: usize,
        num_layers: usize,
        char_map_off: usize,
        num_char_map: usize,
        cjk_lut: Vec<u16>,
        en_map_off: usize,
        num_en_map: usize,
        en_keys_off: usize,
        en_keys_len: usize,
        emb: QMatRef,
        layers: Vec<GruLayerWeights>,
        out_w: QMatRef,
        out_b_off: usize,
        neural_scorer: Option<NeuralLatticeScorer>,
    ) -> Result<Self, String> {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        let use_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        let use_avx2 = false;

        let zero_state = GruState {
            h: [[0.0f32; MAX_DIM]; MAX_LAYERS],
            dim,
            num_layers,
        };

        let mut lm = Self {
            backing: bytes,
            version,
            vocab_size,
            dim,
            num_layers,
            char_map_off,
            num_char_map,
            cjk_lut,
            en_map_off,
            num_en_map,
            en_keys_off,
            en_keys_len,
            emb,
            layers,
            out_w,
            out_b_off,
            neural_scorer,
            bos_state: zero_state,
            use_avx2,
            model_uid: NEXT_MODEL_UID.fetch_add(1, Ordering::Relaxed),
        };
        lm.bos_state = lm.step(&zero_state, TOK_BOS);
        Ok(lm)
    }

    #[inline]
    pub fn neural_scorer(&self) -> Option<&NeuralLatticeScorer> {
        self.neural_scorer.as_ref()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn is_char_hybrid(&self) -> bool {
        self.version >= 2
    }

    #[inline]
    pub fn initial_state(&self) -> GruState {
        self.bos_state
    }

    /// Encode a single Chinese character to its V2 token ID in O(1).
    #[inline]
    pub fn encode_char(&self, ch: char) -> u16 {
        let cp = ch as u32;
        if cp >= CJK_BASE && cp <= CJK_END && !self.cjk_lut.is_empty() {
            return self.cjk_lut[(cp - CJK_BASE) as usize];
        }
        if self.num_char_map > 0 {
            let cmap: &[CharMapRaw] = cast_slice(
                &self.backing[self.char_map_off
                    ..self.char_map_off + self.num_char_map * std::mem::size_of::<CharMapRaw>()],
            );
            if let Ok(idx) = cmap.binary_search_by_key(&cp, |e| e.cp) {
                return cmap[idx].tok_id;
            }
        }
        TOK_UNK_CN
    }

    /// Encode an English/ASCII word (case-insensitive) to its V2 token ID.
    pub fn encode_en_word(&self, word: &str) -> u16 {
        if word.is_empty() {
            return TOK_UNK_EN;
        }
        if word.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return TOK_NUM;
        }
        if self.num_en_map == 0 {
            return TOK_UNK_EN;
        }
        let mut lower_buf = [0u8; 32];
        let lower: &[u8] = if word.len() <= lower_buf.len() {
            for (i, &b) in word.as_bytes().iter().enumerate() {
                lower_buf[i] = b.to_ascii_lowercase();
            }
            &lower_buf[..word.len()]
        } else {
            return TOK_UNK_EN;
        };

        let emap: &[EnMapRaw] = cast_slice(
            &self.backing
                [self.en_map_off..self.en_map_off + self.num_en_map * std::mem::size_of::<EnMapRaw>()],
        );
        let keys = &self.backing[self.en_keys_off..self.en_keys_off + self.en_keys_len];
        let res = emap.binary_search_by(|e| {
            let s = e.key_off as usize;
            let end = (s + e.key_len as usize).min(keys.len());
            keys[s..end].cmp(lower)
        });
        match res {
            Ok(i) => emap[i].tok_id,
            Err(_) => TOK_UNK_EN,
        }
    }

    /// Encode arbitrary mixed Chinese+Punctuation+English+Digit text directly into V2 char+en token IDs.
    pub fn encode_mixed_text(&self, text: &str, out: &mut Vec<u16>) {
        out.clear();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut last_was_cjk = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii() {
                if b.is_ascii_digit() {
                    while i < bytes.len()
                        && (bytes[i].is_ascii_digit()
                            || (bytes[i] == b'.'
                                && i + 1 < bytes.len()
                                && bytes[i + 1].is_ascii_digit()))
                    {
                        i += 1;
                    }
                    out.push(TOK_NUM);
                    last_was_cjk = false;
                } else if b.is_ascii_alphabetic() {
                    let start = i;
                    while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                        i += 1;
                    }
                    out.push(self.encode_en_word(&text[start..i]));
                    last_was_cjk = false;
                } else {
                    if last_was_cjk {
                        let mapped = match b {
                            b',' => Some('，'),
                            b';' => Some('；'),
                            b':' => Some('：'),
                            b'?' => Some('？'),
                            b'!' => Some('！'),
                            _ => None,
                        };
                        if let Some(p_ch) = mapped {
                            let pt = self.encode_char(p_ch);
                            if pt != TOK_UNK_CN {
                                out.push(pt);
                            }
                        }
                    }
                    last_was_cjk = false;
                    i += 1;
                }
            } else if let Some(ch) = text[i..].chars().next() {
                if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                    out.push(self.encode_char(ch));
                    last_was_cjk = true;
                } else {
                    let pt = self.encode_char(ch);
                    if pt != TOK_UNK_CN {
                        out.push(pt);
                    }
                    last_was_cjk = false;
                }
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    #[inline]
    fn f32_slice(&self, off: usize, len: usize) -> &[f32] {
        cast_slice(&self.backing[off..off + len * 4])
    }

    #[inline]
    fn qmat_row_i8(&self, m: &QMatRef, row: usize) -> &[i8] {
        let start = m.data_off + row * m.cols;
        cast_slice(&self.backing[start..start + m.cols])
    }

    #[inline]
    fn qmat_all_i8(&self, m: &QMatRef) -> &[i8] {
        cast_slice(&self.backing[m.data_off..m.data_off + m.rows * m.cols])
    }

    #[inline]
    fn dot_qrow(&self, qrow: &[i8], scale: f32, x: &[f32]) -> f32 {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if self.use_avx2 {
            // SAFETY: `self.use_avx2` verified both AVX2 and FMA at runtime in `finish_init`.
            return unsafe { dot_qrow_avx2(qrow, scale, x) };
        }
        dot_qrow_scalar(qrow, scale, x)
    }

    #[inline]
    fn matvec_q_bias(&self, m: &QMatRef, bias: &[f32], x: &[f32], out: &mut [f32]) {
        let scales = self.f32_slice(m.scales_off, m.rows);
        let qdata = self.qmat_all_i8(m);
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if self.use_avx2 && (m.cols % 16 == 0) && (m.rows % 4 == 0) {
            // SAFETY: `self.use_avx2` verified AVX2+FMA; dimensions checked above.
            unsafe {
                matvec_q_bias_avx2_4row(qdata, scales, bias, x, m.rows, m.cols, out);
            }
            return;
        }
        for row in 0..m.rows {
            let r_off = row * m.cols;
            out[row] = dot_qrow_scalar(&qdata[r_off..r_off + m.cols], scales[row], x) + bias[row];
        }
    }

    #[inline]
    fn matvec_q_bias_batch(
        &self,
        m: &QMatRef,
        bias: &[f32],
        xs: &[&[f32]],
        outs: &mut [&mut [f32]],
    ) {
        let b = xs.len();
        if b == 0 {
            return;
        }
        if b == 1 {
            self.matvec_q_bias(m, bias, xs[0], outs[0]);
            return;
        }
        let scales = self.f32_slice(m.scales_off, m.rows);
        let qdata = self.qmat_all_i8(m);
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if self.use_avx2 && (m.cols % 16 == 0) && (m.rows % 2 == 0) {
            if b == 4 {
                let x_arr = [xs[0], xs[1], xs[2], xs[3]];
                // SAFETY: `self.use_avx2` verified AVX2+FMA; dimensions checked above.
                unsafe {
                    matvec_q_bias_avx2_batch4(qdata, scales, bias, x_arr, m.rows, m.cols, outs);
                }
                return;
            }
            if b == 2 || b == 3 {
                let x_arr = [xs[0], xs[1], xs[b - 1], xs[b - 1]];
                let mut dummy = [0.0f32; MAX_DIM * 3];
                let mut o_ptrs: [*mut f32; 4] = [
                    outs[0].as_mut_ptr(),
                    outs[1].as_mut_ptr(),
                    if b == 3 { outs[2].as_mut_ptr() } else { dummy.as_mut_ptr() },
                    dummy.as_mut_ptr(),
                ];
                // SAFETY: `self.use_avx2` verified AVX2+FMA; each pointer has >= `m.rows` elements (`<= MAX_DIM * 3`).
                unsafe {
                    matvec_q_bias_avx2_batch4_ptrs(
                        qdata,
                        scales,
                        bias,
                        x_arr,
                        m.rows,
                        m.cols,
                        &mut o_ptrs,
                    );
                }
                return;
            }
        }
        for k in 0..b {
            self.matvec_q_bias(m, bias, xs[k], outs[k]);
        }
    }

    /// Exact thread-local cache for Layer-0 `w_ih * emb[tid] + b_ih` (eliminates 25% of GRU bandwidth, bit-identical).
    #[inline]
    fn fill_l0_ih(&self, tid: usize, out_ih: &mut [f32]) {
        let d = self.dim;
        let d3 = 3 * d;
        let lw0 = &self.layers[0];
        let b_ih0 = self.f32_slice(lw0.b_ih_off, d3);
        let uid = self.model_uid;
        let slot_idx = tid & (L0_CACHE_SLOTS - 1);
        let tok_u16 = tid as u16;

        TLS_L0_CACHE.with(|cell| {
            if let Ok(mut cache) = cell.try_borrow_mut() {
                let entry = &mut cache.entries[slot_idx];
                if entry.model_uid == uid && entry.tok_id == tok_u16 {
                    out_ih[..d3].copy_from_slice(&entry.ih[..d3]);
                    return;
                }
                let emb_q = self.qmat_row_i8(&self.emb, tid);
                let emb_s = self.f32_slice(self.emb.scales_off, self.emb.rows)[tid];
                let mut x = [0.0f32; MAX_DIM];
                for i in 0..d {
                    x[i] = (emb_q[i] as f32) * emb_s;
                }
                self.matvec_q_bias(&lw0.w_ih, b_ih0, &x[..d], &mut entry.ih[..d3]);
                entry.model_uid = uid;
                entry.tok_id = tok_u16;
                out_ih[..d3].copy_from_slice(&entry.ih[..d3]);
            } else {
                let emb_q = self.qmat_row_i8(&self.emb, tid);
                let emb_s = self.f32_slice(self.emb.scales_off, self.emb.rows)[tid];
                let mut x = [0.0f32; MAX_DIM];
                for i in 0..d {
                    x[i] = (emb_q[i] as f32) * emb_s;
                }
                self.matvec_q_bias(&lw0.w_ih, b_ih0, &x[..d], &mut out_ih[..d3]);
            }
        });
    }

    /// Advance up to 4 GRU states simultaneously in a single pass over weight matrices (up to 4x less L2/L3 bandwidth).
    fn step_batch_up_to_4(&self, prevs: &[GruState], tokens: &[u16], out: &mut [GruState]) {
        let b = prevs.len();
        debug_assert!(b >= 1 && b <= 4 && tokens.len() == b && out.len() == b);
        if b == 1 {
            out[0] = self.step(&prevs[0], tokens[0]);
            return;
        }
        let d = self.dim;
        let d3 = 3 * d;

        for k in 0..b {
            out[k].dim = d;
            out[k].num_layers = self.num_layers;
        }

        let mut ih = [[0.0f32; MAX_DIM * 3]; 4];
        let mut hh = [[0.0f32; MAX_DIM * 3]; 4];

        for l in 0..self.num_layers {
            let lw = &self.layers[l];
            let b_hh = self.f32_slice(lw.b_hh_off, d3);

            {
                if l == 0 {
                    for k in 0..b {
                        let tid = (tokens[k] as usize).min(self.vocab_size - 1);
                        self.fill_l0_ih(tid, &mut ih[k][..d3]);
                    }
                } else {
                    let b_ih = self.f32_slice(lw.b_ih_off, d3);
                    let mut inp_refs: [&[f32]; 4] = [&[]; 4];
                    for k in 0..b {
                        inp_refs[k] = &out[k].h[l - 1][..d];
                    }
                    let (ih0, rest) = ih.split_at_mut(1);
                    let (ih1, rest) = rest.split_at_mut(1);
                    let (ih2, ih3) = rest.split_at_mut(1);
                    let mut ih_slices: [&mut [f32]; 4] = [
                        &mut ih0[0][..d3],
                        &mut ih1[0][..d3],
                        &mut ih2[0][..d3],
                        &mut ih3[0][..d3],
                    ];
                    self.matvec_q_bias_batch(&lw.w_ih, b_ih, &inp_refs[..b], &mut ih_slices[..b]);
                }

                let mut hprev_refs: [&[f32]; 4] = [&[]; 4];
                for k in 0..b {
                    hprev_refs[k] = &prevs[k].h[l][..d];
                }
                let (hh0, rest) = hh.split_at_mut(1);
                let (hh1, rest) = rest.split_at_mut(1);
                let (hh2, hh3) = rest.split_at_mut(1);
                let mut hh_slices: [&mut [f32]; 4] = [
                    &mut hh0[0][..d3],
                    &mut hh1[0][..d3],
                    &mut hh2[0][..d3],
                    &mut hh3[0][..d3],
                ];
                self.matvec_q_bias_batch(&lw.w_hh, b_hh, &hprev_refs[..b], &mut hh_slices[..b]);
            }

            for k in 0..b {
                let h_prev = &prevs[k].h[l];
                let h_out = &mut out[k].h[l];
                let ih_k = &ih[k];
                let hh_k = &hh[k];
                for i in 0..d {
                    let r = sigmoid(ih_k[i] + hh_k[i]);
                    let z = sigmoid(ih_k[d + i] + hh_k[d + i]);
                    let n = (ih_k[2 * d + i] + r * hh_k[2 * d + i]).tanh();
                    h_out[i] = (1.0 - z) * n + z * h_prev[i];
                }
            }
        }
    }

    /// Score `ln P(target_token | state)` in O(D) via Self-Normalized output row.
    #[inline]
    pub fn score_token(&self, state: &GruState, target_tok: u16) -> f32 {
        let tid = (target_tok as usize).min(self.vocab_size - 1);
        let qrow = self.qmat_row_i8(&self.out_w, tid);
        let scale = self.f32_slice(self.out_w.scales_off, self.out_w.rows)[tid];
        let bias = self.f32_slice(self.out_b_off, self.vocab_size)[tid];
        let top_h = &state.h[self.num_layers - 1][..self.dim];
        (self.dot_qrow(qrow, scale, top_h) + bias).clamp(-18.0, 2.0)
    }

    /// Advance the 1- or 2-layer PyTorch-compatible GRU by one token (`[r, z, n]` gate order)
    /// using 4-row unrolled AVX2 matvec and zero heap allocations.
    pub fn step(&self, prev: &GruState, token_id: u16) -> GruState {
        let d = self.dim;
        let d3 = 3 * d;
        let tid = (token_id as usize).min(self.vocab_size - 1);

        let mut next_state = GruState {
            h: [[0.0f32; MAX_DIM]; MAX_LAYERS],
            dim: d,
            num_layers: self.num_layers,
        };

        let mut ih = [0.0f32; MAX_DIM * 3];
        let mut hh = [0.0f32; MAX_DIM * 3];

        for l in 0..self.num_layers {
            let lw = &self.layers[l];
            let h_prev = &prev.h[l][..d];
            let b_hh = self.f32_slice(lw.b_hh_off, d3);

            if l == 0 {
                self.fill_l0_ih(tid, &mut ih[..d3]);
            } else {
                let b_ih = self.f32_slice(lw.b_ih_off, d3);
                self.matvec_q_bias(&lw.w_ih, b_ih, &next_state.h[l - 1][..d], &mut ih[..d3]);
            }
            self.matvec_q_bias(&lw.w_hh, b_hh, h_prev, &mut hh[..d3]);

            let h_out = &mut next_state.h[l];
            for i in 0..d {
                let r = sigmoid(ih[i] + hh[i]);
                let z = sigmoid(ih[d + i] + hh[d + i]);
                let n = (ih[2 * d + i] + r * hh[2 * d + i]).tanh();
                h_out[i] = (1.0 - z) * n + z * h_prev[i];
            }
        }

        next_state
    }

    /// Score a token sequence starting from `base_state`, skipping the trailing unused GRU step.
    pub fn score_sequence(&self, base_state: &GruState, tokens: &[u16]) -> f32 {
        let mut state = *base_state;
        let mut total = 0.0f32;
        let last = tokens.len().saturating_sub(1);
        for (idx, &tok) in tokens.iter().enumerate() {
            total += self.score_token(&state, tok);
            if idx < last {
                state = self.step(&state, tok);
            }
        }
        total
    }

    /// Score a batch of candidate sequences using an exact Prefix Trie so every shared prefix
    /// is stepped at most once and leaf tokens never invoke `step`.
    pub fn score_sequences_batch(
        &self,
        base_state: &GruState,
        seqs: &[Vec<u16>],
        out_scores: &mut Vec<f32>,
    ) {
        self.score_sequences_trie(base_state, seqs, out_scores);
    }
}

// Helper for Prefix-Trie scoring that safely handles one sequence being a strict prefix of another:
impl MicroLm {
    /// Exact BFS level-batched Prefix-Trie scorer returning full `SeqLmStats` (`sum`, `min`,
    /// `first`, `last`, `tok_len`) per sequence at zero extra matrix multiplications.
    pub fn score_sequences_batch_stats(
        &self,
        base_state: &GruState,
        seqs: &[Vec<u16>],
        out_stats: &mut Vec<SeqLmStats>,
    ) {
        out_stats.clear();
        out_stats.resize(seqs.len(), SeqLmStats::default());
        if seqs.is_empty() {
            return;
        }

        const NONE: u32 = u32::MAX;
        struct NodeMeta {
            tok: u16,
            depth: u16,
            first_child: u32,
            next_sibling: u32,
            cum_score: f32,
            min_score: f32,
            first_score: f32,
            last_score: f32,
        }

        let mut nodes: Vec<NodeMeta> = Vec::with_capacity(seqs.len() * 5 + 8);
        nodes.push(NodeMeta {
            tok: TOK_BOS,
            depth: 0,
            first_child: NONE,
            next_sibling: NONE,
            cum_score: 0.0,
            min_score: f32::INFINITY,
            first_score: 0.0,
            last_score: 0.0,
        });

        let mut seq_end_node: Vec<u32> = vec![0; seqs.len()];
        for (seq_idx, seq) in seqs.iter().enumerate() {
            let mut cur = 0usize;
            for &tok in seq {
                let mut existing = None;
                let mut ch = nodes[cur].first_child;
                while ch != NONE {
                    let cu = ch as usize;
                    if nodes[cu].tok == tok {
                        existing = Some(cu);
                        break;
                    }
                    ch = nodes[cu].next_sibling;
                }
                if let Some(cid) = existing {
                    cur = cid;
                } else {
                    let new_id = nodes.len() as u32;
                    let prev_first = nodes[cur].first_child;
                    let d = nodes[cur].depth + 1;
                    nodes.push(NodeMeta {
                        tok,
                        depth: d,
                        first_child: NONE,
                        next_sibling: prev_first,
                        cum_score: 0.0,
                        min_score: f32::INFINITY,
                        first_score: 0.0,
                        last_score: 0.0,
                    });
                    nodes[cur].first_child = new_id;
                    cur = new_id as usize;
                }
            }
            seq_end_node[seq_idx] = cur as u32;
        }

        let mut cur_ids: Vec<u32> = Vec::with_capacity(16);
        let mut cur_states: Vec<GruState> = Vec::with_capacity(16);
        cur_ids.push(0);
        cur_states.push(*base_state);

        let mut pending_prevs: Vec<GruState> = Vec::with_capacity(32);
        let mut pending_toks: Vec<u16> = Vec::with_capacity(32);
        let mut next_ids: Vec<u32> = Vec::with_capacity(32);
        let mut next_states: Vec<GruState> = Vec::with_capacity(32);

        while !cur_ids.is_empty() {
            pending_prevs.clear();
            pending_toks.clear();
            next_ids.clear();

            for (fi, &pid) in cur_ids.iter().enumerate() {
                let p_state = &cur_states[fi];
                let p_cum = nodes[pid as usize].cum_score;
                let p_min = nodes[pid as usize].min_score;
                let p_first = nodes[pid as usize].first_score;
                let mut ch = nodes[pid as usize].first_child;
                while ch != NONE {
                    let cu = ch as usize;
                    let tok = nodes[cu].tok;
                    let step_lp = self.score_token(p_state, tok);
                    nodes[cu].cum_score = p_cum + step_lp;
                    nodes[cu].min_score = p_min.min(step_lp);
                    nodes[cu].first_score = if nodes[cu].depth == 1 { step_lp } else { p_first };
                    nodes[cu].last_score = step_lp;
                    if nodes[cu].first_child != NONE {
                        pending_prevs.push(*p_state);
                        pending_toks.push(tok);
                        next_ids.push(ch);
                    }
                    ch = nodes[cu].next_sibling;
                }
            }

            next_states.clear();
            let total_next = next_ids.len();
            if total_next > 0 {
                let zero_st = GruState {
                    h: [[0.0f32; MAX_DIM]; MAX_LAYERS],
                    dim: self.dim,
                    num_layers: self.num_layers,
                };
                next_states.resize(total_next, zero_st);
                let mut i = 0usize;
                while i < total_next {
                    let end = (i + 4).min(total_next);
                    self.step_batch_up_to_4(
                        &pending_prevs[i..end],
                        &pending_toks[i..end],
                        &mut next_states[i..end],
                    );
                    i = end;
                }
            }

            std::mem::swap(&mut cur_ids, &mut next_ids);
            std::mem::swap(&mut cur_states, &mut next_states);
        }

        for (seq_idx, &nid) in seq_end_node.iter().enumerate() {
            let nd = &nodes[nid as usize];
            out_stats[seq_idx] = if nd.depth == 0 {
                SeqLmStats::default()
            } else {
                SeqLmStats {
                    sum_lp: nd.cum_score,
                    min_lp: if nd.min_score.is_finite() {
                        nd.min_score
                    } else {
                        0.0
                    },
                    first_lp: nd.first_score,
                    last_lp: nd.last_score,
                    tok_len: nd.depth,
                }
            };
        }
    }

    /// Exact BFS level-batched Prefix-Trie scorer returning cumulative log-prob per sequence.
    pub fn score_sequences_trie(
        &self,
        base_state: &GruState,
        seqs: &[Vec<u16>],
        out_scores: &mut Vec<f32>,
    ) {
        let mut stats = Vec::with_capacity(seqs.len());
        self.score_sequences_batch_stats(base_state, seqs, &mut stats);
        out_scores.clear();
        out_scores.extend(stats.iter().map(|s| s.sum_lp));
    }
}

#[inline]
fn dot_qrow_scalar(qrow: &[i8], scale: f32, x: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let n = qrow.len().min(x.len());
    let chunks = n / 4;
    for c in 0..chunks {
        let i = c * 4;
        acc0 += (qrow[i] as f32) * x[i];
        acc1 += (qrow[i + 1] as f32) * x[i + 1];
        acc2 += (qrow[i + 2] as f32) * x[i + 2];
        acc3 += (qrow[i + 3] as f32) * x[i + 3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for i in (chunks * 4)..n {
        sum += (qrow[i] as f32) * x[i];
    }
    sum * scale
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(acc: x86_simd::__m256) -> f32 {
    use x86_simd::*;
    let hi128 = _mm256_extractf128_ps::<1>(acc);
    let lo128 = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_qrow_avx2(qrow: &[i8], scale: f32, x: &[f32]) -> f32 {
    use x86_simd::*;

    let n = qrow.len().min(x.len());
    let q_ptr = qrow.as_ptr();
    let x_ptr = x.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let q8_0 = _mm_loadl_epi64(q_ptr.add(i) as *const __m128i);
        let qf_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_0));
        let xf_0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(qf_0, xf_0, acc0);

        let q8_1 = _mm_loadl_epi64(q_ptr.add(i + 8) as *const __m128i);
        let qf_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8_1));
        let xf_1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(qf_1, xf_1, acc1);

        i += 16;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += (*q_ptr.add(i) as f32) * (*x_ptr.add(i));
        i += 1;
    }
    sum * scale
}

/// 4-row unrolled AVX2+FMA INT8 matvec + bias: loads `x` once per 16 elements across 4 output rows.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_q_bias_avx2_4row(
    qdata: &[i8],
    scales: &[f32],
    bias: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    use x86_simd::*;

    let q_base = qdata.as_ptr();
    let x_ptr = x.as_ptr();

    let mut r = 0usize;
    while r + 4 <= rows {
        let r0 = q_base.add(r * cols);
        let r1 = q_base.add((r + 1) * cols);
        let r2 = q_base.add((r + 2) * cols);
        let r3 = q_base.add((r + 3) * cols);

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 16 <= cols {
            let xf0 = _mm256_loadu_ps(x_ptr.add(i));
            let xf1 = _mm256_loadu_ps(x_ptr.add(i + 8));

            let q00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r0.add(i) as *const __m128i)));
            let q01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r0.add(i + 8) as *const __m128i)));
            a0 = _mm256_fmadd_ps(q00, xf0, a0);
            a0 = _mm256_fmadd_ps(q01, xf1, a0);

            let q10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r1.add(i) as *const __m128i)));
            let q11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r1.add(i + 8) as *const __m128i)));
            a1 = _mm256_fmadd_ps(q10, xf0, a1);
            a1 = _mm256_fmadd_ps(q11, xf1, a1);

            let q20 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r2.add(i) as *const __m128i)));
            let q21 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r2.add(i + 8) as *const __m128i)));
            a2 = _mm256_fmadd_ps(q20, xf0, a2);
            a2 = _mm256_fmadd_ps(q21, xf1, a2);

            let q30 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r3.add(i) as *const __m128i)));
            let q31 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r3.add(i + 8) as *const __m128i)));
            a3 = _mm256_fmadd_ps(q30, xf0, a3);
            a3 = _mm256_fmadd_ps(q31, xf1, a3);

            i += 16;
        }

        out[r] = hsum256_ps(a0) * scales[r] + bias[r];
        out[r + 1] = hsum256_ps(a1) * scales[r + 1] + bias[r + 1];
        out[r + 2] = hsum256_ps(a2) * scales[r + 2] + bias[r + 2];
        out[r + 3] = hsum256_ps(a3) * scales[r + 3] + bias[r + 3];
        r += 4;
    }
}

/// 2-row x 4-vector AVX2+FMA INT8 batched matvec: reads every weight row ONCE across 4 input states
/// (4x lower L2/L3 cache bandwidth per GRU step while keeping <= 11 YMM registers live).
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_q_bias_avx2_batch4(
    qdata: &[i8],
    scales: &[f32],
    bias: &[f32],
    xs: [&[f32]; 4],
    rows: usize,
    cols: usize,
    outs: &mut [&mut [f32]],
) {
    let mut ptrs = [
        outs[0].as_mut_ptr(),
        outs[1].as_mut_ptr(),
        outs[2].as_mut_ptr(),
        outs[3].as_mut_ptr(),
    ];
    matvec_q_bias_avx2_batch4_ptrs(qdata, scales, bias, xs, rows, cols, &mut ptrs);
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_q_bias_avx2_batch4_ptrs(
    qdata: &[i8],
    scales: &[f32],
    bias: &[f32],
    xs: [&[f32]; 4],
    rows: usize,
    cols: usize,
    out_ptrs: &mut [*mut f32; 4],
) {
    use x86_simd::*;

    let q_base = qdata.as_ptr();
    let x0 = xs[0].as_ptr();
    let x1 = xs[1].as_ptr();
    let x2 = xs[2].as_ptr();
    let x3 = xs[3].as_ptr();

    let mut r = 0usize;
    while r + 2 <= rows {
        let r0 = q_base.add(r * cols);
        let r1 = q_base.add((r + 1) * cols);

        let mut a00 = _mm256_setzero_ps();
        let mut a01 = _mm256_setzero_ps();
        let mut a02 = _mm256_setzero_ps();
        let mut a03 = _mm256_setzero_ps();

        let mut a10 = _mm256_setzero_ps();
        let mut a11 = _mm256_setzero_ps();
        let mut a12 = _mm256_setzero_ps();
        let mut a13 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 16 <= cols {
            let q00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r0.add(i) as *const __m128i)));
            let q01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r0.add(i + 8) as *const __m128i)));
            let q10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r1.add(i) as *const __m128i)));
            let q11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(r1.add(i + 8) as *const __m128i)));

            let vx0a = _mm256_loadu_ps(x0.add(i));
            let vx0b = _mm256_loadu_ps(x0.add(i + 8));
            a00 = _mm256_fmadd_ps(q00, vx0a, a00);
            a00 = _mm256_fmadd_ps(q01, vx0b, a00);
            a10 = _mm256_fmadd_ps(q10, vx0a, a10);
            a10 = _mm256_fmadd_ps(q11, vx0b, a10);

            let vx1a = _mm256_loadu_ps(x1.add(i));
            let vx1b = _mm256_loadu_ps(x1.add(i + 8));
            a01 = _mm256_fmadd_ps(q00, vx1a, a01);
            a01 = _mm256_fmadd_ps(q01, vx1b, a01);
            a11 = _mm256_fmadd_ps(q10, vx1a, a11);
            a11 = _mm256_fmadd_ps(q11, vx1b, a11);

            let vx2a = _mm256_loadu_ps(x2.add(i));
            let vx2b = _mm256_loadu_ps(x2.add(i + 8));
            a02 = _mm256_fmadd_ps(q00, vx2a, a02);
            a02 = _mm256_fmadd_ps(q01, vx2b, a02);
            a12 = _mm256_fmadd_ps(q10, vx2a, a12);
            a12 = _mm256_fmadd_ps(q11, vx2b, a12);

            let vx3a = _mm256_loadu_ps(x3.add(i));
            let vx3b = _mm256_loadu_ps(x3.add(i + 8));
            a03 = _mm256_fmadd_ps(q00, vx3a, a03);
            a03 = _mm256_fmadd_ps(q01, vx3b, a03);
            a13 = _mm256_fmadd_ps(q10, vx3a, a13);
            a13 = _mm256_fmadd_ps(q11, vx3b, a13);

            i += 16;
        }

        let s0 = scales[r];
        let b0 = bias[r];
        let s1 = scales[r + 1];
        let b1 = bias[r + 1];

        *out_ptrs[0].add(r) = hsum256_ps(a00) * s0 + b0;
        *out_ptrs[1].add(r) = hsum256_ps(a01) * s0 + b0;
        *out_ptrs[2].add(r) = hsum256_ps(a02) * s0 + b0;
        *out_ptrs[3].add(r) = hsum256_ps(a03) * s0 + b0;

        *out_ptrs[0].add(r + 1) = hsum256_ps(a10) * s1 + b1;
        *out_ptrs[1].add(r + 1) = hsum256_ps(a11) * s1 + b1;
        *out_ptrs[2].add(r + 1) = hsum256_ps(a12) * s1 + b1;
        *out_ptrs[3].add(r + 1) = hsum256_ps(a13) * s1 + b1;

        r += 2;
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-16.0, 16.0)).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_dot_product_matches_scalar_reference() {
        let mut q = [0i8; 197];
        let mut x = [0.0f32; 197];
        for i in 0..q.len() {
            q[i] = ((i as i32 * 37 - 91) % 127) as i8;
            x[i] = ((i as f32 * 0.13).sin()) * 1.75;
        }
        let scale = 0.015625f32;
        for len in [1usize, 7, 16, 192, 197] {
            let scalar = dot_qrow_scalar(&q[..len], scale, &x[..len]);
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let simd = unsafe { dot_qrow_avx2(&q[..len], scale, &x[..len]) };
                assert!(
                    (simd - scalar).abs() < 1e-4,
                    "len={len}: simd={simd} vs scalar={scalar}"
                );
            }
        }
    }

    #[test]
    fn avx2_4row_matvec_matches_scalar_reference() {
        let rows = 12usize;
        let cols = 192usize;
        let mut qdata = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        let mut bias = vec![0.0f32; rows];
        let mut x = vec![0.0f32; cols];
        for r in 0..rows {
            scales[r] = 0.01 * (r as f32 + 1.0);
            bias[r] = -0.3 + 0.07 * (r as f32);
            for c in 0..cols {
                qdata[r * cols + c] = (((r * 31 + c * 17) as i32 % 251) - 125) as i8;
            }
        }
        for c in 0..cols {
            x[c] = ((c as f32) * 0.11).cos() * 1.3;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut out = vec![0.0f32; rows];
            unsafe {
                matvec_q_bias_avx2_4row(&qdata, &scales, &bias, &x, rows, cols, &mut out);
            }
            for r in 0..rows {
                let ref_v = dot_qrow_scalar(&qdata[r * cols..(r + 1) * cols], scales[r], &x) + bias[r];
                assert!(
                    (out[r] - ref_v).abs() < 1e-3,
                    "row={r}: avx2={} vs scalar={ref_v}",
                    out[r]
                );
            }
        }
    }

    #[test]
    fn avx2_batch4_matvec_matches_scalar_reference() {
        let rows = 14usize;
        let cols = 192usize;
        let mut qdata = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        let mut bias = vec![0.0f32; rows];
        let mut xs = vec![vec![0.0f32; cols]; 4];
        for r in 0..rows {
            scales[r] = 0.008 * (r as f32 + 1.0);
            bias[r] = -0.25 + 0.05 * (r as f32);
            for c in 0..cols {
                qdata[r * cols + c] = (((r * 29 + c * 19) as i32 % 251) - 125) as i8;
            }
        }
        for k in 0..4 {
            for c in 0..cols {
                xs[k][c] = (((c + k * 7) as f32) * 0.13).sin() * (1.1 + 0.2 * (k as f32));
            }
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let mut o0 = vec![0.0f32; rows];
            let mut o1 = vec![0.0f32; rows];
            let mut o2 = vec![0.0f32; rows];
            let mut o3 = vec![0.0f32; rows];
            let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];
            let x_refs: [&[f32]; 4] = [&xs[0], &xs[1], &xs[2], &xs[3]];
            unsafe {
                matvec_q_bias_avx2_batch4(&qdata, &scales, &bias, x_refs, rows, cols, &mut outs);
            }
            for k in 0..4 {
                for r in 0..rows {
                    let ref_v =
                        dot_qrow_scalar(&qdata[r * cols..(r + 1) * cols], scales[r], &xs[k])
                            + bias[r];
                    assert!(
                        (outs[k][r] - ref_v).abs() < 1e-4,
                        "batch={k} row={r}: avx2_batch4={} vs scalar={ref_v}",
                        outs[k][r]
                    );
                }
            }
        }
    }
}
