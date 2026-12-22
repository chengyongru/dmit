//! End-to-End Trained Neural Lattice Scorer (`DMITNLS1`).
//! Replaces hand-tuned heuristic penalties and transition tables with two tiny, L1-cache-resident
//! residual MLPs trained jointly on discriminative lattice ranking:
//!   1. Stage-1 `EdgeTransitionNet` (`32 -> 24 ReLU -> 10` + residual skip): scores every
//!      lattice edge across all 5 predecessor segment kinds (`Chinese`, `English`, `Code`,
//!      `Space`, `RawFallback`) plus learned positive Kneser-Ney bigram lift scales.
//!   2. Stage-2 `PathRerankNet` (`48 -> 32 ReLU -> 1` + residual skip): fuses summed edge
//!      features, Stage-1 score, Kneser-Ney totals, segmentation structure, and 2-layer
//!      Char+EN GRU sequence statistics (`sum`, `mean`, `min`, `first`, `last`, `len`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_simd;
#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_simd;

pub const NLS_MAGIC: &[u8; 8] = b"DMITNLS1";
pub const NLS_VERSION: u32 = 1;

pub const NUM_EDGE_FEATS: usize = 32;
pub const EDGE_HID: usize = 24;
pub const NUM_KINDS: usize = 5;
pub const EDGE_OUT: usize = NUM_KINDS * 2; // 0..5: base_score[prev_kind], 5..10: raw_kn_scale[prev_kind]

pub const NUM_PATH_FEATS: usize = 48;
pub const PATH_HID: usize = 32;

pub const EDGE_PARAM_COUNT: usize =
    EDGE_HID * NUM_EDGE_FEATS + EDGE_HID + EDGE_OUT * EDGE_HID + EDGE_OUT + EDGE_OUT * NUM_EDGE_FEATS;
pub const PATH_PARAM_COUNT: usize =
    PATH_HID * NUM_PATH_FEATS + PATH_HID + PATH_HID + 1 + NUM_PATH_FEATS;
pub const TOTAL_NLS_PARAMS: usize = EDGE_PARAM_COUNT + PATH_PARAM_COUNT; // 1362 + 1649 = 3011

/// Feature indices for `EdgeFeat` (32 orthogonal factual observables, zero magic constants).
pub mod ef {
    pub const WORD_UNI_LP: usize = 0; // empirical lexicon unigram log-prob / 10.0
    pub const READING_LP: usize = 1; // polyphone reading log-share / 4.0
    pub const SPAN_BYTES: usize = 2; // (end - pos) / 8.0
    pub const OUT_CHARS: usize = 3; // text.chars().count() / 4.0
    pub const SYL_EXTRA: usize = 4; // (syllable_count.saturating_sub(1)) / 4.0
    pub const IS_CN_LEX_WORD: usize = 5; // 1.0 for exact/typo/fuzzy Chinese lexicon words
    pub const N_EXACT_SYL: usize = 6; // count of Exact syllables / 4.0
    pub const N_UMLAUT_ALIAS: usize = 7; // count of UmlautAlias syllables
    pub const N_ROLLOVER_HOT: usize = 8; // count of RolloverHot syllables
    pub const N_ROLLOVER_COLD: usize = 9; // count of RolloverCold syllables
    pub const N_ROLLOVER_CANON: usize = 10; // count of RolloverCanon syllables
    pub const N_DOUBLE_TAP: usize = 11; // count of DoubleTap syllables
    pub const N_VOWEL_DROP: usize = 12; // count of VowelDropAbbrev syllables
    pub const N_FUZZY_RETRO: usize = 13; // count of FuzzyRetroflex syllables
    pub const N_FUZZY_NASAL: usize = 14; // count of FuzzyNasal syllables
    pub const IS_JIANPIN: usize = 15; // 1.0 for initial-letter jianpin or repeated hh.. laugh
    pub const JIANPIN_INV_LEN: usize = 16; // 1.0 / span_bytes if is_jianpin else 0.0
    pub const IS_COLLOQ_ABBR: usize = 17; // 1.0 for conversational chat jianpin / hh.. laugh
    pub const IS_TAIL_PREFIX_NONCANON: usize = 18; // right-edge partial syllable (tail non-canonical)
    pub const IS_TAIL_PREFIX_CANON: usize = 19; // right-edge partial syllable (tail canonical)
    pub const IS_TAIL_SINGLE_ONSET: usize = 20; // right-edge 1-2 char trailing onset Chinese char
    pub const IS_EN_IN_LEX: usize = 21; // in-lexicon English word or curated inline English term
    pub const IS_EN_TECH_CLI: usize = 22; // FLAG_TECH_CLI or curated inline acronym
    pub const IS_EN_WHOLE_DELIM: usize = 23; // bounded on both sides by start/end/non-alnum
    pub const IS_EN_NON_PINYIN: usize = 24; // alphabetic span that is not standard Mandarin pinyin
    pub const HAS_EXPLICIT_UPPER: usize = 25; // user explicitly typed uppercase ASCII in span
    pub const IS_OOV_INLINE_EN: usize = 26; // OOV non-pinyin inline English island in mixed clause
    pub const IS_OOV_WHOLE_ASCII: usize = 27; // standalone whole-word unknown ASCII token
    pub const HAS_EN_PREFIX: usize = 28; // standalone unknown ASCII has common English prefix
    pub const IS_ALNUM_OR_NUM: usize = 29; // numeric literal, <digits><unit>, or <letters><digits>
    pub const ALNUM_ALPHA_LEN: usize = 30; // alpha stem/unit length / 4.0 for alnum spec codes
    pub const IS_RAW_FALLBACK_OR_STUB: usize = 31; // 1.0 single-char RawFallback, 0.5 trailing onset stub
}

/// Feature indices for `PathFeat[32..48]` (path-level & GRU sequence features; `[0..32]` holds summed `EdgeFeat`).
pub mod pf {
    pub const STAGE1_SCORE: usize = 32; // Stage-1 Viterbi total score (excl. user_boosts) / 10.0
    pub const KN_TOTAL_LP: usize = 33; // sum of Kneser-Ney log-probs / 10.0
    pub const KN_DELTA_SUM: usize = 34; // sum of Kneser-Ney bigram lifts / 10.0
    pub const NUM_SEGMENTS: usize = 35; // number of non-space segments / 4.0
    pub const NUM_KIND_SWITCHES: usize = 36; // number of CJK <-> EN/Code transitions / 4.0
    pub const GRU_SUM: usize = 37; // sum of Char+EN GRU token log-probs / 10.0
    pub const GRU_MEAN: usize = 38; // mean GRU token log-prob / 5.0
    pub const GRU_MIN: usize = 39; // min GRU token log-prob / 5.0
    pub const GRU_FIRST: usize = 40; // first token GRU log-prob given context / 5.0
    pub const GRU_LAST: usize = 41; // last token GRU log-prob / 5.0
    pub const GRU_TOK_LEN: usize = 42; // GRU token count / 8.0
    pub const HAS_CONTEXT: usize = 43; // 1.0 if preceding committed context tokens exist
    pub const CHAR_MINUS_TOK: usize = 44; // (total_out_chars - gru_tok_len) / 8.0
    pub const IS_SINGLE_SEGMENT: usize = 45; // 1.0 if num_segments == 1
    pub const ALL_CHINESE: usize = 46; // 1.0 if every non-space segment is Chinese
    pub const ALL_ASCII: usize = 47; // 1.0 if candidate is pure ASCII
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct EdgeFeat {
    pub v: [f32; NUM_EDGE_FEATS],
}

impl Default for EdgeFeat {
    #[inline]
    fn default() -> Self {
        Self {
            v: [0.0; NUM_EDGE_FEATS],
        }
    }
}

impl EdgeFeat {
    #[inline]
    pub fn add_assign(&mut self, other: &EdgeFeat) {
        for i in 0..NUM_EDGE_FEATS {
            self.v[i] += other.v[i];
        }
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct PathFeat {
    pub v: [f32; NUM_PATH_FEATS],
}

impl Default for PathFeat {
    #[inline]
    fn default() -> Self {
        Self {
            v: [0.0; NUM_PATH_FEATS],
        }
    }
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn inv_softplus(y: f32) -> f32 {
    if y > 20.0 {
        y
    } else {
        (y.exp() - 1.0).max(1e-6).ln()
    }
}

/// Compact L1-cache-resident Neural Lattice Scorer (`3,011` FP32 params = 11.8 KB).
#[derive(Clone, Debug)]
pub struct NeuralLatticeScorer {
    edge_w1: [[f32; NUM_EDGE_FEATS]; EDGE_HID],
    edge_b1: [f32; EDGE_HID],
    edge_w2: [[f32; EDGE_HID]; EDGE_OUT],
    edge_b2: [f32; EDGE_OUT],
    edge_wskip: [[f32; NUM_EDGE_FEATS]; EDGE_OUT],

    path_w1: [[f32; NUM_PATH_FEATS]; PATH_HID],
    path_b1: [f32; PATH_HID],
    path_w2: [f32; PATH_HID],
    path_b2: f32,
    path_wskip: [f32; NUM_PATH_FEATS],

    use_avx2: bool,
}

impl NeuralLatticeScorer {
    fn detect_avx2() -> bool {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        {
            false
        }
    }

    /// Clean analytical bootstrap initialization used solely to seed Round-1 lattice mining
    /// before end-to-end discriminative PyTorch training learns all 3,011 parameters.
    pub fn bootstrap_init() -> Self {
        let mut s = Self {
            edge_w1: [[0.0; NUM_EDGE_FEATS]; EDGE_HID],
            edge_b1: [0.0; EDGE_HID],
            edge_w2: [[0.0; EDGE_HID]; EDGE_OUT],
            edge_b2: [0.0; EDGE_OUT],
            edge_wskip: [[0.0; NUM_EDGE_FEATS]; EDGE_OUT],
            path_w1: [[0.0; NUM_PATH_FEATS]; PATH_HID],
            path_b1: [0.0; PATH_HID],
            path_w2: [0.0; PATH_HID],
            path_b2: 0.0,
            path_wskip: [0.0; NUM_PATH_FEATS],
            use_avx2: Self::detect_avx2(),
        };

        // Linear skip weights for pure Noisy-Channel & Transition log-likelihood (0 unigram entanglement!)
        for k in 0..NUM_KINDS {
            let w = &mut s.edge_wskip[k];
            w[ef::READING_LP] = 4.0;
            w[ef::SYL_EXTRA] = 1.8;
            w[ef::N_UMLAUT_ALIAS] = -0.15;
            w[ef::N_ROLLOVER_HOT] = -1.15;
            w[ef::N_ROLLOVER_COLD] = -2.05;
            w[ef::N_ROLLOVER_CANON] = -2.85;
            w[ef::N_DOUBLE_TAP] = -2.65;
            w[ef::N_VOWEL_DROP] = -2.95;
            w[ef::N_FUZZY_RETRO] = -2.85;
            w[ef::N_FUZZY_NASAL] = -2.85;
            w[ef::IS_JIANPIN] = -1.0;
            w[ef::JIANPIN_INV_LEN] = -2.5;
            w[ef::IS_COLLOQ_ABBR] = 3.6;
            w[ef::IS_TAIL_PREFIX_NONCANON] = -0.95;
            w[ef::IS_TAIL_PREFIX_CANON] = -1.85;
            w[ef::IS_TAIL_SINGLE_ONSET] = -2.45;
            w[ef::IS_EN_TECH_CLI] = 0.85;
            w[ef::IS_EN_WHOLE_DELIM] = 1.4;
            w[ef::HAS_EXPLICIT_UPPER] = 1.8;
            w[ef::IS_OOV_INLINE_EN] = -7.5;
            w[ef::IS_OOV_WHOLE_ASCII] = -9.5;
            w[ef::HAS_EN_PREFIX] = 5.0;
            w[ef::IS_ALNUM_OR_NUM] = -5.5;
            w[ef::ALNUM_ALPHA_LEN] = -4.0;
            w[ef::IS_RAW_FALLBACK_OR_STUB] = -14.5;

            // Default Kneser-Ney bigram lift scale = 1.0
            s.edge_b2[NUM_KINDS + k] = inv_softplus(1.0);
        }

        // Mild continuity priors on prev_kind rows (0=CN, 1=EN, 2=Code, 3=Space, 4=RawFallback)
        s.edge_wskip[0][ef::IS_CN_LEX_WORD] += 0.10;
        s.edge_wskip[1][ef::IS_EN_IN_LEX] += 1.00;
        s.edge_wskip[1][ef::IS_ALNUM_OR_NUM] += 1.00;
        s.edge_wskip[2][ef::IS_EN_IN_LEX] += 1.00;
        s.edge_wskip[2][ef::IS_ALNUM_OR_NUM] += 1.00;
        s.edge_wskip[4][ef::IS_CN_LEX_WORD] -= 6.5;

        // Stage-2 bootstrap linear fusion: strictly positive orthogonal channel + KN + Char-Hybrid GRU
        s.path_wskip[pf::STAGE1_SCORE] = 10.0;
        s.path_wskip[pf::KN_TOTAL_LP] = 5.5;
        s.path_wskip[pf::GRU_SUM] = 4.5;

        s
    }

    /// Deserialize from `TOTAL_NLS_PARAMS` f32 weights (exact order matching PyTorch exporter).
    pub fn from_f32_slice(params: &[f32]) -> Result<Self, String> {
        if params.len() != TOTAL_NLS_PARAMS {
            return Err(format!(
                "invalid NeuralLatticeScorer param count: got {}, expected {}",
                params.len(),
                TOTAL_NLS_PARAMS
            ));
        }
        let mut s = Self {
            edge_w1: [[0.0; NUM_EDGE_FEATS]; EDGE_HID],
            edge_b1: [0.0; EDGE_HID],
            edge_w2: [[0.0; EDGE_HID]; EDGE_OUT],
            edge_b2: [0.0; EDGE_OUT],
            edge_wskip: [[0.0; NUM_EDGE_FEATS]; EDGE_OUT],
            path_w1: [[0.0; NUM_PATH_FEATS]; PATH_HID],
            path_b1: [0.0; PATH_HID],
            path_w2: [0.0; PATH_HID],
            path_b2: 0.0,
            path_wskip: [0.0; NUM_PATH_FEATS],
            use_avx2: Self::detect_avx2(),
        };
        let mut idx = 0usize;
        for row in &mut s.edge_w1 {
            row.copy_from_slice(&params[idx..idx + NUM_EDGE_FEATS]);
            idx += NUM_EDGE_FEATS;
        }
        s.edge_b1.copy_from_slice(&params[idx..idx + EDGE_HID]);
        idx += EDGE_HID;
        for row in &mut s.edge_w2 {
            row.copy_from_slice(&params[idx..idx + EDGE_HID]);
            idx += EDGE_HID;
        }
        s.edge_b2.copy_from_slice(&params[idx..idx + EDGE_OUT]);
        idx += EDGE_OUT;
        for row in &mut s.edge_wskip {
            row.copy_from_slice(&params[idx..idx + NUM_EDGE_FEATS]);
            idx += NUM_EDGE_FEATS;
        }
        for row in &mut s.path_w1 {
            row.copy_from_slice(&params[idx..idx + NUM_PATH_FEATS]);
            idx += NUM_PATH_FEATS;
        }
        s.path_b1.copy_from_slice(&params[idx..idx + PATH_HID]);
        idx += PATH_HID;
        s.path_w2.copy_from_slice(&params[idx..idx + PATH_HID]);
        idx += PATH_HID;
        s.path_b2 = params[idx];
        idx += 1;
        s.path_wskip.copy_from_slice(&params[idx..idx + NUM_PATH_FEATS]);
        idx += NUM_PATH_FEATS;
        debug_assert_eq!(idx, TOTAL_NLS_PARAMS);
        Ok(s)
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(TOTAL_NLS_PARAMS);
        for row in &self.edge_w1 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.edge_b1);
        for row in &self.edge_w2 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.edge_b2);
        for row in &self.edge_wskip {
            out.extend_from_slice(row);
        }
        for row in &self.path_w1 {
            out.extend_from_slice(row);
        }
        out.extend_from_slice(&self.path_b1);
        out.extend_from_slice(&self.path_w2);
        out.push(self.path_b2);
        out.extend_from_slice(&self.path_wskip);
        debug_assert_eq!(out.len(), TOTAL_NLS_PARAMS);
        out
    }

    pub fn from_bytes_nls1(bytes: &[u8]) -> Result<Self, String> {
        let header_len = 16usize;
        let expected_len = header_len + TOTAL_NLS_PARAMS * 4;
        if bytes.len() < expected_len {
            return Err(format!(
                "DMITNLS1 trailer too short: {} < {}",
                bytes.len(),
                expected_len
            ));
        }
        if &bytes[0..8] != NLS_MAGIC {
            return Err("invalid DMITNLS1 magic".into());
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if ver != NLS_VERSION {
            return Err(format!("unsupported DMITNLS1 version {ver}"));
        }
        let n_params = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if n_params != TOTAL_NLS_PARAMS {
            return Err(format!(
                "DMITNLS1 param count mismatch: {n_params} != {TOTAL_NLS_PARAMS}"
            ));
        }
        let mut params = Vec::with_capacity(TOTAL_NLS_PARAMS);
        for i in 0..TOTAL_NLS_PARAMS {
            let off = header_len + i * 4;
            let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            if !val.is_finite() {
                return Err(format!("non-finite weight in DMITNLS1 at index {i}"));
            }
            params.push(val);
        }
        Self::from_f32_slice(&params)
    }

    pub fn to_bytes_nls1(&self) -> Vec<u8> {
        let params = self.to_f32_vec();
        let mut out = Vec::with_capacity(16 + params.len() * 4);
        out.extend_from_slice(NLS_MAGIC);
        out.extend_from_slice(&NLS_VERSION.to_le_bytes());
        out.extend_from_slice(&(TOTAL_NLS_PARAMS as u32).to_le_bytes());
        for v in params {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Evaluate Stage-1 `EdgeTransitionNet` once for an edge, returning:
    ///   - `base_scores[prev_kind]` for all 5 predecessor kinds
    ///   - `kn_scales[prev_kind]` (positive Kneser-Ney lift multipliers)
    #[inline]
    pub fn score_edge(&self, feat: &EdgeFeat) -> ([f32; NUM_KINDS], [f32; NUM_KINDS]) {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if self.use_avx2 {
            // SAFETY: `self.use_avx2` verified both AVX2 and FMA at runtime.
            return unsafe { self.score_edge_avx2(&feat.v) };
        }
        self.score_edge_scalar(&feat.v)
    }

    /// Convenience single-edge score used for single-word homophone/pagination lists.
    #[inline]
    pub fn score_single_word_edge(&self, feat: &EdgeFeat, prev_kind_idx: usize) -> f32 {
        let (base, _) = self.score_edge(feat);
        base[prev_kind_idx.min(NUM_KINDS - 1)] + 10.0 * feat.v[ef::WORD_UNI_LP]
    }

    /// Evaluate Stage-2 `PathRerankNet` on a complete candidate path.
    #[inline]
    pub fn score_path(&self, feat: &PathFeat) -> f32 {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if self.use_avx2 {
            // SAFETY: `self.use_avx2` verified both AVX2 and FMA at runtime.
            return unsafe { self.score_path_avx2(&feat.v) };
        }
        self.score_path_scalar(&feat.v)
    }

    fn score_edge_scalar(&self, x: &[f32; NUM_EDGE_FEATS]) -> ([f32; NUM_KINDS], [f32; NUM_KINDS]) {
        let mut h = [0.0f32; EDGE_HID];
        for r in 0..EDGE_HID {
            let mut acc = self.edge_b1[r];
            let w = &self.edge_w1[r];
            for c in 0..NUM_EDGE_FEATS {
                acc += w[c] * x[c];
            }
            h[r] = acc.max(0.0);
        }
        let mut out = [0.0f32; EDGE_OUT];
        for o in 0..EDGE_OUT {
            let mut acc = self.edge_b2[o];
            let ws = &self.edge_wskip[o];
            for c in 0..NUM_EDGE_FEATS {
                acc += ws[c] * x[c];
            }
            let w2 = &self.edge_w2[o];
            for r in 0..EDGE_HID {
                acc += w2[r] * h[r];
            }
            out[o] = acc;
        }
        let mut base = [0.0f32; NUM_KINDS];
        let mut kn = [0.0f32; NUM_KINDS];
        for k in 0..NUM_KINDS {
            base[k] = out[k];
            kn[k] = softplus(out[NUM_KINDS + k]);
        }
        (base, kn)
    }

    fn score_path_scalar(&self, x: &[f32; NUM_PATH_FEATS]) -> f32 {
        let mut acc_out = self.path_b2;
        for c in 0..NUM_PATH_FEATS {
            acc_out += self.path_wskip[c] * x[c];
        }
        for r in 0..PATH_HID {
            let mut acc = self.path_b1[r];
            let w = &self.path_w1[r];
            for c in 0..NUM_PATH_FEATS {
                acc += w[c] * x[c];
            }
            if acc > 0.0 {
                acc_out += self.path_w2[r] * acc;
            }
        }
        acc_out
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_edge_avx2(
        &self,
        x: &[f32; NUM_EDGE_FEATS],
    ) -> ([f32; NUM_KINDS], [f32; NUM_KINDS]) {
        use x86_simd::*;

        let xp = x.as_ptr();
        let x0 = _mm256_loadu_ps(xp);
        let x1 = _mm256_loadu_ps(xp.add(8));
        let x2 = _mm256_loadu_ps(xp.add(16));
        let x3 = _mm256_loadu_ps(xp.add(24));

        let mut h = [0.0f32; EDGE_HID];
        for r in 0..EDGE_HID {
            let wp = self.edge_w1[r].as_ptr();
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(wp), x0);
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(wp.add(8)), x1);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(16)), x2, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(24)), x3, a1);
            let v = hsum256_ps(_mm256_add_ps(a0, a1)) + self.edge_b1[r];
            h[r] = if v > 0.0 { v } else { 0.0 };
        }

        let hp = h.as_ptr();
        let h0 = _mm256_loadu_ps(hp);
        let h1 = _mm256_loadu_ps(hp.add(8));
        let h2 = _mm256_loadu_ps(hp.add(16));

        let mut out = [0.0f32; EDGE_OUT];
        for o in 0..EDGE_OUT {
            let wsp = self.edge_wskip[o].as_ptr();
            let mut s0 = _mm256_mul_ps(_mm256_loadu_ps(wsp), x0);
            let mut s1 = _mm256_mul_ps(_mm256_loadu_ps(wsp.add(8)), x1);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(16)), x2, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(24)), x3, s1);

            let w2p = self.edge_w2[o].as_ptr();
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w2p), h0, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w2p.add(8)), h1, s1);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w2p.add(16)), h2, s0);

            out[o] = hsum256_ps(_mm256_add_ps(s0, s1)) + self.edge_b2[o];
        }

        let mut base = [0.0f32; NUM_KINDS];
        let mut kn = [0.0f32; NUM_KINDS];
        for k in 0..NUM_KINDS {
            base[k] = out[k];
            kn[k] = softplus(out[NUM_KINDS + k]);
        }
        (base, kn)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn score_path_avx2(&self, x: &[f32; NUM_PATH_FEATS]) -> f32 {
        use x86_simd::*;

        let xp = x.as_ptr();
        let x0 = _mm256_loadu_ps(xp);
        let x1 = _mm256_loadu_ps(xp.add(8));
        let x2 = _mm256_loadu_ps(xp.add(16));
        let x3 = _mm256_loadu_ps(xp.add(24));
        let x4 = _mm256_loadu_ps(xp.add(32));
        let x5 = _mm256_loadu_ps(xp.add(40));

        let wsp = self.path_wskip.as_ptr();
        let mut s0 = _mm256_mul_ps(_mm256_loadu_ps(wsp), x0);
        let mut s1 = _mm256_mul_ps(_mm256_loadu_ps(wsp.add(8)), x1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(16)), x2, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(24)), x3, s1);
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(32)), x4, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(wsp.add(40)), x5, s1);
        let mut acc_out = hsum256_ps(_mm256_add_ps(s0, s1)) + self.path_b2;

        for r in 0..PATH_HID {
            let wp = self.path_w1[r].as_ptr();
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(wp), x0);
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(wp.add(8)), x1);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(16)), x2, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(24)), x3, a1);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(32)), x4, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(40)), x5, a1);
            let v = hsum256_ps(_mm256_add_ps(a0, a1)) + self.path_b1[r];
            if v > 0.0 {
                acc_out += self.path_w2[r] * v;
            }
        }
        acc_out
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scorer_avx2_matches_scalar_and_nls1_roundtrips() {
        let mut params = vec![0.0f32; TOTAL_NLS_PARAMS];
        for (i, p) in params.iter_mut().enumerate() {
            *p = (((i as f32) * 0.173).sin()) * 0.65;
        }
        let scorer = NeuralLatticeScorer::from_f32_slice(&params).expect("build scorer");
        let bytes = scorer.to_bytes_nls1();
        let reloaded = NeuralLatticeScorer::from_bytes_nls1(&bytes).expect("reload NLS1");

        let mut ef = EdgeFeat::default();
        for i in 0..NUM_EDGE_FEATS {
            ef.v[i] = ((i as f32) * 0.31).cos() * 1.4;
        }
        let (b_sc, k_sc) = reloaded.score_edge_scalar(&ef.v);
        let (b_hw, k_hw) = reloaded.score_edge(&ef);
        for i in 0..NUM_KINDS {
            assert!((b_sc[i] - b_hw[i]).abs() < 1e-4, "edge base mismatch at {i}");
            assert!((k_sc[i] - k_hw[i]).abs() < 1e-4, "edge kn mismatch at {i}");
        }

        let mut pf = PathFeat::default();
        for i in 0..NUM_PATH_FEATS {
            pf.v[i] = ((i as f32) * 0.23).sin() * 1.9;
        }
        let p_sc = reloaded.score_path_scalar(&pf.v);
        let p_hw = reloaded.score_path(&pf);
        assert!((p_sc - p_hw).abs() < 1e-4, "path score mismatch: {p_sc} vs {p_hw}");
    }
}
