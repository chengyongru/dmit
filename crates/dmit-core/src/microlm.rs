//! Pure-Rust INT8 Self-Normalized GRU Micro-LM (`DMITMLM1`).
//! Zero external runtime DLLs; runtime-dispatched AVX2+FMA SIMD kernel on x86_64
//! with portable scalar fallback.
//! Because the output head is trained with Self-Normalized Cross-Entropy (|log Z| ~ 0),
//! scoring any candidate token costs a single 192-element INT8 dot product (< 0.1 us).

use bytemuck::cast_slice;
use std::borrow::Cow;

const MAX_DIM: usize = 256;

struct QMatRef {
    rows: usize,
    cols: usize,
    scales_off: usize,
    data_off: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GruState {
    pub h: [f32; MAX_DIM],
    pub dim: usize,
}

pub struct MicroLm {
    backing: Cow<'static, [u8]>,
    vocab_size: usize,
    dim: usize,
    emb: QMatRef,
    gru_w_ih: QMatRef,
    gru_b_ih_off: usize,
    gru_w_hh: QMatRef,
    gru_b_hh_off: usize,
    out_w: QMatRef,
    out_b_off: usize,
    bos_state: GruState,
    use_avx2: bool,
}

impl MicroLm {
    pub fn from_bytes(bytes: Cow<'static, [u8]>) -> Result<Self, String> {
        if bytes.len() < 32 {
            return Err("microlm file too short".into());
        }
        if &bytes[0..8] != b"DMITMLM1" {
            return Err("invalid microlm magic (expected DMITMLM1)".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("unsupported microlm version {version}"));
        }
        let vocab_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if vocab_size == 0 || dim == 0 || dim > MAX_DIM {
            return Err(format!("invalid microlm shape V={vocab_size} D={dim}"));
        }

        let mut cursor = 32usize;
        let take_qmat = |cursor: &mut usize, rows: usize, cols: usize| -> Result<QMatRef, String> {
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
        };
        let take_f32_vec = |cursor: &mut usize, len: usize| -> Result<usize, String> {
            let off = *cursor;
            *cursor += len * 4;
            if *cursor > bytes.len() {
                return Err("truncated microlm bias vector".into());
            }
            Ok(off)
        };

        let emb = take_qmat(&mut cursor, vocab_size, dim)?;
        let gru_w_ih = take_qmat(&mut cursor, 3 * dim, dim)?;
        let gru_b_ih_off = take_f32_vec(&mut cursor, 3 * dim)?;
        let gru_w_hh = take_qmat(&mut cursor, 3 * dim, dim)?;
        let gru_b_hh_off = take_f32_vec(&mut cursor, 3 * dim)?;
        let out_w = take_qmat(&mut cursor, vocab_size, dim)?;
        let out_b_off = take_f32_vec(&mut cursor, vocab_size)?;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        let zero_state = GruState {
            h: [0.0f32; MAX_DIM],
            dim,
        };

        let mut lm = Self {
            backing: bytes,
            vocab_size,
            dim,
            emb,
            gru_w_ih,
            gru_b_ih_off,
            gru_w_hh,
            gru_b_hh_off,
            out_w,
            out_b_off,
            bos_state: zero_state,
            use_avx2,
        };
        // Precompute <BOS> (token 0) hidden state once at load time
        lm.bos_state = lm.step(&zero_state, 0);
        Ok(lm)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn initial_state(&self) -> GruState {
        self.bos_state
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
    fn dot_qrow(&self, qrow: &[i8], scale: f32, x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: `self.use_avx2` verified both AVX2 and FMA at runtime in `from_bytes`.
            return unsafe { dot_qrow_avx2(qrow, scale, x) };
        }
        dot_qrow_scalar(qrow, scale, x)
    }

    /// Score `ln P(target_token | state)` in O(D) via Self-Normalized output row.
    #[inline]
    pub fn score_token(&self, state: &GruState, target_tok: u16) -> f32 {
        let tid = (target_tok as usize).min(self.vocab_size - 1);
        let qrow = self.qmat_row_i8(&self.out_w, tid);
        let scale = self.f32_slice(self.out_w.scales_off, self.out_w.rows)[tid];
        let bias = self.f32_slice(self.out_b_off, self.vocab_size)[tid];
        (self.dot_qrow(qrow, scale, &state.h[..self.dim]) + bias).clamp(-18.0, 2.0)
    }

    /// Advance the 1-layer PyTorch-compatible GRU by one token (`[r, z, n]` gate order)
    /// using sequential row streaming and zero heap allocations.
    pub fn step(&self, prev: &GruState, token_id: u16) -> GruState {
        let d = self.dim;
        let d3 = 3 * d;
        let tid = (token_id as usize).min(self.vocab_size - 1);

        // Dequantize token embedding row into stack buffer
        let emb_q = self.qmat_row_i8(&self.emb, tid);
        let emb_s = self.f32_slice(self.emb.scales_off, self.emb.rows)[tid];
        let mut x = [0.0f32; MAX_DIM];
        for i in 0..d {
            x[i] = (emb_q[i] as f32) * emb_s;
        }
        let x_slice = &x[..d];
        let h_prev = &prev.h[..d];

        let b_ih = self.f32_slice(self.gru_b_ih_off, d3);
        let s_ih = self.f32_slice(self.gru_w_ih.scales_off, d3);
        let mut ih = [0.0f32; MAX_DIM * 3];
        for row in 0..d3 {
            ih[row] = self.dot_qrow(self.qmat_row_i8(&self.gru_w_ih, row), s_ih[row], x_slice)
                + b_ih[row];
        }

        let b_hh = self.f32_slice(self.gru_b_hh_off, d3);
        let s_hh = self.f32_slice(self.gru_w_hh.scales_off, d3);
        let mut hh = [0.0f32; MAX_DIM * 3];
        for row in 0..d3 {
            hh[row] = self.dot_qrow(self.qmat_row_i8(&self.gru_w_hh, row), s_hh[row], h_prev)
                + b_hh[row];
        }

        let mut h_new = [0.0f32; MAX_DIM];
        for i in 0..d {
            let r = sigmoid(ih[i] + hh[i]);
            let z = sigmoid(ih[d + i] + hh[d + i]);
            let n = (ih[2 * d + i] + r * hh[2 * d + i]).tanh();
            h_new[i] = (1.0 - z) * n + z * h_prev[i];
        }

        GruState { h: h_new, dim: d }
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

    /// Score a small batch of candidate sequences while reusing GRU hidden states across shared prefixes.
    pub fn score_sequences_batch(
        &self,
        base_state: &GruState,
        seqs: &[Vec<u16>],
        out_scores: &mut Vec<f32>,
    ) {
        out_scores.clear();
        out_scores.reserve(seqs.len());
        let mut memo: Vec<(&[u16], GruState, f32)> = Vec::with_capacity(24);

        for seq in seqs {
            if seq.is_empty() {
                out_scores.push(0.0);
                continue;
            }
            let mut start_idx = 0usize;
            let mut state = *base_state;
            let mut total = 0.0f32;

            for &(pref, st, cum) in &memo {
                if pref.len() <= seq.len() && pref.len() > start_idx && seq.starts_with(pref) {
                    start_idx = pref.len();
                    state = st;
                    total = cum;
                }
            }

            let last = seq.len() - 1;
            for idx in start_idx..seq.len() {
                let tok = seq[idx];
                total += self.score_token(&state, tok);
                if idx < last {
                    state = self.step(&state, tok);
                    if memo.len() < 32 {
                        memo.push((&seq[..=idx], state, total));
                    }
                }
            }
            out_scores.push(total);
        }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_qrow_avx2(qrow: &[i8], scale: f32, x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = qrow.len().min(x.len());
    let q_ptr = qrow.as_ptr();
    let x_ptr = x.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let q8_0 = _mm_loadl_epi64(q_ptr.add(i) as *const __m128i);
        let q32_0 = _mm256_cvtepi8_epi32(q8_0);
        let qf_0 = _mm256_cvtepi32_ps(q32_0);
        let xf_0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(qf_0, xf_0, acc0);

        let q8_1 = _mm_loadl_epi64(q_ptr.add(i + 8) as *const __m128i);
        let q32_1 = _mm256_cvtepi8_epi32(q8_1);
        let qf_1 = _mm256_cvtepi32_ps(q32_1);
        let xf_1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(qf_1, xf_1, acc1);

        i += 16;
    }

    let acc = _mm256_add_ps(acc0, acc1);
    let hi128 = _mm256_extractf128_ps::<1>(acc);
    let lo128 = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < n {
        sum += (*q_ptr.add(i) as f32) * (*x_ptr.add(i));
        i += 1;
    }
    sum * scale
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
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let simd = unsafe { dot_qrow_avx2(&q[..len], scale, &x[..len]) };
                assert!(
                    (simd - scalar).abs() < 1e-4,
                    "len={len}: simd={simd} vs scalar={scalar}"
                );
            }
        }
    }
}
