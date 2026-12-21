//! Co-axial Zero-Shift Bilingual + Rollover/Bounce/Vowel-Drop Beam-Viterbi Lattice Decoder
//! with zero-clone borrowed Backpointer Arena (`O(N)` linear speed even on 200+ char inputs)
//! and AVX2-accelerated Self-Normalized GRU Micro-LM Rescoring.

use crate::lexicon::{LexItem, Lexicon, FLAG_TECH_CLI, TOK_BOS, TOK_NUM, TOK_UNK_EN};
use crate::microlm::{GruState, MicroLm};
use crate::syllable::{SyllableAutomaton, SyllableMatch};
use std::collections::{HashMap, HashSet};

const MAX_PHRASE_SYLS: usize = 5;
const MAX_DECODE_BYTES: usize = 220;

const CLI_HEADS: &[&str] = &[
    "git", "cargo", "rustc", "rustup", "docker", "kubectl", "ssh", "scp", "curl", "wget",
    "npm", "pnpm", "bun", "node", "python", "python3", "pytest", "pip", "uv", "cd", "ls",
    "rm", "cp", "mv", "mkdir", "chmod", "chown", "sudo", "grep", "rg", "find", "cat",
    "echo", "vim", "nvim", "tmux", "make", "cmake", "clang", "gcc", "gh", "pwsh", "bash",
    "zsh", "winget", "scoop", "choco", "regsvr32", "icacls", "komorebic",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegKind {
    Chinese,
    English,
    Code,
    Space,
    RawFallback,
}

#[derive(Clone, Debug)]
pub struct DecodedSegment {
    pub text: String,
    pub raw_span: (usize, usize),
    pub kind: SegKind,
    pub token_id: u16,
    pub had_rollover: bool,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub text: String,
    pub score: f32,
    pub is_raw_ascii: bool,
    pub had_rollover: bool,
    pub tokens: Vec<u16>,
    pub consumed_bytes: usize,
    pub primary_kind: SegKind,
    /// Segmented preedit display string derived directly from this candidate's lattice spans.
    pub preedit_segmented: String,
}

#[derive(Clone, Debug)]
pub struct DecodeConfig {
    pub auto_space_cjk_latin: bool,
    pub max_candidates: usize,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            auto_space_cjk_latin: true,
            max_candidates: 6,
        }
    }
}

/// Compact zero-allocation arena node - borrows `&'a str` from `raw_input` or `Lexicon`.
struct LatticeNode<'a> {
    prev: i32,
    score: f32,
    last_tok: u16,
    last_kind: SegKind,
    had_rollover: bool,
    raw_start: usize,
    raw_end: usize,
    kind: SegKind,
    token_id: u16,
    text: &'a str,
}

#[derive(Clone, Copy, Debug)]
struct Edge<'a> {
    end_pos: usize,
    text: &'a str,
    kind: SegKind,
    token_id: u16,
    base_score: f32,
    had_rollover: bool,
}

/// Reusable scratch buffers so `expand_chinese_phrases` allocates zero `Vec`s per decode step.
struct ExpandScratch<'a> {
    matches: [Vec<SyllableMatch>; MAX_PHRASE_SYLS],
    lex_tmp: Vec<LexItem<'a>>,
    canon_buf: String,
}

impl<'a> ExpandScratch<'a> {
    fn new() -> Self {
        Self {
            matches: std::array::from_fn(|_| Vec::with_capacity(12)),
            lex_tmp: Vec::with_capacity(8),
            canon_buf: String::with_capacity(32),
        }
    }
}

pub struct Decoder {
    syllables: SyllableAutomaton,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            syllables: SyllableAutomaton::new(),
        }
    }

    pub fn syllable_automaton(&self) -> &SyllableAutomaton {
        &self.syllables
    }

    /// Segment a continuous pinyin preedit into readable spaced chunks for the popup header
    /// (e.g. `damoyixiaui` -> `da mo yi xia ui`), leaving English/CLI/code verbatim.
    pub fn segment_preedit(&self, raw: &str, lexicon: &Lexicon) -> String {
        if raw.len() < 4
            || raw.contains(' ')
            || !raw.bytes().all(|b| b.is_ascii_lowercase())
            || lexicon.lookup_english(raw).is_some()
        {
            return raw.to_string();
        }
        // Check if it looks like an English prefix (e.g. `docume` -> keep unsplit `docume`)
        let mut en_pref = Vec::new();
        lexicon.lookup_english_prefix(raw, 1, &mut en_pref);
        let bytes = raw.as_bytes();
        let n = bytes.len();
        let mut pos = 0usize;
        let mut parts: Vec<&str> = Vec::with_capacity(8);
        let mut matches = Vec::with_capacity(8);
        let mut all_valid = true;

        while pos < n {
            // Check if an embedded known English/CLI token (len >= 3, non-canonical) starts at `pos`
            let mut matched_en: Option<usize> = None;
            let max_e = (pos + 14).min(n);
            for end in ((pos + 3)..=max_e).rev() {
                let sub = &raw[pos..end];
                if !self.syllables.is_canonical(sub) {
                    if let Some(it) = lexicon.lookup_english(sub) {
                        if (it.flags & FLAG_TECH_CLI) != 0 {
                            matched_en = Some(end);
                            break;
                        }
                    }
                }
            }
            if let Some(end) = matched_en {
                parts.push(&raw[pos..end]);
                pos = end;
                continue;
            }

            self.syllables.matches_at(raw, pos, &mut matches);
            let best = matches
                .iter()
                .filter(|m| !m.is_abbrev)
                .max_by(|a, b| {
                    let sa = (a.end_pos - pos) as f32 + a.penalty * 0.5;
                    let sb = (b.end_pos - pos) as f32 + b.penalty * 0.5;
                    sa.total_cmp(&sb)
                })
                .copied();
            if let Some(m) = best {
                parts.push(&raw[pos..m.end_pos]);
                pos = m.end_pos;
            } else if lexicon.lookup_english(&raw[pos..]).is_some() {
                parts.push(&raw[pos..]);
                pos = n;
            } else {
                all_valid = false;
                break;
            }
        }

        if all_valid && parts.len() >= 2 {
            parts.join(" ")
        } else if !en_pref.is_empty() {
            raw.to_string()
        } else {
            raw.to_string()
        }
    }

    pub fn decode<'a>(
        &self,
        raw_input: &'a str,
        lexicon: &'a Lexicon,
        microlm: Option<&MicroLm>,
        context_tokens: &[u16],
        user_boosts: &HashMap<String, f32>,
        cfg: &DecodeConfig,
    ) -> Vec<Candidate> {
        if raw_input.is_empty() {
            return Vec::new();
        }

        let input: &'a str = if raw_input.len() > MAX_DECODE_BYTES {
            let mut cut = MAX_DECODE_BYTES;
            while cut > 0 && !raw_input.is_char_boundary(cut) {
                cut -= 1;
            }
            &raw_input[..cut]
        } else {
            raw_input
        };

        let lower = input.to_ascii_lowercase();
        let bytes = input.as_bytes();
        let n = bytes.len();

        let looks_like_cli_or_code = self.detect_cli_or_code(input, &lower, lexicon);

        // Adaptive beam width keeps normal inputs diverse (width 12) and 200-char streams < 2ms (width 4)
        let beam_width: usize = if n > 80 { 4 } else { 12 };

        let mut arena: Vec<LatticeNode<'a>> = Vec::with_capacity(n * 20 + 16);
        let start_tok = context_tokens.last().copied().unwrap_or(TOK_BOS);
        arena.push(LatticeNode {
            prev: -1,
            score: 0.0,
            last_tok: start_tok,
            last_kind: if start_tok == TOK_BOS {
                SegKind::Space
            } else {
                SegKind::Chinese
            },
            had_rollover: false,
            raw_start: 0,
            raw_end: 0,
            kind: SegKind::Space,
            token_id: TOK_BOS,
            text: "",
        });

        let mut beams: Vec<Vec<i32>> = vec![Vec::new(); n + 1];
        beams[0].push(0);

        let mut edges_buf: Vec<Edge<'a>> = Vec::with_capacity(64);
        let mut active_hyps: Vec<i32> = Vec::with_capacity(beam_width);
        let mut scratch = ExpandScratch::new();
        let mut beam_dedup: HashSet<String> = HashSet::with_capacity(beam_width * 2);

        for pos in 0..n {
            if beams[pos].is_empty() {
                continue;
            }
            if beams[pos].len() > 1 {
                beams[pos].sort_by(|&a, &b| {
                    arena[b as usize]
                        .score
                        .total_cmp(&arena[a as usize].score)
                });
                if n <= 80 {
                    // Deduplicate partial strings in `beams[pos]` so redundant segmentations
                    // (`打磨一下` vs `打磨+一下` vs `打+磨+一下`) never crowd out genuine homophones (`大漠一下`).
                    beam_dedup.clear();
                    let mut kept = Vec::with_capacity(beam_width);
                    for &id in &beams[pos] {
                        let key = partial_text(&arena, id);
                        if beam_dedup.insert(key) {
                            kept.push(id);
                            if kept.len() >= beam_width {
                                break;
                            }
                        }
                    }
                    beams[pos] = kept;
                } else if beams[pos].len() > beam_width {
                    beams[pos].truncate(beam_width);
                }
            }
            active_hyps.clear();
            active_hyps.extend_from_slice(&beams[pos]);

            edges_buf.clear();
            self.collect_edges_at(input, &lower, pos, lexicon, &mut scratch, &mut edges_buf);

            let push_limit: usize = if n > 80 { 1 } else { 4 };

            for &edge in &edges_buf {
                let u_boost = if user_boosts.is_empty() {
                    0.0
                } else {
                    user_boosts.get(edge.text).copied().unwrap_or(0.0)
                };

                // Keep up to `push_limit` (4) top distinct predecessors so homophones
                // like `打磨一下 UI` and `大漠一下 UI` both survive shared suffixes.
                let mut top_preds: [(i32, f32, u16, SegKind, bool); 4] =
                    [(-1, f32::NEG_INFINITY, 0, SegKind::Space, false); 4];
                let mut top_len = 0usize;

                for &hyp_id in &active_hyps {
                    let hyp = &arena[hyp_id as usize];
                    let bi_bonus = if edge.kind == SegKind::Space {
                        0.0
                    } else {
                        1.05 * lexicon.bigram_bonus(hyp.last_tok, edge.token_id)
                    };

                    let cont = match (hyp.last_kind, edge.kind) {
                        (SegKind::Chinese, SegKind::Chinese) => 0.35,
                        (SegKind::English, SegKind::English)
                        | (SegKind::English, SegKind::Code)
                        | (SegKind::Code, SegKind::English)
                        | (SegKind::Code, SegKind::Code) => 1.35,
                        (SegKind::Chinese, SegKind::English) => -0.15,
                        (SegKind::English, SegKind::Chinese) => -0.45,
                        (SegKind::RawFallback, SegKind::Chinese)
                        | (SegKind::Chinese, SegKind::RawFallback) => -6.5,
                        _ => 0.0,
                    };

                    let next_tok = if edge.kind == SegKind::Space {
                        hyp.last_tok
                    } else {
                        edge.token_id
                    };
                    let next_kind = if edge.kind == SegKind::Space {
                        hyp.last_kind
                    } else {
                        edge.kind
                    };

                    let new_score = hyp.score + edge.base_score + bi_bonus + cont + u_boost;
                    let cand = (
                        hyp_id,
                        new_score,
                        next_tok,
                        next_kind,
                        hyp.had_rollover || edge.had_rollover,
                    );

                    // Insertion sort into tiny 4-element top_preds stack buffer
                    if top_len < push_limit || new_score > top_preds[top_len - 1].1 {
                        let mut ins = top_len.min(push_limit - 1);
                        if top_len < push_limit {
                            top_len += 1;
                        }
                        while ins > 0 && new_score > top_preds[ins - 1].1 {
                            top_preds[ins] = top_preds[ins - 1];
                            ins -= 1;
                        }
                        top_preds[ins] = cand;
                    }
                }

                for &(prev_id, new_score, next_tok, next_kind, had_roll) in &top_preds[..top_len] {
                    let target_beam = &mut beams[edge.end_pos];
                    if target_beam.len() >= beam_width * 2 {
                        target_beam.sort_by(|&a, &b| {
                            arena[b as usize]
                                .score
                                .total_cmp(&arena[a as usize].score)
                        });
                        target_beam.truncate(beam_width);
                    }
                    let new_id = arena.len() as i32;
                    arena.push(LatticeNode {
                        prev: prev_id,
                        score: new_score,
                        last_tok: next_tok,
                        last_kind: next_kind,
                        had_rollover: had_roll,
                        raw_start: pos,
                        raw_end: edge.end_pos,
                        kind: edge.kind,
                        token_id: edge.token_id,
                        text: edge.text,
                    });
                    target_beam.push(new_id);
                }
            }
        }

        let mut final_ids = std::mem::take(&mut beams[n]);
        final_ids.sort_by(|&a, &b| {
            arena[b as usize]
                .score
                .total_cmp(&arena[a as usize].score)
        });
        final_ids.truncate(beam_width);

        let mut candidates: Vec<Candidate> = Vec::with_capacity(cfg.max_candidates + 6);
        let mut seen: HashSet<String> = HashSet::new();
        let mut seen_norm: HashSet<String> = HashSet::new();

        if looks_like_cli_or_code {
            let raw_text = raw_input.to_string();
            let raw_toks = self.tokenize_ascii_words(&lower, lexicon);
            seen.insert(raw_text.clone());
            seen_norm.insert(normalize_dedup_key(&raw_text));
            candidates.push(Candidate {
                text: raw_text.clone(),
                score: 1000.0,
                is_raw_ascii: true,
                had_rollover: false,
                tokens: raw_toks,
                consumed_bytes: raw_input.len(),
                primary_kind: SegKind::Code,
                preedit_segmented: raw_text,
            });
        }

        // Reconstruct and deduplicate lattice paths BEFORE running Layer-2 Micro-LM rescoring.
        // Filter out mixed RawFallback+Chinese chimeras (e.g. `d凑么`, `d哦粗么`) so partial
        // English words like `docume` never show gibberish Chinese fragments.
        let mut unique_hyps: Vec<Candidate> = Vec::with_capacity(final_ids.len());
        let mut dedup_texts: HashSet<String> = HashSet::with_capacity(final_ids.len());
        for fid in final_ids {
            let fnode = &arena[fid as usize];
            let segs = backtrack_segments(&arena, fid);
            let has_raw_fb = segs.iter().any(|s| s.kind == SegKind::RawFallback);
            let has_cn = segs.iter().any(|s| s.kind == SegKind::Chinese);
            if has_raw_fb && has_cn {
                continue;
            }

            let formatted = format_segments(&segs, cfg.auto_space_cjk_latin);
            if formatted.is_empty() || !dedup_texts.insert(formatted.clone()) {
                continue;
            }
            let toks: Vec<u16> = segs
                .iter()
                .filter(|s| s.kind != SegKind::Space)
                .map(|s| s.token_id)
                .collect();

            let primary_kind = segs
                .iter()
                .find(|s| s.kind != SegKind::Space)
                .map(|s| s.kind)
                .unwrap_or(SegKind::RawFallback);

            let is_raw = formatted.eq_ignore_ascii_case(input)
                || formatted == input
                || primary_kind == SegKind::Code;

            let seg_preedit = format_preedit_from_spans(input, &segs);

            unique_hyps.push(Candidate {
                text: formatted,
                score: fnode.score,
                is_raw_ascii: is_raw,
                had_rollover: fnode.had_rollover,
                tokens: toks,
                consumed_bytes: input.len(),
                primary_kind,
                preedit_segmented: seg_preedit,
            });
        }

        // Layer 2: Prefix-shared AVX2 Self-Normalized GRU Micro-LM rescoring on all unique lattice paths
        let use_lm = microlm.is_some() && !looks_like_cli_or_code && n <= 80;
        if use_lm {
            if let Some(lm) = microlm {
                let mut st0: GruState = lm.initial_state();
                let start = context_tokens.len().saturating_sub(6);
                for &t in &context_tokens[start..] {
                    st0 = lm.step(&st0, t);
                }

                let mut rescore_indices: Vec<usize> = Vec::with_capacity(unique_hyps.len());
                let mut seq_batch: Vec<Vec<u16>> = Vec::with_capacity(unique_hyps.len());
                for (i, c) in unique_hyps.iter().enumerate() {
                    if !c.tokens.is_empty() && c.tokens.len() <= 20 {
                        rescore_indices.push(i);
                        seq_batch.push(c.tokens.clone());
                    }
                }
                if !seq_batch.is_empty() {
                    let mut lm_scores = Vec::with_capacity(seq_batch.len());
                    lm.score_sequences_batch(&st0, &seq_batch, &mut lm_scores);
                    for (batch_idx, &hyp_idx) in rescore_indices.iter().enumerate() {
                        unique_hyps[hyp_idx].score += 0.28 * lm_scores[batch_idx];
                    }
                }
            }
        }

        unique_hyps.sort_by(|a, b| b.score.total_cmp(&a.score));

        let is_single_alpha = !input.contains(' ')
            && input.len() <= 20
            && input.bytes().all(|b| b.is_ascii_alphabetic());

        let has_clean_cn_hyp = unique_hyps
            .iter()
            .any(|c| !c.is_raw_ascii && c.primary_kind == SegKind::Chinese);

        // If typing a non-canonical English prefix like `docume` with no clean Chinese decode,
        // lead with verbatim `docume` + ranked English prefix completions (`document`, `documents`, ...).
        if is_single_alpha && !has_clean_cn_hyp && lower.len() >= 3 && !self.syllables.is_canonical(&lower) {
            if seen.insert(raw_input.to_string()) {
                seen_norm.insert(normalize_dedup_key(raw_input));
                let raw_toks = self.tokenize_ascii_words(&lower, lexicon);
                candidates.push(Candidate {
                    text: raw_input.to_string(),
                    score: 50.0,
                    is_raw_ascii: true,
                    had_rollover: false,
                    tokens: raw_toks,
                    consumed_bytes: raw_input.len(),
                    primary_kind: SegKind::English,
                    preedit_segmented: raw_input.to_string(),
                });
            }
            let mut en_pref = Vec::new();
            lexicon.lookup_english_prefix(&lower, 5, &mut en_pref);
            for (rank, it) in en_pref.into_iter().enumerate() {
                if candidates.len() >= cfg.max_candidates {
                    break;
                }
                if seen.insert(it.word.to_string()) {
                    seen_norm.insert(normalize_dedup_key(it.word));
                    candidates.push(Candidate {
                        text: it.word.to_string(),
                        score: 40.0 - (rank as f32),
                        is_raw_ascii: true,
                        had_rollover: false,
                        tokens: vec![it.token_id],
                        consumed_bytes: input.len(),
                        primary_kind: SegKind::English,
                        preedit_segmented: raw_input.to_string(),
                    });
                }
            }
        }

        let all_lower_alpha = raw_input.bytes().all(|b| b.is_ascii_lowercase());
        for (idx, c) in unique_hyps.into_iter().enumerate() {
            if idx > 0
                && has_clean_cn_hyp
                && all_lower_alpha
                && c.is_raw_ascii
                && c.tokens.as_slice() == [TOK_UNK_EN]
            {
                continue;
            }
            let norm = normalize_dedup_key(&c.text);
            if !seen_norm.insert(norm) {
                continue;
            }
            if seen.insert(c.text.clone()) {
                candidates.push(c);
            }
        }

        // Rich single-word / full-key alternatives (e.g. `laing` -> `良`, `两`, `亮`, `量`)
        if is_single_alpha && input.len() <= 16 {
            let mut direct_items: Vec<(LexItem<'_>, f32, bool)> = Vec::new();
            let mut tmp = Vec::new();
            lexicon.lookup_exact(&lower, 8, &mut tmp);
            for it in tmp.drain(..) {
                direct_items.push((it, 0.0, false));
            }
            for &(canon, pen) in self.syllables.rollover_fixes(&lower) {
                lexicon.lookup_exact(canon, 6, &mut tmp);
                for it in tmp.drain(..) {
                    if it.is_chinese() {
                        direct_items.push((it, pen, true));
                    }
                }
            }
            direct_items.sort_by(|a, b| {
                let sa = a.0.log_prob + a.1 + user_boosts.get(a.0.word).copied().unwrap_or(0.0);
                let sb = b.0.log_prob + b.1 + user_boosts.get(b.0.word).copied().unwrap_or(0.0);
                sb.total_cmp(&sa)
            });
            for (it, pen, rolled) in direct_items {
                if candidates.len() >= cfg.max_candidates + 2 {
                    break;
                }
                if seen.insert(it.word.to_string()) {
                    seen_norm.insert(normalize_dedup_key(it.word));
                    candidates.push(Candidate {
                        text: it.word.to_string(),
                        score: it.log_prob + pen,
                        is_raw_ascii: it.is_english(),
                        had_rollover: rolled,
                        tokens: vec![it.token_id],
                        consumed_bytes: input.len(),
                        primary_kind: if it.is_chinese() {
                            SegKind::Chinese
                        } else {
                            SegKind::English
                        },
                        preedit_segmented: raw_input.to_string(),
                    });
                }
            }

            // Also offer top English prefix completions even when a Chinese decode existed
            if lower.len() >= 4 && !self.syllables.is_canonical(&lower) {
                let mut en_pref = Vec::new();
                lexicon.lookup_english_prefix(&lower, 4, &mut en_pref);
                if !en_pref.is_empty() && candidates.len() >= cfg.max_candidates {
                    // Preserve at least 2 trailing slots for English prefix completions (`modu` -> `modular`)
                    let keep = cfg.max_candidates.saturating_sub(2).max(1);
                    candidates.truncate(keep);
                }
                for it in en_pref {
                    if candidates.len() >= cfg.max_candidates {
                        break;
                    }
                    if seen.insert(it.word.to_string()) {
                        seen_norm.insert(normalize_dedup_key(it.word));
                        candidates.push(Candidate {
                            text: it.word.to_string(),
                            score: it.log_prob - 1.5,
                            is_raw_ascii: true,
                            had_rollover: false,
                            tokens: vec![it.token_id],
                            consumed_bytes: input.len(),
                            primary_kind: SegKind::English,
                            preedit_segmented: raw_input.to_string(),
                        });
                    }
                }
            }
        }

        // Only append raw ASCII fallback when no clean Chinese/mixed candidates exist or input has
        // code/uppercase/digit markers (Enter always commits verbatim ASCII cleanly without bloating pills).
        let need_raw_pill = candidates.is_empty()
            || !has_clean_cn_hyp
            || raw_input.bytes().any(|b| !b.is_ascii_lowercase());
        if need_raw_pill && seen.insert(raw_input.to_string()) {
            let raw_toks = self.tokenize_ascii_words(&lower, lexicon);
            candidates.push(Candidate {
                text: raw_input.to_string(),
                score: -100.0,
                is_raw_ascii: true,
                had_rollover: false,
                tokens: raw_toks,
                consumed_bytes: raw_input.len(),
                primary_kind: SegKind::English,
                preedit_segmented: raw_input.to_string(),
            });
        }

        candidates.truncate(cfg.max_candidates.max(1));
        candidates
    }

    fn detect_cli_or_code(&self, raw: &str, lower: &str, lexicon: &Lexicon) -> bool {
        let bytes = raw.as_bytes();
        if bytes.is_empty() {
            return false;
        }
        if !bytes[0].is_ascii_lowercase() {
            return true;
        }
        if raw.contains("--")
            || raw.contains('_')
            || raw.contains('/')
            || raw.contains('\\')
            || raw.contains('@')
            || raw.contains(':')
            || raw.contains('=')
            || raw.contains("::")
            || raw.contains("()")
        {
            return true;
        }
        if let Some(dot_idx) = raw.find('.') {
            if dot_idx > 0 && dot_idx + 1 < raw.len() {
                return true;
            }
        }
        if !raw.contains(' ')
            && raw.bytes().any(|b| b.is_ascii_uppercase())
            && !self.looks_like_mixed_cn_with_cap_tech(raw, lower, lexicon)
        {
            return true;
        }
        if raw.bytes().any(|b| b.is_ascii_digit())
            && (raw.len() <= 10 || raw.contains(' ') || raw.contains('.'))
        {
            return true;
        }

        if let Some((first, rest)) = lower.split_once(' ') {
            if CLI_HEADS.contains(&first) && !rest.is_empty() {
                let all_en_or_flag = rest.split_whitespace().all(|w| {
                    w.starts_with('-')
                        || w.bytes().any(|b| !b.is_ascii_alphabetic())
                        || lexicon.lookup_english(w).is_some()
                        || w.len() <= 2
                });
                if all_en_or_flag {
                    return true;
                }
            }
            let mut count = 0usize;
            let all_en = lower.split_whitespace().all(|w| {
                count += 1;
                lexicon.lookup_english(w).is_some()
                    && (!self.syllables.is_canonical(w) || w.len() >= 4 || CLI_HEADS.contains(&w))
            });
            if count >= 2 && all_en {
                return true;
            }
        }

        false
    }

    fn looks_like_mixed_cn_with_cap_tech(&self, raw: &str, lower: &str, lexicon: &Lexicon) -> bool {
        let bytes = raw.as_bytes();
        let Some(first_up) = bytes.iter().position(|b| b.is_ascii_uppercase()) else {
            return false;
        };
        if first_up < 2 {
            return false;
        }
        let prefix = &lower[..first_up];
        let mut tmp = Vec::with_capacity(2);
        lexicon.lookup_exact(prefix, 1, &mut tmp);
        let prefix_is_cn = tmp.iter().any(|it| it.is_chinese());
        if !prefix_is_cn {
            return false;
        }
        for end in (first_up + 2)..=lower.len() {
            let (en_opt, has_longer) =
                lexicon.lookup_english_and_has_longer_prefix(&lower[first_up..end]);
            if let Some(en) = en_opt {
                if en.is_english() && end < lower.len() {
                    return true;
                }
            }
            if !has_longer {
                break;
            }
        }
        false
    }

    fn tokenize_ascii_words(&self, lower: &str, lexicon: &Lexicon) -> Vec<u16> {
        let mut toks = Vec::new();
        for part in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
            if part.is_empty() {
                continue;
            }
            if part.bytes().all(|b| b.is_ascii_digit()) {
                toks.push(TOK_NUM);
            } else if let Some(it) = lexicon.lookup_english(part) {
                toks.push(it.token_id);
            } else {
                toks.push(TOK_UNK_EN);
            }
        }
        toks
    }

    fn collect_edges_at<'a>(
        &self,
        raw: &'a str,
        lower: &str,
        pos: usize,
        lexicon: &'a Lexicon,
        scratch: &mut ExpandScratch<'a>,
        out: &mut Vec<Edge<'a>>,
    ) {
        let bytes = raw.as_bytes();
        let n = bytes.len();

        // 1. Space separator edge
        if bytes[pos] == b' ' {
            let mut end = pos + 1;
            while end < n && bytes[end] == b' ' {
                end += 1;
            }
            out.push(Edge {
                end_pos: end,
                text: " ",
                kind: SegKind::Space,
                token_id: TOK_BOS,
                base_score: -0.05,
                had_rollover: false,
            });
            return;
        }

        // 2. Apostrophe manual pinyin separator (`xi'an`)
        if bytes[pos] == b'\'' {
            out.push(Edge {
                end_pos: pos + 1,
                text: "",
                kind: SegKind::Space,
                token_id: TOK_BOS,
                base_score: 0.0,
                had_rollover: false,
            });
            return;
        }

        // 3. Atomic numeric/symbol token
        if !bytes[pos].is_ascii_alphabetic() {
            let mut end = pos + 1;
            while end < n && bytes[end] != b' ' && !bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            let slice = &raw[pos..end];
            let tok = if slice.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                TOK_NUM
            } else {
                TOK_UNK_EN
            };
            out.push(Edge {
                end_pos: end,
                text: slice,
                kind: SegKind::Code,
                token_id: tok,
                base_score: -1.5,
                had_rollover: false,
            });
            return;
        }

        // 4. Multi-syllable & single-syllable Chinese edges (exact + rollover + double-tap + multi-syl abbrev)
        scratch.canon_buf.clear();
        self.expand_chinese_phrases(lower, pos, 0, 0, 0, 0.0, lexicon, scratch, out);

        // 5. English & Tech/CLI token edges starting at `pos` (pruned immediately on `!has_longer`)
        let mut word_end = pos;
        while word_end < n && bytes[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }

        let mut alnum_end = pos;
        while alnum_end < n && bytes[alnum_end].is_ascii_alphanumeric() {
            alnum_end += 1;
        }

        let max_en_end = (pos + 16).min(alnum_end);
        for end in (pos + 2)..=max_en_end {
            let sub = &lower[pos..end];
            let (en_opt, has_longer) = lexicon.lookup_english_and_has_longer_prefix(sub);

            if let Some(it) = en_opt {
                let is_whole_delimited = (pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric())
                    && (end == n || !bytes[end].is_ascii_alphanumeric());
                let len = end - pos;
                let is_cli = (it.flags & FLAG_TECH_CLI) != 0;
                let is_canon = self.syllables.is_canonical(sub);
                let skip = if !is_whole_delimited {
                    if len <= 2 {
                        // Allow non-canonical tech acronyms (`ui`, `pr`, `ci`, `id`, `os`, `ip`) and `ai`
                        !(is_cli && (!is_canon || sub == "ai"))
                    } else if len == 3 {
                        // Allow ALL non-canonical 3-letter English/tech words (`pdf`, `app`, `ppt`, `ios`, `mac`, `bug`, `api`)
                        is_canon && !is_cli
                    } else {
                        is_canon && !is_cli
                    }
                } else {
                    false
                };

                if !skip {
                    let raw_sub = &raw[pos..end];
                    let surface: &'a str = if raw_sub.bytes().any(|b| b.is_ascii_uppercase()) {
                        raw_sub
                    } else if is_whole_delimited && it.word == "HEAD" {
                        raw_sub
                    } else {
                        it.word
                    };

                    let mut score = it.log_prob;
                    if is_whole_delimited && !is_canon {
                        score += 1.6;
                    }
                    if !is_whole_delimited && !is_canon {
                        if len >= 3 {
                            score += if is_cli { 1.75 } else { 1.35 };
                        } else if is_cli && len == 2 {
                            score += 2.25;
                        }
                    }

                    out.push(Edge {
                        end_pos: end,
                        text: surface,
                        kind: SegKind::English,
                        token_id: it.token_id,
                        base_score: score,
                        had_rollover: false,
                    });
                }
            }

            if !has_longer {
                break;
            }
        }

        // 6. Unknown ASCII identifier fallback: penalty scales linearly with length (`-2.6 * len`)
        if word_end > pos {
            let is_whole = (pos == 0 || !bytes[pos - 1].is_ascii_alphabetic())
                && (word_end == n || !bytes[word_end].is_ascii_alphabetic());
            if is_whole {
                let raw_w = &raw[pos..word_end];
                let len = raw_w.len() as f32;
                let penalty = if raw_w.bytes().any(|b| b.is_ascii_uppercase()) {
                    -2.5 - 0.8 * len
                } else {
                    -3.5 - 2.6 * len
                };
                out.push(Edge {
                    end_pos: word_end,
                    text: raw_w,
                    kind: SegKind::English,
                    token_id: TOK_UNK_EN,
                    base_score: penalty,
                    had_rollover: false,
                });
            }
        }

        // 7. Guaranteed single-char fallback so DAG never stalls on gibberish
        let char_len = raw[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push(Edge {
            end_pos: pos + char_len,
            text: &raw[pos..pos + char_len],
            kind: SegKind::RawFallback,
            token_id: TOK_UNK_EN,
            base_score: -14.5,
            had_rollover: false,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_chinese_phrases<'a>(
        &self,
        lower: &str,
        pos: usize,
        depth: usize,
        rollovers_used: usize,
        abbrevs_used: usize,
        accum_penalty: f32,
        lexicon: &'a Lexicon,
        scratch: &mut ExpandScratch<'a>,
        out: &mut Vec<Edge<'a>>,
    ) {
        if depth >= MAX_PHRASE_SYLS || pos >= lower.len() {
            return;
        }

        self.syllables
            .matches_at(lower, pos, &mut scratch.matches[depth]);
        let match_count = scratch.matches[depth].len();
        if match_count == 0 {
            return;
        }

        scratch.matches[depth].sort_by(|a, b| {
            let sa = (a.end_pos - pos) as f32 * 0.45 + a.penalty;
            let sb = (b.end_pos - pos) as f32 * 0.45 + b.penalty;
            sb.total_cmp(&sa)
        });
        let branch_cap = if depth == 0 { 6 } else { 4 }.min(match_count);
        let prev_len = scratch.canon_buf.len();

        for idx in 0..branch_cap {
            let m = scratch.matches[depth][idx];
            let next_roll = rollovers_used + usize::from(m.is_transposed);
            let next_abbrev = abbrevs_used + usize::from(m.is_abbrev);
            if next_roll > 2
                || next_abbrev > 1
                || (depth == 0 && m.is_transposed && !m.is_abbrev && m.end_pos - pos < 3)
            {
                continue;
            }
            let next_pen = accum_penalty + m.penalty;
            scratch.canon_buf.truncate(prev_len);
            scratch.canon_buf.push_str(m.canonical);

            let new_depth = depth + 1;
            scratch.lex_tmp.clear();
            let max_items = if new_depth == 1 { 6 } else { 5 };
            let has_longer = lexicon.lookup_exact_and_has_longer_prefix(
                &scratch.canon_buf,
                max_items,
                &mut scratch.lex_tmp,
            );

            // Single-consonant dropped-vowel expansions are strictly restricted to
            // genuine multi-syllable dictionary words (new_depth >= 2).
            if !(new_depth == 1 && next_abbrev > 0) {
                for &it in &scratch.lex_tmp {
                    if !it.is_chinese() {
                        continue;
                    }
                    let rollover_phrase_adj = if next_roll > 0 && new_depth >= 2 {
                        0.55
                    } else {
                        0.0
                    };
                    out.push(Edge {
                        end_pos: m.end_pos,
                        text: it.word,
                        kind: SegKind::Chinese,
                        token_id: it.token_id,
                        base_score: it.log_prob + next_pen + rollover_phrase_adj,
                        had_rollover: next_roll > 0,
                    });
                }
            }

            if new_depth < MAX_PHRASE_SYLS && has_longer {
                self.expand_chinese_phrases(
                    lower,
                    m.end_pos,
                    new_depth,
                    next_roll,
                    next_abbrev,
                    next_pen,
                    lexicon,
                    scratch,
                    out,
                );
            }
        }
        scratch.canon_buf.truncate(prev_len);
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Build a readable spaced preedit string from the winning Viterbi candidate's raw byte spans
/// (e.g. `keneengdoubshihenzhongyao` -> `keneeng doubshi henzhongyao`, `wozaixierustheshader` -> `wozai xie rust he shader`).
fn format_preedit_from_spans(input: &str, segs: &[DecodedSegment]) -> String {
    let mut parts: Vec<&str> = Vec::with_capacity(segs.len());
    for s in segs {
        if s.kind == SegKind::Space {
            continue;
        }
        let (a, b) = s.raw_span;
        if a < b && b <= input.len() && input.is_char_boundary(a) && input.is_char_boundary(b) {
            parts.push(&input[a..b]);
        }
    }
    if parts.len() >= 2 {
        parts.join(" ")
    } else {
        input.to_string()
    }
}

/// Reconstruct the concatenated partial surface string of a lattice node for beam deduplication.
fn partial_text<'a>(arena: &[LatticeNode<'a>], mut cur: i32) -> String {
    let mut parts: Vec<&'a str> = Vec::with_capacity(8);
    let mut total_len = 0usize;
    while cur > 0 {
        let node = &arena[cur as usize];
        if !node.text.is_empty() {
            parts.push(node.text);
            total_len += node.text.len();
        }
        cur = node.prev;
    }
    let mut out = String::with_capacity(total_len);
    for p in parts.into_iter().rev() {
        out.push_str(p);
    }
    out
}

/// Normalize candidate display string for case/space-only duplicate suppression
/// (e.g. suppress redundant `大漠一下ui` when `大漠一下 UI` already exists).
fn normalize_dedup_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch != ' ' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn backtrack_segments<'a>(arena: &[LatticeNode<'a>], mut cur: i32) -> Vec<DecodedSegment> {
    let mut segs = Vec::new();
    while cur > 0 {
        let node = &arena[cur as usize];
        segs.push(DecodedSegment {
            text: node.text.to_string(),
            raw_span: (node.raw_start, node.raw_end),
            kind: node.kind,
            token_id: node.token_id,
            had_rollover: node.had_rollover,
        });
        cur = node.prev;
    }
    segs.reverse();
    segs
}

fn format_segments(segs: &[DecodedSegment], auto_space: bool) -> String {
    let mut out = String::new();
    let mut prev_kind: Option<SegKind> = None;

    for seg in segs {
        if seg.kind == SegKind::Space {
            if seg.text == " " {
                if !out.is_empty() && !out.ends_with(' ') && prev_kind != Some(SegKind::Chinese) {
                    out.push(' ');
                }
            }
            continue;
        }
        if seg.text.is_empty() {
            continue;
        }
        if auto_space {
            match (prev_kind, seg.kind) {
                (Some(SegKind::Chinese), SegKind::English | SegKind::Code)
                | (Some(SegKind::English | SegKind::Code), SegKind::Chinese) => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                }
                (Some(SegKind::English), SegKind::English) => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                }
                _ => {}
            }
        }
        out.push_str(&seg.text);
        prev_kind = Some(seg.kind);
    }

    out
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn rollover_automaton_fixes_common_cross_hand_typos() {
        let auto = SyllableAutomaton::new();
        for (typo, expected) in [
            ("laing", "liang"),
            ("shaung", "shuang"),
            ("xaing", "xiang"),
            ("gaung", "guang"),
            ("zhagn", "zhang"),
            ("chegn", "cheng"),
            ("lign", "ling"),
            ("dogn", "dong"),
            ("sehn", "shen"),
            ("dain", "dian"),
            ("zeh", "zhe"),
        ] {
            let mut m = Vec::new();
            auto.matches_at(typo, 0, &mut m);
            assert!(
                m.iter().any(|x| x.canonical == expected && x.end_pos == typo.len()),
                "expected `{typo}` to fix to `{expected}`, got {:?}",
                m
            );
        }
    }

    #[test]
    fn double_tap_and_abbrev_match_real_fast_typing_slips() {
        let auto = SyllableAutomaton::new();
        let mut m = Vec::new();
        auto.matches_at("keneeng", 2, &mut m);
        assert!(
            m.iter().any(|x| x.canonical == "neng" && x.end_pos == 7),
            "expected `neeng` in `keneeng` to match `neng`, got {:?}",
            m
        );

        auto.matches_at("doubshi", 3, &mut m);
        assert!(
            m.iter().any(|x| x.canonical == "bu" && x.end_pos == 4 && x.is_abbrev),
            "expected `b` in `doubshi` to match abbrev `bu`, got {:?}",
            m
        );
    }
}
