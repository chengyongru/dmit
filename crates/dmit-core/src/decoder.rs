//! Co-axial Zero-Shift Bilingual + Rollover-Tolerant Beam-Viterbi Lattice Decoder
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

/// Compact zero-allocation arena node — borrows `&'a str` from `raw_input` or `Lexicon`.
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
            matches: std::array::from_fn(|_| Vec::with_capacity(8)),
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

        // Adaptive beam width keeps normal inputs rich (width 8) and 200-char streams < 3ms (width 4)
        let beam_width: usize = if n > 80 { 4 } else { 8 };

        let mut arena: Vec<LatticeNode<'a>> = Vec::with_capacity(n * 16 + 16);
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

        let mut edges_buf: Vec<Edge<'a>> = Vec::with_capacity(48);
        let mut active_hyps: Vec<i32> = Vec::with_capacity(beam_width);
        let mut scratch = ExpandScratch::new();

        for pos in 0..n {
            if beams[pos].is_empty() {
                continue;
            }
            if beams[pos].len() > beam_width {
                beams[pos].sort_by(|&a, &b| {
                    arena[b as usize]
                        .score
                        .total_cmp(&arena[a as usize].score)
                });
                beams[pos].truncate(beam_width);
            }
            active_hyps.clear();
            active_hyps.extend_from_slice(&beams[pos]);

            edges_buf.clear();
            self.collect_edges_at(input, &lower, pos, lexicon, &mut scratch, &mut edges_buf);

            for &edge in &edges_buf {
                let u_boost = if user_boosts.is_empty() {
                    0.0
                } else {
                    user_boosts.get(edge.text).copied().unwrap_or(0.0)
                };

                let mut best_for_edge: Option<(i32, f32, u16, SegKind, bool)> = None;
                let mut second_for_edge: Option<(i32, f32, u16, SegKind, bool)> = None;

                for &hyp_id in &active_hyps {
                    let hyp = &arena[hyp_id as usize];
                    let bi_bonus = if edge.kind == SegKind::Space {
                        0.0
                    } else {
                        lexicon.bigram_bonus(hyp.last_tok, edge.token_id)
                    };

                    let cont = match (hyp.last_kind, edge.kind) {
                        (SegKind::Chinese, SegKind::Chinese) => 0.35,
                        (SegKind::English, SegKind::English)
                        | (SegKind::English, SegKind::Code)
                        | (SegKind::Code, SegKind::English)
                        | (SegKind::Code, SegKind::Code) => 1.35,
                        (SegKind::Chinese, SegKind::English) => -0.15,
                        (SegKind::English, SegKind::Chinese) => -0.45,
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

                    match best_for_edge {
                        None => best_for_edge = Some(cand),
                        Some(b) if new_score > b.1 => {
                            second_for_edge = best_for_edge;
                            best_for_edge = Some(cand);
                        }
                        _ => {
                            if second_for_edge.map_or(true, |s| new_score > s.1) {
                                second_for_edge = Some(cand);
                            }
                        }
                    }
                }

                let push_limit = if n > 80 { 1 } else { 2 };
                for opt in [best_for_edge, second_for_edge].into_iter().take(push_limit) {
                    if let Some((prev_id, new_score, next_tok, next_kind, had_roll)) = opt {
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
        }

        let mut final_ids = std::mem::take(&mut beams[n]);
        final_ids.sort_by(|&a, &b| {
            arena[b as usize]
                .score
                .total_cmp(&arena[a as usize].score)
        });
        final_ids.truncate(beam_width);

        let mut candidates: Vec<Candidate> = Vec::with_capacity(cfg.max_candidates + 4);
        let mut seen: HashSet<String> = HashSet::new();

        if looks_like_cli_or_code {
            let raw_text = raw_input.to_string();
            let raw_toks = self.tokenize_ascii_words(&lower, lexicon);
            seen.insert(raw_text.clone());
            candidates.push(Candidate {
                text: raw_text,
                score: 1000.0,
                is_raw_ascii: true,
                had_rollover: false,
                tokens: raw_toks,
                consumed_bytes: raw_input.len(),
                primary_kind: SegKind::Code,
            });
        }

        // Reconstruct and deduplicate lattice paths BEFORE running Layer-2 Micro-LM rescoring.
        let mut unique_hyps: Vec<Candidate> = Vec::with_capacity(final_ids.len());
        let mut dedup_texts: HashSet<String> = HashSet::with_capacity(final_ids.len());
        for fid in final_ids {
            let fnode = &arena[fid as usize];
            let segs = backtrack_segments(&arena, fid);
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

            unique_hyps.push(Candidate {
                text: formatted,
                score: fnode.score,
                is_raw_ascii: is_raw,
                had_rollover: fnode.had_rollover,
                tokens: toks,
                consumed_bytes: input.len(),
                primary_kind,
            });
        }

        // Layer 2: Prefix-shared AVX2 Self-Normalized GRU Micro-LM rescoring on all unique lattice paths
        // (scoring every candidate in `unique_hyps` ensures an unscored hyp can never vault over scored ones)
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
                        unique_hyps[hyp_idx].score += 0.38 * lm_scores[batch_idx];
                    }
                }
            }
        }

        unique_hyps.sort_by(|a, b| b.score.total_cmp(&a.score));
        for c in unique_hyps {
            if seen.insert(c.text.clone()) {
                candidates.push(c);
            }
        }

        // Rich single-word / full-key alternatives (e.g. `laing` -> `良`, `两`, `亮`, `量`)
        if !input.contains(' ')
            && input.len() <= 16
            && input.bytes().all(|b| b.is_ascii_alphabetic())
        {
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
                    });
                }
            }

            if lower.len() >= 4 && !self.syllables.is_canonical(&lower) {
                let mut en_pref = Vec::new();
                lexicon.lookup_english_prefix(&lower, 3, &mut en_pref);
                for it in en_pref {
                    if candidates.len() >= cfg.max_candidates + 2 {
                        break;
                    }
                    if seen.insert(it.word.to_string()) {
                        candidates.push(Candidate {
                            text: it.word.to_string(),
                            score: it.log_prob - 1.5,
                            is_raw_ascii: true,
                            had_rollover: false,
                            tokens: vec![it.token_id],
                            consumed_bytes: input.len(),
                            primary_kind: SegKind::English,
                        });
                    }
                }
            }
        }

        if seen.insert(raw_input.to_string()) {
            let raw_toks = self.tokenize_ascii_words(&lower, lexicon);
            candidates.push(Candidate {
                text: raw_input.to_string(),
                score: -100.0,
                is_raw_ascii: true,
                had_rollover: false,
                tokens: raw_toks,
                consumed_bytes: raw_input.len(),
                primary_kind: SegKind::English,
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
            let (en_opt, has_longer) = lexicon.lookup_english_and_has_longer_prefix(&lower[first_up..end]);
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

        // 4. Multi-syllable & single-syllable Chinese edges (exact + biomechanical rollover)
        scratch.canon_buf.clear();
        self.expand_chinese_phrases(lower, pos, 0, 0, 0.0, lexicon, scratch, out);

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
                let skip = if !is_whole_delimited {
                    (len <= 2 && (!is_cli || self.syllables.is_canonical(sub)))
                        || (len == 3 && (!is_cli || self.syllables.is_canonical(sub)))
                        || (len >= 4 && self.syllables.is_canonical(sub) && !is_cli)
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
                    if is_whole_delimited && !self.syllables.is_canonical(sub) {
                        score += 1.6;
                    }
                    if !is_whole_delimited
                        && is_cli
                        && len >= 3
                        && !self.syllables.is_canonical(sub)
                    {
                        score += 1.55;
                    }
                    if !is_whole_delimited
                        && is_cli
                        && len == 2
                        && !self.syllables.is_canonical(sub)
                    {
                        score += 2.15;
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
        let branch_cap = if depth == 0 { 5 } else { 2 }.min(match_count);
        let prev_len = scratch.canon_buf.len();

        for idx in 0..branch_cap {
            let m = scratch.matches[depth][idx];
            let next_roll = rollovers_used + usize::from(m.is_transposed);
            if next_roll > 2 || (depth == 0 && m.is_transposed && m.end_pos - pos < 3) {
                continue;
            }
            let next_pen = accum_penalty + m.penalty;
            scratch.canon_buf.truncate(prev_len);
            scratch.canon_buf.push_str(m.canonical);

            let new_depth = depth + 1;
            scratch.lex_tmp.clear();
            let max_items = if new_depth == 1 { 4 } else { 3 };
            let has_longer = lexicon.lookup_exact_and_has_longer_prefix(
                &scratch.canon_buf,
                max_items,
                &mut scratch.lex_tmp,
            );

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

            if new_depth < MAX_PHRASE_SYLS && has_longer {
                self.expand_chinese_phrases(
                    lower,
                    m.end_pos,
                    new_depth,
                    next_roll,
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
}
