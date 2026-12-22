//! Co-axial Zero-Shift Bilingual + Rollover/Bounce/Vowel-Drop Beam-Viterbi Lattice Decoder
//! with zero-clone borrowed Backpointer Arena (`O(N)` linear speed even on 200+ char inputs),
//! CSR Kneser-Ney Word Bigram LM, and Prefix-Trie AVX2 Self-Normalized Char-Hybrid GRU Rescoring.

use crate::lexicon::{LexItem, Lexicon, FLAG_TECH_CLI, TOK_BOS, TOK_NUM, TOK_UNK_CN, TOK_UNK_EN};
use crate::microlm::{GruState, MicroLm};
use crate::syllable::{trailing_onset_common_chars, SyllableAutomaton, SyllableMatch};
use std::collections::{HashMap, HashSet};

const MAX_PHRASE_SYLS: usize = 6;
const MAX_DECODE_BYTES: usize = 220;
const LAUGH_12: &str = "哈哈哈哈哈哈哈哈哈哈哈哈";

/// High-frequency short English stopwords & developer acronyms that must NEVER be hijacked by 简拼.
const ENGLISH_PROTECTED_ABBR: &[&str] = &[
    "go", "do", "to", "so", "we", "be", "at", "or", "of", "in", "on", "is", "it", "if", "as",
    "am", "by", "my", "us", "vs", "no", "ok", "hi", "cd", "ls", "rm", "cp", "mv", "ps", "df",
    "du", "wc", "jq", "ln", "sh", "ts", "js", "py", "rs", "md", "id", "ip", "io", "os", "ui",
    "db", "pr", "ci", "cfg", "ctx", "ptr", "src", "dst", "tmp", "fmt", "dbg", "cpp", "jsx",
    "tsx", "yml", "jpg", "png", "svg", "csv", "npx", "tsc", "bfs", "dfs", "wtf", "btw", "tbh",
    "aws", "gcp", "pdb", "cls", "k8s", "vue", "zsh", "vim", "git", "npm", "ssh", "cmd", "pwd",
    "usr", "var", "etc", "dev", "doc", "str", "vec", "std", "err", "min", "max", "len", "idx",
    "buf", "val", "key", "msg", "req", "res", "env", "arg", "cli", "gui", "tui", "api", "sdk",
    "sql", "css", "dom", "pdf", "zip", "tar", "wsl", "tsf", "ime", "dll", "exe",
];

/// Curated everyday non-pinyin English acronyms and connectors allowed inside unbroken zero-shift mixed streams.
const COMMON_INLINE_EN_ACRONYMS: &[&str] = &[
    "vs", "vip", "ppt", "pdf", "ktv", "bbc", "cbs", "cms", "ceo", "cfo", "cto", "coo", "usb",
    "ssd", "hdd", "nvme", "hlsl", "glsl", "wgsl", "nfc", "led", "lcd", "oled", "hdmi", "rgb",
    "fps", "bgm", "dlc", "rpg", "kpl", "ign", "dmp", "garp", "bmt", "sti", "cfb", "acc", "iso",
    "aptech", "the", "xbox", "steam", "excel",
];

/// Everyday bilingual English words & acronyms missing from `en.dict.yaml` (note: DMITMLM2
/// already trained on these tokens in the 232k bilingual corpus, so `lm.encode_en_word` resolves them!).
const CURATED_EXTRA_INLINE_EN: &[(&str, &str, f32)] = &[
    ("vs", "vs", -7.2),
    ("pc", "PC", -7.6),
    ("oa", "OA", -8.0),
    ("ktv", "KTV", -7.8),
    ("bbc", "BBC", -7.6),
    ("cnn", "CNN", -8.0),
    ("cbs", "CBS", -8.0),
    ("cms", "CMS", -8.0),
    ("ceo", "CEO", -7.4),
    ("cfo", "CFO", -8.2),
    ("cto", "CTO", -8.0),
    ("coo", "COO", -8.4),
    ("vip", "VIP", -7.5),
    ("ppt", "PPT", -7.4),
    ("pdf", "PDF", -7.4),
    ("usb", "USB", -7.6),
    ("ssd", "SSD", -7.6),
    ("hdd", "HDD", -8.2),
    ("nvme", "NVMe", -8.0),
    ("hlsl", "HLSL", -8.2),
    ("glsl", "GLSL", -8.2),
    ("wgsl", "WGSL", -8.2),
    ("nfc", "NFC", -8.0),
    ("hdmi", "HDMI", -8.0),
    ("oled", "OLED", -8.0),
    ("wifi", "WiFi", -7.4),
    ("ipad", "iPad", -7.6),
    ("iphone", "iPhone", -7.4),
    ("airpods", "AirPods", -8.0),
    ("macbook", "MacBook", -7.8),
    ("minecraft", "Minecraft", -7.8),
    ("excel", "Excel", -7.8),
    ("steam", "Steam", -7.8),
    ("xbox", "Xbox", -8.0),
    ("chatgpt", "ChatGPT", -7.5),
    ("openai", "OpenAI", -7.6),
    ("deepseek", "DeepSeek", -7.6),
    ("kpl", "KPL", -8.2),
    ("ign", "IGN", -8.2),
    ("dmp", "DMP", -8.2),
    ("cfb", "cfb", -8.4),
    ("nba", "NBA", -8.6),
    ("iv", "IV", -8.4),
    ("av", "AV", -8.2),
    ("garp", "GARP", -8.6),
    ("bmt", "BMT", -8.6),
];

/// Curated conversational 简拼 (initial-letter) priors for everyday chat/slang expressions
/// whose formal Wiki corpus priors are absent or heavily suppressed behind formal compounds.
const COLLOQUIAL_JIANPIN: &[(&str, &str, f32)] = &[
    ("nh", "你好", -7.2),
    ("hh", "哈哈", -7.0),
    ("hhh", "哈哈哈", -7.2),
    ("hhhh", "哈哈哈哈", -7.0),
    ("hhhhh", "哈哈哈哈哈", -7.4),
    ("nb", "牛逼", -7.6),
    ("awsl", "啊我死了", -7.8),
    ("xswl", "笑死我了", -5.2),
    ("yyds", "永远的神", -5.8),
    ("tql", "太强了", -6.2),
    ("nsdd", "你说得对", -8.0),
    ("bzd", "不知道", -7.2),
    ("wsm", "为什么", -7.0),
    ("zml", "怎么了", -7.8),
    ("zmy", "怎么样", -7.6),
    ("mwt", "没问题", -7.8),
    ("bhys", "不好意思", -7.8),
    ("xx", "谢谢", -7.5),
    ("hd", "好的", -7.3),
    ("dbq", "对不起", -7.8),
    ("mgx", "没关系", -8.0),
    ("thl", "太好了", -8.0),
    ("bkn", "不可能", -8.0),
    ("cbd", "差不多", -8.0),
    ("ms", "没事", -7.8),
    ("wx", "微信", -7.8),
    ("zfb", "支付宝", -8.0),
    ("srf", "输入法", -7.8),
    ("sm", "什么", -6.8),
    ("dm", "代码", -7.6),
    ("dn", "电脑", -7.4),
    ("jj", "解决", -7.6),
];

fn is_english_protected_abbr(s: &str) -> bool {
    ENGLISH_PROTECTED_ABBR.contains(&s)
}

fn is_english_contraction(lower: &str) -> bool {
    let Some((left, right)) = lower.split_once('\'') else {
        return false;
    };
    if left.is_empty()
        || right.is_empty()
        || !left.bytes().all(|b| b.is_ascii_lowercase())
        || !right.bytes().all(|b| b.is_ascii_lowercase())
    {
        return false;
    }
    matches!(
        (left, right),
        (
            "don"
                | "can"
                | "won"
                | "isn"
                | "aren"
                | "wasn"
                | "weren"
                | "hasn"
                | "haven"
                | "hadn"
                | "didn"
                | "doesn"
                | "couldn"
                | "wouldn"
                | "shouldn"
                | "mustn"
                | "needn",
            "t"
        ) | (
            "it"
                | "let"
                | "that"
                | "what"
                | "there"
                | "here"
                | "who"
                | "he"
                | "she"
                | "where"
                | "when"
                | "how",
            "s"
        ) | ("i", "m")
            | ("you" | "we" | "they", "re")
            | ("i" | "you" | "we" | "they" | "could" | "would" | "should" | "might", "ve")
            | ("i" | "you" | "he" | "she" | "we" | "they" | "it" | "that", "ll" | "d")
    )
}

const CLI_HEADS: &[&str] = &[
    "git", "cargo", "rustc", "rustup", "docker", "kubectl", "ssh", "scp", "curl", "wget",
    "npm", "pnpm", "bun", "node", "python", "python3", "pytest", "pip", "uv", "cd", "ls",
    "rm", "cp", "mv", "mkdir", "chmod", "chown", "sudo", "grep", "rg", "find", "cat",
    "echo", "vim", "nvim", "tmux", "make", "cmake", "clang", "gcc", "gh", "pwsh", "bash",
    "zsh", "winget", "scoop", "choco", "regsvr32", "icacls", "komorebic", "tar", "sed", "awk",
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
    /// Insert automatic spaces between Chinese and Latin segments. Disabled by default so
    /// DMIT never injects spaces the user did not type.
    pub auto_space_cjk_latin: bool,
    /// Append a trailing space when Space commits a pure ASCII/CLI candidate. Disabled by default
    /// so committed text matches user keystrokes strictly.
    pub append_space_after_ascii_commit: bool,
    /// Replace lowercase English tokens with lexicon display casing (`rust` -> `Rust`).
    /// Disabled by default so DMIT preserves exact user-typed casing.
    pub auto_capitalize_english: bool,
    pub max_candidates: usize,
    /// Interpolation weight for the V2 0%-UNK char-hybrid neural LM (`0.0..=1.0`).
    pub nn_weight: f32,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            auto_space_cjk_latin: false,
            append_space_after_ascii_commit: false,
            auto_capitalize_english: false,
            max_candidates: 30,
            nn_weight: 0.45,
        }
    }
}

/// Compact zero-allocation arena node - borrows `&'a str` from `raw_input` or `Lexicon`.
struct LatticeNode<'a> {
    prev: i32,
    score: f32,
    ngram_score: f32,
    channel_score: f32,
    surface_hash: u64,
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
    lm_unigram: f32,
    channel_adj: f32,
    had_rollover: bool,
}

struct HypItem {
    cand: Candidate,
    ngram_score: f32,
    channel_score: f32,
    lm_seq: Vec<u16>,
}

/// Reusable scratch buffers so `expand_chinese_phrases` allocates zero `Vec`s per decode step.
struct ExpandScratch<'a> {
    matches: [Vec<SyllableMatch>; MAX_PHRASE_SYLS],
    rollover_tmp: Vec<SyllableMatch>,
    lex_tmp: Vec<LexItem<'a>>,
    tail_tmp: Vec<LexItem<'a>>,
    canon_buf: String,
    tail_buf: String,
}

impl<'a> ExpandScratch<'a> {
    fn new() -> Self {
        Self {
            matches: std::array::from_fn(|_| Vec::with_capacity(20)),
            rollover_tmp: Vec::with_capacity(12),
            lex_tmp: Vec::with_capacity(24),
            tail_tmp: Vec::with_capacity(12),
            canon_buf: String::with_capacity(40),
            tail_buf: String::with_capacity(48),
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
        let mut en_pref = Vec::new();
        lexicon.lookup_english_prefix(raw, 1, &mut en_pref);
        let bytes = raw.as_bytes();
        let n = bytes.len();
        let mut pos = 0usize;
        let mut parts: Vec<&str> = Vec::with_capacity(8);
        let mut matches = Vec::with_capacity(8);
        let mut all_valid = true;

        while pos < n {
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
        let last_word_tok = if microlm.map(|m| m.is_char_hybrid()).unwrap_or(false) {
            TOK_BOS
        } else {
            context_tokens.last().copied().unwrap_or(TOK_BOS)
        };
        self.decode_with_context(
            raw_input,
            lexicon,
            microlm,
            last_word_tok,
            context_tokens,
            user_boosts,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_context<'a>(
        &self,
        raw_input: &'a str,
        lexicon: &'a Lexicon,
        microlm: Option<&MicroLm>,
        last_word_tok: u16,
        lm_context_tokens: &[u16],
        user_boosts: &HashMap<String, f32>,
        cfg: &DecodeConfig,
    ) -> Vec<Candidate> {
        let last_kind = if last_word_tok == TOK_BOS {
            SegKind::Space
        } else {
            SegKind::Chinese
        };
        self.decode_with_state(
            raw_input,
            lexicon,
            microlm,
            last_word_tok,
            last_kind,
            lm_context_tokens,
            user_boosts,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_with_state<'a>(
        &self,
        raw_input: &'a str,
        lexicon: &'a Lexicon,
        microlm: Option<&MicroLm>,
        last_word_tok: u16,
        last_committed_kind: SegKind,
        lm_context_tokens: &[u16],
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

        // Adaptive beam width: wide (20) on normal clauses for high recall + sub-ms latency, bounded (6) on 200-char streams
        let beam_width: usize = if n > 80 { 6 } else { 20 };
        let rescore_cap: usize = if n > 80 { 6 } else { 18 };

        let mut arena: Vec<LatticeNode<'a>> = Vec::with_capacity(n * 28 + 16);
        let start_tok = last_word_tok;
        arena.push(LatticeNode {
            prev: -1,
            score: 0.0,
            ngram_score: 0.0,
            channel_score: 0.0,
            surface_hash: 0xcbf29ce484222325u64,
            last_tok: start_tok,
            last_kind: last_committed_kind,
            had_rollover: false,
            raw_start: 0,
            raw_end: 0,
            kind: SegKind::Space,
            token_id: TOK_BOS,
            text: "",
        });

        let mut beams: Vec<Vec<i32>> = vec![Vec::new(); n + 1];
        beams[0].push(0);

        let mut edges_buf: Vec<Edge<'a>> = Vec::with_capacity(96);
        let mut active_hyps: Vec<i32> = Vec::with_capacity(beam_width);
        let mut scratch = ExpandScratch::new();
        let mut beam_dedup: HashSet<u64> = HashSet::with_capacity(beam_width * 2);

        let is_v2_lex = lexicon.is_v2();
        let has_cn_word_boosts =
            !user_boosts.is_empty() && user_boosts.keys().any(|k| !k.contains('\t'));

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
                    // O(1) zero-allocation surface-hash deduplication in `beams[pos]` so redundant
                    // segmentations never crowd out genuine homophones.
                    beam_dedup.clear();
                    let mut kept = Vec::with_capacity(beam_width);
                    for &id in &beams[pos] {
                        let key = arena[id as usize].surface_hash;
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
            self.collect_edges_at(
                input,
                &lower,
                pos,
                last_committed_kind,
                cfg.auto_capitalize_english,
                lexicon,
                &mut scratch,
                &mut edges_buf,
            );

            let push_limit: usize = if n > 80 { 1 } else { 4 };

            for &edge in &edges_buf {
                let u_boost = if has_cn_word_boosts && edge.kind == SegKind::Chinese {
                    user_boosts.get(edge.text).copied().unwrap_or(0.0)
                } else {
                    0.0
                };

                // Keep up to `push_limit` (4) top distinct predecessors so homophones survive shared suffixes.
                let mut top_preds: [(i32, f32, f32, f32, u16, SegKind, bool); 4] =
                    [(-1, f32::NEG_INFINITY, 0.0, 0.0, 0, SegKind::Space, false); 4];
                let mut top_len = 0usize;

                for &hyp_id in &active_hyps {
                    let hyp = &arena[hyp_id as usize];
                    let step_ngram = if edge.kind == SegKind::Space {
                        0.0
                    } else if is_v2_lex {
                        lexicon.kn_bigram_log_prob(hyp.last_tok, edge.token_id, edge.lm_unigram)
                    } else {
                        edge.lm_unigram + 1.05 * lexicon.bigram_bonus(hyp.last_tok, edge.token_id)
                    };

                    let cont = if is_v2_lex {
                        match (hyp.last_kind, edge.kind) {
                            (SegKind::Chinese, SegKind::Chinese) => 0.10,
                            (SegKind::English, SegKind::English)
                            | (SegKind::English, SegKind::Code)
                            | (SegKind::Code, SegKind::English)
                            | (SegKind::Code, SegKind::Code) => 1.10,
                            (SegKind::Chinese, SegKind::English) => -0.10,
                            (SegKind::English, SegKind::Chinese) => -0.25,
                            (SegKind::RawFallback, SegKind::Chinese)
                            | (SegKind::Chinese, SegKind::RawFallback) => -6.5,
                            _ => 0.0,
                        }
                    } else {
                        match (hyp.last_kind, edge.kind) {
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
                        }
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

                    let new_ngram = hyp.ngram_score + step_ngram;
                    let new_chan = hyp.channel_score + edge.channel_adj + cont + u_boost;
                    let new_score = new_ngram + new_chan;
                    let cand = (
                        hyp_id,
                        new_score,
                        new_ngram,
                        new_chan,
                        next_tok,
                        next_kind,
                        hyp.had_rollover || edge.had_rollover,
                    );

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

                for &(prev_id, new_score, new_ngram, new_chan, next_tok, next_kind, had_roll) in
                    &top_preds[..top_len]
                {
                    let target_beam = &mut beams[edge.end_pos];
                    if target_beam.len() >= beam_width * 2 {
                        target_beam.sort_by(|&a, &b| {
                            arena[b as usize]
                                .score
                                .total_cmp(&arena[a as usize].score)
                        });
                        target_beam.truncate(beam_width);
                    }
                    let prev_hash = arena[prev_id as usize].surface_hash;
                    let next_hash = if edge.text.is_empty() {
                        prev_hash
                    } else {
                        fnv1a_extend(prev_hash, edge.text.as_bytes())
                    };
                    let new_id = arena.len() as i32;
                    arena.push(LatticeNode {
                        prev: prev_id,
                        score: new_score,
                        ngram_score: new_ngram,
                        channel_score: new_chan,
                        surface_hash: next_hash,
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
        final_ids.truncate(beam_width * 2);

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
        let mut unique_hyps: Vec<HypItem> = Vec::with_capacity(rescore_cap);
        let mut dedup_texts: HashSet<String> = HashSet::with_capacity(rescore_cap * 2);
        let lm_is_char_hybrid = microlm.map(|m| m.is_char_hybrid()).unwrap_or(false);

        for fid in final_ids {
            if unique_hyps.len() >= rescore_cap {
                break;
            }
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

            let lm_seq = if lm_is_char_hybrid {
                let lm = microlm.unwrap();
                let mut v = Vec::with_capacity(formatted.chars().count());
                encode_segments_for_char_lm(lm, &segs, &mut v);
                v
            } else {
                toks.clone()
            };

            let primary_kind = segs
                .iter()
                .find(|s| s.kind != SegKind::Space)
                .map(|s| s.kind)
                .unwrap_or(SegKind::RawFallback);

            let is_raw = formatted.eq_ignore_ascii_case(input)
                || formatted == input
                || primary_kind == SegKind::Code;

            let seg_preedit = format_preedit_from_spans(input, &segs);

            unique_hyps.push(HypItem {
                cand: Candidate {
                    text: formatted,
                    score: fnode.score,
                    is_raw_ascii: is_raw,
                    had_rollover: fnode.had_rollover,
                    tokens: toks,
                    consumed_bytes: input.len(),
                    primary_kind,
                    preedit_segmented: seg_preedit,
                },
                ngram_score: fnode.ngram_score,
                channel_score: fnode.channel_score,
                lm_seq,
            });
        }

        // Layer 2: Prefix-Trie AVX2 Self-Normalized GRU Micro-LM rescoring on unique lattice paths
        let use_lm = microlm.is_some() && !looks_like_cli_or_code && n <= 80;
        if use_lm {
            if let Some(lm) = microlm {
                let mut st0: GruState = lm.initial_state();
                let ctx_max = if lm.is_char_hybrid() { 20 } else { 6 };
                let start = lm_context_tokens.len().saturating_sub(ctx_max);
                for &t in &lm_context_tokens[start..] {
                    st0 = lm.step(&st0, t);
                }

                let max_lm_len = if lm.is_char_hybrid() { 40 } else { 20 };
                let lm_cap: usize = if lm.is_char_hybrid() {
                    if n > 24 {
                        8
                    } else if n > 16 {
                        10
                    } else {
                        12
                    }
                } else {
                    unique_hyps.len()
                };
                let lm_margin: f32 = if n > 24 { 9.0 } else { 11.5 };
                let best_lattice = unique_hyps
                    .iter()
                    .filter(|h| h.lm_seq.as_slice() != [TOK_UNK_EN] && !h.lm_seq.is_empty())
                    .map(|h| h.cand.score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut rescore_indices: Vec<usize> = Vec::with_capacity(lm_cap.min(unique_hyps.len()));
                let mut seq_batch: Vec<Vec<u16>> = Vec::with_capacity(lm_cap.min(unique_hyps.len()));
                let mut was_rescored = [false; 24];
                for (i, h) in unique_hyps.iter().enumerate() {
                    // Never let an unknown raw ASCII whole-word fallback (`[TOK_UNK_EN]`) dilute
                    // its length penalty via neural LM rescoring.
                    if h.lm_seq.as_slice() == [TOK_UNK_EN] {
                        continue;
                    }
                    if !h.lm_seq.is_empty() && h.lm_seq.len() <= max_lm_len {
                        if rescore_indices.len() < lm_cap
                            && (!lm.is_char_hybrid()
                                || rescore_indices.len() < 4
                                || h.cand.score >= best_lattice - lm_margin)
                        {
                            rescore_indices.push(i);
                            seq_batch.push(h.lm_seq.clone());
                            if i < was_rescored.len() {
                                was_rescored[i] = true;
                            }
                        }
                    }
                }
                if !seq_batch.is_empty() {
                    let mut lm_scores = Vec::with_capacity(seq_batch.len());
                    lm.score_sequences_batch(&st0, &seq_batch, &mut lm_scores);
                    if lm.is_char_hybrid() {
                        let nn_w = cfg.nn_weight.clamp(0.0, 1.0);
                        let ng_w = 1.0 - nn_w;
                        let mut min_rescored = f32::INFINITY;
                        for (batch_idx, &hyp_idx) in rescore_indices.iter().enumerate() {
                            let h = &mut unique_hyps[hyp_idx];
                            h.cand.score =
                                h.channel_score + ng_w * h.ngram_score + nn_w * lm_scores[batch_idx];
                            if h.cand.score < min_rescored {
                                min_rescored = h.cand.score;
                            }
                        }
                        if min_rescored.is_finite() {
                            for (i, h) in unique_hyps.iter_mut().enumerate() {
                                if i < was_rescored.len()
                                    && !was_rescored[i]
                                    && h.lm_seq.as_slice() != [TOK_UNK_EN]
                                    && !h.lm_seq.is_empty()
                                {
                                    let gap = (best_lattice - h.cand.score).max(0.0);
                                    h.cand.score = h.cand.score.min(min_rescored - 0.5 - 0.1 * gap);
                                }
                            }
                        }
                    } else {
                        for (batch_idx, &hyp_idx) in rescore_indices.iter().enumerate() {
                            unique_hyps[hyp_idx].cand.score += 0.28 * lm_scores[batch_idx];
                        }
                    }
                }
            }
        }

        // Apply full-key user history boosts (`"{lower}\t{text}"`) and inject learned custom phrases
        // so multi-word user corrections and personal slang rise straight to #1 across restarts.
        if !user_boosts.is_empty() {
            let prefix_k = format!("{lower}\t");
            for h in &mut unique_hyps {
                let mut full_k = String::with_capacity(prefix_k.len() + h.cand.text.len());
                full_k.push_str(&prefix_k);
                full_k.push_str(&h.cand.text);
                if let Some(&b) = user_boosts.get(&full_k) {
                    h.cand.score += b;
                }
            }
            for (k, &b) in user_boosts {
                if let Some(target_txt) = k.strip_prefix(&prefix_k) {
                    if b > 0.0 && !target_txt.is_empty() && !unique_hyps.iter().any(|h| h.cand.text == target_txt) {
                        let is_ascii = target_txt.is_ascii();
                        unique_hyps.push(HypItem {
                            cand: Candidate {
                                text: target_txt.to_string(),
                                score: -6.0 + b,
                                is_raw_ascii: is_ascii,
                                had_rollover: false,
                                tokens: Vec::new(),
                                consumed_bytes: input.len(),
                                primary_kind: if is_ascii { SegKind::English } else { SegKind::Chinese },
                                preedit_segmented: raw_input.to_string(),
                            },
                            ngram_score: -6.0,
                            channel_score: b,
                            lm_seq: Vec::new(),
                        });
                    }
                }
            }
        }

        unique_hyps.sort_by(|a, b| b.cand.score.total_cmp(&a.cand.score));

        let alpha_clean: String = lower.chars().filter(|&c| c != '\'').collect();
        let is_single_alpha = !input.contains(' ')
            && input.len() <= 20
            && input
                .bytes()
                .all(|b| b.is_ascii_alphabetic() || b == b'\'');

        let has_clean_cn_hyp = unique_hyps
            .iter()
            .any(|h| !h.cand.is_raw_ascii && h.cand.primary_kind == SegKind::Chinese);

        // If typing a non-canonical English prefix like `docume` with no clean Chinese decode,
        // lead with verbatim `docume` + ranked English prefix completions (`document`, `documents`, ...).
        if is_single_alpha
            && !has_clean_cn_hyp
            && lower.len() >= 3
            && !self.syllables.is_canonical(&lower)
        {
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
            let raw_has_upper = raw_input.bytes().any(|b| b.is_ascii_uppercase());
            for (rank, it) in en_pref.into_iter().enumerate() {
                if candidates.len() >= cfg.max_candidates {
                    break;
                }
                let word_text = if !cfg.auto_capitalize_english && !raw_has_upper {
                    it.word.to_ascii_lowercase()
                } else {
                    it.word.to_string()
                };
                if seen.insert(word_text.clone()) {
                    seen_norm.insert(normalize_dedup_key(&word_text));
                    candidates.push(Candidate {
                        text: word_text,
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
        let is_known_en_or_prefix = lexicon.lookup_english(&lower).is_some()
            || (lower.len() >= 3 && lexicon.has_common_english_prefix(&lower));
        for (idx, h) in unique_hyps.into_iter().enumerate() {
            let c = h.cand;
            if has_clean_cn_hyp
                && all_lower_alpha
                && !looks_like_cli_or_code
                && c.is_raw_ascii
                && c.tokens.as_slice() == [TOK_UNK_EN]
                && (idx > 0 || (lower.len() >= 4 && !is_known_en_or_prefix))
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

        // Rich single-word / full-key alternatives (e.g. `laing` -> `良`, `两`, `亮`, `量`,
        // `shi` -> 30+ paginated homophones, `nh` -> `你好`/`女孩`/`男孩`, `hhhh` -> `哈哈哈哈`)
        if is_single_alpha && alpha_clean.len() <= 16 && !is_english_contraction(&lower) {
            let mut direct_items: Vec<(LexItem<'_>, f32, bool)> = Vec::new();
            let mut tmp = Vec::new();
            let exact_cap = if alpha_clean.len() <= 6 && self.syllables.is_canonical(&alpha_clean) {
                32
            } else {
                16
            };
            let min_syls = if lower.contains('\'') {
                lower.split('\'').filter(|s| !s.is_empty()).count()
            } else {
                0
            };
            lexicon.lookup_exact(&alpha_clean, exact_cap, &mut tmp);
            for it in tmp.drain(..) {
                if min_syls > 1 && (it.syllable_count as usize) < min_syls {
                    continue;
                }
                direct_items.push((it, 0.0, false));
            }
            if !lower.contains('\'') && lexicon.lookup_english(&lower).is_none() {
                for &(canon, pen) in self.syllables.rollover_fixes(&lower) {
                    lexicon.lookup_exact(canon, 8, &mut tmp);
                    for it in tmp.drain(..) {
                        if it.is_chinese() {
                            direct_items.push((it, pen, true));
                        }
                    }
                }
            }
            // Also surface rich initial-letter (简拼) candidates when typing a standalone
            // non-English initial string (e.g. `hhhh -> 哈哈哈哈`, `wsm -> 为什么`, `nh -> 你好/女孩/男孩`).
            let is_canon_non_empty =
                self.syllables.is_canonical(&alpha_clean) && !matches!(alpha_clean.as_str(), "hm" | "hng" | "ng");
            if !lower.contains('\'')
                && alpha_clean.len() >= 2
                && alpha_clean.len() <= 6
                && !is_canon_non_empty
                && !is_english_protected_abbr(&alpha_clean)
                && lexicon.lookup_english(&alpha_clean).is_none()
                && !(alpha_clean.len() >= 3 && lexicon.has_common_english_prefix(&alpha_clean))
            {
                let abbr_pen = match alpha_clean.len() {
                    2 => -2.4,
                    3 => -1.8,
                    _ => -1.2,
                };
                lexicon.lookup_abbr(&alpha_clean, 24, &mut tmp);
                for it in tmp.drain(..) {
                    direct_items.push((it, abbr_pen, false));
                }
            }
            direct_items.sort_by(|a, b| {
                let key_a = format!("{lower}\t{}", a.0.word);
                let key_b = format!("{lower}\t{}", b.0.word);
                let boost_a = user_boosts.get(&key_a).copied().unwrap_or(0.0)
                    + user_boosts.get(a.0.word).copied().unwrap_or(0.0);
                let boost_b = user_boosts.get(&key_b).copied().unwrap_or(0.0)
                    + user_boosts.get(b.0.word).copied().unwrap_or(0.0);
                let sa = a.0.log_prob + a.1 + boost_a;
                let sb = b.0.log_prob + b.1 + boost_b;
                sb.total_cmp(&sa)
            });
            for (it, pen, rolled) in direct_items {
                if candidates.len() >= cfg.max_candidates + 2 {
                    break;
                }
                let word_text = if !cfg.auto_capitalize_english && it.is_english() {
                    raw_input.to_string()
                } else {
                    it.word.to_string()
                };
                let norm_k = normalize_dedup_key(&word_text);
                if !seen.contains(&word_text) && (!it.is_english() || !seen_norm.contains(&norm_k))
                {
                    seen.insert(word_text.clone());
                    seen_norm.insert(norm_k);
                    let key_w = format!("{lower}\t{}", it.word);
                    let boost = user_boosts.get(&key_w).copied().unwrap_or(0.0)
                        + user_boosts.get(it.word).copied().unwrap_or(0.0);
                    candidates.push(Candidate {
                        text: word_text,
                        score: it.log_prob + pen + boost,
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

            // Offer top English prefix completions even when a Chinese decode existed (e.g. `modu` -> `modular`)
            if lower.len() >= 4 && !self.syllables.is_canonical(&lower) {
                let mut en_pref = Vec::new();
                lexicon.lookup_english_prefix(&lower, 4, &mut en_pref);
                if !en_pref.is_empty() && candidates.len() >= cfg.max_candidates {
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
        if is_english_contraction(lower) {
            return true;
        }
        if raw.contains('\'') && (raw.starts_with('\'') || raw.ends_with('\'')) {
            return true;
        }
        if !raw.contains(' ')
            && raw.bytes().any(|b| b.is_ascii_uppercase())
            && !self.looks_like_mixed_cn_with_cap_tech(raw, lower, lexicon)
        {
            return true;
        }
        if raw.bytes().any(|b| b.is_ascii_digit()) {
            let mixed_cn_digit = !raw.contains(' ')
                && !raw.contains('.')
                && self.looks_like_mixed_cn_with_digit(lower, lexicon);
            if !mixed_cn_digit && (raw.len() <= 10 || raw.contains(' ') || raw.contains('.')) {
                return true;
            }
        }

        if let Some((first, rest)) = lower.split_once(' ') {
            if CLI_HEADS.contains(&first) && !rest.is_empty() {
                let unambiguous_cli = !matches!(first, "find" | "cat" | "make" | "echo" | "cd");
                let all_en_or_flag = rest.split_whitespace().all(|w| {
                    w.starts_with('-')
                        || w.bytes().any(|b| !b.is_ascii_alphabetic())
                        || lexicon.lookup_english(w).is_some()
                        || w.len() <= 3
                        || (unambiguous_cli && w.is_ascii())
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

    /// Check whether `s` (all lowercase ASCII) can be segmented completely into >= 1 canonical Mandarin syllables.
    fn is_canonical_pinyin_prefix(&self, s: &str) -> bool {
        let n = s.len();
        if n == 0 || n > 48 || !s.bytes().all(|b| b.is_ascii_lowercase()) {
            return false;
        }
        let mut dp = [false; 49];
        dp[0] = true;
        for i in 0..n {
            if !dp[i] {
                continue;
            }
            let max_end = (i + 6).min(n);
            for end in (i + 1)..=max_end {
                if self.syllables.is_canonical(&s[i..end]) {
                    dp[end] = true;
                }
            }
        }
        dp[n]
    }

    /// Check whether `s` (all lowercase ASCII) can be segmented completely into >= 1 standard
    /// Mandarin syllables excluding consonant-only interjections (`m`, `n`, `ng`, `hm`, `hng`)
    /// so English words like `online` or `main` are never misclassified as Chinese pinyin.
    fn is_standard_mandarin_pinyin_seq(&self, s: &str) -> bool {
        let n = s.len();
        if n == 0 || n > 48 || !s.bytes().all(|b| b.is_ascii_lowercase()) {
            return false;
        }
        let mut dp = [false; 49];
        dp[0] = true;
        for i in 0..n {
            if !dp[i] {
                continue;
            }
            let max_end = (i + 6).min(n);
            for end in (i + 1)..=max_end {
                let piece = &s[i..end];
                if self.syllables.is_canonical(piece)
                    && !matches!(piece, "m" | "n" | "ng" | "hm" | "hng")
                {
                    dp[end] = true;
                }
            }
        }
        dp[n]
    }

    /// True if `sub` can be parsed as a single exact, rollover, or double-tap Mandarin syllable.
    fn matches_single_pinyin_or_rollover(&self, sub: &str, tmp: &mut Vec<SyllableMatch>) -> bool {
        if sub.is_empty() || sub.len() > 7 {
            return false;
        }
        tmp.clear();
        self.syllables.matches_at(sub, 0, tmp);
        tmp.iter().any(|m| !m.is_abbrev && m.end_pos == sub.len())
    }

    fn looks_like_mixed_cn_with_digit(&self, lower: &str, lexicon: &Lexicon) -> bool {
        if lexicon.lookup_english(lower).is_some() {
            return false;
        }
        let Some(first_dig) = lower.bytes().position(|b| b.is_ascii_digit()) else {
            return false;
        };
        // Check either direct Chinese pinyin before digit (`you3gebug`, `di1ge`, `wode5g`) or
        // Chinese pinyin + short 1..=4 char ASCII stem before digit (`yongutf8`, `wodeps5`, `zuozaif18`, `nuojiyan1`).
        if first_dig >= 2 && self.is_canonical_pinyin_prefix(&lower[..first_dig]) {
            return true;
        }
        for stem_len in 1..=4 {
            if let Some(stem_start) = first_dig.checked_sub(stem_len) {
                if stem_start >= 2
                    && lower[stem_start..first_dig]
                        .bytes()
                        .all(|b| b.is_ascii_lowercase())
                    && self.is_canonical_pinyin_prefix(&lower[..stem_start])
                {
                    return true;
                }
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
        // Handle both PascalCase/ALLCAPS (`wozaiyongGitHub`, `tijiaoyigePR`, `wozaiyongCursor`)
        // and lowerCamelCase tech names (`wozaiyongiOS`, `wozaiyongmacOS`, `yonggRPC`, `yongiPhone`).
        let mut split_candidates = [first_up, 0, 0, 0];
        let mut n_splits = 1usize;
        for lower_lead in ["i", "mac", "g", "e", "x"] {
            if let Some(st) = first_up.checked_sub(lower_lead.len()) {
                if st >= 2 && &lower[st..first_up] == lower_lead {
                    split_candidates[n_splits] = st;
                    n_splits += 1;
                }
            }
        }
        for &sp in &split_candidates[..n_splits] {
            if !self.is_canonical_pinyin_prefix(&lower[..sp]) {
                continue;
            }
            // Match either a known English/Tech term (`GitHub`, `iOS`, `macOS`, `PR`, `API`, `Rust`)
            // OR an uppercase/PascalCase tech identifier (`Cursor`, `Vue`, `Ghostty`, `AWS`) starting at `sp`.
            for end in (sp + 2)..=lower.len() {
                let (en_opt, has_longer) =
                    lexicon.lookup_english_and_has_longer_prefix(&lower[sp..end]);
                if en_opt.is_some() {
                    return true;
                }
                if !has_longer {
                    break;
                }
            }
            if sp == first_up && bytes[sp].is_ascii_uppercase() && lower.len() - sp >= 2 {
                return true;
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

    #[allow(clippy::too_many_arguments)]
    fn collect_edges_at<'a>(
        &self,
        raw: &'a str,
        lower: &str,
        pos: usize,
        last_committed_kind: SegKind,
        auto_capitalize_english: bool,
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
                lm_unigram: 0.0,
                channel_adj: -0.05,
                had_rollover: false,
            });
            return;
        }

        // 2. Apostrophe: manual pinyin separator (`xi'an`) when flanked by lowercase letters,
        // or literal `'` when closing/opening a quoted token (`'hello'`) or contraction!
        if bytes[pos] == b'\'' {
            let flanked_by_lower = pos > 0
                && pos + 1 < n
                && bytes[pos - 1].is_ascii_lowercase()
                && bytes[pos + 1].is_ascii_lowercase();
            out.push(Edge {
                end_pos: pos + 1,
                text: if flanked_by_lower { "" } else { "'" },
                kind: if flanked_by_lower {
                    SegKind::Space
                } else {
                    SegKind::Code
                },
                token_id: TOK_BOS,
                lm_unigram: 0.0,
                channel_adj: 0.0,
                had_rollover: false,
            });
            return;
        }

        // 3. Atomic numeric/symbol token (+ optional inline tech/unit suffix like `5g`, `4k`, `3d`, `16gb`, `60hz`)
        if !bytes[pos].is_ascii_alphabetic() {
            let mut end = pos + 1;
            while end < n && bytes[end] != b' ' && !bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            let slice = &raw[pos..end];
            let all_digits = slice.bytes().all(|b| b.is_ascii_digit());
            let tok = if all_digits || slice.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                TOK_NUM
            } else {
                TOK_UNK_EN
            };
            out.push(Edge {
                end_pos: end,
                text: slice,
                kind: SegKind::Code,
                token_id: tok,
                lm_unigram: -1.5,
                channel_adj: 0.0,
                had_rollover: false,
            });
            if all_digits && end < n && !raw.contains(' ') {
                let rest = &lower[end..];
                for u in [
                    "gb", "mb", "kb", "tb", "hz", "px", "ms", "db", "g", "k", "d", "p", "w", "v",
                    "t",
                ] {
                    if rest.starts_with(u) {
                        let u_end = end + u.len();
                        let next_is_vowel = u_end < n
                            && matches!(bytes[u_end], b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
                        if !next_is_vowel {
                            out.push(Edge {
                                end_pos: u_end,
                                text: &raw[pos..u_end],
                                kind: SegKind::Code,
                                token_id: TOK_NUM,
                                lm_unigram: -2.5,
                                channel_adj: -0.4,
                                had_rollover: false,
                            });
                            break;
                        }
                    }
                }
            }
            return;
        }

        // 4. Multi-syllable & single-syllable Chinese edges (exact + rollover + double-tap + multi-syl abbrev + fuzzy + tail completion)
        scratch.canon_buf.clear();
        self.expand_chinese_phrases(
            lower,
            pos,
            pos,
            0,
            0,
            0,
            0,
            0.0,
            last_committed_kind,
            lexicon,
            scratch,
            out,
        );

        // Find enclosing contiguous alphabetic token bounds for English-prefix / camelCase checks
        let mut tok_start = pos;
        while tok_start > 0 && bytes[tok_start - 1].is_ascii_alphabetic() {
            tok_start -= 1;
        }
        let mut word_end = pos;
        while word_end < n && bytes[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }
        let enclosing_token = &lower[tok_start..word_end];
        // 4b. Initial-letter (简拼 / 首字母串) multi-char Chinese edges + dynamic repeated laughs (`hhhh...`).
        // Fast consonant-only gate: no Mandarin syllable starts with `i`/`u`/`v`, and real 简拼
        // (`hhhh`, `wsm`, `bzd`, `awsl`, `zhg`, `wshm`, `srf`, `woxz`) never contains vowels after index 0.
        let is_coda_at_pos = pos > 0
            && match bytes[pos] {
                b'n' => matches!(bytes[pos - 1], b'a' | b'e' | b'i' | b'u'),
                b'g' => bytes[pos - 1] == b'n',
                b'r' => bytes[pos - 1] == b'e',
                _ => false,
            };
        let valid_abbr_start = bytes[pos].is_ascii_lowercase()
            && !matches!(bytes[pos], b'i' | b'u' | b'v')
            && pos + 1 < n
            && bytes[pos + 1].is_ascii_lowercase()
            && !matches!(bytes[pos + 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
        let enclosing_is_en_prefix = if valid_abbr_start && !is_coda_at_pos && n <= 80 {
            is_english_protected_abbr(enclosing_token)
                || (enclosing_token.len() >= 3 && lexicon.has_common_english_prefix(enclosing_token))
        } else {
            false
        };
        if valid_abbr_start && !is_coda_at_pos && !enclosing_is_en_prefix && n <= 80 {
            // Dynamic repeated-laugh run (`hh`..`hhhhhhhhhhhh` -> `哈哈`..`哈哈哈哈哈哈哈哈哈哈哈哈`)
            if bytes[pos] == b'h' {
                let mut h_end = pos;
                while h_end < n && bytes[h_end] == b'h' && (h_end - pos) < 12 {
                    h_end += 1;
                }
                let run_len = h_end - pos;
                if run_len >= 2
                    && !(h_end < n
                        && bytes[h_end].is_ascii_lowercase()
                        && matches!(bytes[h_end], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
                        && !(run_len >= 3 && h_end + 1 == n && matches!(bytes[h_end], b'a' | b'o' | b'e')))
                {
                    let laugh_str: &'static str = &LAUGH_12[..run_len * 3];
                    out.push(Edge {
                        end_pos: h_end,
                        text: laugh_str,
                        kind: SegKind::Chinese,
                        token_id: TOK_UNK_CN,
                        lm_unigram: -6.5 - 0.30 * (run_len as f32),
                        channel_adj: 1.0,
                        had_rollover: false,
                    });
                }
            }

            let max_abbr_end = (pos + 6).min(n);
            for end in (pos + 2)..=max_abbr_end {
                let b_last = bytes[end - 1];
                if !b_last.is_ascii_lowercase()
                    || matches!(b_last, b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
                {
                    break;
                }
                let sub = &lower[pos..end];
                if sub == "ng"
                    && pos > 0
                    && matches!(bytes[pos - 1], b'a' | b'e' | b'i' | b'o' | b'u')
                {
                    continue;
                }
                // Never split a 简拼 immediately before a vowel (protects `sh+ijian`, `zh+e`, `ch+u`),
                // EXCEPT allowing `<3+ char 简拼> + terminal particle` (`hhha`, `wsma`, `bzda`, `tqla`).
                // Also never tear `-n` away from trailing `g` in `-ng` codas (`zhon+g`).
                if end < n && bytes[end].is_ascii_lowercase() {
                    if matches!(bytes[end], b'a' | b'e' | b'i' | b'o' | b'u' | b'v') {
                        let is_terminal_particle = sub.len() >= 3
                            && end + 1 == n
                            && matches!(bytes[end], b'a' | b'o' | b'e');
                        if !is_terminal_particle {
                            continue;
                        }
                    }
                    if bytes[end] == b'g' && bytes[end - 1] == b'n' {
                        continue;
                    }
                }
                let is_canon_non_empty =
                    self.syllables.is_canonical(sub) && !matches!(sub, "hm" | "hng" | "ng");
                if is_canon_non_empty {
                    continue;
                }
                if is_english_protected_abbr(sub) || lexicon.lookup_english(sub).is_some() {
                    continue;
                }
                if sub.len() >= 3 && lexicon.has_common_english_prefix(sub) {
                    continue;
                }
                let abbr_pen = match sub.len() {
                    2 => -2.4,
                    3 => -1.8,
                    _ => -1.2,
                };
                // Curated conversational/slang 简拼 priors (`nh->你好`, `bzd->不知道`, `xswl->笑死我了`, `awsl->啊我死了`)
                // Look up `lexicon.lookup_abbr` first so matched entries keep their real Kneser-Ney `token_id`!
                scratch.lex_tmp.clear();
                let cap = if sub.len() == 2 { 10 } else { 6 };
                lexicon.lookup_abbr(sub, cap, &mut scratch.lex_tmp);

                let colloq = COLLOQUIAL_JIANPIN.iter().find(|&&(k, _, _)| k == sub).copied();
                let mut emitted_colloq = false;
                for &it in &scratch.lex_tmp {
                    let (word_uni_lp, reading_pen) =
                        lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                    let (lm_uni, ch_adj) = if let Some((_, cw, clp)) = colloq {
                        if it.word == cw {
                            emitted_colloq = true;
                            let prior_lift = (clp - word_uni_lp).max(0.0);
                            (word_uni_lp.max(clp), abbr_pen + 4.5 + prior_lift)
                        } else {
                            (word_uni_lp, abbr_pen + reading_pen)
                        }
                    } else {
                        (word_uni_lp, abbr_pen + reading_pen)
                    };
                    out.push(Edge {
                        end_pos: end,
                        text: it.word,
                        kind: SegKind::Chinese,
                        token_id: it.token_id,
                        lm_unigram: lm_uni,
                        channel_adj: ch_adj,
                        had_rollover: false,
                    });
                }
                if let Some((_, cw, clp)) = colloq {
                    if !emitted_colloq {
                        out.push(Edge {
                            end_pos: end,
                            text: cw,
                            kind: SegKind::Chinese,
                            token_id: TOK_UNK_CN,
                            lm_unigram: clp,
                            channel_adj: abbr_pen + 3.2,
                            had_rollover: false,
                        });
                    }
                }
            }
        }

        // 4c. Cross-word trailing single-onset completion (`jintianxiawuw` -> `今天下午我`)
        // plus anti-strobing trailing onset fallback (`channel_adj = -5.2`, excluded from char-LM
        // tail penalty so inline preedit NEVER flashes back to raw ASCII!).
        let is_coda_tail = pos > 0
            && match bytes[pos] {
                b'n' => matches!(bytes[pos - 1], b'a' | b'e' | b'i' | b'u'),
                b'g' => bytes[pos - 1] == b'n',
                b'r' => bytes[pos - 1] == b'e',
                _ => false,
            };
        if pos > 0
            && n >= 3
            && n <= 80
            && n - pos <= 2
            && !is_coda_tail
            && !raw.contains(' ')
            && bytes[pos..n].iter().all(|b| b.is_ascii_lowercase())
        {
            let tail = &lower[pos..n];
            let valid_onset = (tail.len() == 1
                && !matches!(tail.as_bytes()[0], b'a' | b'e' | b'i' | b'o' | b'u' | b'v'))
                || matches!(tail, "zh" | "ch" | "sh");
            let blocked_by_en = is_english_protected_abbr(enclosing_token)
                || (enclosing_token.len() >= 3
                    && lexicon.has_common_english_prefix(enclosing_token)
                    && last_committed_kind != SegKind::Chinese);
            if valid_onset && !blocked_by_en {
                for &(py_key, ch_str) in trailing_onset_common_chars(tail) {
                    scratch.lex_tmp.clear();
                    lexicon.lookup_exact(py_key, 8, &mut scratch.lex_tmp);
                    if let Some(&it) = scratch.lex_tmp.iter().find(|it| it.is_chinese() && it.word == ch_str) {
                        let (word_uni_lp, reading_pen) =
                            lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                        out.push(Edge {
                            end_pos: n,
                            text: it.word,
                            kind: SegKind::Chinese,
                            token_id: it.token_id,
                            lm_unigram: word_uni_lp,
                            channel_adj: -2.45 + reading_pen,
                            had_rollover: false,
                        });
                    }
                }
                out.push(Edge {
                    end_pos: n,
                    text: &raw[pos..n],
                    kind: SegKind::Code,
                    token_id: TOK_UNK_EN,
                    lm_unigram: 0.0,
                    channel_adj: -7.2,
                    had_rollover: false,
                });
            }
        }

        // 5. English & Tech/CLI token edges + inline alphanumeric model/spec codes (`c62`, `f18`, `n1`, `snh48`)
        if n <= 80
            && !raw.contains(' ')
            && word_end < n
            && bytes[word_end].is_ascii_digit()
            && (1..=4).contains(&(word_end - pos))
        {
            let mut dig_end = word_end;
            while dig_end < n && bytes[dig_end].is_ascii_digit() {
                dig_end += 1;
            }
            if (1..=8).contains(&(dig_end - word_end)) {
                let alpha_sub = &lower[pos..word_end];
                let steals_ng = pos > 0 && alpha_sub.starts_with('g') && bytes[pos - 1] == b'n';
                let has_known_suffix =
                    (pos..word_end).any(|s| lexicon.lookup_english(&lower[s..dig_end]).is_some());
                let valid_alpha_code = if alpha_sub.len() == 1 {
                    !matches!(alpha_sub, "a" | "e" | "o")
                } else {
                    !(1..=alpha_sub.len()).any(|p| self.syllables.is_canonical(&alpha_sub[..p]))
                };
                if !steals_ng && !has_known_suffix && valid_alpha_code {
                    let (lm_u, ch_a) = if alpha_sub == "n" {
                        (-9.2, -1.5)
                    } else {
                        (-7.8 - 0.9 * (alpha_sub.len() as f32), -0.5)
                    };
                    out.push(Edge {
                        end_pos: dig_end,
                        text: &raw[pos..dig_end],
                        kind: SegKind::Code,
                        token_id: TOK_NUM,
                        lm_unigram: lm_u,
                        channel_adj: ch_a,
                        had_rollover: false,
                    });
                }
            }
        }

        let mut alnum_end = pos;
        while alnum_end < n && bytes[alnum_end].is_ascii_alphanumeric() {
            alnum_end += 1;
        }

        let max_en_end = (pos + 16).min(alnum_end);
        let is_v2_lex = lexicon.is_v2();
        let mut matched_known_en_at_pos = false;
        for end in (pos + 2)..=max_en_end {
            let sub = &lower[pos..end];
            let (en_opt, has_longer) = lexicon.lookup_english_and_has_longer_prefix(sub);

            if let Some(it) = en_opt {
                let is_whole_delimited = (pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric())
                    && (end == n || !bytes[end].is_ascii_alphanumeric());
                let raw_sub = &raw[pos..end];
                let has_upper = raw_sub.bytes().any(|b| b.is_ascii_uppercase());
                let len = end - pos;
                let is_cli = (it.flags & FLAG_TECH_CLI) != 0;
                let is_canon = self.syllables.is_canonical(sub);
                let is_inline_acronym = COMMON_INLINE_EN_ACRONYMS.contains(&sub);
                let steals_ng_coda = pos > 0 && bytes[pos] == b'g' && bytes[pos - 1] == b'n';

                // Inside unbroken lowercase Chinese streams (`!is_whole_delimited` && `!has_upper`),
                // allow curated Tech/CLI terms, curated everyday non-pinyin acronyms, and
                // frequent in-lexicon English words that cannot decompose into Mandarin pinyin
                // or single-syllable rollovers (`google`, `minecraft`, `online`, `sketch`, `john`).
                let skip = if !is_whole_delimited && !has_upper {
                    if len <= 2 {
                        !((is_cli && (!is_canon || sub == "ai")) || is_inline_acronym)
                    } else {
                        let is_safe_general_en = len >= 4
                            && !is_canon
                            && !steals_ng_coda
                            && !self.is_standard_mandarin_pinyin_seq(sub)
                            && !self.matches_single_pinyin_or_rollover(sub, &mut scratch.rollover_tmp)
                            && it.log_prob
                                >= if len >= 6 {
                                    -12.5
                                } else if len == 5 {
                                    -10.8
                                } else {
                                    -9.2
                                };
                        !((is_cli && !is_canon)
                            || (is_inline_acronym && !steals_ng_coda)
                            || is_safe_general_en)
                    }
                } else {
                    false
                };

                if !skip {
                    matched_known_en_at_pos = true;
                    let surface: &'a str = if !auto_capitalize_english
                        || has_upper
                        || (is_whole_delimited && it.word == "HEAD")
                    {
                        raw_sub
                    } else {
                        it.word
                    };

                    let mut chan_adj = 0.0f32;
                    if is_whole_delimited && !is_canon {
                        chan_adj += 1.6;
                    } else if !is_whole_delimited {
                        if sub == "ai" {
                            // Keep `ai` balanced against `爱`: let Kneser-Ney + Char-Hybrid LM decide!
                            chan_adj += if is_v2_lex { 0.15 } else { 0.35 };
                        } else if !is_canon {
                            if is_v2_lex {
                                if is_cli {
                                    chan_adj += if len >= 3 { 0.85 } else { 0.70 };
                                } else if is_inline_acronym {
                                    chan_adj += 0.25;
                                } else {
                                    chan_adj += -0.25;
                                }
                            } else if len >= 3 {
                                chan_adj += if is_cli { 1.75 } else { 1.35 };
                            } else if is_cli && len == 2 {
                                chan_adj += 2.25;
                            }
                        }
                    }

                    out.push(Edge {
                        end_pos: end,
                        text: surface,
                        kind: SegKind::English,
                        token_id: it.token_id,
                        lm_unigram: it.log_prob,
                        channel_adj: chan_adj,
                        had_rollover: false,
                    });
                }
            }

            if !has_longer {
                break;
            }
        }

        if n <= 80 && !(pos > 0 && bytes[pos] == b'g' && bytes[pos - 1] == b'n') {
            let rem_alpha = word_end.saturating_sub(pos);
            let first_b = lower.as_bytes()[pos];
            if rem_alpha >= 2
                && matches!(
                    first_b,
                    b'a' | b'b'
                        | b'c'
                        | b'd'
                        | b'e'
                        | b'g'
                        | b'h'
                        | b'i'
                        | b'k'
                        | b'm'
                        | b'n'
                        | b'o'
                        | b'p'
                        | b's'
                        | b'u'
                        | b'v'
                        | b'w'
                        | b'x'
                )
            {
                for &(key, display, lp) in CURATED_EXTRA_INLINE_EN {
                    if key.as_bytes()[0] != first_b {
                        continue;
                    }
                    let klen = key.len();
                    if klen <= rem_alpha && &lower[pos..pos + klen] == key {
                        if lexicon.lookup_english(key).is_none() {
                            let end = pos + klen;
                            let raw_sub = &raw[pos..end];
                            let has_upper = raw_sub.bytes().any(|b| b.is_ascii_uppercase());
                            let surface: &'a str = if !auto_capitalize_english || has_upper {
                                raw_sub
                            } else {
                                display
                            };
                            let ch_adj = if key == "nba" { -0.8 } else { 0.25 };
                            out.push(Edge {
                                end_pos: end,
                                text: surface,
                                kind: SegKind::English,
                                token_id: TOK_UNK_EN,
                                lm_unigram: lp,
                                channel_adj: ch_adj,
                                had_rollover: false,
                            });
                            matched_known_en_at_pos = true;
                        }
                    }
                }
            }
        }

        // 6. Unknown ASCII identifier fallback (whole word OR mid-sentence PascalCase tech token like `wozaiyongCursor`)
        if word_end > pos {
            let is_whole = (pos == 0 || !bytes[pos - 1].is_ascii_alphabetic())
                && (word_end == n || !bytes[word_end].is_ascii_alphabetic());
            let is_camel_start = pos > 0
                && bytes[pos].is_ascii_uppercase()
                && bytes[pos - 1].is_ascii_lowercase();
            if is_whole {
                let raw_w = &raw[pos..word_end];
                let len = raw_w.len() as f32;
                let has_upper = raw_w.bytes().any(|b| b.is_ascii_uppercase());
                let is_mixed_cn_cap =
                    has_upper && self.looks_like_mixed_cn_with_cap_tech(raw_w, &lower[pos..word_end], lexicon);
                let is_en_pref = raw_w.len() >= 3 && lexicon.has_common_english_prefix(&lower[pos..word_end]);
                let penalty = if has_upper && !is_mixed_cn_cap {
                    -2.5 - 0.8 * len
                } else if is_en_pref {
                    -3.5 - 2.6 * len
                } else {
                    -8.0 - 3.2 * len
                };
                out.push(Edge {
                    end_pos: word_end,
                    text: raw_w,
                    kind: SegKind::English,
                    token_id: TOK_UNK_EN,
                    lm_unigram: 0.0,
                    channel_adj: penalty,
                    had_rollover: false,
                });
            } else if is_camel_start && !matched_known_en_at_pos && word_end - pos <= 12 {
                // Unknown capitalized tech word at tail (`wozaiyongCursor`, `wozaiyongVue`, `wozaiyongGhostty`)
                let slice = &raw[pos..word_end];
                out.push(Edge {
                    end_pos: word_end,
                    text: slice,
                    kind: SegKind::English,
                    token_id: TOK_UNK_EN,
                    lm_unigram: -9.5,
                    channel_adj: -0.5,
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
            lm_unigram: 0.0,
            channel_adj: -14.5,
            had_rollover: false,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_chinese_phrases<'a>(
        &self,
        lower: &str,
        phrase_start: usize,
        pos: usize,
        depth: usize,
        rollovers_used: usize,
        abbrevs_used: usize,
        fuzzies_used: usize,
        accum_penalty: f32,
        last_committed_kind: SegKind,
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

        // Always rank exact canonical syllables ahead of rollover/bounce/abbrev/fuzzy variants so
        // real exact syllables are never evicted by `branch_cap`.
        scratch.matches[depth].sort_by(|a, b| {
            let exact_a = !a.is_transposed && !a.is_abbrev && !a.is_fuzzy;
            let exact_b = !b.is_transposed && !b.is_abbrev && !b.is_fuzzy;
            exact_b.cmp(&exact_a).then_with(|| {
                let sa = (a.end_pos - pos) as f32 * 0.45 + a.penalty;
                let sb = (b.end_pos - pos) as f32 * 0.45 + b.penalty;
                sb.total_cmp(&sa)
            })
        });
        let branch_cap = if depth == 0 { 10 } else { 6 }.min(match_count);
        let prev_len = scratch.canon_buf.len();
        let total_n = lower.len();

        for idx in 0..branch_cap {
            let m = scratch.matches[depth][idx];
            if fuzzies_used > 0 && (m.is_transposed || m.is_abbrev) {
                continue;
            }
            // Never treat an exact curated Tech/CLI English token (`main`, `clang`, `align`, `train`)
            // OR any standalone exact English word (`pain`, `luna`, `tuna`, `tina`) as a rollover typo.
            if m.is_transposed && !m.is_abbrev {
                let raw_slice = &lower[pos..m.end_pos];
                if let Some(en) = lexicon.lookup_english(raw_slice) {
                    let is_standalone = pos == 0 && m.end_pos == total_n;
                    if en.is_tech_cli() || is_standalone {
                        continue;
                    }
                }
            }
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
            let max_items = match new_depth {
                1 => 16,
                2 => 8,
                _ => 6,
            };
            let has_longer = lexicon.lookup_exact_and_has_longer_prefix(
                &scratch.canon_buf,
                max_items,
                &mut scratch.lex_tmp,
            );

            // Single-consonant dropped-vowel expansions are strictly restricted to
            // genuine multi-syllable dictionary words (new_depth >= 2).
            let enforce_syl_count = lower.contains('\'');
            if !(new_depth == 1 && next_abbrev > 0) && !(new_depth == 1 && fuzzies_used > 0) {
                for &it in &scratch.lex_tmp {
                    if !it.is_chinese()
                        || (enforce_syl_count && (it.syllable_count as usize) != new_depth)
                    {
                        continue;
                    }
                    let rollover_phrase_adj = if next_roll > 0 && new_depth >= 2 {
                        0.55
                    } else {
                        0.0
                    };
                    let phrase_cohesion = if fuzzies_used == 0 && new_depth >= 2 {
                        0.45 * ((it.syllable_count.saturating_sub(1)) as f32)
                    } else {
                        0.0
                    };
                    let (word_uni_lp, reading_pen) =
                        lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                    out.push(Edge {
                        end_pos: m.end_pos,
                        text: it.word,
                        kind: SegKind::Chinese,
                        token_id: it.token_id,
                        lm_unigram: word_uni_lp,
                        channel_adj: next_pen + rollover_phrase_adj + phrase_cohesion + reading_pen,
                        had_rollover: next_roll > 0 || fuzzies_used > 0,
                    });
                }
            }

            // Trailing incomplete syllable prefix completion at the active right edge of input
            // (e.g. `woxianz` -> `我现在`, `woxianza` -> `我现在`, `xianz` -> `现在`, `wom` -> `我们`,
            // `shenm` -> `什么`, `bush` -> `不是`, `shuruf` -> `输入法`, `kene` -> `可能`, `rugu` -> `如果`).
            if total_n <= 80
                && !enforce_syl_count
                && new_depth >= 1
                && new_depth < MAX_PHRASE_SYLS
                && next_roll <= 1
                && next_abbrev == 0
                && fuzzies_used == 0
                && !(phrase_start == 0 && is_english_protected_abbr(lower))
                && m.end_pos < total_n
                && total_n - m.end_pos <= 5
                && has_longer
                && lower[m.end_pos..]
                    .bytes()
                    .all(|b| b.is_ascii_lowercase())
            {
                let tail = &lower[m.end_pos..];
                let tail_is_canon = self.syllables.is_canonical(tail);
                if !(tail.len() >= 3 && tail_is_canon) {
                    scratch.tail_buf.clear();
                    scratch.tail_buf.push_str(&scratch.canon_buf);
                    scratch.tail_buf.push_str(tail);
                    lexicon.lookup_chinese_tail_completion(
                        &scratch.tail_buf,
                        (new_depth + 1) as u8,
                        tail,
                        &self.syllables,
                        6,
                        &mut scratch.tail_tmp,
                    );
                    if !scratch.tail_tmp.is_empty() {
                        let tail_pen = if tail_is_canon { -1.85 } else { -0.95 };
                        let standalone_en_conflict = phrase_start == 0
                            && last_committed_kind != SegKind::Chinese
                            && (lexicon
                                .lookup_english(lower)
                                .map(|e| e.is_tech_cli() || e.log_prob >= -9.6)
                                .unwrap_or(false)
                                || lexicon.has_common_english_prefix(lower));
                        for &it in &scratch.tail_tmp {
                            let (word_uni_lp, reading_pen) =
                                lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                            if standalone_en_conflict && word_uni_lp < -9.2 {
                                continue;
                            }
                            let tail_cohesion =
                                0.45 * ((it.syllable_count.saturating_sub(1)) as f32);
                            out.push(Edge {
                                end_pos: total_n,
                                text: it.word,
                                kind: SegKind::Chinese,
                                token_id: it.token_id,
                                lm_unigram: word_uni_lp,
                                channel_adj: next_pen + tail_pen + tail_cohesion + reading_pen,
                                had_rollover: next_roll > 0,
                            });
                        }
                    }
                }
            }

            let max_d = if fuzzies_used > 0 { 3 } else { MAX_PHRASE_SYLS };
            if new_depth < max_d && has_longer {
                // Step cleanly across explicit apostrophe pinyin separators (`xi'an -> 西安`, `tian'an'men -> 天安门`)
                let next_pos = if m.end_pos < total_n && lower.as_bytes()[m.end_pos] == b'\'' {
                    m.end_pos + 1
                } else {
                    m.end_pos
                };
                self.expand_chinese_phrases(
                    lower,
                    phrase_start,
                    next_pos,
                    new_depth,
                    next_roll,
                    next_abbrev,
                    fuzzies_used,
                    next_pen,
                    last_committed_kind,
                    lexicon,
                    scratch,
                    out,
                );
            }

            // Targeted sub-millisecond Mandarin fuzzy pinyin (`surufa -> 输入法`, `zege -> 这个`, `senme -> 什么`):
            // at most 1 fuzzy syllable inside 2..=3 syllable dictionary words on interactive inputs (`n <= 36`).
            if total_n <= 36
                && (total_n <= 20 || idx < 4)
                && !enforce_syl_count
                && fuzzies_used == 0
                && next_roll == 0
                && next_abbrev == 0
                && !m.is_transposed
                && !m.is_abbrev
                && depth <= 1
            {
                for &(f_canon, f_pen) in self.syllables.fuzzy_fixes(m.canonical) {
                    scratch.canon_buf.truncate(prev_len);
                    scratch.canon_buf.push_str(f_canon);
                    scratch.lex_tmp.clear();
                    let f_has_longer = lexicon.lookup_exact_and_has_longer_prefix(
                        &scratch.canon_buf,
                        6,
                        &mut scratch.lex_tmp,
                    );
                    if new_depth >= 2 {
                        for &it in &scratch.lex_tmp {
                            if !it.is_chinese() {
                                continue;
                            }
                            let (word_uni_lp, reading_pen) =
                                lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                            out.push(Edge {
                                end_pos: m.end_pos,
                                text: it.word,
                                kind: SegKind::Chinese,
                                token_id: it.token_id,
                                lm_unigram: word_uni_lp,
                                channel_adj: accum_penalty + f_pen + reading_pen,
                                had_rollover: true,
                            });
                        }
                    }
                    if new_depth < 3 && f_has_longer && m.end_pos < total_n {
                        self.expand_chinese_phrases(
                            lower,
                            phrase_start,
                            m.end_pos,
                            new_depth,
                            0,
                            0,
                            1,
                            accum_penalty + f_pen,
                            last_committed_kind,
                            lexicon,
                            scratch,
                            out,
                        );
                    }
                }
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

fn encode_segments_for_char_lm(lm: &MicroLm, segs: &[DecodedSegment], out: &mut Vec<u16>) {
    out.clear();
    let has_cn = segs.iter().any(|s| s.kind == SegKind::Chinese);
    for (idx, seg) in segs.iter().enumerate() {
        match seg.kind {
            SegKind::Space => {}
            SegKind::Chinese => {
                for ch in seg.text.chars() {
                    out.push(lm.encode_char(ch));
                }
            }
            SegKind::English | SegKind::Code | SegKind::RawFallback => {
                // Skip trailing 1-2 char incomplete pinyin onset fallback (`4c`) so Micro-LM
                // scores the clean Chinese prefix instead of penalizing an unfinished consonant.
                if has_cn
                    && idx + 1 == segs.len()
                    && seg.kind == SegKind::Code
                    && seg.token_id == TOK_UNK_EN
                    && seg.raw_span.1.saturating_sub(seg.raw_span.0) <= 2
                {
                    continue;
                }
                if !seg.text.is_empty() {
                    let mut tok = lm.encode_en_word(&seg.text);
                    if tok == TOK_UNK_EN && seg.token_id == TOK_NUM {
                        tok = TOK_NUM;
                    }
                    out.push(tok);
                }
            }
        }
    }
}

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

#[inline]
fn fnv1a_extend(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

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
            if seg.text == " " && !out.is_empty() && !out.ends_with(' ') {
                // Preserve spaces that the user explicitly typed.
                out.push(' ');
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
