//! Deterministic Byte-Span Lattice Skeleton + End-to-End Neural Lattice Scorer (`DMITMLM3`).
//!
//! Architectural split:
//!   1. **Skeleton** (100% deterministic): Lexicon Trie + biomechanical rollover/bounce/vowel-drop/fuzzy
//!      automaton + right-edge partial completion + non-pinyin inline English & alphanumeric code
//!      span proposal with exact `(raw_start..raw_end)` byte alignment and instant `user_boosts`.
//!   2. **Brain** (100% learned): Stage-1 `EdgeTransitionNet` scores every edge across all 5
//!      predecessor kinds inside the O(N) Viterbi beam; Stage-2 `PathRerankNet` fuses path-level
//!      observables with Prefix-Trie AVX2 2-layer Char+EN GRU sequence statistics.

use crate::lexicon::{LexItem, Lexicon, FLAG_TECH_CLI, TOK_BOS, TOK_NUM, TOK_UNK_CN, TOK_UNK_EN};
use crate::microlm::{GruState, MicroLm, SeqLmStats};
use crate::scorer::{
    ef, pf, EdgeFeat, NeuralLatticeScorer, PathFeat, NUM_EDGE_FEATS, NUM_KINDS,
};
use crate::syllable::{trailing_onset_common_chars, SyllableAutomaton, SyllableEdit, SyllableMatch};
use std::collections::{HashMap, HashSet};

const MAX_PHRASE_SYLS: usize = 6;
const MAX_DECODE_BYTES: usize = 220;
const LAUGH_12: &str = "哈哈哈哈哈哈哈哈哈哈哈哈";

/// High-frequency short English stopwords & developer acronyms that must NEVER be hijacked by jianpin.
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

/// Curated everyday non-pinyin English acronyms allowed inside unbroken zero-shift mixed streams.
const COMMON_INLINE_EN_ACRONYMS: &[&str] = &[
    "vs", "vip", "ppt", "pdf", "ktv", "bbc", "cbs", "cms", "ceo", "cfo", "cto", "coo", "usb",
    "ssd", "hdd", "nvme", "hlsl", "glsl", "wgsl", "nfc", "led", "lcd", "oled", "hdmi", "rgb",
    "fps", "bgm", "dlc", "rpg", "kpl", "ign", "dmp", "garp", "bmt", "sti", "cfb", "acc", "iso",
    "aptech", "the", "xbox", "steam", "excel",
];

/// Supplementary everyday bilingual English words & acronyms not present in `en.dict.yaml`.
/// Pure lexical supplement (zero magic float scores); scored by `NeuralLatticeScorer`.
const CURATED_EXTRA_INLINE_EN: &[(&str, &str)] = &[
    ("vs", "vs"),
    ("pc", "PC"),
    ("oa", "OA"),
    ("ktv", "KTV"),
    ("bbc", "BBC"),
    ("cnn", "CNN"),
    ("cbs", "CBS"),
    ("cms", "CMS"),
    ("ceo", "CEO"),
    ("cfo", "CFO"),
    ("cto", "CTO"),
    ("coo", "COO"),
    ("vip", "VIP"),
    ("ppt", "PPT"),
    ("pdf", "PDF"),
    ("usb", "USB"),
    ("ssd", "SSD"),
    ("hdd", "HDD"),
    ("nvme", "NVMe"),
    ("hlsl", "HLSL"),
    ("glsl", "GLSL"),
    ("wgsl", "WGSL"),
    ("nfc", "NFC"),
    ("hdmi", "HDMI"),
    ("oled", "OLED"),
    ("wifi", "WiFi"),
    ("ipad", "iPad"),
    ("iphone", "iPhone"),
    ("airpods", "AirPods"),
    ("macbook", "MacBook"),
    ("minecraft", "Minecraft"),
    ("excel", "Excel"),
    ("steam", "Steam"),
    ("xbox", "Xbox"),
    ("chatgpt", "ChatGPT"),
    ("openai", "OpenAI"),
    ("deepseek", "DeepSeek"),
    ("kpl", "KPL"),
    ("ign", "IGN"),
    ("dmp", "DMP"),
    ("cfb", "cfb"),
    ("nba", "NBA"),
    ("iv", "IV"),
    ("av", "AV"),
    ("garp", "GARP"),
    ("bmt", "BMT"),
];

/// Pure conversational jianpin membership list (zero hardcoded float scores);
/// marks `ef::IS_COLLOQ_ABBR = 1.0` so `NeuralLatticeScorer` learns its exact prior.
const COLLOQUIAL_JIANPIN: &[(&str, &str)] = &[
    ("nh", "你好"),
    ("hh", "哈哈"),
    ("hhh", "哈哈哈"),
    ("hhhh", "哈哈哈哈"),
    ("hhhhh", "哈哈哈哈哈"),
    ("nb", "牛逼"),
    ("awsl", "啊我死了"),
    ("xswl", "笑死我了"),
    ("yyds", "永远的神"),
    ("tql", "太强了"),
    ("nsdd", "你说得对"),
    ("bzd", "不知道"),
    ("wsm", "为什么"),
    ("zml", "怎么了"),
    ("zmy", "怎么样"),
    ("mwt", "没问题"),
    ("bhys", "不好意思"),
    ("xx", "谢谢"),
    ("hd", "好的"),
    ("dbq", "对不起"),
    ("mgx", "没关系"),
    ("thl", "太好了"),
    ("bkn", "不可能"),
    ("cbd", "差不多"),
    ("ms", "没事"),
    ("wx", "微信"),
    ("zfb", "支付宝"),
    ("srf", "输入法"),
    ("sm", "什么"),
    ("dm", "代码"),
    ("dn", "电脑"),
    ("jj", "解决"),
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
#[repr(u8)]
pub enum SegKind {
    Chinese = 0,
    English = 1,
    Code = 2,
    Space = 3,
    RawFallback = 4,
}

impl SegKind {
    #[inline]
    pub fn as_index(self) -> usize {
        self as usize
    }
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
    /// Retained for API/legacy-V2 compatibility; `DMITMLM3` uses `PathRerankNet` directly.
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

/// Compact per-segment reference exported by `dump_training_lattice` so PyTorch replays
/// Stage-1 `EdgeTransitionNet` and Stage-2 `PathRerankNet` bit-for-bit.
#[derive(Clone, Copy, Debug)]
pub struct DumpStep {
    pub edge_idx: u16,
    pub prev_kind: u8,
    pub kn_delta: f32,
}

/// One competing candidate path inside a `LatticeDump`.
#[derive(Clone, Debug)]
pub struct LatticeDumpPath {
    pub text: String,
    pub is_raw_ascii: bool,
    pub steps: Vec<DumpStep>,
    /// `PathFeat[32..48]` (16 path-level & GRU stats scalars).
    pub tail_feats: [f32; 16],
}

/// Complete lattice feature dump for a single training query.
#[derive(Clone, Debug)]
pub struct LatticeDump {
    pub unique_edges: Vec<EdgeFeat>,
    pub paths: Vec<LatticeDumpPath>,
}

/// Compact structural edit counts accumulated along a multi-syllable Chinese phrase.
#[derive(Clone, Copy, Default)]
struct EditCounts {
    counts: [u8; 9],
}

impl EditCounts {
    #[inline]
    fn with_edit(mut self, edit: SyllableEdit) -> Self {
        self.counts[edit as usize] = self.counts[edit as usize].saturating_add(1);
        self
    }

    #[inline]
    fn fill_edge_feat(&self, f: &mut EdgeFeat) {
        f.v[ef::N_EXACT_SYL] = (self.counts[SyllableEdit::Exact as usize] as f32) / 4.0;
        f.v[ef::N_UMLAUT_ALIAS] = self.counts[SyllableEdit::UmlautAlias as usize] as f32;
        f.v[ef::N_ROLLOVER_HOT] = self.counts[SyllableEdit::RolloverHot as usize] as f32;
        f.v[ef::N_ROLLOVER_COLD] = self.counts[SyllableEdit::RolloverCold as usize] as f32;
        f.v[ef::N_ROLLOVER_CANON] = self.counts[SyllableEdit::RolloverCanon as usize] as f32;
        f.v[ef::N_DOUBLE_TAP] = self.counts[SyllableEdit::DoubleTap as usize] as f32;
        f.v[ef::N_VOWEL_DROP] = self.counts[SyllableEdit::VowelDropAbbrev as usize] as f32;
        f.v[ef::N_FUZZY_RETRO] = self.counts[SyllableEdit::FuzzyRetroflex as usize] as f32;
        f.v[ef::N_FUZZY_NASAL] = self.counts[SyllableEdit::FuzzyNasal as usize] as f32;
    }
}

/// Compact cache-line-friendly arena node borrowing `&'a str` from `raw_input` or `Lexicon`.
struct LatticeNode<'a> {
    prev: i32,
    score: f32,
    stage1_no_boost: f32,
    channel_sum: f32,
    kn_total_lp: f32,
    kn_delta_sum: f32,
    kn_delta_step: f32,
    prev_kind_step: SegKind,
    surface_hash: u64,
    last_tok: u16,
    last_kind: SegKind,
    had_rollover: bool,
    raw_start: usize,
    raw_end: usize,
    kind: SegKind,
    token_id: u16,
    text: &'a str,
    edge_feat_id: u32,
}

#[derive(Clone, Copy, Debug)]
struct Edge<'a> {
    end_pos: usize,
    text: &'a str,
    kind: SegKind,
    token_id: u16,
    raw_uni_lp: f32,
    has_lex_uni: bool,
    had_rollover: bool,
    feat: EdgeFeat,
}

struct HypItem {
    cand: Candidate,
    fid: i32,
    path_feat: PathFeat,
    lm_seq: Vec<u16>,
    user_boost_total: f32,
    out_chars_total: usize,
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
    default_scorer: NeuralLatticeScorer,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            syllables: SyllableAutomaton::new(),
            default_scorer: NeuralLatticeScorer::bootstrap_init(),
        }
    }

    pub fn syllable_automaton(&self) -> &SyllableAutomaton {
        &self.syllables
    }

    #[inline]
    fn active_scorer<'s>(&'s self, microlm: Option<&'s MicroLm>) -> &'s NeuralLatticeScorer {
        microlm
            .and_then(|m| m.neural_scorer())
            .unwrap_or(&self.default_scorer)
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
                .filter(|m| !m.is_abbrev())
                .min_by(|a, b| {
                    a.edit
                        .structural_rank()
                        .cmp(&b.edit.structural_rank())
                        .then_with(|| (b.end_pos - pos).cmp(&(a.end_pos - pos)))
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

    /// Run the exact production Viterbi Lattice Skeleton + Stage-1 & Stage-2 feature extraction
    /// and return deduplicated edges + competing paths for discriminative PyTorch training.
    #[allow(clippy::too_many_arguments)]
    pub fn dump_training_lattice<'a>(
        &self,
        raw_input: &'a str,
        lexicon: &'a Lexicon,
        microlm: Option<&MicroLm>,
        last_word_tok: u16,
        last_committed_kind: SegKind,
        lm_context_tokens: &[u16],
        cfg: &DecodeConfig,
        max_paths: usize,
    ) -> LatticeDump {
        let empty_boosts = HashMap::new();
        let (arena, edge_feat_arena, unique_hyps, _) = self.run_lattice_core(
            raw_input,
            lexicon,
            microlm,
            last_word_tok,
            last_committed_kind,
            lm_context_tokens,
            &empty_boosts,
            cfg,
            max_paths.min(24),
        );

        let mut unique_edges: Vec<EdgeFeat> = Vec::with_capacity(64);
        let mut edge_map: HashMap<[u32; NUM_EDGE_FEATS], u16> = HashMap::with_capacity(64);
        let mut paths = Vec::with_capacity(unique_hyps.len());

        for h in &unique_hyps {
            let mut steps = Vec::new();
            let mut cur = h.fid;
            while cur > 0 {
                let node = &arena[cur as usize];
                if node.kind != SegKind::Space {
                    let ef = &edge_feat_arena[node.edge_feat_id as usize];
                    let mut key = [0u32; NUM_EDGE_FEATS];
                    for i in 0..NUM_EDGE_FEATS {
                        key[i] = ef.v[i].to_bits();
                    }
                    let eidx = if let Some(&idx) = edge_map.get(&key) {
                        idx
                    } else {
                        let idx = unique_edges.len() as u16;
                        unique_edges.push(*ef);
                        edge_map.insert(key, idx);
                        idx
                    };
                    steps.push(DumpStep {
                        edge_idx: eidx,
                        prev_kind: node.prev_kind_step.as_index() as u8,
                        kn_delta: node.kn_delta_step,
                    });
                }
                cur = node.prev;
            }
            steps.reverse();
            let mut tail_feats = [0.0f32; 16];
            tail_feats.copy_from_slice(&h.path_feat.v[32..48]);
            paths.push(LatticeDumpPath {
                text: h.cand.text.clone(),
                is_raw_ascii: h.cand.is_raw_ascii,
                steps,
                tail_feats,
            });
        }

        LatticeDump {
            unique_edges,
            paths,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lattice_core<'a>(
        &self,
        raw_input: &'a str,
        lexicon: &'a Lexicon,
        microlm: Option<&MicroLm>,
        last_word_tok: u16,
        last_committed_kind: SegKind,
        lm_context_tokens: &[u16],
        user_boosts: &HashMap<String, f32>,
        cfg: &DecodeConfig,
        rescore_cap_override: usize,
    ) -> (Vec<LatticeNode<'a>>, Vec<EdgeFeat>, Vec<HypItem>, bool) {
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
        let scorer = self.active_scorer(microlm);

        // O(N) backward tiling DP (`< 1 us`): true at `i` iff `lower[i..n]` can be tiled
        // cleanly by standard Mandarin syllables, in-lexicon English words, or numeric runs.
        // Gates OOV inline English bridging so clean Chinese and known mixed CN+EN pay 0 overhead!
        let mut can_tile = [true; 84];
        let use_tiling = n <= 80 && !input.contains(' ');
        if use_tiling {
            for v in &mut can_tile[..n] {
                *v = false;
            }
            can_tile[n] = true;
            for i in (0..n).rev() {
                if !bytes[i].is_ascii_alphabetic() {
                    let mut end = i + 1;
                    while end < n && !bytes[end].is_ascii_alphabetic() {
                        end += 1;
                    }
                    if can_tile[end] {
                        can_tile[i] = true;
                        continue;
                    }
                } else {
                    let max_syl = (i + 6).min(n);
                    let mut ok = false;
                    for end in (i + 1)..=max_syl {
                        if !bytes[end - 1].is_ascii_alphabetic() {
                            break;
                        }
                        if end == i + 1
                            && i > 0
                            && ((lower.as_bytes()[i] == b'o' && lower.as_bytes()[i - 1] == b'o')
                                || (lower.as_bytes()[i] == b'e'
                                    && lower.as_bytes()[i - 1] == b'e'))
                        {
                            continue;
                        }
                        if can_tile[end] && self.syllables.is_standard_syllable(&lower[i..end]) {
                            ok = true;
                            break;
                        }
                    }
                    if !ok {
                        let max_en = (i + 16).min(n);
                        for end in (i + 2)..=max_en {
                            if !bytes[end - 1].is_ascii_alphanumeric() {
                                break;
                            }
                            let (en_opt, has_longer) =
                                lexicon.lookup_english_and_has_longer_prefix(&lower[i..end]);
                            if en_opt.is_some() && can_tile[end] {
                                ok = true;
                                break;
                            }
                            if !has_longer {
                                break;
                            }
                        }
                    }
                    can_tile[i] = ok;
                }
            }
        }

        let beam_width: usize = if n > 80 {
            6
        } else if n > 24 {
            24
        } else {
            20
        };
        let rescore_cap: usize = if n > 80 {
            6
        } else {
            rescore_cap_override.max(12)
        };

        let mut edge_feat_arena: Vec<EdgeFeat> = Vec::with_capacity(n * 16 + 16);
        edge_feat_arena.push(EdgeFeat::default());

        let mut arena: Vec<LatticeNode<'a>> = Vec::with_capacity(n * 28 + 16);
        arena.push(LatticeNode {
            prev: -1,
            score: 0.0,
            stage1_no_boost: 0.0,
            channel_sum: 0.0,
            kn_total_lp: 0.0,
            kn_delta_sum: 0.0,
            kn_delta_step: 0.0,
            prev_kind_step: SegKind::Space,
            surface_hash: 0xcbf29ce484222325u64,
            last_tok: last_word_tok,
            last_kind: last_committed_kind,
            had_rollover: false,
            raw_start: 0,
            raw_end: 0,
            kind: SegKind::Space,
            token_id: TOK_BOS,
            text: "",
            edge_feat_id: 0,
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

            let has_active_cn_pred = active_hyps
                .iter()
                .any(|&id| arena[id as usize].last_kind == SegKind::Chinese);

            edges_buf.clear();
            self.collect_edges_at(
                input,
                &lower,
                pos,
                last_committed_kind,
                has_active_cn_pred,
                use_tiling,
                &can_tile,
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

                // Stage-1 Neural Edge & Transition MLP evaluated ONCE per edge across all 5 prev_kinds (~40 ns)
                let (base_scores, kn_scales) = if edge.kind == SegKind::Space {
                    ([0.0f32; NUM_KINDS], [0.0f32; NUM_KINDS])
                } else {
                    scorer.score_edge(&edge.feat)
                };
                let edge_feat_id = if edge.kind == SegKind::Space {
                    0u32
                } else {
                    let id = edge_feat_arena.len() as u32;
                    edge_feat_arena.push(edge.feat);
                    id
                };

                // (prev_id, total_score, no_boost_score, channel_sum, kn_total_lp, kn_delta_sum, kn_delta_step, prev_kind_step, next_tok, next_kind, had_roll)
                let mut top_preds: [(i32, f32, f32, f32, f32, f32, f32, SegKind, u16, SegKind, bool); 4] =
                    [(
                        -1,
                        f32::NEG_INFINITY,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        SegKind::Space,
                        0,
                        SegKind::Space,
                        false,
                    ); 4];
                let mut top_len = 0usize;

                for &hyp_id in &active_hyps {
                    let hyp = &arena[hyp_id as usize];
                    let pk_idx = hyp.last_kind.as_index();

                    let (step_kn_lp, step_kn_delta) = if edge.kind == SegKind::Space {
                        (0.0, 0.0)
                    } else if !edge.has_lex_uni {
                        (edge.feat.v[ef::WORD_UNI_LP] * 10.0, 0.0)
                    } else if is_v2_lex {
                        let kn_lp =
                            lexicon.kn_bigram_log_prob(hyp.last_tok, edge.token_id, edge.raw_uni_lp);
                        (kn_lp, kn_lp - edge.raw_uni_lp)
                    } else {
                        let bonus = lexicon.bigram_bonus(hyp.last_tok, edge.token_id);
                        (edge.raw_uni_lp + bonus, bonus)
                    };

                    let step_channel = if edge.kind == SegKind::Space {
                        0.0
                    } else {
                        base_scores[pk_idx]
                    };
                    let step_neural = if edge.kind == SegKind::Space {
                        0.0
                    } else {
                        step_channel
                            + 10.0 * edge.feat.v[ef::WORD_UNI_LP]
                            + kn_scales[pk_idx] * step_kn_delta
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

                    let new_no_boost = hyp.stage1_no_boost + step_neural;
                    let new_channel = hyp.channel_sum + step_channel;
                    let new_score = hyp.score + step_neural + u_boost;
                    let new_kn_total = hyp.kn_total_lp + step_kn_lp;
                    let new_kn_delta = hyp.kn_delta_sum + step_kn_delta;

                    let cand = (
                        hyp_id,
                        new_score,
                        new_no_boost,
                        new_channel,
                        new_kn_total,
                        new_kn_delta,
                        step_kn_delta,
                        hyp.last_kind,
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

                for &(
                    prev_id,
                    new_score,
                    new_no_boost,
                    new_channel,
                    new_kn_total,
                    new_kn_delta,
                    step_kn_delta,
                    prev_kind_step,
                    next_tok,
                    next_kind,
                    had_roll,
                ) in &top_preds[..top_len]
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
                        stage1_no_boost: new_no_boost,
                        channel_sum: new_channel,
                        kn_total_lp: new_kn_total,
                        kn_delta_sum: new_kn_delta,
                        kn_delta_step: step_kn_delta,
                        prev_kind_step,
                        surface_hash: next_hash,
                        last_tok: next_tok,
                        last_kind: next_kind,
                        had_rollover: had_roll,
                        raw_start: pos,
                        raw_end: edge.end_pos,
                        kind: edge.kind,
                        token_id: edge.token_id,
                        text: edge.text,
                        edge_feat_id,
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

        let mut unique_hyps: Vec<HypItem> = Vec::with_capacity(rescore_cap);
        let mut dedup_texts: HashSet<String> = HashSet::with_capacity(rescore_cap * 2);
        let lm_is_char_hybrid = microlm.map(|m| m.is_char_hybrid()).unwrap_or(false);
        let has_context = if !lm_context_tokens.is_empty() {
            1.0f32
        } else {
            0.0f32
        };

        for fid in final_ids {
            if unique_hyps.len() >= rescore_cap {
                break;
            }
            let fnode = &arena[fid as usize];
            let (segs, mut path_feat, num_segs, num_switches, all_chinese, out_chars_total) =
                backtrack_segments_and_feats(&arena, &edge_feat_arena, fid);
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

            path_feat.v[pf::STAGE1_SCORE] = fnode.channel_sum / 10.0;
            path_feat.v[pf::KN_TOTAL_LP] = fnode.kn_total_lp / 10.0;
            path_feat.v[pf::KN_DELTA_SUM] = fnode.kn_delta_sum / 10.0;
            path_feat.v[pf::NUM_SEGMENTS] = (num_segs as f32) / 4.0;
            path_feat.v[pf::NUM_KIND_SWITCHES] = (num_switches as f32) / 4.0;
            path_feat.v[pf::HAS_CONTEXT] = has_context;
            path_feat.v[pf::IS_SINGLE_SEGMENT] = if num_segs == 1 { 1.0 } else { 0.0 };
            path_feat.v[pf::ALL_CHINESE] = if all_chinese && num_segs > 0 { 1.0 } else { 0.0 };
            path_feat.v[pf::ALL_ASCII] = if is_raw { 1.0 } else { 0.0 };

            let user_boost_total = fnode.score - fnode.stage1_no_boost;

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
                fid,
                path_feat,
                lm_seq,
                user_boost_total,
                out_chars_total,
            });
        }

        // Layer 2: Prefix-Trie AVX2 2-Layer Char+EN GRU stats + Stage-2 `PathRerankNet`
        let use_lm = microlm.is_some() && !looks_like_cli_or_code && n <= 80;
        if use_lm {
            if let Some(lm) = microlm {
                let mut st0: GruState = lm.initial_state();
                let ctx_max = if lm.is_char_hybrid() { 20 } else { 6 };
                let start = lm_context_tokens.len().saturating_sub(ctx_max);
                for &t in &lm_context_tokens[start..] {
                    if lm.is_char_hybrid() && t == TOK_UNK_EN {
                        continue;
                    }
                    st0 = lm.step(&st0, t);
                }

                let max_lm_len = if lm.is_char_hybrid() { 40 } else { 20 };
                let lm_cap: usize = if rescore_cap_override > 18 {
                    unique_hyps.len().min(24)
                } else if lm.is_char_hybrid() {
                    if n > 24 {
                        14
                    } else {
                        12
                    }
                } else {
                    unique_hyps.len()
                };
                let lm_margin: f32 = if rescore_cap_override > 18 {
                    40.0
                } else if n > 24 {
                    16.0
                } else {
                    14.0
                };
                let best_lattice = unique_hyps
                    .iter()
                    .filter(|h| h.lm_seq.as_slice() != [TOK_UNK_EN] && !h.lm_seq.is_empty())
                    .map(|h| h.cand.score)
                    .fold(f32::NEG_INFINITY, f32::max);

                let mut rescore_indices: Vec<usize> =
                    Vec::with_capacity(lm_cap.min(unique_hyps.len()));
                let mut seq_batch: Vec<Vec<u16>> =
                    Vec::with_capacity(lm_cap.min(unique_hyps.len()));
                let mut was_rescored = [false; 28];

                for (i, h) in unique_hyps.iter().enumerate() {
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
                    let mut lm_stats: Vec<SeqLmStats> = Vec::with_capacity(seq_batch.len());
                    lm.score_sequences_batch_stats(&st0, &seq_batch, &mut lm_stats);

                    let mut min_rescored = f32::INFINITY;
                    for (batch_idx, &hyp_idx) in rescore_indices.iter().enumerate() {
                        let h = &mut unique_hyps[hyp_idx];
                        let st = lm_stats[batch_idx];
                        let tl = (st.tok_len as f32).max(1.0);
                        h.path_feat.v[pf::GRU_SUM] = st.sum_lp / 10.0;
                        h.path_feat.v[pf::GRU_MEAN] = (st.sum_lp / tl) / 5.0;
                        h.path_feat.v[pf::GRU_MIN] = st.min_lp / 5.0;
                        h.path_feat.v[pf::GRU_FIRST] = st.first_lp / 5.0;
                        h.path_feat.v[pf::GRU_LAST] = st.last_lp / 5.0;
                        h.path_feat.v[pf::GRU_TOK_LEN] = (st.tok_len as f32) / 8.0;
                        h.path_feat.v[pf::CHAR_MINUS_TOK] =
                            ((h.out_chars_total as f32) - (st.tok_len as f32)) / 8.0;

                        if lm.is_char_hybrid() {
                            h.cand.score = scorer.score_path(&h.path_feat) + h.user_boost_total;
                        } else {
                            h.cand.score += 0.28 * st.sum_lp;
                        }
                        if h.cand.score < min_rescored {
                            min_rescored = h.cand.score;
                        }
                    }

                    // Score non-GRU-evaluated raw whole-word / fallback paths consistently via `PathRerankNet`
                    if lm.is_char_hybrid() && min_rescored.is_finite() {
                        for (i, h) in unique_hyps.iter_mut().enumerate() {
                            if i < was_rescored.len() && !was_rescored[i] {
                                if h.lm_seq.as_slice() == [TOK_UNK_EN] || h.lm_seq.is_empty() {
                                    h.cand.score =
                                        scorer.score_path(&h.path_feat) + h.user_boost_total;
                                } else {
                                    let gap = (best_lattice - h.cand.score).max(0.0);
                                    h.cand.score = h.cand.score.min(min_rescored - 0.5 - 0.1 * gap);
                                }
                            }
                        }
                    }
                } else if lm.is_char_hybrid() {
                    for h in &mut unique_hyps {
                        h.cand.score = scorer.score_path(&h.path_feat) + h.user_boost_total;
                    }
                }
            }
        }

        (arena, edge_feat_arena, unique_hyps, looks_like_cli_or_code)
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
        let scorer = self.active_scorer(microlm);

        let (_arena, _edge_feat_arena, mut unique_hyps, looks_like_cli_or_code) = self
            .run_lattice_core(
            input,
            lexicon,
            microlm,
            last_word_tok,
            last_committed_kind,
            lm_context_tokens,
            user_boosts,
            cfg,
            18,
        );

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

        // Apply full-key user history boosts (`"{lower}\t{text}"`) and inject learned custom phrases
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
                    if b > 0.0
                        && !target_txt.is_empty()
                        && !unique_hyps.iter().any(|h| h.cand.text == target_txt)
                    {
                        let is_ascii = target_txt.is_ascii();
                        unique_hyps.push(HypItem {
                            cand: Candidate {
                                text: target_txt.to_string(),
                                score: -6.0 + b,
                                is_raw_ascii: is_ascii,
                                had_rollover: false,
                                tokens: Vec::new(),
                                consumed_bytes: input.len(),
                                primary_kind: if is_ascii {
                                    SegKind::English
                                } else {
                                    SegKind::Chinese
                                },
                                preedit_segmented: raw_input.to_string(),
                            },
                            fid: 0,
                            path_feat: PathFeat::default(),
                            lm_seq: Vec::new(),
                            user_boost_total: b,
                            out_chars_total: target_txt.chars().count(),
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

        let has_clean_cn_hyp = unique_hyps.iter().any(|h| {
            !h.cand.is_raw_ascii
                && h.cand
                    .text
                    .chars()
                    .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        });

        // Standalone non-canonical English prefix (`docume`, `progra`, `pyth`) with no clean Chinese decode:
        // lead with verbatim prefix + ranked English prefix completions.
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
        for (idx, h) in unique_hyps.into_iter().enumerate() {
            let c = h.cand;
            if has_clean_cn_hyp
                && all_lower_alpha
                && !looks_like_cli_or_code
                && c.is_raw_ascii
                && c.tokens.as_slice() == [TOK_UNK_EN]
                && idx > 0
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

        // Rich single-word / full-key pagination alternatives (`shi` 30+ homophones, `laing`, `nh`)
        // scored directly by `NeuralLatticeScorer::score_single_word_edge` (zero magic floats!).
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
            let pk_idx = last_committed_kind.as_index();

            lexicon.lookup_exact(&alpha_clean, exact_cap, &mut tmp);
            for it in tmp.drain(..) {
                if min_syls > 1 && (it.syllable_count as usize) < min_syls {
                    continue;
                }
                let ef = self.build_direct_item_feat(&alpha_clean, raw_input, it, None, false, lexicon);
                let s = scorer.score_single_word_edge(&ef, pk_idx);
                direct_items.push((it, s, false));
            }
            if !lower.contains('\'') && lexicon.lookup_english(&lower).is_none() {
                for &(canon, edit) in self.syllables.rollover_fixes(&lower) {
                    lexicon.lookup_exact(canon, 8, &mut tmp);
                    for it in tmp.drain(..) {
                        if it.is_chinese() {
                            let ef = self.build_direct_item_feat(
                                &alpha_clean,
                                raw_input,
                                it,
                                Some(edit),
                                false,
                                lexicon,
                            );
                            let s = scorer.score_single_word_edge(&ef, pk_idx);
                            direct_items.push((it, s, edit.is_transposed_or_typo()));
                        }
                    }
                }
            }
            let is_canon_non_empty = self.syllables.is_canonical(&alpha_clean)
                && !matches!(alpha_clean.as_str(), "hm" | "hng" | "ng");
            if !lower.contains('\'')
                && alpha_clean.len() >= 2
                && alpha_clean.len() <= 6
                && !is_canon_non_empty
                && !is_english_protected_abbr(&alpha_clean)
                && lexicon.lookup_english(&alpha_clean).is_none()
                && !(alpha_clean.len() >= 3 && lexicon.has_common_english_prefix(&alpha_clean))
            {
                lexicon.lookup_abbr(&alpha_clean, 24, &mut tmp);
                for it in tmp.drain(..) {
                    let ef = self.build_direct_item_feat(
                        &alpha_clean,
                        raw_input,
                        it,
                        None,
                        true,
                        lexicon,
                    );
                    let s = scorer.score_single_word_edge(&ef, pk_idx);
                    direct_items.push((it, s, false));
                }
            }

            direct_items.sort_by(|a, b| {
                let key_a = format!("{lower}\t{}", a.0.word);
                let key_b = format!("{lower}\t{}", b.0.word);
                let boost_a = user_boosts.get(&key_a).copied().unwrap_or(0.0)
                    + user_boosts.get(a.0.word).copied().unwrap_or(0.0);
                let boost_b = user_boosts.get(&key_b).copied().unwrap_or(0.0)
                    + user_boosts.get(b.0.word).copied().unwrap_or(0.0);
                (b.1 + boost_b).total_cmp(&(a.1 + boost_a))
            });

            for (it, base_s, rolled) in direct_items {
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
                        score: base_s + boost,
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
                            score: it.log_prob,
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

    fn build_direct_item_feat(
        &self,
        alpha_clean: &str,
        raw_input: &str,
        it: LexItem<'_>,
        rollover_edit: Option<SyllableEdit>,
        is_jianpin: bool,
        lexicon: &Lexicon,
    ) -> EdgeFeat {
        let mut f = EdgeFeat::default();
        f.v[ef::SPAN_BYTES] = (alpha_clean.len() as f32) / 8.0;
        f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
        if it.is_chinese() {
            let (word_uni_lp, reading_pen) = lexicon.split_polyphone_lp(it.token_id, it.log_prob);
            f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
            f.v[ef::READING_LP] = reading_pen / 4.0;
            f.v[ef::SYL_EXTRA] = (it.syllable_count.saturating_sub(1) as f32) / 4.0;
            f.v[ef::IS_CN_LEX_WORD] = 1.0;
            if is_jianpin {
                f.v[ef::IS_JIANPIN] = 1.0;
                f.v[ef::JIANPIN_INV_LEN] = 1.0 / (alpha_clean.len().max(1) as f32);
                if COLLOQUIAL_JIANPIN
                    .iter()
                    .any(|&(k, w)| k == alpha_clean && w == it.word)
                {
                    f.v[ef::IS_COLLOQ_ABBR] = 1.0;
                }
            } else if let Some(ed) = rollover_edit {
                EditCounts::default().with_edit(ed).fill_edge_feat(&mut f);
            } else {
                f.v[ef::N_EXACT_SYL] = (it.syllable_count.max(1) as f32) / 4.0;
            }
        } else {
            f.v[ef::WORD_UNI_LP] = it.log_prob / 10.0;
            f.v[ef::IS_EN_IN_LEX] = 1.0;
            if it.is_tech_cli() {
                f.v[ef::IS_EN_TECH_CLI] = 1.0;
            }
            f.v[ef::IS_EN_WHOLE_DELIM] = 1.0;
            if !self.is_standard_mandarin_pinyin_seq(alpha_clean) {
                f.v[ef::IS_EN_NON_PINYIN] = 1.0;
            }
            if raw_input.bytes().any(|b| b.is_ascii_uppercase()) {
                f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
            }
        }
        f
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

    /// True if `s` segments completely into >= 1 standard Mandarin syllables excluding
    /// consonant-only interjections (`m`, `n`, `ng`, `hm`, `hng`).
    fn is_standard_mandarin_pinyin_seq(&self, s: &str) -> bool {
        let n = s.len();
        if n == 0
            || n > 48
            || !s.bytes().all(|b| b.is_ascii_lowercase())
            || s.contains("oo")
            || s.contains("ee")
        {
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
                if self.syllables.is_standard_syllable(&s[i..end]) {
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
        tmp.iter().any(|m| !m.is_abbrev() && m.end_pos == sub.len())
    }

    /// True if `s` (`len <= 12`) can be tiled by 1+ exact, rollover, or double-tap Mandarin
    /// syllables (plus at most one consonant vowel-drop abbreviation when `allow_one_abbrev`).
    fn can_tile_pinyin_or_rollover(
        &self,
        s: &str,
        allow_one_abbrev: bool,
        tmp: &mut Vec<SyllableMatch>,
    ) -> bool {
        let n = s.len();
        if n == 0 || n > 12 {
            return false;
        }
        let mut dp = [[false; 2]; 13];
        dp[0][0] = true;
        for i in 0..n {
            if !dp[i][0] && !dp[i][1] {
                continue;
            }
            tmp.clear();
            self.syllables.matches_at(s, i, tmp);
            for m in tmp.iter() {
                if m.end_pos > n {
                    continue;
                }
                if m.is_abbrev() {
                    if allow_one_abbrev && dp[i][0] {
                        dp[m.end_pos][1] = true;
                    }
                } else {
                    if dp[i][0] {
                        dp[m.end_pos][0] = true;
                    }
                    if dp[i][1] {
                        dp[m.end_pos][1] = true;
                    }
                }
            }
        }
        dp[n][0] || dp[n][1]
    }

    /// True if `lower[pos..end]` inside a noisy Chinese clause is explainable as Mandarin
    /// rollover, vowel-drop, boundary double-tap (`shii+edu`), or internal 1-char double-tap (`eedu`).
    fn looks_like_noisy_mandarin_span(
        &self,
        lower: &str,
        pos: usize,
        end: usize,
        can_tile: &[bool; 84],
        tmp: &mut Vec<SyllableMatch>,
    ) -> bool {
        let sub = &lower[pos..end];
        let len = sub.len();
        if self.can_tile_pinyin_or_rollover(sub, len >= 4, tmp) {
            return true;
        }
        let bytes = lower.as_bytes();
        if pos > 0
            && bytes[pos] == bytes[pos - 1]
            && ((pos + 1 <= lower.len() && can_tile[pos + 1])
                || (len >= 2 && self.can_tile_pinyin_or_rollover(&sub[1..], len >= 5, tmp)))
        {
            return true;
        }
        if (3..=11).contains(&len) {
            let sb = sub.as_bytes();
            let mut collapsed = [0u8; 11];
            for k in 0..(len - 1) {
                if sb[k] == sb[k + 1] {
                    let clen = len - 1;
                    collapsed[..=k].copy_from_slice(&sb[..=k]);
                    collapsed[k + 1..clen].copy_from_slice(&sb[k + 2..]);
                    if let Ok(cs) = std::str::from_utf8(&collapsed[..clen]) {
                        if self.can_tile_pinyin_or_rollover(cs, clen >= 4, tmp) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// True if `s` starts with a >= 2-char canonical Mandarin syllable (used to prevent OOV
    /// inline English spans from gobbling normal Mandarin syllable starts).
    fn starts_with_noninterjection_syllable(&self, s: &str) -> bool {
        let max_e = s.len().min(6);
        for end in 2..=max_e {
            let p = &s[..end];
            if self.syllables.is_canonical(p) && !matches!(p, "hm" | "hng" | "ng") {
                return true;
            }
        }
        false
    }

    fn looks_like_mixed_cn_with_digit(&self, lower: &str, lexicon: &Lexicon) -> bool {
        if lexicon.lookup_english(lower).is_some() {
            return false;
        }
        let Some(first_dig) = lower.bytes().position(|b| b.is_ascii_digit()) else {
            return false;
        };
        if first_dig >= 2 && self.is_canonical_pinyin_prefix(&lower[..first_dig]) {
            return true;
        }
        for stem_len in 1..=6 {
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
        has_active_cn_pred: bool,
        use_tiling: bool,
        can_tile: &[bool; 84],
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
                raw_uni_lp: 0.0,
                has_lex_uni: false,
                had_rollover: false,
                feat: EdgeFeat::default(),
            });
            return;
        }

        // 2. Apostrophe: manual pinyin separator (`xi'an`) when flanked by lowercase letters,
        // or literal `'` when closing/opening a quoted token (`'hello'`) or contraction.
        if bytes[pos] == b'\'' {
            let flanked_by_lower = pos > 0
                && pos + 1 < n
                && bytes[pos - 1].is_ascii_lowercase()
                && bytes[pos + 1].is_ascii_lowercase();
            let mut f = EdgeFeat::default();
            if !flanked_by_lower {
                f.v[ef::SPAN_BYTES] = 1.0 / 8.0;
                f.v[ef::OUT_CHARS] = 1.0 / 4.0;
                f.v[ef::IS_ALNUM_OR_NUM] = 1.0;
            }
            out.push(Edge {
                end_pos: pos + 1,
                text: if flanked_by_lower { "" } else { "'" },
                kind: if flanked_by_lower {
                    SegKind::Space
                } else {
                    SegKind::Code
                },
                token_id: TOK_BOS,
                raw_uni_lp: 0.0,
                has_lex_uni: false,
                had_rollover: false,
                feat: f,
            });
            return;
        }

        // 3. Atomic numeric/symbol token (+ optional inline tech/unit suffix like `5g`, `4k`, `16gb`)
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
            let mut f = EdgeFeat::default();
            f.v[ef::SPAN_BYTES] = ((end - pos) as f32) / 8.0;
            f.v[ef::OUT_CHARS] = (slice.len() as f32) / 4.0;
            f.v[ef::IS_ALNUM_OR_NUM] = 1.0;
            out.push(Edge {
                end_pos: end,
                text: slice,
                kind: SegKind::Code,
                token_id: tok,
                raw_uni_lp: 0.0,
                has_lex_uni: false,
                had_rollover: false,
                feat: f,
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
                            let mut fu = EdgeFeat::default();
                            fu.v[ef::SPAN_BYTES] = ((u_end - pos) as f32) / 8.0;
                            fu.v[ef::OUT_CHARS] = ((u_end - pos) as f32) / 4.0;
                            fu.v[ef::IS_ALNUM_OR_NUM] = 1.0;
                            fu.v[ef::ALNUM_ALPHA_LEN] = (u.len() as f32) / 4.0;
                            out.push(Edge {
                                end_pos: u_end,
                                text: &raw[pos..u_end],
                                kind: SegKind::Code,
                                token_id: TOK_NUM,
                                raw_uni_lp: 0.0,
                                has_lex_uni: false,
                                had_rollover: false,
                                feat: fu,
                            });
                            break;
                        }
                    }
                }
            }
            return;
        }

        // 4. Multi-syllable & single-syllable Chinese edges (exact + rollover + double-tap + vowel-drop + fuzzy + tail completion)
        scratch.canon_buf.clear();
        self.expand_chinese_phrases(
            raw,
            lower,
            pos,
            pos,
            0,
            0,
            0,
            0,
            EditCounts::default(),
            last_committed_kind,
            lexicon,
            scratch,
            out,
        );

        let mut tok_start = pos;
        while tok_start > 0 && bytes[tok_start - 1].is_ascii_alphabetic() {
            tok_start -= 1;
        }
        let mut word_end = pos;
        while word_end < n && bytes[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }
        let enclosing_token = &lower[tok_start..word_end];

        // 4b. Initial-letter (jianpin) multi-char Chinese edges + dynamic repeated laughs (`hhhh...`)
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
                || (enclosing_token.len() >= 3
                    && lexicon.has_common_english_prefix(enclosing_token))
        } else {
            false
        };
        if valid_abbr_start && !is_coda_at_pos && !enclosing_is_en_prefix && n <= 80 {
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
                        && !(run_len >= 3
                            && h_end + 1 == n
                            && matches!(bytes[h_end], b'a' | b'o' | b'e')))
                {
                    let laugh_str: &'static str = &LAUGH_12[..run_len * 3];
                    let mut f = EdgeFeat::default();
                    f.v[ef::SPAN_BYTES] = (run_len as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (run_len as f32) / 4.0;
                    f.v[ef::SYL_EXTRA] = (run_len.saturating_sub(1) as f32) / 4.0;
                    f.v[ef::IS_JIANPIN] = 1.0;
                    f.v[ef::JIANPIN_INV_LEN] = 1.0 / (run_len as f32);
                    f.v[ef::IS_COLLOQ_ABBR] = 1.0;
                    // Look up empirical log-prob for `哈哈` / `哈哈哈` if present, else use `TOK_UNK_CN` cleanly
                    let mut laugh_uni = -6.5 - 0.25 * (run_len as f32);
                    let mut laugh_tok = TOK_UNK_CN;
                    if run_len <= 4 {
                        let key_ha = &"hahahaha"[..run_len * 2];
                        scratch.lex_tmp.clear();
                        lexicon.lookup_exact(key_ha, 4, &mut scratch.lex_tmp);
                        if let Some(it) = scratch.lex_tmp.iter().find(|it| it.word == laugh_str) {
                            let (u, _) = lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                            laugh_uni = u;
                            laugh_tok = it.token_id;
                        }
                    }
                    f.v[ef::WORD_UNI_LP] = laugh_uni / 10.0;
                    out.push(Edge {
                        end_pos: h_end,
                        text: laugh_str,
                        kind: SegKind::Chinese,
                        token_id: laugh_tok,
                        raw_uni_lp: laugh_uni,
                        has_lex_uni: laugh_tok != TOK_UNK_CN,
                        had_rollover: false,
                        feat: f,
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

                scratch.lex_tmp.clear();
                let cap = if sub.len() == 2 { 10 } else { 6 };
                lexicon.lookup_abbr(sub, cap, &mut scratch.lex_tmp);

                let colloq_word = COLLOQUIAL_JIANPIN
                    .iter()
                    .find(|&&(k, _)| k == sub)
                    .map(|&(_, w)| w);
                // Prevent 2-char non-colloquial jianpin from slicing mid-word inside a longer
                // lowercase token (e.g. `ru + st(石头) + ...` inside `rustzhendebuxing`).
                if sub.len() == 2 && pos > tok_start && end < word_end && colloq_word.is_none() {
                    continue;
                }
                let mut emitted_colloq = false;

                for &it in &scratch.lex_tmp {
                    let (word_uni_lp, reading_pen) =
                        lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                    let is_colloq = colloq_word == Some(it.word);
                    if is_colloq {
                        emitted_colloq = true;
                    }
                    let mut f = EdgeFeat::default();
                    f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                    f.v[ef::READING_LP] = reading_pen / 4.0;
                    f.v[ef::SPAN_BYTES] = (sub.len() as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
                    f.v[ef::SYL_EXTRA] = (it.syllable_count.saturating_sub(1) as f32) / 4.0;
                    f.v[ef::IS_CN_LEX_WORD] = 1.0;
                    f.v[ef::IS_JIANPIN] = 1.0;
                    f.v[ef::JIANPIN_INV_LEN] = 1.0 / (sub.len() as f32);
                    if is_colloq {
                        f.v[ef::IS_COLLOQ_ABBR] = 1.0;
                    }
                    out.push(Edge {
                        end_pos: end,
                        text: it.word,
                        kind: SegKind::Chinese,
                        token_id: it.token_id,
                        raw_uni_lp: word_uni_lp,
                        has_lex_uni: true,
                        had_rollover: false,
                        feat: f,
                    });
                }

                if let Some(cw) = colloq_word {
                    if !emitted_colloq {
                        let mut f = EdgeFeat::default();
                        f.v[ef::WORD_UNI_LP] = -0.78;
                        f.v[ef::SPAN_BYTES] = (sub.len() as f32) / 8.0;
                        f.v[ef::OUT_CHARS] = (cw.chars().count() as f32) / 4.0;
                        f.v[ef::SYL_EXTRA] = (cw.chars().count().saturating_sub(1) as f32) / 4.0;
                        f.v[ef::IS_JIANPIN] = 1.0;
                        f.v[ef::JIANPIN_INV_LEN] = 1.0 / (sub.len() as f32);
                        f.v[ef::IS_COLLOQ_ABBR] = 1.0;
                        out.push(Edge {
                            end_pos: end,
                            text: cw,
                            kind: SegKind::Chinese,
                            token_id: TOK_UNK_CN,
                            raw_uni_lp: -7.8,
                            has_lex_uni: false,
                            had_rollover: false,
                            feat: f,
                        });
                    }
                }
            }
        }

        // 4c. Cross-word trailing single-onset completion (`jintianxiawuw` -> `今天下午我`, `chidefeil` -> `吃得肥了`)
        // plus anti-strobing trailing onset stub so inline preedit never flashes back to raw ASCII.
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
                    if let Some(&it) = scratch
                        .lex_tmp
                        .iter()
                        .find(|it| it.is_chinese() && it.word == ch_str)
                    {
                        let (word_uni_lp, reading_pen) =
                            lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                        let mut f = EdgeFeat::default();
                        f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                        f.v[ef::READING_LP] = reading_pen / 4.0;
                        f.v[ef::SPAN_BYTES] = (tail.len() as f32) / 8.0;
                        f.v[ef::OUT_CHARS] = 1.0 / 4.0;
                        f.v[ef::IS_CN_LEX_WORD] = 1.0;
                        f.v[ef::IS_TAIL_SINGLE_ONSET] = 1.0;
                        out.push(Edge {
                            end_pos: n,
                            text: it.word,
                            kind: SegKind::Chinese,
                            token_id: it.token_id,
                            raw_uni_lp: word_uni_lp,
                            has_lex_uni: true,
                            had_rollover: false,
                            feat: f,
                        });
                    }
                }
                let mut f_stub = EdgeFeat::default();
                f_stub.v[ef::SPAN_BYTES] = (tail.len() as f32) / 8.0;
                f_stub.v[ef::OUT_CHARS] = (tail.len() as f32) / 4.0;
                f_stub.v[ef::IS_RAW_FALLBACK_OR_STUB] = 0.5;
                out.push(Edge {
                    end_pos: n,
                    text: &raw[pos..n],
                    kind: SegKind::Code,
                    token_id: TOK_UNK_EN,
                    raw_uni_lp: 0.0,
                    has_lex_uni: false,
                    had_rollover: false,
                    feat: f_stub,
                });
            }
        }

        // 5a. Inline alphanumeric spec/model codes (`c62`, `d51`, `f18`, `amnh6710`, `snh48`, `utf8`)
        if n <= 80
            && !raw.contains(' ')
            && word_end < n
            && bytes[word_end].is_ascii_digit()
            && (1..=6).contains(&(word_end - pos))
        {
            let mut dig_end = word_end;
            while dig_end < n && bytes[dig_end].is_ascii_digit() {
                dig_end += 1;
            }
            if (1..=8).contains(&(dig_end - word_end)) {
                let alpha_sub = &lower[pos..word_end];
                let steals_ng = pos > 0 && alpha_sub.starts_with('g') && bytes[pos - 1] == b'n';
                let has_known_suffix = (pos..word_end)
                    .any(|s| lexicon.lookup_english(&lower[s..dig_end]).is_some());
                let valid_alpha_code = if alpha_sub.len() == 1 {
                    !matches!(alpha_sub, "a" | "e" | "o")
                } else {
                    !self.is_standard_mandarin_pinyin_seq(alpha_sub)
                        && !(alpha_sub.len() >= 3
                            && self.starts_with_noninterjection_syllable(alpha_sub)
                            && self.is_standard_mandarin_pinyin_seq(&alpha_sub[..alpha_sub.len() - 1]))
                };
                if !steals_ng && !has_known_suffix && valid_alpha_code {
                    let raw_sub = &raw[pos..dig_end];
                    let mut f = EdgeFeat::default();
                    f.v[ef::SPAN_BYTES] = (raw_sub.len() as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (raw_sub.len() as f32) / 4.0;
                    f.v[ef::IS_ALNUM_OR_NUM] = 1.0;
                    f.v[ef::ALNUM_ALPHA_LEN] = (alpha_sub.len() as f32) / 4.0;
                    if raw_sub.bytes().any(|b| b.is_ascii_uppercase()) {
                        f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                    }
                    out.push(Edge {
                        end_pos: dig_end,
                        text: raw_sub,
                        kind: SegKind::Code,
                        token_id: TOK_NUM,
                        raw_uni_lp: 0.0,
                        has_lex_uni: false,
                        had_rollover: false,
                        feat: f,
                    });
                }
            }
        }

        // 5b. In-lexicon English & Tech/CLI token edges (continuous empirical `it.log_prob`, no hardcoded cutoff cliff!)
        let mut alnum_end = pos;
        while alnum_end < n && bytes[alnum_end].is_ascii_alphanumeric() {
            alnum_end += 1;
        }

        let max_en_end = (pos + 16).min(alnum_end);
        let mut matched_known_en_at_pos = false;
        let mut matched_en_ends_mask: u32 = 0;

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
                let is_non_pinyin = !is_canon && !self.is_standard_mandarin_pinyin_seq(sub);

                let skip = if !is_whole_delimited && !has_upper {
                    if len <= 2 {
                        !((is_cli && (!is_canon || sub == "ai")) || is_inline_acronym)
                    } else {
                        let is_safe_general_en = len >= 3
                            && is_non_pinyin
                            && !steals_ng_coda
                            && !self.matches_single_pinyin_or_rollover(sub, &mut scratch.rollover_tmp);
                        !((is_cli && !is_canon)
                            || (is_inline_acronym && !steals_ng_coda)
                            || is_safe_general_en)
                    }
                } else {
                    false
                };

                if !skip {
                    matched_known_en_at_pos = true;
                    if len < 32 {
                        matched_en_ends_mask |= 1u32 << len;
                    }
                    let surface: &'a str = if !auto_capitalize_english
                        || has_upper
                        || (is_whole_delimited && it.word == "HEAD")
                    {
                        raw_sub
                    } else {
                        it.word
                    };

                    let mut f = EdgeFeat::default();
                    f.v[ef::WORD_UNI_LP] = it.log_prob / 10.0;
                    f.v[ef::SPAN_BYTES] = (len as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (len as f32) / 4.0;
                    f.v[ef::IS_EN_IN_LEX] = 1.0;
                    if is_cli || is_inline_acronym {
                        f.v[ef::IS_EN_TECH_CLI] = 1.0;
                    }
                    if is_whole_delimited {
                        f.v[ef::IS_EN_WHOLE_DELIM] = 1.0;
                    }
                    if is_non_pinyin {
                        f.v[ef::IS_EN_NON_PINYIN] = 1.0;
                    }
                    if has_upper {
                        f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                    }
                    out.push(Edge {
                        end_pos: end,
                        text: surface,
                        kind: SegKind::English,
                        token_id: it.token_id,
                        raw_uni_lp: it.log_prob,
                        has_lex_uni: true,
                        had_rollover: false,
                        feat: f,
                    });
                }
            }

            if !has_longer {
                break;
            }
        }

        // 5c. Curated extra inline English terms missing from `en.dict.yaml`
        if n <= 80 && !(pos > 0 && bytes[pos] == b'g' && bytes[pos - 1] == b'n') {
            let rem_alpha = word_end.saturating_sub(pos);
            let first_b = lower.as_bytes()[pos];
            if rem_alpha >= 2 {
                for &(key, display) in CURATED_EXTRA_INLINE_EN {
                    if key.as_bytes()[0] != first_b {
                        continue;
                    }
                    let klen = key.len();
                    if klen <= rem_alpha
                        && &lower[pos..pos + klen] == key
                        && lexicon.lookup_english(key).is_none()
                    {
                        let end = pos + klen;
                        let raw_sub = &raw[pos..end];
                        let has_upper = raw_sub.bytes().any(|b| b.is_ascii_uppercase());
                        let surface: &'a str = if !auto_capitalize_english || has_upper {
                            raw_sub
                        } else {
                            display
                        };
                        let is_whole_delimited = (pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric())
                            && (end == n || !bytes[end].is_ascii_alphanumeric());
                        let mut f = EdgeFeat::default();
                        f.v[ef::WORD_UNI_LP] = -0.78;
                        f.v[ef::SPAN_BYTES] = (klen as f32) / 8.0;
                        f.v[ef::OUT_CHARS] = (klen as f32) / 4.0;
                        f.v[ef::IS_EN_IN_LEX] = 1.0;
                        f.v[ef::IS_EN_TECH_CLI] = 1.0;
                        if is_whole_delimited {
                            f.v[ef::IS_EN_WHOLE_DELIM] = 1.0;
                        }
                        if !self.is_standard_mandarin_pinyin_seq(key) {
                            f.v[ef::IS_EN_NON_PINYIN] = 1.0;
                        }
                        if has_upper {
                            f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                        }
                        out.push(Edge {
                            end_pos: end,
                            text: surface,
                            kind: SegKind::English,
                            token_id: TOK_UNK_EN,
                            raw_uni_lp: -7.8,
                            has_lex_uni: false,
                            had_rollover: false,
                            feat: f,
                        });
                        matched_known_en_at_pos = true;
                        if klen < 32 {
                            matched_en_ends_mask |= 1u32 << klen;
                        }
                    }
                }
            }
        }

        // 5d. General OOV non-pinyin inline English / acronym spans inside Chinese clauses.
        // Strictly gated on `!can_tile[pos]` (zero overhead and zero beam pollution on 100% of
        // clean Chinese and known mixed CN+EN streams like `wozaixierustheshader`!) and `pos >= 4`
        // (protects standalone English prefixes like `docume` from Chinese chimeras).
        let steals_coda = pos > 0
            && match bytes[pos] {
                b'g' => bytes[pos - 1] == b'n',
                b'n' => matches!(bytes[pos - 1], b'a' | b'e' | b'i' | b'u'),
                b'r' => bytes[pos - 1] == b'e',
                _ => false,
            };
        if use_tiling
            && !can_tile[0]
            && pos >= 4
            && !can_tile[pos]
            && !can_tile[pos - 1]
            && has_active_cn_pred
            && !steals_coda
            && word_end > pos + 2
        {
            // Never start an OOV island on a >= 2-char standard Mandarin syllable whose remainder
            // already tiles cleanly (e.g. `he` + `shader` or `de` + `shader`).
            let starts_clean_cn_bridge = (pos + 2..=(pos + 6).min(word_end)).any(|p2| {
                self.syllables.is_standard_syllable(&lower[pos..p2]) && can_tile[p2]
            });
            if !starts_clean_cn_bridge {
                let max_oov_end = (pos + 10).min(word_end);
                let mut emitted_oov = 0usize;
                for end in (pos + 3)..=max_oov_end {
                    if emitted_oov >= 3 {
                        break;
                    }
                    let len = end - pos;
                    if len < 32 && (matched_en_ends_mask & (1u32 << len)) != 0 {
                        continue;
                    }
                    // Require right boundary to reconnect into tileable Chinese/known-EN or token end
                    if end < word_end
                        && (!can_tile[end] || (bytes[end] == b'g' && bytes[end - 1] == b'n'))
                    {
                        continue;
                    }
                    let sub = &lower[pos..end];
                    if self.is_standard_mandarin_pinyin_seq(sub)
                        || self.matches_single_pinyin_or_rollover(sub, &mut scratch.rollover_tmp)
                        || self.looks_like_noisy_mandarin_span(
                            lower,
                            pos,
                            end,
                            can_tile,
                            &mut scratch.rollover_tmp,
                        )
                    {
                        continue;
                    }
                    // Reject if `sub` splits cleanly as `<>=2-char Mandarin syl> + <known English>`
                    let splits_cn_plus_en = (2..len.saturating_sub(2).min(6) + 1).any(|sp| {
                        self.syllables.is_standard_syllable(&sub[..sp])
                            && lexicon.lookup_english(&sub[sp..]).is_some()
                    });
                    if splits_cn_plus_en {
                        continue;
                    }
                    let raw_sub = &raw[pos..end];
                    let mut f = EdgeFeat::default();
                    f.v[ef::SPAN_BYTES] = (len as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (len as f32) / 4.0;
                    f.v[ef::IS_EN_NON_PINYIN] = 1.0;
                    f.v[ef::IS_OOV_INLINE_EN] = 1.0;
                    if raw_sub.bytes().any(|b| b.is_ascii_uppercase()) {
                        f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                    }
                    out.push(Edge {
                        end_pos: end,
                        text: raw_sub,
                        kind: SegKind::English,
                        token_id: TOK_UNK_EN,
                        raw_uni_lp: 0.0,
                        has_lex_uni: false,
                        had_rollover: false,
                        feat: f,
                    });
                    emitted_oov += 1;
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
                let len = raw_w.len();
                let has_upper = raw_w.bytes().any(|b| b.is_ascii_uppercase());
                let word_sub = &lower[pos..word_end];
                let is_mixed_cn_cap = has_upper
                    && self.looks_like_mixed_cn_with_cap_tech(raw_w, word_sub, lexicon);
                let is_en_pref = len >= 4
                    && !self.syllables.is_canonical(word_sub)
                    && lexicon.has_common_english_prefix(word_sub);
                let mut f = EdgeFeat::default();
                f.v[ef::SPAN_BYTES] = (len as f32) / 8.0;
                f.v[ef::OUT_CHARS] = (len as f32) / 4.0;
                f.v[ef::IS_EN_WHOLE_DELIM] = 1.0;
                f.v[ef::IS_OOV_WHOLE_ASCII] = 1.0;
                if !self.is_standard_mandarin_pinyin_seq(word_sub) {
                    f.v[ef::IS_EN_NON_PINYIN] = 1.0;
                }
                if has_upper && !is_mixed_cn_cap {
                    f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                }
                if is_en_pref {
                    f.v[ef::HAS_EN_PREFIX] = 1.0;
                }
                out.push(Edge {
                    end_pos: word_end,
                    text: raw_w,
                    kind: SegKind::English,
                    token_id: TOK_UNK_EN,
                    raw_uni_lp: 0.0,
                    has_lex_uni: false,
                    had_rollover: false,
                    feat: f,
                });
            } else if is_camel_start && !matched_known_en_at_pos && word_end - pos <= 12 {
                let slice = &raw[pos..word_end];
                let len = slice.len();
                let mut f = EdgeFeat::default();
                f.v[ef::SPAN_BYTES] = (len as f32) / 8.0;
                f.v[ef::OUT_CHARS] = (len as f32) / 4.0;
                f.v[ef::IS_OOV_INLINE_EN] = 1.0;
                f.v[ef::HAS_EXPLICIT_UPPER] = 1.0;
                if !self.is_standard_mandarin_pinyin_seq(&lower[pos..word_end]) {
                    f.v[ef::IS_EN_NON_PINYIN] = 1.0;
                }
                out.push(Edge {
                    end_pos: word_end,
                    text: slice,
                    kind: SegKind::English,
                    token_id: TOK_UNK_EN,
                    raw_uni_lp: 0.0,
                    has_lex_uni: false,
                    had_rollover: false,
                    feat: f,
                });
            }
        }

        // 7. Guaranteed single-char fallback so DAG never stalls on gibberish
        let char_len = raw[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        let mut f_fb = EdgeFeat::default();
        f_fb.v[ef::SPAN_BYTES] = (char_len as f32) / 8.0;
        f_fb.v[ef::OUT_CHARS] = 1.0 / 4.0;
        f_fb.v[ef::IS_RAW_FALLBACK_OR_STUB] = 1.0;
        out.push(Edge {
            end_pos: pos + char_len,
            text: &raw[pos..pos + char_len],
            kind: SegKind::RawFallback,
            token_id: TOK_UNK_EN,
            raw_uni_lp: 0.0,
            has_lex_uni: false,
            had_rollover: false,
            feat: f_fb,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_chinese_phrases<'a>(
        &self,
        raw: &str,
        lower: &str,
        phrase_start: usize,
        pos: usize,
        depth: usize,
        rollovers_used: usize,
        abbrevs_used: usize,
        fuzzies_used: usize,
        edits: EditCounts,
        last_committed_kind: SegKind,
        lexicon: &'a Lexicon,
        scratch: &mut ExpandScratch<'a>,
        out: &mut Vec<Edge<'a>>,
    ) {
        if depth >= MAX_PHRASE_SYLS || pos >= lower.len() || raw.as_bytes()[pos].is_ascii_uppercase()
        {
            return;
        }

        self.syllables
            .matches_at(lower, pos, &mut scratch.matches[depth]);
        let match_count = scratch.matches[depth].len();
        if match_count == 0 {
            return;
        }

        // Pure structural ordering (Exact first, then structural edit class, then longer byte span)
        scratch.matches[depth].sort_by(|a, b| {
            a.edit
                .structural_rank()
                .cmp(&b.edit.structural_rank())
                .then_with(|| (b.end_pos - pos).cmp(&(a.end_pos - pos)))
        });
        let branch_cap = if depth == 0 { 10 } else { 6 }.min(match_count);
        let prev_len = scratch.canon_buf.len();
        let total_n = lower.len();

        for idx in 0..branch_cap {
            let m = scratch.matches[depth][idx];
            if raw.as_bytes()[pos..m.end_pos]
                .iter()
                .any(|b| b.is_ascii_uppercase())
            {
                continue;
            }
            if fuzzies_used > 0 && (m.is_transposed() || m.is_abbrev()) {
                continue;
            }
            // Never treat an exact curated Tech/CLI English token (`main`, `clang`, `align`, `train`)
            // OR any standalone exact English word (`pain`, `luna`, `tuna`, `tina`) as a rollover typo.
            if m.is_transposed() && !m.is_abbrev() {
                let raw_slice = &lower[pos..m.end_pos];
                if let Some(en) = lexicon.lookup_english(raw_slice) {
                    let is_standalone = pos == 0 && m.end_pos == total_n;
                    if en.is_tech_cli() || is_standalone {
                        continue;
                    }
                }
            }
            let next_roll = rollovers_used + usize::from(m.is_transposed());
            let next_abbrev = abbrevs_used + usize::from(m.is_abbrev());
            if next_roll > 2
                || next_abbrev > 1
                || (depth == 0 && m.is_transposed() && !m.is_abbrev() && m.end_pos - pos < 3)
            {
                continue;
            }
            let next_edits = edits.with_edit(m.edit);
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

            let enforce_syl_count = lower.contains('\'');
            let allow_single_fuzzy = new_depth == 1 && fuzzies_used > 0;
            if !(new_depth == 1 && next_abbrev > 0) {
                for &it in &scratch.lex_tmp {
                    if !it.is_chinese()
                        || (enforce_syl_count && (it.syllable_count as usize) != new_depth)
                    {
                        continue;
                    }
                    let (word_uni_lp, reading_pen) =
                        lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                    // Restrict single-char fuzzy pinyin strictly to ultra-high-frequency words (`在`, `是`, `这`, `上`, `真`)
                    if allow_single_fuzzy && word_uni_lp < -6.4 {
                        continue;
                    }
                    let mut f = EdgeFeat::default();
                    f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                    f.v[ef::READING_LP] = reading_pen / 4.0;
                    f.v[ef::SPAN_BYTES] = ((m.end_pos - phrase_start) as f32) / 8.0;
                    f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
                    f.v[ef::SYL_EXTRA] = (it.syllable_count.saturating_sub(1) as f32) / 4.0;
                    f.v[ef::IS_CN_LEX_WORD] = 1.0;
                    next_edits.fill_edge_feat(&mut f);

                    out.push(Edge {
                        end_pos: m.end_pos,
                        text: it.word,
                        kind: SegKind::Chinese,
                        token_id: it.token_id,
                        raw_uni_lp: word_uni_lp,
                        has_lex_uni: true,
                        had_rollover: next_roll > 0 || fuzzies_used > 0,
                        feat: f,
                    });
                }
            }

            // Right-edge incomplete syllable prefix completion (`woxianz -> 我现在`, `mem -> 么么`, `shenm -> 什么`)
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
                && raw.as_bytes()[m.end_pos..]
                    .iter()
                    .all(|b| b.is_ascii_lowercase())
            {
                let tail = &lower[m.end_pos..];
                let tail_is_canon = self.syllables.is_canonical(tail);
                if !(tail.len() >= 3 && tail_is_canon) && !(tail_is_canon && next_roll > 0) {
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
                            let mut f = EdgeFeat::default();
                            f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                            f.v[ef::READING_LP] = reading_pen / 4.0;
                            f.v[ef::SPAN_BYTES] = ((total_n - phrase_start) as f32) / 8.0;
                            f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
                            f.v[ef::SYL_EXTRA] =
                                (it.syllable_count.saturating_sub(1) as f32) / 4.0;
                            f.v[ef::IS_CN_LEX_WORD] = 1.0;
                            next_edits.fill_edge_feat(&mut f);
                            if tail_is_canon {
                                f.v[ef::IS_TAIL_PREFIX_CANON] = 1.0;
                            } else {
                                f.v[ef::IS_TAIL_PREFIX_NONCANON] = 1.0;
                            }
                            out.push(Edge {
                                end_pos: total_n,
                                text: it.word,
                                kind: SegKind::Chinese,
                                token_id: it.token_id,
                                raw_uni_lp: word_uni_lp,
                                has_lex_uni: true,
                                had_rollover: next_roll > 0,
                                feat: f,
                            });
                        }
                    }
                }
            }

            // Right-edge mixed `<1..2 exact syllables> + <2..3 consonant initials>` lexicon lookup
            // (`woxz -> 我现在`, `buzd -> 不知道`, `weism -> 为什么`, `zhegesrf -> 这个输入法`)
            if total_n <= 40
                && !enforce_syl_count
                && (1..=2).contains(&new_depth)
                && next_roll == 0
                && next_abbrev == 0
                && fuzzies_used == 0
                && m.end_pos < total_n
                && (2..=3).contains(&(total_n - m.end_pos))
                && has_longer
                && !(phrase_start == 0
                    && (is_english_protected_abbr(lower)
                        || lexicon.lookup_english(lower).is_some()
                        || (total_n >= 4 && lexicon.has_common_english_prefix(lower))))
            {
                let tail = &lower[m.end_pos..];
                let raw_tail = &raw.as_bytes()[m.end_pos..];
                let all_consonants = raw_tail.iter().all(|&b| {
                    b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
                });
                if all_consonants && !self.syllables.is_canonical(tail) {
                    lexicon.lookup_chinese_mixed_jianpin_tail(
                        &scratch.canon_buf,
                        new_depth as u8,
                        tail,
                        &self.syllables,
                        6,
                        &mut scratch.tail_tmp,
                    );
                    for &it in &scratch.tail_tmp {
                        let (word_uni_lp, reading_pen) =
                            lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                        let mut f = EdgeFeat::default();
                        f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                        f.v[ef::READING_LP] = reading_pen / 4.0;
                        f.v[ef::SPAN_BYTES] = ((total_n - phrase_start) as f32) / 8.0;
                        f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
                        f.v[ef::SYL_EXTRA] =
                            (it.syllable_count.saturating_sub(1) as f32) / 4.0;
                        f.v[ef::IS_CN_LEX_WORD] = 1.0;
                        next_edits.fill_edge_feat(&mut f);
                        f.v[ef::IS_JIANPIN] = 1.0;
                        f.v[ef::JIANPIN_INV_LEN] = 1.0 / (tail.len() as f32);
                        out.push(Edge {
                            end_pos: total_n,
                            text: it.word,
                            kind: SegKind::Chinese,
                            token_id: it.token_id,
                            raw_uni_lp: word_uni_lp,
                            has_lex_uni: true,
                            had_rollover: false,
                            feat: f,
                        });
                    }
                }
            }

            let max_d = if fuzzies_used > 0 { 3 } else { MAX_PHRASE_SYLS };
            if new_depth < max_d && has_longer {
                let next_pos = if m.end_pos < total_n && lower.as_bytes()[m.end_pos] == b'\'' {
                    m.end_pos + 1
                } else {
                    m.end_pos
                };
                self.expand_chinese_phrases(
                    raw,
                    lower,
                    phrase_start,
                    next_pos,
                    new_depth,
                    next_roll,
                    next_abbrev,
                    fuzzies_used,
                    next_edits,
                    last_committed_kind,
                    lexicon,
                    scratch,
                    out,
                );
            }

            // Tight sub-millisecond Mandarin fuzzy pinyin (`total_n <= 76`, top single-char
            // grammatical words `word_uni_lp >= -6.4`, plus 2..3-syllable dictionary words)
            if total_n <= 76
                && (total_n <= 24 || idx < 4)
                && !enforce_syl_count
                && fuzzies_used == 0
                && next_roll == 0
                && next_abbrev == 0
                && m.is_exact()
                && depth <= 1
            {
                for &(f_canon, f_edit) in self.syllables.fuzzy_fixes(m.canonical) {
                    let f_edits = edits.with_edit(f_edit);
                    scratch.canon_buf.truncate(prev_len);
                    scratch.canon_buf.push_str(f_canon);
                    scratch.lex_tmp.clear();
                    let f_has_longer = lexicon.lookup_exact_and_has_longer_prefix(
                        &scratch.canon_buf,
                        6,
                        &mut scratch.lex_tmp,
                    );
                    for &it in &scratch.lex_tmp {
                        if !it.is_chinese() {
                            continue;
                        }
                        let (word_uni_lp, reading_pen) =
                            lexicon.split_polyphone_lp(it.token_id, it.log_prob);
                        if new_depth == 1 && word_uni_lp < -6.4 {
                            continue;
                        }
                        let mut f = EdgeFeat::default();
                        f.v[ef::WORD_UNI_LP] = word_uni_lp / 10.0;
                        f.v[ef::READING_LP] = reading_pen / 4.0;
                        f.v[ef::SPAN_BYTES] = ((m.end_pos - phrase_start) as f32) / 8.0;
                        f.v[ef::OUT_CHARS] = (it.word.chars().count() as f32) / 4.0;
                        f.v[ef::SYL_EXTRA] = (it.syllable_count.saturating_sub(1) as f32) / 4.0;
                        f.v[ef::IS_CN_LEX_WORD] = 1.0;
                        f_edits.fill_edge_feat(&mut f);
                        out.push(Edge {
                            end_pos: m.end_pos,
                            text: it.word,
                            kind: SegKind::Chinese,
                            token_id: it.token_id,
                            raw_uni_lp: word_uni_lp,
                            has_lex_uni: true,
                            had_rollover: true,
                            feat: f,
                        });
                    }
                    if new_depth < 3 && f_has_longer && m.end_pos < total_n {
                        self.expand_chinese_phrases(
                            raw,
                            lower,
                            phrase_start,
                            m.end_pos,
                            new_depth,
                            0,
                            0,
                            1,
                            f_edits,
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

fn backtrack_segments_and_feats<'a>(
    arena: &[LatticeNode<'a>],
    edge_feat_arena: &[EdgeFeat],
    mut cur: i32,
) -> (Vec<DecodedSegment>, PathFeat, usize, usize, bool, usize) {
    let mut segs = Vec::new();
    let mut path_feat = PathFeat::default();
    let mut num_segs = 0usize;
    let mut all_chinese = true;
    let mut out_chars_total = 0usize;

    while cur > 0 {
        let node = &arena[cur as usize];
        if node.kind != SegKind::Space {
            let ef = &edge_feat_arena[node.edge_feat_id as usize];
            for i in 0..NUM_EDGE_FEATS {
                path_feat.v[i] += ef.v[i];
            }
            num_segs += 1;
            if node.kind != SegKind::Chinese {
                all_chinese = false;
            }
            out_chars_total += node.text.chars().count();
        }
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

    let mut num_switches = 0usize;
    let mut prev_k: Option<SegKind> = None;
    for s in &segs {
        if s.kind == SegKind::Space {
            continue;
        }
        if let Some(pk) = prev_k {
            let p_cn = pk == SegKind::Chinese;
            let c_cn = s.kind == SegKind::Chinese;
            if p_cn != c_cn {
                num_switches += 1;
            }
        }
        prev_k = Some(s.kind);
    }

    (
        segs,
        path_feat,
        num_segs,
        num_switches,
        all_chinese,
        out_chars_total,
    )
}

fn format_segments(segs: &[DecodedSegment], auto_space: bool) -> String {
    let mut out = String::new();
    let mut prev_kind: Option<SegKind> = None;

    for seg in segs {
        if seg.kind == SegKind::Space {
            if seg.text == " " && !out.is_empty() && !out.ends_with(' ') {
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
            m.iter().any(|x| x.canonical == "bu" && x.end_pos == 4 && x.is_abbrev()),
            "expected `b` in `doubshi` to match abbrev `bu`, got {:?}",
            m
        );
    }
}
