//! Stateful keystroke session: zero-intercept passthrough for code/CLI starts,
//! 5-per-page candidate pagination (`PageUp`/`PageDown`/`-`/`=`/`Shift+Tab`),
//! context-smart paired punctuation (`3.14` vs `你好。`, `“...”`, `（...）`, `、` `《》` `【】`),
//! 1-key Undo / In-Place Re-decode (`Ctrl + ;`), and cross-app persistent personal learning.

use crate::decoder::{Candidate, DecodeConfig, Decoder, SegKind};
use crate::lexicon::{Lexicon, TOK_BOS};
use crate::microlm::MicroLm;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const PAGE_SIZE: usize = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyInput {
    Char(char),
    /// Physical Numpad digit (`0..=9`): never hijacks 1-5 candidate selection.
    LiteralDigit(char),
    Space,
    Enter,
    Backspace,
    Delete,
    Home,
    End,
    Escape,
    Tab,
    ShiftTab,
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    /// `Ctrl + ;` - 1-key Undo / In-Place Re-decode ("后悔药")
    FlipLastCommit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyAction {
    /// Let the host application handle this key untouched (0% interception).
    PassThrough,
    /// Update inline preedit & popup candidate list.
    UpdateUi,
    /// Commit final text to the host application and close composition.
    Commit(String),
    /// Cancel/clear the active composition without committing text.
    Cancel,
    /// In-place replace the immediately preceding commit (`Ctrl + ;` "后悔药").
    ReplaceLastCommit {
        delete_utf16_len: usize,
        expected_prev: String,
        replacement: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LastCommittedKind {
    None,
    Chinese,
    AsciiWord,
    Digit,
}

#[derive(Clone, Debug)]
struct LastCommitRecord {
    raw_keys: String,
    committed: String,
    was_raw_ascii: bool,
    alt_decoded: String,
}

pub struct DmitEngine {
    pub lexicon: Lexicon,
    pub microlm: Option<MicroLm>,
    pub decoder: Decoder,
}

impl DmitEngine {
    pub fn from_bytes(
        lexicon_bytes: std::borrow::Cow<'static, [u8]>,
        microlm_bytes: Option<std::borrow::Cow<'static, [u8]>>,
    ) -> Result<Self, String> {
        let lexicon = Lexicon::from_bytes(lexicon_bytes)?;
        // Pre-warm initial-letter (简拼) index once at engine creation so keystrokes stay sub-ms.
        lexicon.warm_abbr_index();
        let microlm = match microlm_bytes {
            Some(b) => Some(MicroLm::from_bytes(b)?),
            None => None,
        };
        Ok(Self {
            lexicon,
            microlm,
            decoder: Decoder::new(),
        })
    }

    pub fn from_data_dir(dir: &Path) -> Result<Self, String> {
        let lex_bytes = std::fs::read(dir.join("dmit_lexicon.bin"))
            .map_err(|e| format!("failed to read dmit_lexicon.bin: {e}"))?;
        let mlm_path = dir.join("dmit_microlm_int8.bin");
        let mlm_bytes = if mlm_path.exists() {
            Some(
                std::fs::read(&mlm_path)
                    .map_err(|e| format!("failed to read dmit_microlm_int8.bin: {e}"))?,
            )
        } else {
            None
        };
        Self::from_bytes(
            std::borrow::Cow::Owned(lex_bytes),
            mlm_bytes.map(std::borrow::Cow::Owned),
        )
    }
}

pub struct DmitSession {
    engine: Arc<DmitEngine>,
    pub config: DecodeConfig,
    preedit: String,
    candidates: Vec<Candidate>,
    selected_idx: usize,
    last_word_tok: u16,
    context_tokens: VecDeque<u16>,
    last_kind: LastCommittedKind,
    last_commit: Option<LastCommitRecord>,
    prev_commit_before_flip: Option<(Option<LastCommitRecord>, LastCommittedKind)>,
    user_boosts: HashMap<String, f32>,
    history_path: Option<PathBuf>,
    last_decode_us: u64,
    quote_open: bool,
    single_quote_open: bool,
    cn_paren_depth: u8,
}

impl DmitSession {
    pub fn new(engine: Arc<DmitEngine>) -> Self {
        Self {
            engine,
            config: DecodeConfig::default(),
            preedit: String::new(),
            candidates: Vec::new(),
            selected_idx: 0,
            last_word_tok: TOK_BOS,
            context_tokens: VecDeque::with_capacity(24),
            last_kind: LastCommittedKind::None,
            last_commit: None,
            prev_commit_before_flip: None,
            user_boosts: HashMap::new(),
            history_path: None,
            last_decode_us: 0,
            quote_open: false,
            single_quote_open: false,
            cn_paren_depth: 0,
        }
    }

    /// Enable cross-app persistent personal learning under `%LOCALAPPDATA%\DMIT\user_history.tsv`
    /// (overridable via `DMIT_USER_HISTORY_PATH`). Called by live TSF & Workbench hosts, while
    /// keeping `DmitSession::new` hermetic for unit tests.
    pub fn enable_persistent_history(&mut self) {
        let path = if let Ok(p) = std::env::var("DMIT_USER_HISTORY_PATH") {
            PathBuf::from(p)
        } else if let Ok(local) = std::env::var("LOCALAPPDATA") {
            PathBuf::from(local).join("DMIT").join("user_history.tsv")
        } else {
            return;
        };
        self.load_user_history_from(&path);
        self.history_path = Some(path);
    }

    pub fn load_user_history_from(&mut self, path: &Path) {
        let Ok(content) = std::fs::read_to_string(path) else {
            return;
        };
        for line in content.lines() {
            let mut parts = line.split('\t');
            let (Some(k), Some(v_str)) = (parts.next(), parts.next()) else {
                continue;
            };
            if let Ok(val) = v_str.parse::<f32>() {
                if val.is_finite() {
                    if let Some(target) = parts.next() {
                        // Format: `raw\tboost\ttext`
                        let full_k = format!("{k}\t{target}");
                        self.user_boosts.insert(full_k, val.clamp(-4.0, 12.0));
                    } else {
                        self.user_boosts.insert(k.to_string(), val.clamp(-4.0, 8.0));
                    }
                }
            }
        }
    }

    fn persist_user_history(&self) {
        let Some(path) = &self.history_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut items: Vec<(&String, f32)> = self
            .user_boosts
            .iter()
            .map(|(k, &v)| (k, v))
            .collect();
        items.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        items.truncate(2000);
        let mut buf = String::with_capacity(items.len() * 24);
        for (k, v) in items {
            if let Some((raw, text)) = k.split_once('\t') {
                buf.push_str(&format!("{raw}\t{v:.2}\t{text}\n"));
            } else {
                buf.push_str(&format!("{k}\t{v:.2}\n"));
            }
        }
        let tmp = path.with_extension("tsv.tmp");
        if std::fs::write(&tmp, buf.as_bytes()).is_ok() {
            let _ = std::fs::rename(&tmp, path).or_else(|_| {
                let r = std::fs::write(path, buf.as_bytes());
                let _ = std::fs::remove_file(&tmp);
                r
            });
        }
    }

    pub fn preedit(&self) -> &str {
        &self.preedit
    }

    pub fn preedit_display(&self) -> String {
        if let Some(top) = self.candidates.first() {
            if !top.preedit_segmented.is_empty() && !top.is_raw_ascii {
                return top.preedit_segmented.clone();
            }
        }
        self.engine
            .decoder
            .segment_preedit(&self.preedit, &self.engine.lexicon)
    }

    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    pub fn selected_idx(&self) -> usize {
        self.selected_idx
    }

    pub fn page_index(&self) -> usize {
        self.selected_idx / PAGE_SIZE
    }

    pub fn page_count(&self) -> usize {
        if self.candidates.is_empty() {
            0
        } else {
            self.candidates.len().div_ceil(PAGE_SIZE)
        }
    }

    pub fn page_range(&self) -> std::ops::Range<usize> {
        let start = self.page_index() * PAGE_SIZE;
        let end = (start + PAGE_SIZE).min(self.candidates.len());
        start..end
    }

    pub fn selected_in_page(&self) -> usize {
        self.selected_idx % PAGE_SIZE
    }

    pub fn is_composing(&self) -> bool {
        !self.preedit.is_empty()
    }

    pub fn inline_digits_active(&self) -> bool {
        self.buffer_wants_inline_digits()
    }

    pub fn last_decode_us(&self) -> u64 {
        self.last_decode_us
    }

    pub fn reset_composition(&mut self) {
        self.preedit.clear();
        self.candidates.clear();
        self.selected_idx = 0;
    }

    pub fn on_focus_change(&mut self) {
        self.reset_composition();
        self.last_kind = LastCommittedKind::None;
        self.last_word_tok = TOK_BOS;
        self.context_tokens.clear();
        self.quote_open = false;
        self.single_quote_open = false;
        self.cn_paren_depth = 0;
        self.prev_commit_before_flip = None;
    }

    /// Passively observe an idle passthrough character (digits, uppercase, code symbols, space)
    /// that TSF did NOT eat so smart punctuation & LM context stay accurate (fixes `你好3.14 -> 你好3。14`,
    /// `你好TODO: -> TODO：`).
    pub fn observe_idle_passthrough_char(&mut self, ch: char) {
        if !self.preedit.is_empty() {
            return;
        }
        if ch.is_ascii_digit() {
            self.last_kind = LastCommittedKind::Digit;
        } else if ch == ' ' {
            // Keep Chinese context across a single space only if needed? No, after space in shell/code,
            // leave context neutral unless Chinese follows.
        } else if ch.is_ascii_uppercase()
            || matches!(
                ch,
                '/' | '-' | '_' | '~' | '@' | '#' | '$' | '`' | '|' | '=' | '+' | '*' | ':'
            )
        {
            self.last_kind = LastCommittedKind::AsciiWord;
        }
    }

    /// Passively observe idle navigation / `Enter` / `Backspace` so new lines reset Chinese punctuation
    /// state (fixes `你好<Enter>.gitignore -> 。gitignore`).
    pub fn observe_idle_passthrough_nav(&mut self, reset_context: bool) {
        if !self.preedit.is_empty() {
            return;
        }
        self.last_kind = LastCommittedKind::None;
        if reset_context {
            self.last_word_tok = TOK_BOS;
            self.context_tokens.clear();
            self.quote_open = false;
            self.single_quote_open = false;
            self.cn_paren_depth = 0;
        }
    }

    /// Exact query used by TSF `OnTestKeyDown` so `OnTestKeyDown` and `OnKeyDown` return 100%
    /// identical `pfEaten` values for idle punctuation.
    pub fn will_transform_idle_punct(&self, ch: char) -> bool {
        if !self.preedit.is_empty() {
            return false;
        }
        match ch {
            '.' | ',' | ';' | ':' | '?' | '!' | '\\' | '[' | ']' | '<' | '>' | '^' | '(' => {
                self.last_kind == LastCommittedKind::Chinese
            }
            ')' => self.last_kind == LastCommittedKind::Chinese || self.cn_paren_depth > 0,
            '"' => self.last_kind == LastCommittedKind::Chinese || self.quote_open,
            _ => false,
        }
    }

    /// Commit a specific candidate index directly (used by mouse click on candidate pills).
    pub fn select_candidate_index(&mut self, idx: usize) -> KeyAction {
        if self.preedit.is_empty() || idx >= self.candidates.len() {
            return KeyAction::PassThrough;
        }
        self.selected_idx = idx;
        self.commit_selected(false)
    }

    /// Move to next candidate page (used by `PageDown`, `=`, or mouse wheel / next arrow).
    pub fn next_page(&mut self) -> KeyAction {
        if self.preedit.is_empty() || self.candidates.is_empty() {
            return KeyAction::PassThrough;
        }
        let pages = self.page_count();
        if pages > 1 {
            let next_p = (self.page_index() + 1) % pages;
            self.selected_idx = next_p * PAGE_SIZE;
        }
        KeyAction::UpdateUi
    }

    /// Move to previous candidate page (used by `PageUp`, `-`, or mouse wheel / prev arrow).
    pub fn prev_page(&mut self) -> KeyAction {
        if self.preedit.is_empty() || self.candidates.is_empty() {
            return KeyAction::PassThrough;
        }
        let pages = self.page_count();
        if pages > 1 {
            let cur_p = self.page_index();
            let prev_p = if cur_p == 0 { pages - 1 } else { cur_p - 1 };
            self.selected_idx = prev_p * PAGE_SIZE;
        }
        KeyAction::UpdateUi
    }

    /// Directly decode a raw string (used by benchmarks and verification suites).
    pub fn decode_now(&mut self, raw: &str) -> Vec<Candidate> {
        let t0 = Instant::now();
        let ctx: Vec<u16> = self.context_tokens.iter().copied().collect();
        let last_seg_kind = match self.last_kind {
            LastCommittedKind::Chinese => SegKind::Chinese,
            LastCommittedKind::AsciiWord | LastCommittedKind::Digit => SegKind::English,
            LastCommittedKind::None => SegKind::Space,
        };
        let res = self.engine.decoder.decode_with_state(
            raw,
            &self.engine.lexicon,
            self.engine.microlm.as_ref(),
            self.last_word_tok,
            last_seg_kind,
            &ctx,
            &self.user_boosts,
            &self.config,
        );
        self.last_decode_us = t0.elapsed().as_micros() as u64;
        res
    }

    fn refresh_candidates(&mut self) {
        if self.preedit.is_empty() {
            self.candidates.clear();
            self.selected_idx = 0;
            return;
        }
        let raw = self.preedit.clone();
        self.candidates = self.decode_now(&raw);
        self.selected_idx = 0;
    }

    pub fn handle_key(&mut self, key: KeyInput) -> KeyAction {
        match key {
            KeyInput::FlipLastCommit => self.handle_flip_last_commit(),

            KeyInput::Escape => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    self.reset_composition();
                    KeyAction::Cancel
                }
            }

            KeyInput::Backspace => {
                if self.preedit.is_empty() {
                    self.last_kind = LastCommittedKind::None;
                    KeyAction::PassThrough
                } else {
                    self.preedit.pop();
                    if self.preedit.is_empty() {
                        self.candidates.clear();
                        self.selected_idx = 0;
                        KeyAction::Cancel
                    } else {
                        self.refresh_candidates();
                        KeyAction::UpdateUi
                    }
                }
            }

            KeyInput::Delete => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    // Eat Delete while composing so host text after composition is never accidentally deleted
                    KeyAction::UpdateUi
                }
            }

            KeyInput::Home => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    self.selected_idx = 0;
                    KeyAction::UpdateUi
                }
            }

            KeyInput::End => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    if !self.candidates.is_empty() {
                        self.selected_idx = self.candidates.len() - 1;
                    }
                    KeyAction::UpdateUi
                }
            }

            KeyInput::Up | KeyInput::Left | KeyInput::ShiftTab => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    if !self.candidates.is_empty() {
                        if self.selected_idx == 0 {
                            self.selected_idx = self.candidates.len() - 1;
                        } else {
                            self.selected_idx -= 1;
                        }
                    }
                    KeyAction::UpdateUi
                }
            }

            KeyInput::Down | KeyInput::Right | KeyInput::Tab => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    if !self.candidates.is_empty() {
                        self.selected_idx = (self.selected_idx + 1) % self.candidates.len();
                    }
                    KeyAction::UpdateUi
                }
            }

            KeyInput::PageUp => self.prev_page(),
            KeyInput::PageDown => self.next_page(),

            KeyInput::Enter => {
                if self.preedit.is_empty() {
                    self.observe_idle_passthrough_nav(true);
                    KeyAction::PassThrough
                } else {
                    // Enter ALWAYS commits exact verbatim ASCII (zero-friction escape hatch!)
                    let raw = self.preedit.clone();
                    let alt_cn = self
                        .candidates
                        .iter()
                        .find(|c| !c.is_raw_ascii)
                        .map(|c| c.text.clone())
                        .unwrap_or_else(|| raw.clone());
                    self.record_commit(&raw, &raw, true, &alt_cn, &[]);
                    self.reset_composition();
                    KeyAction::Commit(raw)
                }
            }

            KeyInput::Space => {
                if self.preedit.is_empty() {
                    KeyAction::PassThrough
                } else {
                    self.commit_selected(true)
                }
            }

            KeyInput::LiteralDigit(ch) => {
                if self.preedit.is_empty() {
                    self.last_kind = LastCommittedKind::Digit;
                    KeyAction::PassThrough
                } else if self.top_is_chinese() && !self.buffer_wants_inline_digits() {
                    let out = self.commit_with_trailing_punct(ch, &ch.to_string());
                    self.last_kind = LastCommittedKind::Digit;
                    KeyAction::Commit(out)
                } else {
                    self.preedit.push(ch);
                    self.refresh_candidates();
                    KeyAction::UpdateUi
                }
            }

            KeyInput::Char(ch) => self.handle_char(ch),
        }
    }

    fn top_is_chinese(&self) -> bool {
        self.candidates
            .get(self.selected_idx)
            .map(|c| !c.is_raw_ascii && c.primary_kind == SegKind::Chinese)
            .unwrap_or(false)
    }

    fn handle_char(&mut self, ch: char) -> KeyAction {
        // Case 1: Composition buffer is EMPTY
        if self.preedit.is_empty() {
            if ch.is_ascii_lowercase() {
                self.preedit.push(ch);
                self.refresh_candidates();
                return KeyAction::UpdateUi;
            }

            if ch.is_ascii_digit() {
                self.last_kind = LastCommittedKind::Digit;
                return KeyAction::PassThrough;
            }

            // Context-smart punctuation when buffer is empty (check BEFORE generic code symbol passthrough
            // so `\` -> `、` and `<`/`>` -> `《`/`》` work right after Chinese!)
            if self.will_transform_idle_punct(ch) {
                if let Some(smart) = self.smart_punctuation(ch) {
                    self.last_kind = if smart.is_ascii() {
                        LastCommittedKind::AsciiWord
                    } else {
                        LastCommittedKind::Chinese
                    };
                    self.record_punct_context(&smart);
                    if smart.len() == 1 && smart.starts_with(ch) {
                        return KeyAction::PassThrough;
                    }
                    return KeyAction::Commit(smart);
                }
            }

            if ch.is_ascii_uppercase()
                || matches!(
                    ch,
                    '/' | '\\' | '-' | '_' | '~' | '@' | '#' | '$' | '`' | '<' | '>' | '|' | '=' | '+' | '*' | ':'
                )
            {
                self.last_kind = LastCommittedKind::AsciiWord;
                return KeyAction::PassThrough;
            }

            return KeyAction::PassThrough;
        }

        // Case 2: Composition buffer is NON-EMPTY
        // Number keys 1..=5 select from the CURRENT PAGE unless buffer looks like code/version (`vec3`, `python3`, `v0`)
        if ('1'..='5').contains(&ch) && !self.buffer_wants_inline_digits() {
            let offset = (ch as u8 - b'1') as usize;
            let page_start = self.page_index() * PAGE_SIZE;
            let abs_idx = page_start + offset;
            if abs_idx < self.candidates.len() {
                self.selected_idx = abs_idx;
                return self.commit_selected(false);
            } else if self.top_is_chinese() {
                let out = self.commit_with_trailing_punct(ch, &ch.to_string());
                self.last_kind = LastCommittedKind::Digit;
                return KeyAction::Commit(out);
            }
        }

        // Number keys 6..=9, 0 while composing Chinese commit candidate + digit (`今天6`, `今天2026`)
        // instead of corrupting Chinese into raw pinyin `jintian6`!
        if ch.is_ascii_digit() && self.top_is_chinese() && !self.buffer_wants_inline_digits() {
            let out = self.commit_with_trailing_punct(ch, &ch.to_string());
            self.last_kind = LastCommittedKind::Digit;
            return KeyAction::Commit(out);
        }

        // `-` and `=` paginate candidates when composing pure Chinese with > 1 page!
        if matches!(ch, '-' | '=')
            && self.top_is_chinese()
            && !self.buffer_wants_inline_digits()
            && self.page_count() > 1
        {
            return if ch == '-' {
                self.prev_page()
            } else {
                self.next_page()
            };
        }

        // Letters stay in composition buffer
        if ch.is_ascii_alphabetic() {
            self.preedit.push(ch);
            self.refresh_candidates();
            return KeyAction::UpdateUi;
        }

        // Apostrophe `'`: keep inline for pinyin separators (`xi'an`) and English contractions (`don't`);
        // preserve closing `'` in code (`'hello'`) via decoder literal edge.
        if ch == '\'' {
            self.preedit.push('\'');
            self.refresh_candidates();
            return KeyAction::UpdateUi;
        }

        if ch.is_ascii_digit() || matches!(ch, '_' | '-' | '/' | '@') {
            self.preedit.push(ch);
            self.refresh_candidates();
            return KeyAction::UpdateUi;
        }

        // Dot `.` and Colon `:`: keep inline in filenames/URLs/versions/namespaces (`foo.rs`, `v0.1`, `http:`, `std::`),
        // otherwise if top candidate is Chinese prose, commit Chinese + `。` / `：`!
        if matches!(ch, '.' | ':') {
            let top_is_ascii = self
                .candidates
                .get(self.selected_idx)
                .map(|c| {
                    c.is_raw_ascii
                        || c.primary_kind == SegKind::Code
                        || c.primary_kind == SegKind::English
                })
                .unwrap_or(true);
            if top_is_ascii || self.buffer_wants_inline_digits() {
                self.preedit.push(ch);
                self.refresh_candidates();
                return KeyAction::UpdateUi;
            }
            let cn_p = if ch == '.' { "。" } else { "：" };
            let out = self.commit_with_trailing_punct(ch, cn_p);
            return KeyAction::Commit(out);
        }

        // Other punctuation while composing: commit active candidate + context-matched punctuation
        if matches!(
            ch,
            ',' | ';' | '?' | '!' | '(' | ')' | '"' | '[' | ']' | '\\' | '<' | '>' | '^'
        ) {
            let top_is_cn = self.top_is_chinese();
            let force_cn_close =
                (ch == '"' && self.quote_open) || (ch == ')' && self.cn_paren_depth > 0);
            let punct = if top_is_cn || force_cn_close {
                self.map_cn_punct(ch)
            } else {
                ch.to_string()
            };
            let out = self.commit_with_trailing_punct(ch, &punct);
            return KeyAction::Commit(out);
        }

        // Anything else (`+`, `=`, `*`, etc.): commit active candidate + literal char and record full commit
        let out = self.commit_with_trailing_punct(ch, &ch.to_string());
        KeyAction::Commit(out)
    }

    fn buffer_wants_inline_digits(&self) -> bool {
        let b = self.preedit.as_bytes();
        if b.is_empty() {
            return false;
        }
        if self.preedit.contains('.')
            || self.preedit.contains('_')
            || self.preedit.contains('-')
            || self.preedit.contains('/')
            || self.preedit.contains('@')
            || self.preedit.contains(':')
            || b.iter().any(|c| c.is_ascii_digit())
        {
            return true;
        }
        // Only treat uppercase in preedit as inline-digit code when the top candidate is NOT mixed Chinese
        // (so `dabaoWindowsanzhuangbao` and `wozaiyongGitHub` keep `1-5` selection working!).
        if b.iter().any(|c| c.is_ascii_uppercase()) && !self.top_is_chinese() {
            return true;
        }
        let lower = self.preedit.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "v" | "i"
                | "x"
                | "p"
                | "f"
                | "u"
                | "s"
                | "h"
                | "o"
                | "c"
                | "k"
                | "vec"
                | "mat"
                | "ivec"
                | "uvec"
                | "tex"
                | "arg"
                | "var"
                | "col"
                | "row"
                | "utf"
                | "int"
                | "uint"
                | "fp"
                | "bf"
                | "dx"
                | "d3d"
                | "sha"
                | "md"
                | "mp"
                | "win"
                | "py"
                | "python"
                | "rtx"
                | "gpt"
                | "qwen"
                | "llama"
                | "claude"
                | "gemini"
                | "http"
                | "ipv"
                | "tls"
                | "cuda"
                | "ps"
                | "rc"
                | "es"
        ) {
            return true;
        }
        // Mid-sentence tech stems before digits (`yongfp16`, `yongdx12`, `yongwin32`, `xievec3`)
        for stem in [
            "fp", "bf", "int", "uint", "utf", "dx", "d3d", "win", "vec", "mat", "http", "ipv",
            "gpt", "rtx",
        ] {
            if lower.len() > stem.len() + 1 && lower.ends_with(stem) {
                return true;
            }
        }
        false
    }

    fn smart_punctuation(&mut self, ch: char) -> Option<String> {
        let is_cn = self.last_kind == LastCommittedKind::Chinese;
        match ch {
            '.' => Some(if is_cn { "。" } else { "." }.to_string()),
            ',' => Some(if is_cn { "，" } else { "," }.to_string()),
            ';' => Some(if is_cn { "；" } else { ";" }.to_string()),
            ':' => Some(if is_cn { "：" } else { ":" }.to_string()),
            '?' => Some(if is_cn { "？" } else { "?" }.to_string()),
            '!' => Some(if is_cn { "！" } else { "!" }.to_string()),
            '\\' => Some(if is_cn { "、" } else { "\\" }.to_string()),
            '[' => Some(if is_cn { "【" } else { "[" }.to_string()),
            ']' => Some(if is_cn { "】" } else { "]" }.to_string()),
            '<' => Some(if is_cn { "《" } else { "<" }.to_string()),
            '>' => Some(if is_cn { "》" } else { ">" }.to_string()),
            '^' => Some(if is_cn { "……" } else { "^" }.to_string()),
            '"' => {
                if is_cn || self.quote_open {
                    self.quote_open = !self.quote_open;
                    Some(if self.quote_open { "“" } else { "”" }.to_string())
                } else {
                    Some("\"".to_string())
                }
            }
            '(' => {
                if is_cn {
                    self.cn_paren_depth = self.cn_paren_depth.saturating_add(1);
                    Some("（".to_string())
                } else {
                    Some("(".to_string())
                }
            }
            ')' => {
                if self.cn_paren_depth > 0 {
                    self.cn_paren_depth -= 1;
                    Some("）".to_string())
                } else if is_cn {
                    Some("）".to_string())
                } else {
                    Some(")".to_string())
                }
            }
            _ => None,
        }
    }

    fn map_cn_punct(&mut self, ch: char) -> String {
        match ch {
            ',' => "，".into(),
            '.' => "。".into(),
            ';' => "；".into(),
            ':' => "：".into(),
            '?' => "？".into(),
            '!' => "！".into(),
            '\\' => "、".into(),
            '[' => "【".into(),
            ']' => "】".into(),
            '<' => "《".into(),
            '>' => "》".into(),
            '^' => "……".into(),
            '(' => {
                self.cn_paren_depth = self.cn_paren_depth.saturating_add(1);
                "（".into()
            }
            ')' => {
                self.cn_paren_depth = self.cn_paren_depth.saturating_sub(1);
                "）".into()
            }
            '"' => {
                self.quote_open = !self.quote_open;
                if self.quote_open { "“" } else { "”" }.into()
            }
            _ => ch.to_string(),
        }
    }

    fn commit_selected(&mut self, triggered_by_space: bool) -> KeyAction {
        let text = self.commit_text_only(triggered_by_space);
        KeyAction::Commit(text)
    }

    fn commit_with_trailing_punct(&mut self, raw_punct: char, emitted_punct: &str) -> String {
        let raw_keys_full = format!("{}{}", self.preedit, raw_punct);
        let committed_base = self.commit_text_only(false);
        let full_out = format!("{committed_base}{emitted_punct}");
        if let Some(rec) = &mut self.last_commit {
            rec.raw_keys = raw_keys_full;
            rec.committed = full_out.clone();
            if rec.was_raw_ascii {
                rec.alt_decoded = format!("{}{}", rec.alt_decoded, emitted_punct);
            }
        }
        // Keep `last_kind` aligned with the emitted trailing punctuation (fixes `我是UI，` losing Chinese context!)
        if let Some(p_ch) = emitted_punct.chars().last() {
            self.last_kind = if p_ch.is_ascii_digit() {
                LastCommittedKind::Digit
            } else if p_ch.is_ascii() {
                LastCommittedKind::AsciiWord
            } else {
                LastCommittedKind::Chinese
            };
        }
        self.record_punct_context(emitted_punct);
        full_out
    }

    /// Propagate Chinese discourse punctuation (`，。！？、：；`) into both Kneser-Ney `last_word_tok`
    /// and the 2-layer Char-Hybrid GRU `context_tokens` so multi-clause typing stays coherent.
    fn record_punct_context(&mut self, emitted_punct: &str) {
        for p_ch in emitted_punct.chars() {
            if !matches!(p_ch, '，' | '。' | '？' | '！' | '、' | '：' | '；') {
                continue;
            }
            self.last_word_tok = self
                .engine
                .lexicon
                .lookup_punct_tok(p_ch)
                .unwrap_or(TOK_BOS);
            if let Some(lm) = &self.engine.microlm {
                if lm.is_char_hybrid() {
                    let pt = lm.encode_char(p_ch);
                    if pt != crate::lexicon::TOK_UNK_CN && pt != TOK_BOS {
                        if self.context_tokens.len() >= 24 {
                            self.context_tokens.pop_front();
                        }
                        self.context_tokens.push_back(pt);
                    }
                }
            }
        }
    }

    /// Prime session state with prior committed text (e.g. `"以后作为独立 Release Data Asset 上传，"`)
    /// for coherent multi-clause benchmarks and tests.
    pub fn feed_committed_context(&mut self, committed_text: &str) {
        self.on_focus_change();
        let trimmed = committed_text.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(last_ch) = trimmed.chars().last() {
            self.last_kind = if last_ch.is_ascii_digit() {
                LastCommittedKind::Digit
            } else if last_ch.is_ascii() {
                LastCommittedKind::AsciiWord
            } else {
                LastCommittedKind::Chinese
            };
            if let Some(pt) = self.engine.lexicon.lookup_punct_tok(last_ch) {
                self.last_word_tok = pt;
            }
        }
        if let Some(lm) = &self.engine.microlm {
            if lm.is_char_hybrid() {
                let mut enc = Vec::new();
                lm.encode_mixed_text(trimmed, &mut enc);
                for t in enc {
                    if t != TOK_BOS {
                        if self.context_tokens.len() >= 24 {
                            self.context_tokens.pop_front();
                        }
                        self.context_tokens.push_back(t);
                    }
                }
            }
        }
    }

    fn boost_user_choice(&mut self, raw_key: &str, text: &str, delta: f32) {
        if raw_key.is_empty()
            || text.is_empty()
            || raw_key.len() > 36
            || text.chars().count() > 20
        {
            return;
        }
        let lower_raw = raw_key.to_ascii_lowercase();
        let full_k = format!("{lower_raw}\t{text}");
        let entry = self.user_boosts.entry(full_k).or_insert(0.0);
        *entry = (*entry + delta).clamp(-4.0, 12.0);
        if !text.is_ascii() && text.chars().count() <= 6 {
            let word_entry = self.user_boosts.entry(text.to_string()).or_insert(0.0);
            *word_entry = (*word_entry + delta * 0.5).clamp(-3.0, 6.0);
        }
        if self.user_boosts.len() > 512 {
            let mut pairs: Vec<(String, f32)> = self.user_boosts.drain().collect();
            pairs.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            pairs.truncate(384);
            self.user_boosts.extend(pairs);
        }
        self.persist_user_history();
    }

    fn commit_text_only(&mut self, append_space_if_ascii: bool) -> String {
        let raw = self.preedit.clone();
        let chosen = self
            .candidates
            .get(self.selected_idx)
            .cloned()
            .unwrap_or_else(|| Candidate {
                text: raw.clone(),
                score: 0.0,
                is_raw_ascii: true,
                had_rollover: false,
                tokens: vec![],
                consumed_bytes: raw.len(),
                primary_kind: SegKind::English,
                preedit_segmented: raw.clone(),
            });

        let alt_cn = self
            .candidates
            .iter()
            .find(|c| !c.is_raw_ascii)
            .map(|c| c.text.clone())
            .unwrap_or_else(|| chosen.text.clone());

        let mut out_text = chosen.text.clone();
        let pure_ascii_commit = self.config.append_space_after_ascii_commit
            && chosen.is_raw_ascii
            && !out_text.is_empty()
            && out_text.is_ascii()
            && append_space_if_ascii;
        if pure_ascii_commit {
            out_text.push(' ');
        }

        // Personal frequency adaptation: learn from non-default picks (both Chinese & English!)
        if self.selected_idx > 0 {
            self.boost_user_choice(&raw, &chosen.text, 2.2);
        }

        self.record_commit(&raw, &out_text, chosen.is_raw_ascii, &alt_cn, &chosen.tokens);
        self.reset_composition();
        out_text
    }

    fn record_commit(
        &mut self,
        raw: &str,
        committed: &str,
        was_raw_ascii: bool,
        alt_cn: &str,
        tokens: &[u16],
    ) {
        let trimmed = committed.trim_end();
        self.last_kind = if let Some(last_ch) = trimmed.chars().last() {
            if last_ch.is_ascii_digit() {
                LastCommittedKind::Digit
            } else if last_ch.is_ascii() {
                LastCommittedKind::AsciiWord
            } else {
                LastCommittedKind::Chinese
            }
        } else {
            LastCommittedKind::None
        };

        if let Some(&last_w) = tokens.last() {
            if last_w != TOK_BOS {
                self.last_word_tok = last_w;
            }
        }

        if let Some(lm) = &self.engine.microlm {
            if lm.is_char_hybrid() {
                let mut enc = Vec::new();
                lm.encode_mixed_text(committed, &mut enc);
                for t in enc {
                    if t != TOK_BOS {
                        if self.context_tokens.len() >= 24 {
                            self.context_tokens.pop_front();
                        }
                        self.context_tokens.push_back(t);
                    }
                }
            } else {
                for &t in tokens {
                    if t != TOK_BOS {
                        if self.context_tokens.len() >= 12 {
                            self.context_tokens.pop_front();
                        }
                        self.context_tokens.push_back(t);
                    }
                }
            }
        } else {
            for &t in tokens {
                if t != TOK_BOS {
                    if self.context_tokens.len() >= 12 {
                        self.context_tokens.pop_front();
                    }
                    self.context_tokens.push_back(t);
                }
            }
        }

        self.last_commit = Some(LastCommitRecord {
            raw_keys: raw.to_string(),
            committed: committed.to_string(),
            was_raw_ascii,
            alt_decoded: alt_cn.to_string(),
        });
        self.prev_commit_before_flip = None;
    }

    /// Roll back the `last_commit` state update if the host rejected `EditOp::ReplaceLast`.
    pub fn revert_last_flip(&mut self) {
        if let Some((old_rec, old_kind)) = self.prev_commit_before_flip.take() {
            self.last_commit = old_rec;
            self.last_kind = old_kind;
        }
    }

    fn handle_flip_last_commit(&mut self) -> KeyAction {
        // If currently composing, flip immediately between top Chinese candidate and verbatim raw ASCII!
        if !self.preedit.is_empty() {
            if let Some(raw_idx) = self.candidates.iter().position(|c| c.is_raw_ascii) {
                if self.selected_idx == raw_idx {
                    if let Some(cn_idx) = self.candidates.iter().position(|c| !c.is_raw_ascii) {
                        self.selected_idx = cn_idx;
                        return KeyAction::UpdateUi;
                    }
                } else {
                    self.selected_idx = raw_idx;
                    return KeyAction::UpdateUi;
                }
            } else {
                // Synthesize verbatim raw ASCII candidate so `Ctrl+;` always works mid-composition!
                let raw = self.preedit.clone();
                self.candidates.push(Candidate {
                    text: raw.clone(),
                    score: -50.0,
                    is_raw_ascii: true,
                    had_rollover: false,
                    tokens: Vec::new(),
                    consumed_bytes: raw.len(),
                    primary_kind: SegKind::English,
                    preedit_segmented: raw,
                });
                self.selected_idx = self.candidates.len() - 1;
                return KeyAction::UpdateUi;
            }
            return KeyAction::PassThrough;
        }

        let Some(prev) = self.last_commit.clone() else {
            return KeyAction::PassThrough;
        };

        let replacement = if prev.was_raw_ascii {
            if prev.alt_decoded != prev.raw_keys && !prev.alt_decoded.is_empty() {
                prev.alt_decoded.clone()
            } else {
                let cands = self.decode_now(&prev.raw_keys);
                cands
                    .into_iter()
                    .find(|c| !c.is_raw_ascii)
                    .map(|c| c.text)
                    .unwrap_or_else(|| prev.raw_keys.clone())
            }
        } else {
            prev.raw_keys.clone()
        };

        if replacement == prev.committed {
            return KeyAction::PassThrough;
        }

        let delete_utf16_len = prev.committed.encode_utf16().count();
        let expected_prev = prev.committed.clone();

        self.prev_commit_before_flip = Some((self.last_commit.clone(), self.last_kind));

        // Learn from user's explicit undo-flip correction!
        self.boost_user_choice(&prev.raw_keys, &replacement, 2.5);

        self.last_commit = Some(LastCommitRecord {
            raw_keys: prev.raw_keys,
            committed: replacement.clone(),
            was_raw_ascii: !prev.was_raw_ascii,
            alt_decoded: if prev.was_raw_ascii {
                replacement.clone()
            } else {
                prev.committed
            },
        });

        self.last_kind = if replacement.is_ascii() {
            LastCommittedKind::AsciiWord
        } else {
            LastCommittedKind::Chinese
        };

        KeyAction::ReplaceLastCommit {
            delete_utf16_len,
            expected_prev,
            replacement,
        }
    }
}
