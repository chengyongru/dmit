//! Stateful keystroke session: zero-intercept passthrough for code/CLI starts,
//! context-smart punctuation (`3.14` vs `你好。`), 1-key Undo / In-Place Re-decode (`Ctrl + ;`),
//! and personal frequency learning.

use crate::decoder::{Candidate, DecodeConfig, Decoder, SegKind};
use crate::lexicon::{Lexicon, TOK_BOS};
use crate::microlm::MicroLm;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyInput {
    Char(char),
    Space,
    Enter,
    Backspace,
    Escape,
    Tab,
    Up,
    Down,
    Left,
    Right,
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
    context_tokens: VecDeque<u16>,
    last_kind: LastCommittedKind,
    last_commit: Option<LastCommitRecord>,
    user_boosts: HashMap<String, f32>,
    last_decode_us: u64,
    quote_open: bool,
}

impl DmitSession {
    pub fn new(engine: Arc<DmitEngine>) -> Self {
        Self {
            engine,
            config: DecodeConfig::default(),
            preedit: String::new(),
            candidates: Vec::new(),
            selected_idx: 0,
            context_tokens: VecDeque::with_capacity(16),
            last_kind: LastCommittedKind::None,
            last_commit: None,
            user_boosts: HashMap::new(),
            last_decode_us: 0,
            quote_open: false,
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

    pub fn is_composing(&self) -> bool {
        !self.preedit.is_empty()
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
        self.context_tokens.clear();
    }

    /// Directly decode a raw string (used by benchmarks and verification suites).
    pub fn decode_now(&mut self, raw: &str) -> Vec<Candidate> {
        let t0 = Instant::now();
        let ctx: Vec<u16> = self.context_tokens.iter().copied().collect();
        let res = self.engine.decoder.decode(
            raw,
            &self.engine.lexicon,
            self.engine.microlm.as_ref(),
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

            KeyInput::Up | KeyInput::Left => {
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

            KeyInput::Enter => {
                if self.preedit.is_empty() {
                    self.last_kind = LastCommittedKind::None;
                    self.context_tokens.clear();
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
                    // If the user is actively typing a multi-word CLI command or English phrase
                    // like `git` -> Space -> `status`, check if keeping space inline makes sense?
                    // Wait: on Space, commit the active candidate cleanly; if it's a CLI verb like `git`
                    // and the user presses Space, committing `"git "` immediately gives them natural
                    // real-time terminal feedback AND allows them to keep typing `status` right away!
                    self.commit_selected(true)
                }
            }

            KeyInput::Char(ch) => self.handle_char(ch),
        }
    }

    fn handle_char(&mut self, ch: char) -> KeyAction {
        // Case 1: Composition buffer is EMPTY
        if self.preedit.is_empty() {
            // Pure lowercase a..=z enters zero-Shift unified composition!
            if ch.is_ascii_lowercase() {
                self.preedit.push(ch);
                self.refresh_candidates();
                return KeyAction::UpdateUi;
            }

            // Digits pass straight through and remember Digit context (so `3.14` never becomes `3。14`!)
            if ch.is_ascii_digit() {
                self.last_kind = LastCommittedKind::Digit;
                return KeyAction::PassThrough;
            }

            // Uppercase A..=Z or leading code symbols (`:`, `/`, `-`, `_`, `~`, `@`, `#`) pass straight through!
            if ch.is_ascii_uppercase()
                || matches!(
                    ch,
                    '/' | '\\' | '-' | '_' | '~' | '@' | '#' | '$' | '`' | '<' | '>' | '|' | '=' | '+' | '*'
                )
            {
                self.last_kind = LastCommittedKind::AsciiWord;
                return KeyAction::PassThrough;
            }

            // Context-smart punctuation when buffer is empty
            if let Some(smart) = self.smart_punctuation(ch) {
                self.last_kind = if smart.is_ascii() {
                    LastCommittedKind::AsciiWord
                } else {
                    LastCommittedKind::Chinese
                };
                if smart.len() == 1 && smart.starts_with(ch) {
                    return KeyAction::PassThrough;
                }
                return KeyAction::Commit(smart);
            }

            return KeyAction::PassThrough;
        }

        // Case 2: Composition buffer is NON-EMPTY
        // Number keys 1..=5 select visible candidate directly - UNLESS buffer looks like a code/version
        // identifier (e.g. `vec3`, `mat4`, `h2`, `u1`, `v0`, `utf8`, `192.168`) where digits belong inline!
        if ('1'..='5').contains(&ch) && !self.buffer_wants_inline_digits() {
            let idx = (ch as u8 - b'1') as usize;
            if idx < self.candidates.len().min(5) {
                self.selected_idx = idx;
                return self.commit_selected(false);
            }
        }

        // Letters, apostrophe, and inline code characters stay in buffer when appropriate
        if ch.is_ascii_alphabetic() || ch == '\'' {
            self.preedit.push(ch);
            self.refresh_candidates();
            return KeyAction::UpdateUi;
        }

        if ch.is_ascii_digit() || matches!(ch, '_' | '-' | '/' | '@' | ':') {
            self.preedit.push(ch);
            self.refresh_candidates();
            return KeyAction::UpdateUi;
        }

        // Dot `.`: keep inline inside filenames/versions/identifiers (`foo.rs`, `v0.1`, `a.b`);
        // otherwise if top candidate is Chinese prose, commit Chinese + `。` AND record full commit for Ctrl+;!
        if ch == '.' {
            let top_is_ascii = self
                .candidates
                .get(self.selected_idx)
                .map(|c| c.is_raw_ascii || c.primary_kind == SegKind::Code || c.primary_kind == SegKind::English)
                .unwrap_or(true);
            if top_is_ascii || self.buffer_wants_inline_digits() {
                self.preedit.push('.');
                self.refresh_candidates();
                return KeyAction::UpdateUi;
            }
            let out = self.commit_with_trailing_punct('.', "。");
            self.last_kind = LastCommittedKind::Chinese;
            return KeyAction::Commit(out);
        }

        // Other punctuation while composing: commit active candidate + context-matched punctuation
        // while preserving full trailing punctuation inside `last_commit` so `Ctrl + ;` flips cleanly!
        if matches!(ch, ',' | ';' | '?' | '!' | '(' | ')' | '"' | '[' | ']') {
            let top_is_cn = self
                .candidates
                .get(self.selected_idx)
                .map(|c| !c.is_raw_ascii && c.primary_kind == SegKind::Chinese)
                .unwrap_or(false);
            let punct = if top_is_cn {
                self.map_cn_punct(ch)
            } else {
                ch.to_string()
            };
            let out = self.commit_with_trailing_punct(ch, &punct);
            return KeyAction::Commit(out);
        }

        // Anything else: commit active candidate and append char
        let committed = self.commit_text_only(false);
        KeyAction::Commit(format!("{committed}{ch}"))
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
            || b.iter().any(|c| c.is_ascii_digit() || c.is_ascii_uppercase())
        {
            return true;
        }
        // Common short code/shader/version prefixes preceding digits:
        // `v0`, `i5`, `u1`, `h2`, `vec3`, `mat4`, `arg1`, `utf8`, `int8`, `fp16`, `x64`
        matches!(
            self.preedit.as_str(),
            "v" | "i"
                | "x"
                | "p"
                | "f"
                | "u"
                | "s"
                | "h"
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
                | "fp"
                | "bf"
                | "dx"
                | "sha"
                | "win"
                | "py"
                | "rtx"
                | "gpt"
        )
    }

    fn smart_punctuation(&mut self, ch: char) -> Option<String> {
        match ch {
            '.' => match self.last_kind {
                LastCommittedKind::Chinese => Some("。".to_string()),
                _ => Some(".".to_string()),
            },
            ',' => match self.last_kind {
                LastCommittedKind::Chinese => Some("，".to_string()),
                _ => Some(",".to_string()),
            },
            ';' => match self.last_kind {
                LastCommittedKind::Chinese => Some("；".to_string()),
                _ => Some(";".to_string()),
            },
            ':' => match self.last_kind {
                LastCommittedKind::Chinese => Some("：".to_string()),
                _ => Some(":".to_string()),
            },
            '?' => match self.last_kind {
                LastCommittedKind::Chinese => Some("？".to_string()),
                _ => Some("?".to_string()),
            },
            '!' => match self.last_kind {
                LastCommittedKind::Chinese => Some("！".to_string()),
                _ => Some("!".to_string()),
            },
            '"' => match self.last_kind {
                LastCommittedKind::Chinese => {
                    self.quote_open = !self.quote_open;
                    Some(if self.quote_open { "“" } else { "”" }.to_string())
                }
                _ => Some("\"".to_string()),
            },
            '(' => match self.last_kind {
                LastCommittedKind::Chinese => Some("（".to_string()),
                _ => Some("(".to_string()),
            },
            ')' => match self.last_kind {
                LastCommittedKind::Chinese => Some("）".to_string()),
                _ => Some(")".to_string()),
            },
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
            '(' => "（".into(),
            ')' => "）".into(),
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
        full_out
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

        // When Space commits a pure English/CLI token (like `git` -> Space -> `status`),
        // append the space seamlessly so typing `git status` takes zero extra spacebars!
        let mut out_text = chosen.text.clone();
        let pure_ascii_commit = chosen.is_raw_ascii
            && !out_text.is_empty()
            && out_text.is_ascii()
            && append_space_if_ascii;
        if pure_ascii_commit {
            out_text.push(' ');
        }

        // Personal frequency adaptation: gently boost user-selected candidates
        if self.selected_idx > 0 && !chosen.is_raw_ascii {
            let entry = self.user_boosts.entry(chosen.text.clone()).or_insert(0.0);
            *entry = (*entry + 1.2).min(4.8);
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

        for &t in tokens {
            if t != TOK_BOS {
                if self.context_tokens.len() >= 12 {
                    self.context_tokens.pop_front();
                }
                self.context_tokens.push_back(t);
            }
        }

        self.last_commit = Some(LastCommitRecord {
            raw_keys: raw.to_string(),
            committed: committed.to_string(),
            was_raw_ascii,
            alt_decoded: alt_cn.to_string(),
        });
    }

    fn handle_flip_last_commit(&mut self) -> KeyAction {
        // If currently composing, flip immediately between top Chinese candidate and raw ASCII!
        if !self.preedit.is_empty() {
            if let Some(raw_idx) = self.candidates.iter().position(|c| c.is_raw_ascii) {
                if self.selected_idx == raw_idx {
                    self.selected_idx = 0;
                } else {
                    self.selected_idx = raw_idx;
                }
                return KeyAction::UpdateUi;
            }
            return KeyAction::PassThrough;
        }

        let Some(prev) = self.last_commit.clone() else {
            return KeyAction::PassThrough;
        };

        let replacement = if prev.was_raw_ascii {
            // Flip raw ASCII -> top Chinese decode!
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
            // Flip decoded Chinese -> exact raw ASCII!
            prev.raw_keys.clone()
        };

        if replacement == prev.committed {
            return KeyAction::PassThrough;
        }

        let delete_utf16_len = prev.committed.encode_utf16().count();
        let expected_prev = prev.committed.clone();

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
