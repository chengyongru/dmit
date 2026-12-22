//! Canonical Mandarin full-pinyin syllable set (~415 syllables) +
//! biomechanical fast-typing fault-tolerance automaton:
//! 1. Cross-hand rollover transpositions (`laing -> liang`, `shaung -> shuang`, `zhagn -> zhang`)
//! 2. Accidental double-tap key bounce (`keneeng -> ke + neng`, `shuurufa -> shu + ru + fa`)
//! 3. Multi-syllable consonant vowel-drop abbreviations (`doubshi -> dou + bu + shi`, `bshi -> bu + shi`)
//! 4. Mandarin flat/retroflex & front/back nasal fuzzy pinyin (`z<->zh`, `s<->sh`, `-in<->-ing`, ...)
//!
//! Emits purely structural `SyllableEdit` tags (zero hand-tuned float penalties); all
//! probabilistic weights are learned end-to-end by `NeuralLatticeScorer`.

use std::collections::{HashMap, HashSet};

pub const CANONICAL_SYLLABLES: &[&str] = &[
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hm", "hng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lue", "lun", "luo", "lv", "lve",
    "m", "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
    "n", "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nue", "nun", "nuo", "nv", "nve",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
];

/// High-frequency consonant-initial expansions for dropped vowels inside multi-syllable Chinese words
/// (e.g. `doubshi` -> `dou + bu + shi` = "都不是", `bshi` -> `bu + shi` = "不是").
/// Restricted by the decoder strictly to multi-syllable dictionary words so English prefixes stay clean.
#[inline]
fn consonant_abbreviations(b: u8) -> &'static [&'static str] {
    match b {
        b'b' => &["bu"],
        b'p' => &["pu"],
        b'm' => &["mei", "me"],
        b'f' => &["fa", "fu"],
        b'd' => &["dou", "de", "du"],
        b't' => &["ta", "te"],
        b'n' => &["ni", "na", "ne"],
        b'l' => &["le", "la"],
        b'g' => &["ge"],
        b'k' => &["ke"],
        b'h' => &["hai", "he", "hen", "hao", "ha", "hui"],
        b'j' => &["jiu", "ji"],
        b'q' => &["qi", "qu"],
        b'x' => &["xi", "xu"],
        b'z' => &["zai", "zi", "zen", "zhe", "zhi"],
        b'c' => &["ci"],
        b's' => &["shi", "si", "shen", "shuo", "shang"],
        b'r' => &["ru", "re"],
        b'w' => &["wo", "wei", "wen"],
        b'y' => &["yi", "you", "yao", "ye"],
        _ => &[],
    }
}

/// Ultra-high-frequency single Chinese characters for a trailing incomplete 1-2 char consonant onset
/// at the active right edge of a Chinese clause (e.g. `jintianxiawuw` -> `今天下午我`).
#[inline]
pub fn trailing_onset_common_chars(onset: &str) -> &'static [(&'static str, &'static str)] {
    match onset {
        "w" => &[("wo", "我"), ("wei", "为")],
        "z" => &[("zai", "在"), ("zhe", "这")],
        "d" => &[("de", "的"), ("dou", "都")],
        "l" => &[("le", "了"), ("lai", "来")],
        "s" => &[("shi", "是"), ("shuo", "说")],
        "sh" => &[("shi", "是"), ("shang", "上")],
        "zh" => &[("zhe", "这"), ("zhi", "只")],
        "ch" => &[("chu", "出"), ("chi", "吃")],
        "b" => &[("bu", "不"), ("ba", "吧")],
        "m" => &[("ma", "吗"), ("mei", "没")],
        "n" => &[("ni", "你"), ("ne", "呢")],
        "y" => &[("you", "有"), ("yi", "一")],
        "j" => &[("jiu", "就"), ("ji", "几")],
        "h" => &[("he", "和"), ("hai", "还")],
        "g" => &[("ge", "个"), ("gei", "给")],
        "t" => &[("ta", "他"), ("tai", "太")],
        "k" => &[("kan", "看"), ("ke", "可")],
        "q" => &[("qu", "去"), ("qi", "起")],
        "x" => &[("xiang", "想"), ("xian", "先")],
        "r" => &[("rang", "让"), ("ren", "人")],
        "f" => &[("fa", "发"), ("fang", "放")],
        "c" => &[("cai", "才"), ("cong", "从")],
        "p" => &[("pao", "跑"), ("pa", "怕")],
        _ => &[],
    }
}

/// Pure structural edit classification for a syllable alignment (zero magic penalties).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SyllableEdit {
    Exact = 0,
    UmlautAlias = 1,
    RolloverHot = 2,
    RolloverCold = 3,
    RolloverCanon = 4,
    DoubleTap = 5,
    VowelDropAbbrev = 6,
    FuzzyRetroflex = 7,
    FuzzyNasal = 8,
}

impl SyllableEdit {
    #[inline]
    pub fn is_exact(self) -> bool {
        self == Self::Exact
    }

    #[inline]
    pub fn is_transposed_or_typo(self) -> bool {
        matches!(
            self,
            Self::RolloverHot
                | Self::RolloverCold
                | Self::RolloverCanon
                | Self::DoubleTap
                | Self::VowelDropAbbrev
        )
    }

    #[inline]
    pub fn is_abbrev(self) -> bool {
        self == Self::VowelDropAbbrev
    }

    #[inline]
    pub fn is_fuzzy(self) -> bool {
        matches!(self, Self::FuzzyRetroflex | Self::FuzzyNasal)
    }

    /// Structural priority rank for deterministic branch ordering (lower is preferred).
    #[inline]
    pub fn structural_rank(self) -> u8 {
        self as u8
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SyllableMatch {
    pub canonical: &'static str,
    pub end_pos: usize,
    pub edit: SyllableEdit,
}

impl SyllableMatch {
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.edit.is_exact()
    }

    #[inline]
    pub fn is_transposed(&self) -> bool {
        self.edit.is_transposed_or_typo()
    }

    #[inline]
    pub fn is_abbrev(&self) -> bool {
        self.edit.is_abbrev()
    }

    #[inline]
    pub fn is_fuzzy(&self) -> bool {
        self.edit.is_fuzzy()
    }
}

#[derive(Clone, Copy)]
struct SylTrieNode {
    next: [u16; 26],
    canon: Option<&'static str>,
    is_standard: bool,
}

pub struct SyllableAutomaton {
    trie: Vec<SylTrieNode>,
    /// Maps non-canonical (or biomechanically common swapped) lowercase keys -> Vec<(canonical, SyllableEdit)>
    variants: HashMap<String, Vec<(&'static str, SyllableEdit)>>,
    /// Mandarin fuzzy pinyin variants (`z<->zh`, `c<->ch`, `s<->sh`, `-in<->-ing`, `-en<->-eng`, `-an<->-ang`)
    fuzzy_variants: HashMap<&'static str, Vec<(&'static str, SyllableEdit)>>,
    max_len: usize,
}

impl SyllableAutomaton {
    pub fn new() -> Self {
        let mut exact = HashSet::with_capacity(512);
        let mut trie = vec![SylTrieNode {
            next: [0; 26],
            canon: None,
            is_standard: false,
        }];
        let mut max_len = 0usize;
        for &syl in CANONICAL_SYLLABLES {
            exact.insert(syl);
            max_len = max_len.max(syl.len());
            let mut cur = 0usize;
            for &b in syl.as_bytes() {
                let idx = (b - b'a') as usize;
                let nxt = trie[cur].next[idx] as usize;
                if nxt == 0 {
                    let nid = trie.len() as u16;
                    trie.push(SylTrieNode {
                        next: [0; 26],
                        canon: None,
                        is_standard: false,
                    });
                    trie[cur].next[idx] = nid;
                    cur = nid as usize;
                } else {
                    cur = nxt;
                }
            }
            trie[cur].canon = Some(syl);
            trie[cur].is_standard = !matches!(syl, "m" | "n" | "ng" | "hm" | "hng");
        }

        let mut variants: HashMap<String, Vec<(&'static str, SyllableEdit)>> =
            HashMap::with_capacity(2048);

        for &syl in CANONICAL_SYLLABLES {
            let bytes = syl.as_bytes();
            if bytes.len() < 3 {
                continue;
            }
            for i in 0..(bytes.len() - 1) {
                if bytes[i] == bytes[i + 1] {
                    continue;
                }
                let mut swapped = bytes.to_vec();
                swapped.swap(i, i + 1);
                let key = String::from_utf8(swapped).unwrap();

                let pair = (bytes[i], bytes[i + 1]);
                let is_cross_hand_hot = matches!(
                    pair,
                    (b'i', b'a')
                        | (b'u', b'a')
                        | (b'n', b'g')
                        | (b'a', b'n')
                        | (b'e', b'n')
                        | (b'i', b'n')
                        | (b'u', b'n')
                        | (b'o', b'n')
                        | (b'h', b'e')
                        | (b'h', b'a')
                        | (b'h', b'u')
                        | (b'h', b'i')
                        | (b'h', b'o')
                        | (b'z', b'h')
                        | (b'c', b'h')
                        | (b's', b'h')
                        | (b'i', b'e')
                        | (b'u', b'o')
                        | (b'i', b'o')
                );

                if !exact.contains(key.as_str()) {
                    let edit = if is_cross_hand_hot {
                        SyllableEdit::RolloverHot
                    } else {
                        SyllableEdit::RolloverCold
                    };
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, edit));
                    }
                } else if is_cross_hand_hot && bytes.len() >= 4 {
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, SyllableEdit::RolloverCanon));
                    }
                }
            }
        }

        for (alias, canon) in [("lue", "lve"), ("nue", "nve"), ("lu", "lv"), ("nu", "nv")] {
            variants
                .entry(alias.to_string())
                .or_default()
                .push((canon, SyllableEdit::UmlautAlias));
        }

        for list in variants.values_mut() {
            list.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)));
        }

        // Mandarin fuzzy pinyin pairs (`z<->zh`, `c<->ch`, `s<->sh`, `-in<->-ing`, `-en<->-eng`, `-an<->-ang`)
        let mut fuzzy_variants: HashMap<&'static str, Vec<(&'static str, SyllableEdit)>> =
            HashMap::with_capacity(256);
        let mut add_fuzzy = |src: &'static str, dst: &'static str, edit: SyllableEdit| {
            if src != dst {
                let list = fuzzy_variants.entry(src).or_default();
                if !list.iter().any(|(c, _)| *c == dst) {
                    list.push((dst, edit));
                }
            }
        };
        for &syl in CANONICAL_SYLLABLES {
            if syl.starts_with("zh") || syl.starts_with("ch") || syl.starts_with("sh") {
                let flat = format!("{}{}", &syl[..1], &syl[2..]);
                if let Some(&dst) = exact.get(flat.as_str()) {
                    add_fuzzy(syl, dst, SyllableEdit::FuzzyRetroflex);
                    add_fuzzy(dst, syl, SyllableEdit::FuzzyRetroflex);
                }
            }
            if syl.ends_with("ing") || syl.ends_with("eng") || syl.ends_with("ang") {
                let front = &syl[..syl.len() - 1];
                if let Some(&dst) = exact.get(front) {
                    add_fuzzy(syl, dst, SyllableEdit::FuzzyNasal);
                    add_fuzzy(dst, syl, SyllableEdit::FuzzyNasal);
                }
            }
        }

        Self {
            trie,
            variants,
            fuzzy_variants,
            max_len: max_len.max(6),
        }
    }

    #[inline]
    fn trie_lookup(&self, s: &str) -> Option<(Option<&'static str>, bool)> {
        let bytes = s.as_bytes();
        if bytes.is_empty() || bytes.len() > self.max_len {
            return None;
        }
        let mut cur = 0usize;
        for &b in bytes {
            if !b.is_ascii_lowercase() {
                return None;
            }
            let nxt = self.trie[cur].next[(b - b'a') as usize] as usize;
            if nxt == 0 {
                return None;
            }
            cur = nxt;
        }
        Some((self.trie[cur].canon, self.trie[cur].is_standard))
    }

    #[inline]
    pub fn is_canonical(&self, s: &str) -> bool {
        matches!(self.trie_lookup(s), Some((Some(_), _)))
    }

    /// True if `s` is a canonical Mandarin syllable excluding consonant-only interjections (`m/n/ng/hm/hng`).
    #[inline]
    pub fn is_standard_syllable(&self, s: &str) -> bool {
        matches!(self.trie_lookup(s), Some((Some(_), true)))
    }

    /// Match all valid (exact + rollover + double-tap bounce + multi-syllable consonant abbrev)
    /// syllables starting at `start` in lowercase ASCII `input`.
    pub fn matches_at(&self, input: &str, start: usize, out: &mut Vec<SyllableMatch>) {
        out.clear();
        let bytes = input.as_bytes();
        let n = bytes.len();
        if start >= n {
            return;
        }

        let max_end = (start + self.max_len).min(n);
        let mut trie_cur: Option<usize> = Some(0);
        for end in (start + 1)..=max_end {
            let b = bytes[end - 1];
            if !b.is_ascii_lowercase() {
                break;
            }
            if let Some(c) = trie_cur {
                let nxt = self.trie[c].next[(b - b'a') as usize] as usize;
                if nxt != 0 {
                    trie_cur = Some(nxt);
                    if let Some(canon) = self.trie[nxt].canon {
                        out.push(SyllableMatch {
                            canonical: canon,
                            end_pos: end,
                            edit: SyllableEdit::Exact,
                        });
                    }
                } else {
                    trie_cur = None;
                }
            }
            if end - start >= 2 {
                let slice = &input[start..end];
                if let Some(vars) = self.variants.get(slice) {
                    for &(canon, edit) in vars {
                        out.push(SyllableMatch {
                            canonical: canon,
                            end_pos: end,
                            edit,
                        });
                    }
                }
            }
        }

        // Single accidental double-tap collapse (e.g. `neeng -> neng` in `keneeng`, `shuu -> shu`)
        let max_dup_end = (start + self.max_len + 1).min(n);
        for end in (start + 3)..=max_dup_end {
            if !bytes[end - 1].is_ascii_lowercase() {
                break;
            }
            let seg = &bytes[start..end];
            let mut dup_idx = None;
            let mut dup_count = 0usize;
            for k in 0..(seg.len() - 1) {
                if seg[k] == seg[k + 1] {
                    if dup_idx.is_none() {
                        dup_idx = Some(k);
                    }
                    dup_count += 1;
                }
            }
            if dup_count == 1 {
                if let Some(k) = dup_idx {
                    let mut buf = [0u8; 8];
                    let collapsed_len = seg.len() - 1;
                    if collapsed_len >= 2 && collapsed_len <= buf.len() {
                        // Guard standalone 3-letter English words (`see`, `foo`, `err`) from 2-char collapse
                        if collapsed_len == 2 && start == 0 && end == n {
                            continue;
                        }
                        // Never collapse a real zero-initial boundary like `ma+a` (`吗啊` in `nishuodeguoqumaa`),
                        // `ba+a`, `la+a`, `ta+a`, or `da+an` (`答案`) / `fa+an` (`法案`).
                        let left_part = &input[start..start + k + 1];
                        let right_part = &input[start + k + 1..end];
                        if self.is_canonical(left_part)
                            && (right_part == "a" || (seg[k] == b'a' && right_part == "an"))
                        {
                            continue;
                        }
                        buf[..=k].copy_from_slice(&seg[..=k]);
                        buf[k + 1..collapsed_len].copy_from_slice(&seg[k + 2..]);
                        if let Ok(collapsed) = std::str::from_utf8(&buf[..collapsed_len]) {
                            if let Some((Some(canon), _)) = self.trie_lookup(collapsed) {
                                if !out
                                    .iter()
                                    .any(|m| m.canonical == canon && m.end_pos == end)
                                {
                                    out.push(SyllableMatch {
                                        canonical: canon,
                                        end_pos: end,
                                        edit: SyllableEdit::DoubleTap,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Single-consonant dropped-vowel expansion (strictly inside multi-syllable dictionary words
        // when followed by another consonant, never tearing valid Mandarin syllable codas).
        let is_coda_letter = start > 0
            && match bytes[start] {
                b'n' => matches!(bytes[start - 1], b'a' | b'e' | b'i' | b'u'),
                b'g' => bytes[start - 1] == b'n',
                b'r' => bytes[start - 1] == b'e',
                _ => false,
            };
        if !is_coda_letter
            && start + 1 < n
            && bytes[start].is_ascii_lowercase()
            && bytes[start + 1].is_ascii_lowercase()
            && !matches!(bytes[start + 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
        {
            for &canon in consonant_abbreviations(bytes[start]) {
                out.push(SyllableMatch {
                    canonical: canon,
                    end_pos: start + 1,
                    edit: SyllableEdit::VowelDropAbbrev,
                });
            }
        }
    }

    /// Biomechanical rollover / umlaut fixes for a standalone non-canonical token.
    pub fn rollover_fixes(&self, s: &str) -> &[(&'static str, SyllableEdit)] {
        self.variants.get(s).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Mandarin flat/retroflex & front/back nasal fuzzy fixes for a canonical syllable.
    pub fn fuzzy_fixes(&self, canon: &str) -> &[(&'static str, SyllableEdit)] {
        self.fuzzy_variants
            .get(canon)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

impl Default for SyllableAutomaton {
    fn default() -> Self {
        Self::new()
    }
}
