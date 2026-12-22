//! Canonical Mandarin full-pinyin syllable set (~415 syllables) +
//! biomechanical fast-typing fault-tolerance automaton:
//! 1. Cross-hand rollover transpositions (`laing -> liang`, `shaung -> shuang`, `zhagn -> zhang`)
//! 2. Accidental double-tap key bounce (`keneeng -> ke + neng`, `shuurufa -> shu + ru + fa`)
//! 3. Multi-syllable consonant vowel-drop abbreviations (`doubshi -> dou + bu + shi`, `bshi -> bu + shi`)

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

#[derive(Clone, Copy, Debug)]
pub struct SyllableMatch {
    pub canonical: &'static str,
    pub end_pos: usize,
    /// Log-probability penalty (0.0 for exact canonical syllable; negative for typo tolerance).
    pub penalty: f32,
    pub is_transposed: bool,
    /// True for accidental double-tap key bounce collapse (`keneeng -> ke+neng`).
    pub is_double_tap: bool,
    /// True for single-consonant dropped-vowel expansion (valid only inside multi-syllable phrases).
    pub is_abbrev: bool,
    /// True for Mandarin flat/retroflex or front/back nasal fuzzy pinyin (`s<->sh`, `z<->zh`, `in<->ing`, ...).
    pub is_fuzzy: bool,
}

pub struct SyllableAutomaton {
    exact: HashSet<&'static str>,
    /// Maps non-canonical (or biomechanically common swapped) lowercase keys -> Vec<(canonical, penalty)>
    variants: HashMap<String, Vec<(&'static str, f32)>>,
    /// Mandarin fuzzy pinyin variants (`z<->zh`, `c<->ch`, `s<->sh`, `-in<->-ing`, `-en<->-eng`, `-an<->-ang`)
    fuzzy_variants: HashMap<&'static str, Vec<(&'static str, f32)>>,
    max_len: usize,
}

impl SyllableAutomaton {
    pub fn new() -> Self {
        let mut exact = HashSet::with_capacity(512);
        let mut max_len = 0usize;
        for &syl in CANONICAL_SYLLABLES {
            exact.insert(syl);
            max_len = max_len.max(syl.len());
        }

        let mut variants: HashMap<String, Vec<(&'static str, f32)>> = HashMap::with_capacity(2048);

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
                    let penalty = if is_cross_hand_hot { -1.15 } else { -2.05 };
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, penalty));
                    }
                } else if is_cross_hand_hot && bytes.len() >= 4 {
                    let penalty = -2.85;
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, penalty));
                    }
                }
            }
        }

        for (alias, canon) in [("lue", "lve"), ("nue", "nve"), ("lu", "lv"), ("nu", "nv")] {
            variants.entry(alias.to_string()).or_default().push((canon, -0.15));
        }

        for list in variants.values_mut() {
            list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }

        // Mandarin fuzzy pinyin pairs (`z<->zh`, `c<->ch`, `s<->sh`, `-in<->-ing`, `-en<->-eng`, `-an<->-ang`)
        let mut fuzzy_variants: HashMap<&'static str, Vec<(&'static str, f32)>> =
            HashMap::with_capacity(256);
        let mut add_fuzzy = |src: &'static str, dst: &'static str, pen: f32| {
            if src != dst {
                let list = fuzzy_variants.entry(src).or_default();
                if !list.iter().any(|(c, _)| *c == dst) {
                    list.push((dst, pen));
                }
            }
        };
        for &syl in CANONICAL_SYLLABLES {
            // Retroflex <-> flat (`zh<->z`, `ch<->c`, `sh<->s`)
            if syl.starts_with("zh") || syl.starts_with("ch") || syl.starts_with("sh") {
                let flat = format!("{}{}", &syl[..1], &syl[2..]);
                if let Some(&dst) = exact.get(flat.as_str()) {
                    add_fuzzy(syl, dst, -2.85);
                    add_fuzzy(dst, syl, -2.85);
                }
            }
            // Back nasal <-> front nasal (`-ing<->-in`, `-eng<->-en`, `-ang<->-an`)
            if syl.ends_with("ing") || syl.ends_with("eng") || syl.ends_with("ang") {
                let front = &syl[..syl.len() - 1];
                if let Some(&dst) = exact.get(front) {
                    add_fuzzy(syl, dst, -2.85);
                    add_fuzzy(dst, syl, -2.85);
                }
            }
        }

        Self {
            exact,
            variants,
            fuzzy_variants,
            max_len: max_len.max(6),
        }
    }

    pub fn is_canonical(&self, s: &str) -> bool {
        self.exact.contains(s)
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
        for end in (start + 1)..=max_end {
            if !bytes[end - 1].is_ascii_lowercase() {
                break;
            }
            let slice = &input[start..end];
            if let Some(&canon) = self.exact.get(slice) {
                out.push(SyllableMatch {
                    canonical: canon,
                    end_pos: end,
                    penalty: 0.0,
                    is_transposed: false,
                    is_double_tap: false,
                    is_abbrev: false,
                    is_fuzzy: false,
                });
            }
            if let Some(vars) = self.variants.get(slice) {
                for &(canon, pen) in vars {
                    out.push(SyllableMatch {
                        canonical: canon,
                        end_pos: end,
                        penalty: pen,
                        is_transposed: pen < -0.5,
                        is_double_tap: false,
                        is_abbrev: false,
                        is_fuzzy: false,
                    });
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
            // Find first adjacent duplicate byte inside `seg`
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
                        // `ba+a`, `la+a`, `ta+a`, or `da+an` (`答案`) / `fa+an` (`法案`), while keeping
                        // fast-typing double-tap recovery intact (`haao->hao`, `laai->lai`, `keneeng->ke+neng`).
                        let left_part = &input[start..start + k + 1];
                        let right_part = &input[start + k + 1..end];
                        if self.exact.contains(left_part)
                            && (right_part == "a"
                                || (seg[k] == b'a' && right_part == "an"))
                        {
                            continue;
                        }
                        buf[..=k].copy_from_slice(&seg[..=k]);
                        buf[k + 1..collapsed_len].copy_from_slice(&seg[k + 2..]);
                        if let Ok(collapsed) = std::str::from_utf8(&buf[..collapsed_len]) {
                            if let Some(&canon) = self.exact.get(collapsed) {
                                let pen = if collapsed_len >= 3 { -2.65 } else { -3.15 };
                                if !out
                                    .iter()
                                    .any(|m| m.canonical == canon && m.end_pos == end)
                                {
                                    out.push(SyllableMatch {
                                        canonical: canon,
                                        end_pos: end,
                                        penalty: pen,
                                        is_transposed: true,
                                        is_double_tap: true,
                                        is_abbrev: false,
                                        is_fuzzy: false,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Single-consonant dropped-vowel expansion (only usable inside multi-syllable dictionary phrases,
        // and only when immediately followed by another consonant, e.g. `b` before `s` in `doubshi`,
        // never when followed by a vowel like `d` before `o` in `docume`, and NEVER tearing a valid
        // Mandarin syllable coda (`-n` after a/e/i/u, `-g` after `n`, `-r` after `e`) into a phantom char
        // like `huigun + gangcai` -> `hui + gu + n(i) + gangcai` = "回顾你刚才").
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
                    penalty: -2.95,
                    is_transposed: true,
                    is_double_tap: false,
                    is_abbrev: true,
                    is_fuzzy: false,
                });
            }
        }
    }

    /// Quick helper to check if a single non-canonical token has a biomechanical rollover fix.
    pub fn rollover_fixes(&self, s: &str) -> &[(&'static str, f32)] {
        self.variants.get(s).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Mandarin flat/retroflex & front/back nasal fuzzy fixes for a canonical syllable
    /// (queried selectively for short multi-syllable dictionary words to keep latency sub-ms).
    pub fn fuzzy_fixes(&self, canon: &str) -> &[(&'static str, f32)] {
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
