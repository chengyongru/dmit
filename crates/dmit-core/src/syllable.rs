//! Canonical Mandarin full-pinyin syllable set (~415 syllables) +
//! biomechanically weighted rollover transposition automaton (e.g., `laing -> liang`,
//! `shaung -> shuang`, `zhagn -> zhang`, `dain -> dian`, `sehn -> shen`).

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

#[derive(Clone, Copy, Debug)]
pub struct SyllableMatch {
    pub canonical: &'static str,
    pub end_pos: usize,
    /// Log-probability penalty (0.0 for exact canonical syllable; negative for rollover transposition).
    pub penalty: f32,
    pub is_transposed: bool,
}

pub struct SyllableAutomaton {
    exact: HashSet<&'static str>,
    /// Maps non-canonical (or biomechanically common swapped) lowercase keys -> Vec<(canonical, penalty)>
    variants: HashMap<String, Vec<(&'static str, f32)>>,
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
                    // Unambiguously non-canonical key (e.g., laing, shaung, xaing, zhagn, dain, sehn, zeh)
                    let penalty = if is_cross_hand_hot { -1.15 } else { -2.05 };
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, penalty));
                    }
                } else if is_cross_hand_hot && bytes.len() >= 4 {
                    // Rare canonical-to-canonical high-frequency rollover (e.g., shuo <-> shou, lian <-> lain(non-canon))
                    let penalty = -2.85;
                    let list = variants.entry(key).or_default();
                    if !list.iter().any(|(c, _)| *c == syl) {
                        list.push((syl, penalty));
                    }
                }
            }
        }

        // Common ue/ve aliases so typing "lue"/"nue" matches "lve"/"nve" cleanly at zero penalty
        for (alias, canon) in [("lue", "lve"), ("nue", "nve"), ("lu", "lv"), ("nu", "nv")] {
            variants.entry(alias.to_string()).or_default().push((canon, -0.15));
        }

        // Keep variant lists deterministic and best-penalty first
        for list in variants.values_mut() {
            list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }

        Self {
            exact,
            variants,
            max_len: max_len.max(6),
        }
    }

    pub fn is_canonical(&self, s: &str) -> bool {
        self.exact.contains(s)
    }

    /// Match all valid (exact + rollover-transposed) syllables starting at `start` in lowercase ASCII `input`.
    pub fn matches_at(&self, input: &str, start: usize, out: &mut Vec<SyllableMatch>) {
        out.clear();
        let bytes = input.as_bytes();
        if start >= bytes.len() {
            return;
        }
        let max_end = (start + self.max_len).min(bytes.len());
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
                });
            }
            if let Some(vars) = self.variants.get(slice) {
                for &(canon, pen) in vars {
                    out.push(SyllableMatch {
                        canonical: canon,
                        end_pos: end,
                        penalty: pen,
                        is_transposed: pen < -0.5,
                    });
                }
            }
        }
    }

    /// Quick helper to check if a single non-canonical token has a biomechanical rollover fix.
    pub fn rollover_fixes(&self, s: &str) -> &[(&'static str, f32)] {
        self.variants.get(s).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

impl Default for SyllableAutomaton {
    fn default() -> Self {
        Self::new()
    }
}
