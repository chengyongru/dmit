#!/usr/bin/env python3
"""
End-to-End Discriminative Neural Lattice Scorer Trainer (`DMITNLS1` -> `DMITMLM3`).

Subcommands:
  1. `synth`: Synthesize strictly leak-free multi-regime `<regime>\t<prev_ctx>\t<raw_keys>\t<target>`
     queries from `clean_train_corpus.txt` (asserting 0 exact overlap with `public_benchmark.tsv`,
     `interactive_benchmark.tsv`, and `dev_benchmark.tsv`).
  2. `train`: Train Stage-1 `EdgeTransitionNet` (`32 -> 24 ReLU -> 10` + skip) and Stage-2
     `PathRerankNet` (`48 -> 32 ReLU -> 1` + skip) jointly on exact Rust-dumped lattices
     (`DMITDMP1`) using CUDA PyTorch, then package `DMITMLM3` (`data/dmit_microlm_int8.bin`).
"""

import argparse
import collections
import hashlib
import math
import os
import random
import re
import struct
import time
from pathlib import Path

import numpy as np

NUM_EDGE_FEATS = 32
EDGE_HID = 24
NUM_KINDS = 5
EDGE_OUT = NUM_KINDS * 2
NUM_PATH_FEATS = 48
PATH_HID = 32
TOTAL_NLS_PARAMS = (
    EDGE_HID * NUM_EDGE_FEATS
    + EDGE_HID
    + EDGE_OUT * EDGE_HID
    + EDGE_OUT
    + EDGE_OUT * NUM_EDGE_FEATS
    + PATH_HID * NUM_PATH_FEATS
    + PATH_HID
    + PATH_HID
    + 1
    + NUM_PATH_FEATS
)
assert TOTAL_NLS_PARAMS == 3011

DISCOURSE_PUNCT = set("，。！？、：；")
PUNCT_SPLIT_RE = re.compile(r"([，。！？：；])")

CANONICAL_SYLLABLES = {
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
}

HOT_SWAPS = {
    ("i", "a"), ("u", "a"), ("n", "g"), ("a", "n"), ("e", "n"), ("i", "n"),
    ("u", "n"), ("o", "n"), ("h", "e"), ("h", "a"), ("h", "u"), ("h", "i"),
    ("h", "o"), ("z", "h"), ("c", "h"), ("s", "h"), ("i", "e"), ("u", "o"), ("i", "o"),
}

VOWEL_DROP_MAP = {
    "bu": "b", "dou": "d", "de": "d", "shi": "s", "shen": "s", "wo": "w",
    "ni": "n", "ta": "t", "le": "l", "ge": "g", "ke": "k", "hai": "h",
    "he": "h", "hen": "h", "hao": "h", "jiu": "j", "zai": "z", "zhe": "z",
    "mei": "m", "yi": "y", "you": "y", "yao": "y",
}

SYNTH_OOV_EN_ISLANDS = [
    "ora", "elwin", "snl", "hci", "lauis", "yaeno", "kpl", "bmt", "garp", "qnx",
    "vortex", "kestrel", "zephyr", "solaris", "valkyrie", "nyx", "kryo", "mira",
    "verna", "kuro", "draco", "tundra", "lyra", "cinder", "sylph", "orion",
    "nexa", "vanta", "triton", "cobalt", "quartz", "prism", "glint", "spire",
    "rtx", "amd", "arm", "x86", "avx", "sse", "vulkan", "dx12", "opengl", "metal",
    "lldb", "gdb", "perf", "strace", "valgrind", "ninja", "meson", "bazel",
    "grpc", "quic", "mqtt", "amqp", "etcd", "consul", "envoy", "istio",
    "k8s", "helm", "argo", "flink", "trino", "duckdb", "clickhouse", "polars",
]

SYNTH_ALNUM_CODES = [
    "c62", "d51", "f18", "b52", "k40", "m4", "m3", "r9", "i9", "x64", "v2", "v3",
    "5g", "4k", "8k", "60hz", "144hz", "16gb", "32gb", "512gb", "1080p",
    "utf8", "int8", "fp16", "bf16", "ps5", "snh48", "amnh6710", "iso9001",
    "h264", "h265", "av1", "mp4", "mp3", "crc32", "sha256", "md5", "rfc9110",
]

ENGLISH_CONTRAST_WORDS = [
    "rust", "json", "yaml", "toml", "http", "https", "git", "ssh", "npm", "pnpm",
    "zsh", "vim", "nvim", "gcc", "clang", "llvm", "cmake", "cargo", "rustc",
    "docker", "kubectl", "python", "java", "swift", "kotlin", "golang", "linux",
    "windows", "macos", "ios", "android", "github", "vscode", "chrome", "react",
    "main", "align", "again", "string", "design", "domain", "pain", "good", "book",
    "look", "need", "tree", "diff", "see", "foo", "bar", "baz", "too", "fee", "bee",
    "go", "do", "to", "so", "we", "be",
    "at", "or", "of", "in", "on", "is", "it", "if", "as", "am", "by", "my", "us",
    "vs", "no", "ok", "hi", "cd", "ls", "rm", "cp", "mv", "ps", "df", "du", "wc",
    "jq", "ln", "sh", "ts", "js", "py", "rs", "md", "id", "ip", "io", "os", "ui",
    "db", "pr", "ci", "cfg", "ctx", "ptr", "src", "dst", "tmp", "fmt", "dbg", "cpp",
    "jsx", "tsx", "yml", "jpg", "png", "svg", "csv", "npx", "tsc", "bfs", "dfs",
    "wtf", "btw", "tbh", "aws", "gcp", "pdb", "cls", "k8s", "vue", "cmd", "pwd",
    "usr", "var", "etc", "dev", "doc", "str", "vec", "std", "err", "min", "max",
    "len", "idx", "buf", "val", "key", "msg", "req", "res", "env", "arg", "cli",
    "gui", "tui", "api", "sdk", "sql", "css", "dom", "pdf", "zip", "tar", "wsl",
    "tsf", "ime", "dll", "exe", "fine", "online", "sketch", "google", "minecraft",
    "steam", "excel", "shader", "buffer", "kernel", "thread", "mutex", "async",
    "commit", "branch", "merge", "rebase", "status", "build", "test", "debug",
    "release", "deploy", "plugin", "proxy", "token", "prompt", "agent", "model",
]

COLLOQUIAL_JIANPIN_PAIRS = [
    ("hh", "哈哈"), ("hhh", "哈哈哈"), ("hhhh", "哈哈哈哈"),
    ("hhhhh", "哈哈哈哈哈"), ("hhhhhh", "哈哈哈哈哈哈"),
    ("nh", "你好"), ("awsl", "啊我死了"), ("xswl", "笑死我了"),
    ("yyds", "永远的神"), ("tql", "太强了"), ("wsm", "为什么"),
    ("bzd", "不知道"), ("zml", "怎么了"), ("zmy", "怎么样"),
    ("mwt", "没问题"), ("bhys", "不好意思"), ("srf", "输入法"),
    ("sjk", "数据库"), ("rgzn", "人工智能"), ("czxt", "操作系统"),
    ("cbd", "差不多"), ("bkn", "不可能"), ("dbq", "对不起"),
    ("mgx", "没关系"), ("thl", "太好了"), ("nsdd", "你说得对"),
    ("sm", "什么"), ("ky", "可以"), ("gz", "工作"), ("wt", "问题"),
    ("kk", "看看"), ("dn", "电脑"), ("zfb", "支付宝"), ("wx", "微信"),
    ("xx", "谢谢"), ("hd", "好的"), ("ms", "没事"), ("dm", "代码"),
    ("jj", "解决"), ("nb", "牛逼"), ("sj", "时间"), ("zhg", "中国"),
    ("zhd", "找到"), ("shm", "什么"), ("wshm", "为什么"), ("shj", "时间"),
    ("bsh", "不是"), ("hsh", "还是"), ("jsh", "就是"), ("hm", "后面"),
    ("ng", "能够"),
]


def norm_cmp(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch != " " and ch not in DISCOURSE_PUNCT)


def is_standard_pinyin_seq(s: str) -> bool:
    n = len(s)
    if n == 0 or n > 48 or not s.isalpha() or not s.isascii() or "oo" in s or "ee" in s:
        return False
    dp = [False] * (n + 1)
    dp[0] = True
    for i in range(n):
        if not dp[i]:
            continue
        for end in range(i + 1, min(i + 6, n) + 1):
            piece = s[i:end]
            if piece in CANONICAL_SYLLABLES and piece not in ("m", "n", "ng", "hm", "hng"):
                dp[end] = True
    return dp[n]


def load_benchmark_exclusions(paths: list[Path]) -> set[str]:
    excl = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 3:
                    t = norm_cmp(cols[-1])
                    if len(t) >= 4:
                        excl.add(t)
    return excl


def load_en_dict_words(en_dict_path: Path) -> list[str]:
    weighted = []
    if not en_dict_path.exists():
        return []
    in_body = False
    with en_dict_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            w = parts[0].strip().lower()
            if 3 <= len(w) <= 12 and w.isalpha() and w.isascii():
                wt = 1
                col = parts[2].strip() if len(parts) >= 3 else (parts[1].strip() if len(parts) == 2 else "")
                if col and col.isdigit():
                    wt = int(col)
                weighted.append((wt, w))
    weighted.sort(key=lambda x: (-x[0], x[1]))
    seen = set()
    out = []
    for _, w in weighted:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def text_to_zh_pinyin(text: str, lazy_pinyin_fn, style_normal) -> list[str] | None:
    raw = lazy_pinyin_fn(text, style=style_normal, v_to_u=False)
    if len(raw) != len(text):
        return None
    syls = []
    for s in raw:
        c = s.lower().replace("ü", "v")
        c = re.sub(r"[^a-z]", "", c)
        if c not in CANONICAL_SYLLABLES:
            return None
        syls.append(c)
    return syls


def text_to_mixed_keys(text: str, lazy_pinyin_fn, style_normal, keep_case: bool) -> tuple[str, str] | None:
    keys = []
    tgt = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            syls = text_to_zh_pinyin(ch, lazy_pinyin_fn, style_normal)
            if not syls:
                return None
            keys.append(syls[0])
            tgt.append(ch)
        elif ch.isascii() and (ch.isalnum()):
            if keep_case:
                keys.append(ch)
                tgt.append(ch)
            else:
                lc = ch.lower()
                keys.append(lc)
                tgt.append(lc)
        else:
            return None
    return "".join(keys), "".join(tgt)


def inject_rollover_or_bounce(syls: list[str], rng: random.Random) -> str | None:
    out = list(syls)
    idxs = list(range(len(out)))
    rng.shuffle(idxs)
    changed = 0
    max_changes = 2 if len(out) >= 6 and rng.random() < 0.30 else 1

    for idx in idxs:
        if changed >= max_changes:
            break
        s = out[idx]
        mode = rng.random()
        if mode < 0.55 and len(s) >= 3:
            cands = []
            for i in range(len(s) - 1):
                if s[i] == s[i + 1]:
                    continue
                sw = s[:i] + s[i + 1] + s[i] + s[i + 2:]
                hot = (s[i], s[i + 1]) in HOT_SWAPS
                if sw not in CANONICAL_SYLLABLES or (hot and len(s) >= 4):
                    cands.append((0 if hot else 1, sw))
            if cands:
                cands.sort(key=lambda x: x[0])
                out[idx] = cands[0][1]
                changed += 1
        elif mode < 0.80 and len(s) >= 2:
            # Accidental double-tap key bounce (avoiding ma+a boundary)
            pos = rng.randrange(len(s))
            if not (pos == len(s) - 1 and s[pos] == "a"):
                out[idx] = s[: pos + 1] + s[pos] + s[pos + 1:]
                changed += 1
        elif idx + 1 < len(out) and s in VOWEL_DROP_MAP and out[idx + 1][0] not in "aeiouv":
            out[idx] = VOWEL_DROP_MAP[s]
            changed += 1

    if changed == 0:
        return None
    res = "".join(out)
    return res if res != "".join(syls) else None


def inject_fuzzy_pinyin(syls: list[str], rng: random.Random) -> str | None:
    out = list(syls)
    cands = []
    for i, s in enumerate(out):
        alts = []
        if s.startswith(("zh", "ch", "sh")):
            flat = s[0] + s[2:]
            if flat in CANONICAL_SYLLABLES:
                alts.append(flat)
        elif s.startswith(("z", "c", "s")) and len(s) >= 2:
            retro = s[0] + "h" + s[1:]
            if retro in CANONICAL_SYLLABLES:
                alts.append(retro)
        if s.endswith(("ing", "eng", "ang")):
            front = s[:-1]
            if front in CANONICAL_SYLLABLES:
                alts.append(front)
        elif s.endswith(("in", "en", "an")):
            back = s + "g"
            if back in CANONICAL_SYLLABLES:
                alts.append(back)
        if alts:
            cands.append((i, alts))
    if not cands:
        return None
    idx, alts = rng.choice(cands)
    out[idx] = rng.choice(alts)
    res = "".join(out)
    return res if res != "".join(syls) else None


def cmd_synth(args):
    from pypinyin import Style, lazy_pinyin

    t0 = time.time()
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    excl = load_benchmark_exclusions([Path(p) for p in args.exclude])
    en_words = load_en_dict_words(Path(args.en_dict))
    en_non_pinyin = [w for w in en_words if len(w) >= 3 and not is_standard_pinyin_seq(w)]
    print(f"[synth] loaded {len(excl):,} benchmark exclusions, {len(en_non_pinyin):,} non-pinyin EN words")

    rng = random.Random(args.seed)

    # Read and bucket corpus utterances into train (92%) and internal val (8%) via deterministic hash
    pools = {
        "train": {"pure_cn": [], "short_cn": [], "punct": [], "mixed": []},
        "val": {"pure_cn": [], "short_cn": [], "punct": [], "mixed": []},
    }
    char_counts = collections.Counter()
    short_word_counts = {"train": collections.Counter(), "val": collections.Counter()}

    with corpus_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            utt = line.strip()
            if not utt or len(utt) < 2 or len(utt) > 44:
                continue
            nc = norm_cmp(utt)
            if nc in excl:
                continue
            h = int(hashlib.blake2b(utt.encode("utf-8"), digest_size=4).hexdigest(), 16)
            split_name = "val" if (h % 100) < 8 else "train"
            bucket = pools[split_name]

            has_p = any(ch in DISCOURSE_PUNCT for ch in utt)
            has_ascii = any(ch.isascii() and ch.isalnum() for ch in utt)
            has_cn = any("\u4e00" <= ch <= "\u9fff" for ch in utt)
            all_cn = all("\u4e00" <= ch <= "\u9fff" for ch in utt)

            if split_name == "train" and len(char_counts) < 20000 and len(utt) <= 16:
                for ch in utt:
                    if "\u4e00" <= ch <= "\u9fff":
                        char_counts[ch] += 1

            if has_p:
                for seg in PUNCT_SPLIT_RE.split(utt)[::2]:
                    seg = seg.strip()
                    if 2 <= len(seg) <= 3 and all("\u4e00" <= ch <= "\u9fff" for ch in seg):
                        short_word_counts[split_name][seg] += 1
                if len(bucket["punct"]) < (120000 if split_name == "train" else 12000):
                    bucket["punct"].append(utt)
            elif has_ascii and has_cn and not has_p:
                if len(bucket["mixed"]) < (120000 if split_name == "train" else 12000):
                    bucket["mixed"].append(utt)
            elif all_cn:
                if 2 <= len(utt) <= 3:
                    short_word_counts[split_name][utt] += 1
                if 2 <= len(utt) <= 5 and len(bucket["short_cn"]) < (150000 if split_name == "train" else 15000):
                    bucket["short_cn"].append(utt)
                if 3 <= len(utt) <= 18 and len(bucket["pure_cn"]) < (300000 if split_name == "train" else 25000):
                    bucket["pure_cn"].append(utt)

    top_single_chars = [ch for ch, _ in char_counts.most_common(600)]
    top_single_weights = [math.sqrt(char_counts[ch]) for ch in top_single_chars]
    top_2char_words = [w for w, _ in short_word_counts["train"].most_common(3000) if len(w) == 2]
    known_2_3 = {
        sp: {w for w, c in short_word_counts[sp].items() if (c >= 2 if sp == "train" else c >= 1)}
        for sp in ("train", "val")
    }
    en_non_pinyin_top = en_non_pinyin[:6000]

    for sp in ("train", "val"):
        for k in pools[sp]:
            rng.shuffle(pools[sp][k])
        print(f"[synth] {sp} pools: " + ", ".join(f"{k}={len(v):,}" for k, v in pools[sp].items()))

    def build_split(sp: str, scale: float) -> list[tuple[int, str, str, str]]:
        b = pools[sp]
        rows: list[tuple[int, str, str, str]] = []

        def ok_target(t: str) -> bool:
            nt = norm_cmp(t)
            return len(nt) >= 1 and nt not in excl

        # Regime 0: Clean multi-domain Chinese clauses (24k 4..18-char + 10k 2..4-char short exact contrast)
        n0_long = int(24000 * scale)
        i0 = 0
        for utt in b["pure_cn"]:
            if i0 >= n0_long:
                break
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if syls and ok_target(utt):
                rows.append((0, "", "".join(syls), utt))
                i0 += 1
        n0_short = int(10000 * scale)
        i0s = 0
        for utt in b["short_cn"]:
            if i0s >= n0_short:
                break
            if not (2 <= len(utt) <= 4):
                continue
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if syls and ok_target(utt):
                rows.append((0, "", "".join(syls), utt))
                i0s += 1
        # Single-syllable Chinese contrast (`shi -> 是`, `de -> 的`, `wo -> 我`, ...) so 1-char
        # Chinese is explicitly calibrated against raw OOV `[TOK_UNK_EN]` in PathRerankNet
        n0_single = int(4000 * scale)
        if top_single_chars:
            picked_chars = rng.choices(top_single_chars, weights=top_single_weights, k=n0_single)
            for ch in picked_chars:
                syls = text_to_zh_pinyin(ch, lazy_pinyin, Style.NORMAL)
                if syls and ok_target(ch):
                    rows.append((0, "", syls[0], ch))
        n0 = n0_long

        # Regime 1: Punctuated multi-clause coherent context (24k train / 1.3k val)
        n1 = int(24000 * scale)
        i1 = 0
        for utt in b["punct"]:
            if i1 >= n1:
                break
            parts = PUNCT_SPLIT_RE.split(utt)
            # Reconstruct (prev_with_punct, next_clause)
            acc = ""
            for j in range(0, len(parts) - 2, 2):
                acc += parts[j] + parts[j + 1]
                nxt = parts[j + 2].strip()
                if len(acc) >= 3 and 2 <= len(nxt) <= 12 and all("\u4e00" <= c <= "\u9fff" for c in nxt):
                    syls = text_to_zh_pinyin(nxt, lazy_pinyin, Style.NORMAL)
                    if syls and ok_target(nxt):
                        rows.append((1, acc[-24:], "".join(syls), nxt))
                        i1 += 1
                        break

        # Regime 2: Zero-shift mixed CN+EN+Tech + OOV non-pinyin inline EN + Alnum spec codes (28k train / 1.5k val)
        n2_real = int(14000 * scale)
        i2 = 0
        for utt in b["mixed"]:
            if i2 >= n2_real:
                break
            if not (3 <= len(utt) <= 38) or not ok_target(utt):
                continue
            keep_case = rng.random() < 0.25
            res = text_to_mixed_keys(utt, lazy_pinyin, Style.NORMAL, keep_case=keep_case)
            if res and res[0] != res[1]:
                rows.append((2, "", res[0], res[1]))
                i2 += 1

        # Synthetic leading-EN + mid-sentence + tail + multi-digit/alnum mixed clauses (14k train)
        n2_synth = int(14000 * scale)
        i2s = 0
        cn_for_mix = b["pure_cn"][n0 : n0 + n2_synth * 3]
        lead_tech_words = [
            w for w in ENGLISH_CONTRAST_WORDS
            if len(w) >= 2 and not is_standard_pinyin_seq(w)
        ]
        for utt in cn_for_mix:
            if i2s >= n2_synth:
                break
            if not (4 <= len(utt) <= 12):
                continue
            pos_mode = rng.random()
            if pos_mode < 0.20 and len(utt) >= 6:
                # Longer multi-segment CN + 2-digit num + CN + alnum code + CN (`...30...c62...`)
                c1 = rng.randint(2, len(utt) - 4)
                c2 = rng.randint(c1 + 2, len(utt) - 2)
                left, mid, right = utt[:c1], utt[c1:c2], utt[c2:]
                ls = text_to_zh_pinyin(left, lazy_pinyin, Style.NORMAL)
                ms = text_to_zh_pinyin(mid, lazy_pinyin, Style.NORMAL)
                rs = text_to_zh_pinyin(right, lazy_pinyin, Style.NORMAL)
                if not ls or not ms or not rs:
                    continue
                num = str(rng.randint(10, 99))
                code = rng.choice(SYNTH_ALNUM_CODES)
                rk = f"{''.join(ls)}{num}{''.join(ms)}{code}{''.join(rs)}"
                tg = f"{left}{num}{mid}{code}{right}"
            else:
                cut = rng.randint(2, len(utt) - 1)
                left, right = utt[:cut], utt[cut:]
                ls = text_to_zh_pinyin(left, lazy_pinyin, Style.NORMAL)
                rs = text_to_zh_pinyin(right, lazy_pinyin, Style.NORMAL)
                if not ls or not rs:
                    continue
                if pos_mode < 0.48:
                    # Leading lowercase/capitalized Tech/EN + Chinese (`rust...`, `docker...`, `python...`, `api...`)
                    w = rng.choice(lead_tech_words if rng.random() < 0.70 else (en_non_pinyin or lead_tech_words))
                    if rng.random() < 0.25:
                        w = w.capitalize()
                    rk = w + "".join(ls) + "".join(rs)
                    tg = w + utt
                else:
                    r_kind = rng.random()
                    if r_kind < 0.40:
                        w = rng.choice(lead_tech_words if rng.random() < 0.5 else (en_non_pinyin or lead_tech_words))
                        if rng.random() < 0.20:
                            w = w.capitalize()
                    elif r_kind < 0.72:
                        w = rng.choice(SYNTH_OOV_EN_ISLANDS)
                        if rng.random() < 0.15:
                            w = w.upper()
                    else:
                        w = rng.choice(SYNTH_ALNUM_CODES)
                    if pos_mode < 0.65:
                        # Tail placement (`雷珀莱elwin`, `名字中fine`, `编号amnh6710`)
                        rk = "".join(ls) + w
                        tg = left + w
                    else:
                        # Mid-sentence placement (`以及左边的ora河`, `我在写rust和shader`)
                        rk = "".join(ls) + w + "".join(rs)
                        tg = left + w + right
            if ok_target(tg):
                rows.append((2, "", rk, tg))
                i2s += 1

        # Regime 3: Biomechanical rollover, double-tap bounce, and internal vowel-drop (24k train / 1.2k val)
        n3 = int(24000 * scale)
        i3 = 0
        for utt in b["pure_cn"][n0 // 2 :]:
            if i3 >= n3:
                break
            if not (3 <= len(utt) <= 14):
                continue
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if not syls:
                continue
            noisy = inject_rollover_or_bounce(syls, rng)
            if noisy and ok_target(utt):
                rows.append((3, "", noisy, utt))
                i3 += 1

        # Regime 4: Mandarin fuzzy pinyin (both short & long clauses, up to 16 chars) (20k train / 1.0k val)
        n4 = int(20000 * scale)
        i4 = 0
        for utt in b["pure_cn"][n0 // 3 :]:
            if i4 >= n4:
                break
            if not (2 <= len(utt) <= 16):
                continue
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if not syls:
                continue
            fz = inject_fuzzy_pinyin(syls, rng)
            if fz and ok_target(utt):
                rows.append((4, "", fz, utt))
                i4 += 1

        # Regime 5: Right-edge partial syllable prefixes (short words + 4..7 char multi-word clauses) and jianpin
        n5_short_part = int(10000 * scale)
        i5 = 0
        for utt in b["short_cn"][i0s:]:
            if i5 >= n5_short_part:
                break
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if not syls or len(syls) < 2:
                continue
            last = syls[-1]
            if len(last) < 2:
                continue
            cut = rng.randint(1, len(last) - 1)
            trunc = "".join(syls[:-1]) + last[:cut]
            if len(trunc) >= 3 and ok_target(utt):
                rows.append((5, "", trunc, utt))
                i5 += 1

        n5_clause_part = int(7000 * scale)
        i5c = 0
        for utt in b["pure_cn"][n0 // 4 :]:
            if i5c >= n5_clause_part:
                break
            if not (4 <= len(utt) <= 7):
                continue
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if not syls or len(syls) < 4:
                continue
            last = syls[-1]
            if len(last) < 2:
                continue
            cut = rng.randint(1, len(last) - 1)
            trunc = "".join(syls[:-1]) + last[:cut]
            if len(trunc) >= 5 and ok_target(utt):
                rows.append((5, "", trunc, utt))
                i5c += 1

        # High-frequency 2-char partial prefixes (`wom -> 我们`, `nim -> 你们`, `bush -> 不是`, `zheg -> 这个`)
        n5_top2 = int(4500 * scale)
        if top_2char_words:
            for _ in range(n5_top2):
                w = rng.choice(top_2char_words)
                syls = text_to_zh_pinyin(w, lazy_pinyin, Style.NORMAL)
                if not syls or len(syls) != 2 or len(syls[1]) < 2:
                    continue
                cut = rng.randint(1, len(syls[1]) - 1)
                trunc = syls[0] + syls[1][:cut]
                if len(trunc) >= 3 and ok_target(w):
                    rows.append((5, "", trunc, w))

        n5_jp = int(7000 * scale)
        i5j = 0
        for utt in b["short_cn"][i5:]:
            if i5j >= n5_jp - int(1200 * scale):
                break
            if not (2 <= len(utt) <= 5):
                continue
            syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
            if not syls:
                continue
            if rng.random() < 0.70:
                initials = "".join(s[0] for s in syls)
            else:
                # Mixed full prefix + jianpin tail (`wobzd`, `zhegesrf`)
                k = rng.randint(1, len(syls) - 1)
                initials = "".join(syls[:k]) + "".join(s[0] for s in syls[k:])
            if len(initials) >= 2 and initials not in CANONICAL_SYLLABLES and ok_target(utt):
                rows.append((5, "", initials, utt))
                i5j += 1
        # Natural-frequency conversational clause-opening `<1..2 full syllables> + <2..3 jianpin initials>`
        # (`woxz -> 我现在`, `wojd -> 我觉得`, `wobzd -> 我不知道`, `womenxz -> 我们现在`)
        n5_mixed_jp = int(6000 * scale)
        k23 = known_2_3[sp]
        clause_open_counts = collections.Counter()

        def harvest_clause_openings(seg: str):
            ln = len(seg)
            if ln < 3 or not all("\u4e00" <= ch <= "\u9fff" for ch in seg):
                return
            if ln <= 5:
                if seg[1:] in k23:
                    clause_open_counts[(seg, 1)] += 2
                elif ln >= 4 and seg[:2] in k23 and seg[2:] in k23:
                    clause_open_counts[(seg, 2)] += 2
                else:
                    clause_open_counts[(seg, 1 if ln == 3 else 2)] += 1
            else:
                if seg[1:3] in k23:
                    clause_open_counts[(seg[:3], 1)] += 1
                if seg[1:4] in k23:
                    clause_open_counts[(seg[:4], 1)] += 1
                if seg[:2] in k23 and seg[2:4] in k23:
                    clause_open_counts[(seg[:4], 2)] += 1
                if seg[:2] in k23 and seg[2:5] in k23:
                    clause_open_counts[(seg[:5], 2)] += 1

        for utt in b["short_cn"]:
            harvest_clause_openings(utt)
        for utt in b["pure_cn"][:80000]:
            harvest_clause_openings(utt)
        for utt in b["punct"][:60000]:
            for seg in PUNCT_SPLIT_RE.split(utt)[::2]:
                harvest_clause_openings(seg.strip())

        top_open_items = clause_open_counts.most_common(4500)
        if top_open_items:
            open_keys = [item[0] for item in top_open_items]
            open_weights = [math.sqrt(item[1]) for item in top_open_items]
            for utt, k in rng.choices(open_keys, weights=open_weights, k=n5_mixed_jp):
                syls = text_to_zh_pinyin(utt, lazy_pinyin, Style.NORMAL)
                if not syls or len(syls) < 3 or k >= len(syls):
                    continue
                mixed_jp = "".join(syls[:k]) + "".join(s[0] for s in syls[k:])
                if len(mixed_jp) >= 3 and not is_standard_pinyin_seq(mixed_jp) and ok_target(utt):
                    rows.append((5, "", mixed_jp, utt))

        # Upsample standard conversational jianpin pairs so the scorer learns IS_COLLOQ_ABBR cleanly
        for _ in range(max(1, int(25 * scale))):
            for abbr, word in COLLOQUIAL_JIANPIN_PAIRS:
                if ok_target(word):
                    rows.append((5, "", abbr, word))

        # Regime 6: Standalone pure English words, Tech/CLI acronyms & English prefixes (10k train / 550 val)
        clean_contrast = [w for w in ENGLISH_CONTRAST_WORDS if ok_target(w)]
        clean_en_np = [w for w in en_non_pinyin_top if ok_target(w)]
        n6 = int(10000 * scale)
        if clean_contrast:
            for _ in range(n6 // 2):
                w = rng.choice(clean_contrast)
                rows.append((6, "", w, w))
        if clean_en_np:
            for _ in range(n6 // 3):
                w = rng.choice(clean_en_np)
                rows.append((6, "", w, w))
            for _ in range(n6 - (n6 // 2) - (n6 // 3)):
                w = rng.choice(clean_en_np)
                if len(w) >= 6:
                    pref = w[: rng.randint(4, min(7, len(w) - 1))]
                    if not is_standard_pinyin_seq(pref) and ok_target(pref):
                        rows.append((6, "", pref, pref))

        rng.shuffle(rows)
        return rows

    train_rows = build_split("train", 1.0)
    val_rows = build_split("val", 0.055)

    # Strict zero-leakage assertion
    leak_cnt = sum(1 for _, _, _, t in train_rows if len(norm_cmp(t)) >= 4 and norm_cmp(t) in excl)
    assert leak_cnt == 0, f"Leakage detected: {leak_cnt} train rows overlap benchmarks!"

    out_train = Path(args.out_train)
    out_val = Path(args.out_val)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    with out_train.open("w", encoding="utf-8", newline="\n") as f:
        for reg, ctx, rk, tgt in train_rows:
            f.write(f"{reg}\t{ctx}\t{rk}\t{tgt}\n")
    with out_val.open("w", encoding="utf-8", newline="\n") as f:
        for reg, ctx, rk, tgt in val_rows:
            f.write(f"{reg}\t{ctx}\t{rk}\t{tgt}\n")

    print(
        f"[synth] DONE in {time.time() - t0:.1f}s | train={len(train_rows):,} ({out_train}) "
        f"| val={len(val_rows):,} ({out_val}) | benchmark_overlap=0"
    )


def load_dump_bin(path: Path):
    t0 = time.time()
    data = path.read_bytes()
    assert data[:8] == b"DMITDMP1", f"Bad dump magic in {path}"
    ver, n_groups = struct.unpack_from("<II", data, 8)
    assert ver == 1

    # Pass 1: count totals for preallocated NumPy arrays
    off = 16
    total_edges = 0
    total_paths = 0
    total_steps = 0
    for _ in range(n_groups):
        n_edges, n_paths, _reg = struct.unpack_from("<HHB", data, off)
        off += 8 + n_edges * NUM_EDGE_FEATS * 4
        total_edges += n_edges
        total_paths += n_paths
        for _ in range(n_paths):
            n_steps = data[off + 5]
            off += 8 + 16 * 4 + n_steps * 8
            total_steps += n_steps

    edge_feats = np.empty((total_edges, NUM_EDGE_FEATS), dtype=np.float32)
    path_edge_sums = np.zeros((total_paths, NUM_EDGE_FEATS), dtype=np.float32)
    path_tail_feats = np.empty((total_paths, 16), dtype=np.float32)
    path_char_acc = np.empty((total_paths,), dtype=np.float32)
    path_is_exact = np.empty((total_paths,), dtype=np.float32)
    path_group_id = np.empty((total_paths,), dtype=np.int64)
    group_path_starts = np.empty((n_groups + 1,), dtype=np.int64)
    group_regimes = np.empty((n_groups,), dtype=np.uint8)

    step_edge_idx = np.empty((total_steps,), dtype=np.int64)
    step_prev_kind = np.empty((total_steps,), dtype=np.int64)
    step_kn_delta = np.empty((total_steps,), dtype=np.float32)
    step_path_id = np.empty((total_steps,), dtype=np.int64)

    off = 16
    e_cur = 0
    p_cur = 0
    s_cur = 0
    mv = memoryview(data)

    for g in range(n_groups):
        n_edges, n_paths, reg = struct.unpack_from("<HHB", data, off)
        off += 8
        group_regimes[g] = reg
        group_path_starts[g] = p_cur

        e_bytes = n_edges * NUM_EDGE_FEATS * 4
        e_arr = np.frombuffer(mv[off : off + e_bytes], dtype=np.float32).reshape(n_edges, NUM_EDGE_FEATS)
        edge_feats[e_cur : e_cur + n_edges] = e_arr
        off += e_bytes

        for _ in range(n_paths):
            cacc = struct.unpack_from("<f", data, off)[0]
            is_ex = data[off + 4]
            n_steps = data[off + 5]
            off += 8
            tail = np.frombuffer(mv[off : off + 64], dtype=np.float32)
            path_tail_feats[p_cur] = tail
            off += 64

            path_char_acc[p_cur] = cacc
            path_is_exact[p_cur] = float(is_ex)
            path_group_id[p_cur] = g

            if n_steps > 0:
                step_view = np.frombuffer(
                    mv[off : off + n_steps * 8],
                    dtype=np.dtype([("eidx", "<u2"), ("pk", "u1"), ("pad", "u1"), ("kn", "<f4")]),
                )
                local_e = step_view["eidx"].astype(np.int64)
                step_edge_idx[s_cur : s_cur + n_steps] = e_cur + local_e
                step_prev_kind[s_cur : s_cur + n_steps] = step_view["pk"].astype(np.int64)
                step_kn_delta[s_cur : s_cur + n_steps] = step_view["kn"]
                step_path_id[s_cur : s_cur + n_steps] = p_cur
                path_edge_sums[p_cur] = e_arr[local_e].sum(axis=0)
                s_cur += n_steps
                off += n_steps * 8

            p_cur += 1
        e_cur += n_edges
    group_path_starts[n_groups] = p_cur

    print(
        f"[load] {path.name}: groups={n_groups:,} edges={total_edges:,} paths={total_paths:,} "
        f"steps={total_steps:,} in {time.time() - t0:.2f}s"
    )
    return {
        "n_groups": n_groups,
        "edge_feats": edge_feats,
        "path_edge_sums": path_edge_sums,
        "path_tail_feats": path_tail_feats,
        "path_char_acc": path_char_acc,
        "path_is_exact": path_is_exact,
        "path_group_id": path_group_id,
        "group_path_starts": group_path_starts,
        "group_regimes": group_regimes,
        "step_edge_idx": step_edge_idx,
        "step_prev_kind": step_prev_kind,
        "step_kn_delta": step_kn_delta,
        "step_path_id": step_path_id,
    }


def make_bootstrap_params() -> np.ndarray:
    """Exact mirror of Rust `NeuralLatticeScorer::bootstrap_init` to give smooth Round-1 initialization."""
    edge_w1 = np.zeros((EDGE_HID, NUM_EDGE_FEATS), dtype=np.float32)
    edge_b1 = np.zeros((EDGE_HID,), dtype=np.float32)
    edge_w2 = np.zeros((EDGE_OUT, EDGE_HID), dtype=np.float32)
    edge_b2 = np.zeros((EDGE_OUT,), dtype=np.float32)
    edge_wskip = np.zeros((EDGE_OUT, NUM_EDGE_FEATS), dtype=np.float32)

    inv_sp_1 = math.log(math.exp(1.0) - 1.0)
    for k in range(NUM_KINDS):
        w = edge_wskip[k]
        w[1] = 4.0
        w[4] = 1.8
        w[7] = -0.15
        w[8] = -1.15
        w[9] = -2.05
        w[10] = -2.85
        w[11] = -2.65
        w[12] = -2.95
        w[13] = -2.85
        w[14] = -2.85
        w[15] = -1.0
        w[16] = -2.5
        w[17] = 3.6
        w[18] = -0.95
        w[19] = -1.85
        w[20] = -2.45
        w[22] = 0.85
        w[23] = 1.4
        w[25] = 1.8
        w[26] = -7.5
        w[27] = -9.5
        w[28] = 5.0
        w[29] = -5.5
        w[30] = -4.0
        w[31] = -14.5
        edge_b2[NUM_KINDS + k] = inv_sp_1

    edge_wskip[0, 5] += 0.10
    edge_wskip[1, 21] += 1.00
    edge_wskip[1, 29] += 1.00
    edge_wskip[2, 21] += 1.00
    edge_wskip[2, 29] += 1.00
    edge_wskip[4, 5] -= 6.5

    path_w1 = np.zeros((PATH_HID, NUM_PATH_FEATS), dtype=np.float32)
    path_b1 = np.zeros((PATH_HID,), dtype=np.float32)
    path_w2 = np.zeros((PATH_HID,), dtype=np.float32)
    path_b2 = np.zeros((1,), dtype=np.float32)
    path_wskip = np.zeros((NUM_PATH_FEATS,), dtype=np.float32)
    path_wskip[32] = 10.0
    path_wskip[33] = 5.5
    path_wskip[37] = 4.5

    return np.concatenate([
        edge_w1.ravel(), edge_b1.ravel(), edge_w2.ravel(), edge_b2.ravel(), edge_wskip.ravel(),
        path_w1.ravel(), path_b1.ravel(), path_w2.ravel(), path_b2.ravel(), path_wskip.ravel(),
    ])


def extract_nls1_from_mlm3(path: Path) -> np.ndarray | None:
    raw = path.read_bytes()
    if raw[:8] != b"DMITMLM3":
        return None
    idx = raw.rfind(b"DMITNLS1")
    if idx < 0:
        return None
    ver, n_params = struct.unpack_from("<II", raw, idx + 8)
    if ver != 1 or n_params != TOTAL_NLS_PARAMS:
        return None
    return np.frombuffer(raw[idx + 16 : idx + 16 + TOTAL_NLS_PARAMS * 4], dtype=np.float32).copy()


def write_mlm3(base_mlm_path: Path, params: np.ndarray, out_path: Path):
    assert params.shape == (TOTAL_NLS_PARAMS,) and params.dtype == np.float32
    assert np.all(np.isfinite(params)), "Non-finite scorer weights!"
    raw = bytearray(base_mlm_path.read_bytes())
    magic = bytes(raw[:8])
    if magic == b"DMITMLM3":
        nls_off = raw.rfind(b"DMITNLS1")
        assert nls_off > 48, "Corrupt DMITMLM3 file"
        raw = raw[:nls_off]
    elif magic != b"DMITMLM2":
        raise ValueError(f"Expected DMITMLM2 or DMITMLM3 base file, got {magic!r}")
    raw[0:8] = b"DMITMLM3"
    raw[8:12] = struct.pack("<I", 3)
    trailer = b"DMITNLS1" + struct.pack("<II", 1, TOTAL_NLS_PARAMS) + params.astype("<f4").tobytes()
    raw.extend(trailer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    print(f"[export] wrote DMITMLM3 -> {out_path} ({len(raw):,} bytes, NLS1={len(trailer):,} bytes)")


def cmd_train(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[train] device={device}")

    tr = load_dump_bin(Path(args.train_dump))
    va = load_dump_bin(Path(args.val_dump))

    class NeuralLatticeScorerNet(nn.Module):
        def __init__(self, init_params: np.ndarray, add_mlp_noise: bool):
            super().__init__()
            idx = 0
            def take(shape):
                nonlocal idx
                sz = int(np.prod(shape))
                arr = init_params[idx : idx + sz].reshape(shape).copy()
                idx += sz
                return arr

            ew1 = take((EDGE_HID, NUM_EDGE_FEATS))
            eb1 = take((EDGE_HID,))
            ew2 = take((EDGE_OUT, EDGE_HID))
            eb2 = take((EDGE_OUT,))
            ewskip = take((EDGE_OUT, NUM_EDGE_FEATS))

            pw1 = take((PATH_HID, NUM_PATH_FEATS))
            pb1 = take((PATH_HID,))
            pw2 = take((PATH_HID,))
            pb2 = take((1,))
            pwskip = take((NUM_PATH_FEATS,))

            if add_mlp_noise:
                rng_np = np.random.default_rng(args.seed)
                ew1 = rng_np.normal(0.0, 0.08, size=ew1.shape).astype(np.float32)
                ew2 = rng_np.normal(0.0, 0.03, size=ew2.shape).astype(np.float32)
                ew1[:16, 0] = 0.0
                ew1[16:20, 0] = -np.abs(ew1[16:20, 0]) - 0.02
                ew1[20:24, 0] = np.abs(ew1[20:24, 0]) + 0.02
                ew2[:NUM_KINDS, 16:20] = -np.abs(ew2[:NUM_KINDS, 16:20]) - 0.01
                ew2[:NUM_KINDS, 20:24] = np.abs(ew2[:NUM_KINDS, 20:24]) + 0.01
                pw1 = rng_np.normal(0.0, 0.08, size=pw1.shape).astype(np.float32)
                pw2 = rng_np.normal(0.0, 0.03, size=pw2.shape).astype(np.float32)

            self.edge_w1 = nn.Parameter(torch.from_numpy(ew1))
            self.edge_b1 = nn.Parameter(torch.from_numpy(eb1))
            self.edge_w2 = nn.Parameter(torch.from_numpy(ew2))
            self.edge_b2 = nn.Parameter(torch.from_numpy(eb2))
            self.edge_wskip = nn.Parameter(torch.from_numpy(ewskip))

            self.path_w1 = nn.Parameter(torch.from_numpy(pw1))
            self.path_b1 = nn.Parameter(torch.from_numpy(pb1))
            self.path_w2 = nn.Parameter(torch.from_numpy(pw2))
            self.path_b2 = nn.Parameter(torch.from_numpy(pb2))
            self.path_wskip = nn.Parameter(torch.from_numpy(pwskip))
            self.raw_tau1 = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

            edge_skip_mask = torch.ones((1, NUM_EDGE_FEATS), dtype=torch.float32)
            edge_skip_mask[0, 0] = 0.0
            self.register_buffer("edge_skip_mask", edge_skip_mask)

            path_mask = torch.ones((1, NUM_PATH_FEATS), dtype=torch.float32)
            for col in (0, 1, 32, 33, 34, 37, 38, 39, 40, 41):
                path_mask[0, col] = 0.0
            self.register_buffer("path_mlp_mask", path_mask)

        def effective_edge_weights(self):
            # Partition 24 hidden units for provably non-decreasing d(ch_s)/d(WORD_UNI_LP) >= 0:
            # - units  0..16: pure structural units (ew1[:, 0] == 0, ew2 unconstrained)
            # - units 16..20: inhibitory rare-word penalty gates (ew1[:, 0] <= 0, ew2[:NUM_KINDS] <= 0)
            # - units 20..24: excitatory high-freq trust gates (ew1[:, 0] >= 0, ew2[:NUM_KINDS] >= 0)
            w1_col0 = torch.cat(
                [
                    torch.zeros_like(self.edge_w1[:16, :1]),
                    self.edge_w1[16:20, :1].clamp(max=0.0),
                    self.edge_w1[20:24, :1].clamp(min=0.0),
                ],
                dim=0,
            )
            ew1_eff = torch.cat([w1_col0, self.edge_w1[:, 1:]], dim=1)
            w2_ch = torch.cat(
                [
                    self.edge_w2[:NUM_KINDS, :16],
                    self.edge_w2[:NUM_KINDS, 16:20].clamp(max=0.0),
                    self.edge_w2[:NUM_KINDS, 20:24].clamp(min=0.0),
                ],
                dim=1,
            )
            ew2_eff = torch.cat([w2_ch, self.edge_w2[NUM_KINDS:, :]], dim=0)
            ewskip_eff = self.edge_wskip * self.edge_skip_mask
            return ew1_eff, ew2_eff, ewskip_eff

        def export_flat(self) -> np.ndarray:
            with torch.no_grad():
                ew1_eff, ew2_eff, ewskip_eff = self.effective_edge_weights()
                pw1_eff = self.path_w1 * self.path_mlp_mask
                parts = [
                    ew1_eff.detach().cpu().numpy().ravel(),
                    self.edge_b1.detach().cpu().numpy().ravel(),
                    ew2_eff.detach().cpu().numpy().ravel(),
                    self.edge_b2.detach().cpu().numpy().ravel(),
                    ewskip_eff.detach().cpu().numpy().ravel(),
                    pw1_eff.detach().cpu().numpy().ravel(),
                    self.path_b1.detach().cpu().numpy().ravel(),
                    self.path_w2.detach().cpu().numpy().ravel(),
                    self.path_b2.detach().cpu().numpy().ravel(),
                    self.path_wskip.detach().cpu().numpy().ravel(),
                ]
                return np.concatenate(parts).astype(np.float32)

        def forward(
            self,
            edge_feats: torch.Tensor,
            step_edge_idx: torch.Tensor,
            step_prev_kind: torch.Tensor,
            step_kn_delta: torch.Tensor,
            step_path_id: torch.Tensor,
            path_edge_sums: torch.Tensor,
            path_tail_rest: torch.Tensor,
        ):
            # Stage-1 EdgeTransitionNet: monotone Noisy-Channel & Transition model
            ew1_eff, ew2_eff, ewskip_eff = self.effective_edge_weights()
            h_e = F.relu(F.linear(edge_feats, ew1_eff, self.edge_b1))
            raw_e = F.linear(edge_feats, ewskip_eff) + F.linear(h_e, ew2_eff, self.edge_b2)
            ch_s = raw_e[:, :NUM_KINDS]
            kn_sc = F.softplus(raw_e[:, NUM_KINDS:], beta=1.0, threshold=20.0)

            step_ch = ch_s[step_edge_idx, step_prev_kind]
            step_uni = edge_feats[step_edge_idx, 0] * 10.0
            step_kn = kn_sc[step_edge_idx, step_prev_kind] * step_kn_delta
            step_tot = step_ch + step_uni + step_kn

            n_paths = path_edge_sums.shape[0]
            s1_ch = torch.zeros((n_paths,), dtype=edge_feats.dtype, device=edge_feats.device)
            s1_ch.index_add_(0, step_path_id, step_ch)
            s1_path = torch.zeros((n_paths,), dtype=edge_feats.dtype, device=edge_feats.device)
            s1_path.index_add_(0, step_path_id, step_tot)

            # Stage-2 PathRerankNet: strictly orthogonal channel + KN + GRU + structural MLP
            p_feat = torch.cat([path_edge_sums, (s1_ch / 10.0).unsqueeze(-1), path_tail_rest], dim=-1)
            pw1_eff = self.path_w1 * self.path_mlp_mask
            h_p = F.relu(F.linear(p_feat, pw1_eff, self.path_b1))
            s2_path = (
                F.linear(p_feat, self.path_wskip.unsqueeze(0)).squeeze(-1)
                + F.linear(h_p, self.path_w2.unsqueeze(0), self.path_b2).squeeze(-1)
            )
            return s1_path, s2_path

    def build_gpu_dataset(d: dict):
        # Convert variable-length groups into padded (G, MAX_P) index tensors for ultra-fast GPU loss!
        n_groups = d["n_groups"]
        starts = d["group_path_starts"]
        counts = np.diff(starts)
        max_p = int(counts.max())
        pad_idx = np.zeros((n_groups, max_p), dtype=np.int64)
        pad_mask = np.zeros((n_groups, max_p), dtype=np.bool_)
        pad_cacc = np.zeros((n_groups, max_p), dtype=np.float32)
        pad_exact = np.zeros((n_groups, max_p), dtype=np.float32)
        for g in range(n_groups):
            s0, s1 = int(starts[g]), int(starts[g + 1])
            ln = s1 - s0
            pad_idx[g, :ln] = np.arange(s0, s1, dtype=np.int64)
            pad_mask[g, :ln] = True
            pad_cacc[g, :ln] = d["path_char_acc"][s0:s1]
            pad_exact[g, :ln] = d["path_is_exact"][s0:s1]

        return {
            "n_groups": n_groups,
            "max_p": max_p,
            "edge_feats": torch.from_numpy(d["edge_feats"]).to(device),
            "step_edge_idx": torch.from_numpy(d["step_edge_idx"]).to(device),
            "step_prev_kind": torch.from_numpy(d["step_prev_kind"]).to(device),
            "step_kn_delta": torch.from_numpy(d["step_kn_delta"]).to(device),
            "step_path_id": torch.from_numpy(d["step_path_id"]).to(device),
            "path_edge_sums": torch.from_numpy(d["path_edge_sums"]).to(device),
            "path_tail_rest": torch.from_numpy(d["path_tail_feats"][:, 1:].copy()).to(device),
            "pad_idx": torch.from_numpy(pad_idx).to(device),
            "pad_mask": torch.from_numpy(pad_mask).to(device),
            "pad_cacc": torch.from_numpy(pad_cacc).to(device),
            "pad_exact": torch.from_numpy(pad_exact).to(device),
            "regimes": torch.from_numpy(d["group_regimes"].astype(np.int64)).to(device),
        }

    tr_g = build_gpu_dataset(tr)
    va_g = build_gpu_dataset(va)

    # Regime balancing weights so rare critical regimes (mixed/fuzzy/partial/EN-contrast) stay sharp
    reg_w_table = torch.tensor([1.05, 1.35, 1.45, 1.25, 1.30, 1.30, 1.32], dtype=torch.float32, device=device)

    init_p = None
    add_noise = True
    if args.warm_start:
        init_p = extract_nls1_from_mlm3(Path(args.warm_start))
        if init_p is not None:
            add_noise = False
            print(f"[train] warm-starting from DMITMLM3 weights in {args.warm_start}")
    if init_p is None:
        init_p = make_bootstrap_params()
        print("[train] initializing from analytical bootstrap skip weights + small MLP init")

    torch.manual_seed(args.seed)
    model = NeuralLatticeScorerNet(init_p, add_mlp_noise=add_noise).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)

    def compute_loss_and_metrics(ds: dict, s1: torch.Tensor, s2: torch.Tensor):
        idx = ds["pad_idx"]
        mask = ds["pad_mask"]
        cacc = ds["pad_cacc"]
        exact = ds["pad_exact"]
        rw = reg_w_table[ds["regimes"].clamp(0, len(reg_w_table) - 1)]

        tau1 = F.softplus(model.raw_tau1).clamp(0.25, 2.5)
        s1_g = (s1[idx] * tau1).masked_fill(~mask, -1e9)
        s2_g = s2[idx].masked_fill(~mask, -1e9)

        # Soft target distribution over paths emphasizing exact hit + character accuracy
        tgt_logits = (16.0 * cacc + 3.0 * exact).masked_fill(~mask, -1e9)
        q = F.softmax(tgt_logits, dim=-1)

        log_p1 = F.log_softmax(s1_g, dim=-1)
        log_p2 = F.log_softmax(s2_g, dim=-1)

        ce1 = -(q * log_p1).sum(dim=-1)
        ce2 = -(q * log_p2).sum(dim=-1)

        # Pairwise hard-negative margin loss on groups with an exact match
        has_exact = (exact * mask).sum(dim=-1) > 0.5
        has_neg = ((1.0 - exact) * mask).sum(dim=-1) > 0.5
        valid_m = has_exact & has_neg
        if valid_m.any():
            pos_s2 = s2_g.masked_fill(~(mask & (exact > 0.5)), -1e9).max(dim=-1).values
            neg_s2 = s2_g.masked_fill(~(mask & (exact < 0.5)), -1e9).max(dim=-1).values
            margin2 = F.relu(0.8 - (pos_s2 - neg_s2)) * valid_m.float()
            pos_s1 = s1_g.masked_fill(~(mask & (exact > 0.5)), -1e9).max(dim=-1).values
            neg_s1 = s1_g.masked_fill(~(mask & (exact < 0.5)), -1e9).max(dim=-1).values
            margin1 = F.relu(0.6 - (pos_s1 - neg_s1)) * valid_m.float()
        else:
            margin1 = torch.zeros_like(ce1)
            margin2 = torch.zeros_like(ce2)

        per_g_loss = 0.45 * ce1 + 1.0 * ce2 + 0.35 * margin2 + 0.15 * margin1
        loss = (per_g_loss * rw).sum() / rw.sum().clamp_min(1.0)

        with torch.no_grad():
            top1_s1 = s1_g.argmax(dim=-1)
            top1_s2 = s2_g.argmax(dim=-1)
            g_arange = torch.arange(ds["n_groups"], device=s2.device)
            r1_s1 = exact[g_arange, top1_s1].mean().item()
            r1_s2 = exact[g_arange, top1_s2].mean().item()
            ca_s2 = cacc[g_arange, top1_s2].mean().item()
            # Top-5 exact recall for Stage 2
            k5 = min(5, ds["max_p"])
            top5_idx = s2_g.topk(k5, dim=-1).indices
            top5_ex = exact.gather(1, top5_idx).max(dim=-1).values.mean().item()

        return loss, r1_s1, r1_s2, top5_ex, ca_s2

    # Baseline evaluation at epoch 0
    model.eval()
    with torch.no_grad():
        vs1, vs2 = model(
            va_g["edge_feats"], va_g["step_edge_idx"], va_g["step_prev_kind"],
            va_g["step_kn_delta"], va_g["step_path_id"], va_g["path_edge_sums"], va_g["path_tail_rest"],
        )
        vloss0, vr1_s1_0, vr1_s2_0, vr5_0, vca_0 = compute_loss_and_metrics(va_g, vs1, vs2)
    print(
        f"[epoch 00/{args.epochs}] val_loss={vloss0.item():.4f} | "
        f"S1_R@1={vr1_s1_0*100:.2f}% | S2_R@1={vr1_s2_0*100:.2f}% | "
        f"S2_R@5={vr5_0*100:.2f}% | S2_CharAcc={vca_0*100:.2f}%"
    )

    best_score = -1.0
    best_params = model.export_flat()
    t_start = time.time()

    # Full-batch / micro-step optimization (entire dataset is resident in 32GB RTX 5090 VRAM!)
    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ts1, ts2 = model(
            tr_g["edge_feats"], tr_g["step_edge_idx"], tr_g["step_prev_kind"],
            tr_g["step_kn_delta"], tr_g["step_path_id"], tr_g["path_edge_sums"], tr_g["path_tail_rest"],
        )
        loss, tr_r1_s1, tr_r1_s2, tr_r5, tr_ca = compute_loss_and_metrics(tr_g, ts1, ts2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        with torch.no_grad():
            model.edge_wskip[:, 0].zero_()
            model.edge_w1[:16, 0].zero_()
            model.edge_w1[16:20, 0].clamp_(max=0.0)
            model.edge_w1[20:24, 0].clamp_(min=0.0)
            model.edge_w2[:NUM_KINDS, 16:20].clamp_(max=0.0)
            model.edge_w2[:NUM_KINDS, 20:24].clamp_(min=0.0)
            model.path_wskip[0].zero_()
            model.path_wskip[34].zero_()
            model.path_wskip[32].clamp_(min=6.5)
            model.path_wskip[37].clamp_(min=3.8)
            w37 = float(model.path_wskip[37].item())
            model.path_wskip[33].clamp_(1.00 * w37, 1.48 * w37)
            model.path_wskip[38:42].clamp_(min=0.0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vs1, vs2 = model(
                va_g["edge_feats"], va_g["step_edge_idx"], va_g["step_prev_kind"],
                va_g["step_kn_delta"], va_g["step_path_id"], va_g["path_edge_sums"], va_g["path_tail_rest"],
            )
            vloss, vr1_s1, vr1_s2, vr5, vca = compute_loss_and_metrics(va_g, vs1, vs2)

        # Model selection score: blend Val S2 R@1, S2 CharAcc, S1 R@1, and -val_loss
        sel = 0.45 * vr1_s2 + 0.30 * vca + 0.15 * vr5 + 0.10 * vr1_s1
        if sel > best_score:
            best_score = sel
            best_params = model.export_flat()

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(
                f"[epoch {ep:03d}/{args.epochs}] tr_loss={loss.item():.4f} tr_R@1={tr_r1_s2*100:.2f}% | "
                f"val_loss={vloss.item():.4f} S1_R@1={vr1_s1*100:.2f}% S2_R@1={vr1_s2*100:.2f}% "
                f"S2_R@5={vr5*100:.2f}% S2_CharAcc={vca*100:.2f}%",
                flush=True,
            )

    print(f"[train] finished {args.epochs} steps in {time.time() - t_start:.2f}s | best_sel={best_score:.5f}")
    write_mlm3(Path(args.base_mlm), best_params, Path(args.out_mlm))

    if args.export_params_bin:
        p_out = Path(args.export_params_bin)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        trailer = b"DMITNLS1" + struct.pack("<II", 1, TOTAL_NLS_PARAMS) + best_params.astype("<f4").tobytes()
        p_out.write_bytes(trailer)
        print(f"[export] wrote raw DMITNLS1 trailer -> {p_out} ({len(trailer):,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_s = sub.add_parser("synth")
    sp_s.add_argument("--corpus", default="target/dmit_forge/out/clean_train_corpus.txt")
    sp_s.add_argument("--en-dict", default="target/dmit_forge/raw/en.dict.yaml")
    sp_s.add_argument(
        "--exclude",
        nargs="+",
        default=[
            "data/public_benchmark.tsv",
            "data/interactive_benchmark.tsv",
            "target/dmit_forge/out/dev_benchmark.tsv",
        ],
    )
    sp_s.add_argument("--out-train", default="target/dmit_forge/out/lattice_train_queries.tsv")
    sp_s.add_argument("--out-val", default="target/dmit_forge/out/lattice_val_queries.tsv")
    sp_s.add_argument("--seed", type=int, default=20261222)

    sp_t = sub.add_parser("train")
    sp_t.add_argument("--train-dump", required=True)
    sp_t.add_argument("--val-dump", required=True)
    sp_t.add_argument("--base-mlm", required=True)
    sp_t.add_argument("--out-mlm", required=True)
    sp_t.add_argument("--warm-start", default="")
    sp_t.add_argument("--export-params-bin", default="")
    sp_t.add_argument("--epochs", type=int, default=260)
    sp_t.add_argument("--lr", type=float, default=4e-3)
    sp_t.add_argument("--weight-decay", type=float, default=3e-4)
    sp_t.add_argument("--seed", type=int, default=20261222)
    sp_t.add_argument("--cpu", action="store_true")

    args = ap.parse_args()
    if args.cmd == "synth":
        cmd_synth(args)
    elif args.cmd == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
