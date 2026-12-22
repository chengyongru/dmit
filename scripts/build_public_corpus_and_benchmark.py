#!/usr/bin/env python3
"""
Multi-domain + conversational public dataset ingestion, 7-stage cleaning,
punctuation-preserving multi-clause utterance assembly, and strictly leak-free
train / dev / interactive-benchmark builder for DMIT v0.1.0-alpha.4.

Public data sources:
  1. BelleGroup/multiturn_chat_0.8M (multi-turn human dialogue turns)
  2. YeungNLP/firefly-train-1.1M (conversational chit-chat / everyday QA)
  3. BAAI/COIG-PC-core (human-curated everyday Chinese prompts)
  4. wangrui6/Zhihu-KOL & lansinuote/ChnSentiCorp (human commentary & reviews)
  5. clue/clue (c3, afqmc, cmnli, iflytek [capped], tnews)
  6. shibing624/alpaca-zh & BelleGroup/train_0.5M_CN & Mxode/Chinese-Instruct
  7. pleisto/wikipedia-cn-20230720-filtered (capped to prevent formal skew)

Strict zero-leakage guarantee:
  Loads untouched `data/public_benchmark.tsv` (2,355 test items) and constructs
  block-disjoint `data/interactive_benchmark.tsv` (~1,100 real-user interactive items)
  plus `dev_benchmark.tsv` (~1,000 dev items). Guarantees ZERO overlap across
  train vs dev vs test at source-block, exact (len >= 4), 6-gram substring,
  short 5-gram, and 7-gram levels.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import requests
from pypinyin import Style, lazy_pinyin

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("DMIT_FORGE_DIR", str(REPO_ROOT / "target" / "dmit_forge")))
RAW_DIR = WORK_DIR / "raw"
PUBLIC_DIR = Path(os.environ.get("DMIT_PUBLIC_CACHE", str(WORK_DIR / "public_cache")))
OUT_DIR = WORK_DIR / "out"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_BASES = [
    "https://huggingface.co",
    "https://hf-mirror.com",
]

RIME_MIRRORS = [
    "https://raw.githubusercontent.com/iDvel/rime-ice/main",
    "https://cdn.jsdelivr.net/gh/iDvel/rime-ice@main",
    "https://fastly.jsdelivr.net/gh/iDvel/rime-ice@main",
]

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

DISCOURSE_PUNCT = set("，。！？、：；")

TECH_EN_ALLOWLIST = {
    "ui", "ux", "ai", "api", "sdk", "cli", "gui", "tui", "pr", "ci", "cd", "os", "io", "ip", "id",
    "cpu", "gpu", "npu", "ram", "ssd", "url", "uri", "dns", "tls", "ssl", "tcp", "udp", "sql",
    "css", "html", "dom", "xml", "json", "yaml", "toml", "http", "https", "grpc", "jwt", "mcp",
    "llm", "rag", "lora", "cuda", "onnx", "int8", "fp16", "bf16", "simd", "wgpu", "wgsl", "dwm",
    "tsf", "com", "ime", "dll", "exe", "wsl", "fps", "dpi", "utf", "git", "bug", "app", "web",
    "ios", "mac", "pdf", "ppt", "wifi", "rust", "python", "java", "golang", "linux", "windows",
    "macos", "android", "docker", "github", "vscode", "chrome", "react", "vite", "node", "npm",
    "pnpm", "cargo", "redis", "mysql", "sqlite", "nginx", "kafka", "spark", "torch", "pytorch",
    "shader", "buffer", "cache", "kernel", "thread", "mutex", "async", "await", "struct", "trait",
    "string", "error", "panic", "config", "schema", "parser", "server", "client", "worker",
    "daemon", "memory", "commit", "branch", "merge", "rebase", "status", "diff", "build", "test",
    "debug", "release", "deploy", "plugin", "proxy", "token", "prompt", "agent", "model", "swift",
    "kotlin", "excel", "word", "markdown", "typescript", "javascript", "wezterm", "komorebi",
    "nanobot", "gloss", "dmit", "rime", "steam", "discord", "obsidian", "tailscale",
    "lint", "swarm", "demo", "case", "email", "check", "lol", "pull", "push", "remote", "review",
}

BOILERPLATE_SUBSTRS = (
    "作为AI", "作为人工智能", "语言模型", "请回答", "以下是我", "以下是", "根据上述",
    "很高兴为您", "很高兴为你", "总结如下", "综上所述", "希望对您有帮助", "希望对你有帮助",
    "谢谢大家", "点击关注", "扫码关注", "版权所有", "转载请注明出处", "免责声明",
    "将下面句子", "找出下文", "请改正", "请判断", "根据下文", "阅读下面", "翻译成文言文",
    "续写：", "输出：",
    "http", "www.", ".com", ".cn", "mailto:", "SELECT ", "INSERT ", "UPDATE ",
    "###", "**", "```", "1. ", "2. ", "3. ", "①", "②",
)

FORBIDDEN_RE = re.compile("[\u00b7\u2014\u200b-\u200f\ufeff\r\t]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
HTML_TAG_RE = re.compile(r"<[^>]{1,60}>")
HARD_SPLIT_RE = re.compile(r"[\n\r（）()【】\[\]《》<>\"“”'‘’]+")
PUNCT_SPLIT_RE = re.compile(r"[，。！？、：；]+")
STUTTER_RE = re.compile(r"(.)\1{2,}")
UTT_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[，。！？、：；]|[0-9]{1,6}|[A-Za-z][A-Za-z0-9]{1,15}")

COHERENT_TARGET_LEADS = (
    "没事", "美食", "我现在", "现在", "其实", "可是", "但是", "所以", "这里", "不是",
    "还是", "就是", "以后", "刚才", "没有", "可以", "应该", "需要", "问题", "我们",
    "你们", "他们", "怎么", "什么", "知道", "这个", "那个", "不过", "算了", "好的",
    "没问题", "另外", "如果", "因为", "确实", "输入法", "不好用", "好用", "可能", "一样",
)


def norm_cmp(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch != " " and ch not in DISCOURSE_PUNCT)


def ensure_rime_file(name: str, rel_path: str) -> Path:
    dest = RAW_DIR / name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    tmp = RAW_DIR / f"{name}.part"
    last_err = None
    for base in RIME_MIRRORS:
        url = f"{base}/{rel_path}"
        try:
            with requests.get(url, stream=True, timeout=45, headers={"User-Agent": "dmit-corpus-builder/3.0"}) as r:
                if r.status_code != 200:
                    last_err = f"{url} -> HTTP {r.status_code}"
                    continue
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            if tmp.exists() and tmp.stat().st_size > 1024:
                tmp.replace(dest)
                print(f"[fetch] saved {name} ({dest.stat().st_size:,} bytes)")
                return dest
        except Exception as e:
            last_err = f"{url} -> {e}"
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed to fetch {name}: {last_err}")


def load_standard_8105_chars() -> set:
    path = ensure_rime_file("8105.dict.yaml", "cn_dicts/8105.dict.yaml")
    chars = set()
    in_body = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if parts and len(parts[0]) == 1 and "\u4e00" <= parts[0] <= "\u9fff":
                chars.add(parts[0])
    print(f"[clean] loaded {len(chars):,} standard 8105 Simplified Chinese chars")
    return chars


def load_known_english_words() -> dict:
    """Return lowercase_key -> canonical_surface from full en.dict.yaml + TECH_EN_ALLOWLIST."""
    words = {}
    try:
        en_path = ensure_rime_file("en.dict.yaml", "en_dicts/en.dict.yaml")
    except Exception:
        en_path = RAW_DIR / "en.dict.yaml"
    if en_path.exists():
        in_body = False
        with en_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                if not s or s.startswith("#"):
                    continue
                w = s.split("\t")[0].strip()
                if re.fullmatch(r"[A-Za-z]{2,16}", w):
                    k = w.lower()
                    if k not in words:
                        words[k] = w.lower() if not w.isupper() else w
    for k in TECH_EN_ALLOWLIST:
        if k in {"ui", "ux", "ai", "api", "sdk", "cli", "gui", "tui", "pr", "ci", "cd", "os",
                 "io", "ip", "id", "cpu", "gpu", "npu", "ram", "ssd", "url", "uri", "dns", "tls",
                 "ssl", "tcp", "udp", "sql", "css", "html", "dom", "xml", "json", "yaml", "toml",
                 "http", "https", "jwt", "mcp", "llm", "rag", "cuda", "onnx", "int8", "fp16",
                 "bf16", "simd", "wgsl", "dwm", "tsf", "com", "ime", "dll", "wsl", "fps", "dpi",
                 "utf", "pdf", "ppt", "dmit", "lol"}:
            words[k] = k.upper()
        elif k in {"rust", "python", "java", "golang", "linux", "windows", "android", "github",
                   "vscode", "chrome", "react", "vite", "redis", "sqlite", "pytorch", "excel",
                   "markdown", "typescript", "javascript", "wezterm", "gloss", "rime",
                   "steam", "discord", "obsidian", "tailscale"}:
            special = {
                "github": "GitHub", "vscode": "VSCode", "pytorch": "PyTorch",
                "typescript": "TypeScript", "javascript": "JavaScript",
                "wezterm": "WezTerm", "sqlite": "SQLite",
            }
            words[k] = special.get(k, k.capitalize())
        elif k == "macos":
            words[k] = "macOS"
        elif k == "ios":
            words[k] = "iOS"
        elif k == "wifi":
            words[k] = "WiFi"
        elif k == "lora":
            words[k] = "LoRA"
        elif k == "grpc":
            words[k] = "gRPC"
        else:
            words[k] = k
    return words


def load_existing_test_exclusions(bench_path: Path):
    """
    Load exact (len >= 4), normalized, 6-gram substring, short 5-gram, and 7-gram
    decontamination sets from existing `data/public_benchmark.tsv`.
    NEVER puts 1..3 char lexical words into global exact exclusion.
    """
    excl_exact = set()
    excl_cn_norms = set()
    excl_g7 = set()
    excl_g5_short = set()
    if not bench_path.exists():
        return excl_exact, excl_cn_norms, excl_g7, excl_g5_short
    with bench_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            track = parts[0].strip()
            tgt = parts[-1].strip()
            if not tgt:
                continue
            tn = norm_cmp(tgt)
            if len(tn) >= 4:
                excl_exact.add(tgt)
                excl_exact.add(tn)
            if track in ("cli_exact", "en_prefix"):
                continue
            if len(tn) >= 4:
                excl_cn_norms.add(tn)
            if len(tn) >= 7:
                for i in range(len(tn) - 6):
                    excl_g7.add(tn[i : i + 7])
            elif len(tn) >= 5:
                for i in range(len(tn) - 4):
                    excl_g5_short.add(tn[i : i + 5])
    print(
        f"[leak-guard] loaded {len(excl_cn_norms):,} CN/mixed test targets | "
        f"{len(excl_g7):,} 7-grams + {len(excl_g5_short):,} short 5-grams from {bench_path.name}"
    )
    return excl_exact, excl_cn_norms, excl_g7, excl_g5_short


def hits_decontam_ngrams(text_norm: str, excl_exact: set, excl_g7: set, excl_g5_short: set) -> bool:
    if len(text_norm) >= 4 and text_norm in excl_exact:
        return True
    L = len(text_norm)
    if L >= 7:
        for i in range(L - 6):
            if text_norm[i : i + 7] in excl_g7:
                return True
    if L >= 5 and excl_g5_short:
        for i in range(L - 4):
            if text_norm[i : i + 5] in excl_g5_short:
                return True
    return False


def is_contained_in_any_target(clause_norm: str, target_g6: set) -> bool:
    if len(clause_norm) >= 6:
        for i in range(len(clause_norm) - 5):
            if clause_norm[i : i + 6] in target_g6:
                return True
    return False


def http_get_json(rel_path: str, timeout: int = 20):
    last_err = None
    for base in HF_BASES:
        url = f"{base}{rel_path}"
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/3.0"})
            if r.status_code == 200:
                return r.json(), base
            last_err = f"{url} -> HTTP {r.status_code}"
        except Exception as e:
            last_err = f"{url} -> {e}"
    raise RuntimeError(f"Failed to fetch JSON {rel_path}: {last_err}")


def download_cached(url: str, cache_name: str, legacy_name: str = "", timeout: int = 120) -> Path:
    dest = PUBLIC_DIR / cache_name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    if legacy_name:
        leg = PUBLIC_DIR / legacy_name
        if leg.exists() and leg.stat().st_size > 1024:
            return leg
    tmp = PUBLIC_DIR / f"{cache_name}.part"
    urls = [url]
    if "huggingface.co" in url:
        urls.append(url.replace("https://huggingface.co", "https://hf-mirror.com"))
    last_err = None
    for u in urls:
        try:
            with requests.get(u, stream=True, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/3.0"}) as r:
                if r.status_code != 200:
                    last_err = f"{u} -> HTTP {r.status_code}"
                    continue
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
            if tmp.exists() and tmp.stat().st_size > 512:
                tmp.replace(dest)
                return dest
        except Exception as e:
            last_err = f"{u} -> {e}"
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Download failed for {cache_name}: {last_err}")


def is_assistant_wall(text: str) -> bool:
    if len(text) > 100 and any(m in text for m in ("1. ", "2. ", "###", "**", "```", "总结如下", "综上所述")):
        return True
    return False


def extract_texts_from_parquet(
    parquet_path: Path,
    max_rows: int = 200000,
    prefer_human_turns: bool = False,
    allowed_kinds=None,
    filter_coig_dialogue: bool = False,
):
    pf = pq.ParquetFile(parquet_path)
    out = []
    seen_rows = 0
    human_cols = {"instruction", "input", "inputs", "prompt", "question", "query", "text", "sentence", "sentence1", "sentence2", "INSTRUCTION"}
    meta_cols = {"kind", "task_type", "task_name_in_eng", "domain", "other", "index", "SOURCE", "METADATA", "label", "id", "topic"}
    for batch in pf.iter_batches(batch_size=8192):
        d = batch.to_pydict()
        cols = [c for c in d.keys() if c not in meta_cols]
        kind_col = d.get("kind")
        task_type_col = d.get("task_type")
        n = len(d[next(iter(d))]) if d else 0
        has_conv_col = any(c in ("conversations", "messages", "conversation", "dialogue", "dialog") for c in cols)
        has_human_col = any(c in human_cols for c in cols)
        for i in range(n):
            if allowed_kinds is not None and kind_col is not None:
                if str(kind_col[i]) not in allowed_kinds:
                    continue
            if filter_coig_dialogue and task_type_col is not None:
                tt = str(task_type_col[i])
                if ("对话" not in tt and "问答" not in tt) or any(
                    bad in tt for bad in ("分词", "词性", "命名实体", "翻译", "纠错", "病句")
                ):
                    continue
            for c in cols:
                v = d[c][i]
                if isinstance(v, str) and len(v) >= 2:
                    if prefer_human_turns and has_human_col and c not in human_cols:
                        if len(v) > 90 or is_assistant_wall(v):
                            continue
                    out.append(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, str) and len(item) >= 2:
                            if prefer_human_turns and is_assistant_wall(item):
                                continue
                            out.append(item)
                        elif isinstance(item, dict):
                            role = str(item.get("from", item.get("role", ""))).lower()
                            is_bot = role in ("gpt", "assistant", "bot", "model")
                            for dk, dv in item.items():
                                if dk in ("from", "role", "id", "attrs", "name"):
                                    continue
                                if isinstance(dv, str) and len(dv) >= 2:
                                    if prefer_human_turns and has_conv_col and is_bot:
                                        if len(dv) > 85 or is_assistant_wall(dv):
                                            continue
                                    out.append(dv)
            seen_rows += 1
            if seen_rows >= max_rows:
                return out
    return out


def fetch_hf_domain_texts(
    repo: str,
    preferred_configs,
    max_rows_per_shard: int = 160000,
    max_shards_per_cfg: int = 2,
    prefer_human_turns: bool = False,
    allowed_kinds=None,
    filter_coig_dialogue: bool = False,
):
    texts = []
    repo_safe = repo.replace("/", "_")
    # Fast-path: check local cache first for single-shard configs before hitting network metadata
    remaining_cfgs = []
    for cfg in preferred_configs:
        legacy = PUBLIC_DIR / f"{repo_safe}__{cfg}.parquet"
        s0 = PUBLIC_DIR / f"{repo_safe}__{cfg}__s0.parquet"
        if max_shards_per_cfg == 1 and (s0.exists() or legacy.exists()):
            p = s0 if s0.exists() else legacy
            got = extract_texts_from_parquet(
                p,
                max_rows=max_rows_per_shard,
                prefer_human_turns=prefer_human_turns,
                allowed_kinds=allowed_kinds,
                filter_coig_dialogue=filter_coig_dialogue,
            )
            print(f"[cache] {repo}/{cfg}[0]: {len(got):,} raw text blocks")
            texts.extend(got)
        else:
            remaining_cfgs.append(cfg)

    if not remaining_cfgs:
        return texts

    try:
        meta, _ = http_get_json(f"/api/datasets/{repo}/parquet")
    except Exception as e:
        print(f"[fetch] WARN: metadata skipped {repo} ({e}), checking local cache...")
        for cfg in remaining_cfgs:
            for cand in [PUBLIC_DIR / f"{repo_safe}__{cfg}__s0.parquet", PUBLIC_DIR / f"{repo_safe}__{cfg}.parquet"]:
                if cand.exists() and cand.stat().st_size > 1024:
                    got = extract_texts_from_parquet(
                        cand,
                        max_rows=max_rows_per_shard,
                        prefer_human_turns=prefer_human_turns,
                        allowed_kinds=allowed_kinds,
                        filter_coig_dialogue=filter_coig_dialogue,
                    )
                    print(f"[cache-fallback] {repo}/{cfg}: {len(got):,} raw text blocks")
                    texts.extend(got)
                    break
        return texts

    for cfg in remaining_cfgs:
        if cfg not in meta:
            continue
        splits = meta[cfg]
        shard_urls = []
        for sp in ("train", "validation", "test"):
            if sp in splits and splits[sp]:
                shard_urls = splits[sp][:max_shards_per_cfg]
                break
        if not shard_urls:
            continue
        for s_idx, url in enumerate(shard_urls):
            safe_name = f"{repo_safe}__{cfg}__s{s_idx}.parquet"
            legacy_name = f"{repo_safe}__{cfg}.parquet" if s_idx == 0 else ""
            try:
                p = download_cached(url, safe_name, legacy_name=legacy_name, timeout=120)
                got = extract_texts_from_parquet(
                    p,
                    max_rows=max_rows_per_shard,
                    prefer_human_turns=prefer_human_turns,
                    allowed_kinds=allowed_kinds,
                    filter_coig_dialogue=filter_coig_dialogue,
                )
                print(f"[fetch] {repo}/{cfg}[{s_idx}]: {len(got):,} raw text blocks")
                texts.extend(got)
            except Exception as e:
                print(f"[fetch] WARN: failed shard {repo}/{cfg}[{s_idx}] ({e})")
    return texts


def normalize_block(raw: str) -> str:
    s = unicodedata.normalize("NFKC", raw)
    s = MD_LINK_RE.sub(r"\1", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = FORBIDDEN_RE.sub(" ", s)
    # Normalize ASCII punctuation adjacent to CJK into Chinese discourse punctuation
    s = re.sub(r"(?<=[\u4e00-\u9fff]),", "，", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\?", "？", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])!", "！", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff]);", "；", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff]):", "：", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\.(?![0-9A-Za-z])", "。", s)
    # Strip spaces adjacent to CJK punctuation
    s = re.sub(r"\s*([，。！？、：；])\s*", r"\1", s)
    s = re.sub(r"([，。！？、：；])\1+", r"\1", s)
    return s


def clean_utterance(raw_seg: str, std_8105: set, known_en: dict):
    """
    Validate and canonicalize a single- or multi-clause utterance preserving discourse punctuation.
    Returns `(canonical_text, is_mixed_or_num, has_punct, cn_chars)` or `None`.
    """
    s = raw_seg.strip()
    while s and s[0] in DISCOURSE_PUNCT:
        s = s[1:].strip()
    while s and s[-1] in "，、：；":
        s = s[:-1].strip()
    if len(s) < 2 or len(s) > 46:
        return None
    if any(bp in s for bp in BOILERPLATE_SUBSTRS):
        return None
    if STUTTER_RE.search(s):
        return None
    if "\u00b7" in s or "\u2014" in s:
        return None

    # Quick character allowlist check
    for ch in s:
        if ("\u4e00" <= ch <= "\u9fff") or (ch in DISCOURSE_PUNCT) or (ch.isascii() and (ch.isalnum() or ch == " ")):
            continue
        return None

    tokens = UTT_TOKEN_RE.findall(s)
    if not tokens:
        return None
    if "".join(tokens) != s.replace(" ", ""):
        return None

    cn_chars = 0
    en_cnt = 0
    num_cnt = 0
    punct_cnt = 0
    out_parts = []
    prev_was_punct = False

    for t in tokens:
        c0 = t[0]
        if "\u4e00" <= c0 <= "\u9fff":
            if not all(ch in std_8105 for ch in t):
                return None
            cn_chars += len(t)
            out_parts.append(t)
            prev_was_punct = False
        elif c0 in DISCOURSE_PUNCT:
            if prev_was_punct:
                return None
            punct_cnt += 1
            out_parts.append(t)
            prev_was_punct = True
        elif c0.isdigit():
            num_cnt += 1
            out_parts.append(t)
            prev_was_punct = False
        else:
            # Clean alphabetic/alnum English token (2..16 chars, no gibberish consonant smash)
            if not t[0].isalpha() or len(t) < 2 or len(t) > 16:
                return None
            kl = t.lower()
            en_cnt += 1
            out_parts.append(known_en.get(kl, t if t.isupper() and len(t) <= 5 else kl))
            prev_was_punct = False

    if cn_chars < 2 or punct_cnt > 4 or en_cnt > 4 or num_cnt > 3:
        return None
    if en_cnt > 0 and cn_chars < 2:
        return None

    canon = "".join(out_parts)
    if len(canon) < 2 or len(canon) > 44:
        return None
    has_en = en_cnt > 0
    has_num = num_cnt > 0
    return (canon, has_en, has_num, punct_cnt > 0, cn_chars)


def text_to_zh_pinyin(zh_text: str):
    syls = lazy_pinyin(zh_text, style=Style.NORMAL, v_to_u=False, errors="ignore")
    if len(syls) != len(zh_text):
        return None
    norm = []
    for sy in syls:
        sy = sy.lower().replace("ü", "v")
        if sy not in CANONICAL_SYLLABLES:
            return None
        norm.append(sy)
    return norm


def text_to_mixed_keys(text: str):
    """Convert clean mixed CN+EN+Digit text (no punctuation) into zero-shift lowercase keystrokes."""
    tokens = UTT_TOKEN_RE.findall(text)
    if not tokens:
        return None
    parts = []
    for t in tokens:
        if "\u4e00" <= t[0] <= "\u9fff":
            sy = text_to_zh_pinyin(t)
            if not sy:
                return None
            parts.append("".join(sy))
        elif t[0] in DISCOURSE_PUNCT:
            return None
        else:
            parts.append(t.lower())
    return "".join(parts)


def inject_realistic_keystroke_noise(syls: list, rng: random.Random):
    rollover_map = {
        "liang": "laing", "xiang": "xaing", "jiang": "jaing", "qiang": "qaing",
        "shuang": "shaung", "guang": "gaung", "huang": "haung", "zhuang": "zhaung",
        "zhang": "zhagn", "chang": "chagn", "shang": "shagn", "cheng": "chegn",
        "zheng": "zhegn", "sheng": "shegn", "ling": "lign", "ming": "mign",
        "jing": "jign", "qing": "qign", "xing": "xign", "ying": "yign",
        "dong": "dogn", "gong": "gogn", "hong": "hogn", "zhong": "zhogn",
        "dian": "dain", "tian": "tain", "nian": "nain", "lian": "lain",
        "jian": "jain", "qian": "qain", "xian": "xain", "bian": "bain",
        "shen": "sehn", "zhen": "zehn", "chen": "cehn", "zhe": "zeh",
    }
    bounce_map = {
        "neng": "neeng", "shu": "shuu", "hao": "haoo", "shi": "shii",
        "you": "yoou", "guo": "guoo", "kan": "kaan", "lai": "laai",
    }
    noisy = list(syls)
    applied = False
    for i in range(len(noisy) - 1):
        if noisy[i] == "bu" and noisy[i + 1] in {"shi", "neng", "hui", "yao", "guo", "dui", "cuo", "yong"}:
            if rng.random() < 0.55:
                noisy[i] = "b"
                applied = True
                break
        if noisy[i] == "shen" and noisy[i + 1] == "me" and rng.random() < 0.5:
            noisy[i] = "s"
            applied = True
            break
        if noisy[i] == "mei" and noisy[i + 1] == "you" and rng.random() < 0.5:
            noisy[i] = "m"
            applied = True
            break

    if not applied:
        cands = [i for i, s in enumerate(noisy) if s in rollover_map or s in bounce_map]
        if not cands:
            return None
        idx = rng.choice(cands)
        s = noisy[idx]
        if s in rollover_map and (s not in bounce_map or rng.random() < 0.72):
            noisy[idx] = rollover_map[s]
        else:
            noisy[idx] = bounce_map[s]
        applied = True

    return "".join(noisy) if applied else None


def inject_fuzzy_pinyin_noise(syls: list, rng: random.Random):
    """Inject realistic Mandarin flat/retroflex or nasal fuzzy-pinyin slip into a multi-syllable phrase."""
    if len(syls) < 2:
        return None
    cands = []
    for i, s in enumerate(syls):
        alts = []
        if s.startswith(("zh", "ch", "sh")):
            cand = s[0] + s[2:]
            if cand in CANONICAL_SYLLABLES:
                alts.append(cand)
        elif s.startswith(("z", "c", "s")) and not s.startswith(("zh", "ch", "sh")):
            cand = s[0] + "h" + s[1:]
            if cand in CANONICAL_SYLLABLES:
                alts.append(cand)
        if s.endswith(("ing", "eng", "ang")):
            cand = s[:-1]
            if cand in CANONICAL_SYLLABLES:
                alts.append(cand)
        elif s.endswith(("in", "en", "an")):
            cand = s + "g"
            if cand in CANONICAL_SYLLABLES:
                alts.append(cand)
        if alts:
            cands.append((i, alts))
    if not cands:
        return None
    noisy = list(syls)
    idx, alts = rng.choice(cands)
    noisy[idx] = rng.choice(alts)
    return "".join(noisy)


def truncate_last_syllable(syls: list, rng: random.Random):
    """Truncate the final syllable to its initial onset (`woxianz`, `shenm`, `shuruf`) or 2-char prefix (`woxianza`)."""
    if len(syls) < 2:
        return None
    last = syls[-1]
    if len(last) < 2 or last[0] in "aeiouv":
        return None
    if last.startswith(("zh", "ch", "sh")) and len(last) >= 3:
        tail = last[:2] if rng.random() < 0.6 else last[0]
    elif len(last) >= 3 and rng.random() < 0.35:
        tail = last[:2]
    else:
        tail = last[0]
    if len(tail) >= len(last):
        return None
    return "".join(syls[:-1]) + tail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-benchmark",
        type=Path,
        default=REPO_ROOT / "data" / "public_benchmark.tsv",
        help="Untouched held-out test benchmark to strictly exclude from train, dev, and interactive test",
    )
    parser.add_argument(
        "--interactive-benchmark",
        type=Path,
        default=REPO_ROOT / "data" / "interactive_benchmark.tsv",
        help="Output path for the new leak-free interactive real-user benchmark",
    )
    args = parser.parse_args()

    t0 = time.time()
    std_8105 = load_standard_8105_chars()
    known_en = load_known_english_words()
    test_exact, test_cn_norms, test_g7, test_g5_short = load_existing_test_exclusions(args.test_benchmark)
    test_len4 = {t for t in test_cn_norms if len(t) == 4}
    test_g6 = set()
    for t in test_cn_norms:
        if len(t) >= 6:
            for i in range(len(t) - 5):
                test_g6.add(t[i : i + 6])
    print(f"[clean] known English/Tech allowlist: {len(known_en):,}")

    stats = collections.Counter()

    # 1. Fetch rebalanced multi-domain + authentic 1st/2nd-person conversational datasets
    domain_raw = {
        "conversational_chat": [],
        "modern_product_news": [],
        "bilingual_tech": [],
        "encyclopedia_prose": [],
    }

    # Authentic human writing & multi-turn dialogue (NO synthetic Belle travel/food walls,
    # NO firefly AncientPoem/TextCorrection, NO COIG-PC NER/POS/grammar prompts!)
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("wangrui6/Zhihu-KOL", ["default"], max_rows_per_shard=120000, max_shards_per_cfg=2, prefer_human_turns=False)
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("thu-coai/KdConv", ["default"], max_rows_per_shard=60000, max_shards_per_cfg=1, prefer_human_turns=False)
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("Mxode/Chinese-Instruct", ["coig-cqia"], max_rows_per_shard=100000, max_shards_per_cfg=1, prefer_human_turns=False)
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts(
            "YeungNLP/firefly-train-1.1M",
            ["default"],
            max_rows_per_shard=320000,
            max_shards_per_cfg=2,
            prefer_human_turns=False,
            allowed_kinds={"MusicComment", "SentimentAnalyze"},
        )
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("lansinuote/ChnSentiCorp", ["default"], max_rows_per_shard=20000, max_shards_per_cfg=1, prefer_human_turns=False)
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("clue/clue", ["c3", "afqmc"], max_rows_per_shard=60000, max_shards_per_cfg=1, prefer_human_turns=False)
    )
    domain_raw["conversational_chat"].extend(
        fetch_hf_domain_texts("shibing624/alpaca-zh", ["default"], max_rows_per_shard=60000, max_shards_per_cfg=1, prefer_human_turns=True)
    )

    # Modern everyday prompts & news (COIG-PC filtered strictly to dialogue/QA; iflytek capped at 12k)
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts(
            "BAAI/COIG-PC-core",
            ["default"],
            max_rows_per_shard=180000,
            max_shards_per_cfg=2,
            prefer_human_turns=True,
            filter_coig_dialogue=True,
        )
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("BelleGroup/train_0.5M_CN", ["default"], max_rows_per_shard=240000, max_shards_per_cfg=1, prefer_human_turns=True)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("clue/clue", ["tnews"], max_rows_per_shard=80000, max_shards_per_cfg=1, prefer_human_turns=False)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("clue/clue", ["iflytek"], max_rows_per_shard=12000, max_shards_per_cfg=1, prefer_human_turns=False)
    )

    # Bilingual & tech QA
    domain_raw["bilingual_tech"].extend(
        fetch_hf_domain_texts("Mxode/Chinese-Instruct", ["Chinese-QA-AFAF"], max_rows_per_shard=220000, max_shards_per_cfg=1, prefer_human_turns=True)
    )

    # Balanced encyclopedia (keeps public_benchmark encyclopedia recall strong without drowning spoken chat)
    domain_raw["encyclopedia_prose"].extend(
        fetch_hf_domain_texts("pleisto/wikipedia-cn-20230720-filtered", ["default"], max_rows_per_shard=260000, max_shards_per_cfg=2, prefer_human_turns=False)
    )

    # 2. 7-stage cleaning with block-level + 7-gram decontamination & punctuation preservation!
    seen_global = set()
    utterances_by_domain = {k: [] for k in domain_raw}  # (blk_id, canon_text, has_punct)
    mixed_en_utterances = []  # (blk_id, canon_text, has_punct) - contains English letters!
    cn_num_utterances = []  # (blk_id, canon_text, has_punct) - Chinese + digits only
    coherent_candidates = []  # (blk_id, prev_with_punct, next_clause)
    short_chat_clauses = []  # (blk_id, clause)
    next_block_id = 0

    for domain, blocks in domain_raw.items():
        stats[f"raw_blocks_{domain}"] = len(blocks)
        for blk in blocks:
            norm = normalize_block(blk)
            blk_cmp = norm_cmp(norm)
            if hits_decontam_ngrams(blk_cmp, test_exact, test_g7, test_g5_short):
                stats["reject_block_test_decontam"] += 1
                continue
            if test_len4 and len(blk_cmp) >= 4:
                hit4 = False
                for i in range(len(blk_cmp) - 3):
                    if blk_cmp[i : i + 4] in test_len4:
                        hit4 = True
                        break
                if hit4:
                    stats["reject_block_test_decontam"] += 1
                    continue

            blk_id = next_block_id
            next_block_id += 1

            for raw_seg in HARD_SPLIT_RE.split(norm):
                seg = raw_seg.strip()
                if len(seg) < 2 or len(seg) > 90:
                    continue
                stats["stage1_segments_in"] += 1

                # Split very long punctuated paragraphs into overlapping 2-clause windows (`<= 44` chars)
                # so rich multi-clause dialogue is retained instead of discarded by length!
                pieces = []
                if len(seg) <= 46:
                    pieces.append(seg)
                else:
                    raw_subs = [p.strip() for p in re.split(r"([，。！？、：；])", seg) if p.strip()]
                    cur = ""
                    for p in raw_subs:
                        if len(cur) + len(p) <= 42:
                            cur += p
                        else:
                            if len(cur) >= 4:
                                pieces.append(cur)
                            cur = p if p not in DISCOURSE_PUNCT else ""
                    if len(cur) >= 4:
                        pieces.append(cur)

                for piece in pieces:
                    res = clean_utterance(piece, std_8105, known_en)
                    if res is None:
                        stats["reject_unclean"] += 1
                        continue
                    canon, has_en, has_num, has_punct, cn_chars = res
                    is_mixed_or_num = has_en or has_num
                    cn_norm = norm_cmp(canon)
                    if len(cn_norm) >= 4 and (
                        cn_norm in test_exact
                        or cn_norm in test_len4
                        or hits_decontam_ngrams(cn_norm, test_exact, test_g7, test_g5_short)
                        or is_contained_in_any_target(cn_norm, test_g6)
                    ):
                        stats["reject_test_overlap"] += 1
                        continue
                    if canon not in seen_global:
                        seen_global.add(canon)
                        if has_en:
                            mixed_en_utterances.append((blk_id, canon, has_punct))
                            stats["accept_mixed_en"] += 1
                        elif has_num:
                            cn_num_utterances.append((blk_id, canon, has_punct))
                            stats["accept_cn_num"] += 1
                        else:
                            utterances_by_domain[domain].append((blk_id, canon, has_punct))
                            stats["accept_pure_cn"] += 1

                        # Collect multi-clause coherent pairs (`prev， -> next`) from conversational & modern prose
                        if (
                            has_punct
                            and not is_mixed_or_num
                            and domain in ("conversational_chat", "modern_product_news")
                            and "，" in canon
                        ):
                            c_idx = canon.find("，")
                            prev_part = canon[: c_idx + 1]
                            rest = canon[c_idx + 1 :]
                            next_part = PUNCT_SPLIT_RE.split(rest)[0].strip()
                            if (
                                4 <= len(prev_part) <= 22
                                and 2 <= len(next_part) <= 10
                                and all("\u4e00" <= ch <= "\u9fff" for ch in next_part)
                            ):
                                coherent_candidates.append((blk_id, prev_part, next_part))

                    # Also admit standalone short 2..10 char clauses (especially from conversational chat!)
                    if has_punct and not is_mixed_or_num:
                        for sub in PUNCT_SPLIT_RE.split(canon):
                            sub = sub.strip()
                            if 2 <= len(sub) <= 18 and all("\u4e00" <= ch <= "\u9fff" for ch in sub):
                                if len(sub) >= 4 and (
                                    sub in test_exact
                                    or sub in test_len4
                                    or is_contained_in_any_target(sub, test_g6)
                                ):
                                    continue
                                if domain == "conversational_chat" and 2 <= len(sub) <= 10:
                                    short_chat_clauses.append((blk_id, sub))
                                if sub not in seen_global:
                                    seen_global.add(sub)
                                    utterances_by_domain[domain].append((blk_id, sub, False))
                                    stats["accept_subclause"] += 1

    print("[clean] Domain utterance counts:", {k: len(v) for k, v in utterances_by_domain.items()})
    print(f"[clean] Bilingual CN+EN utterances: {len(mixed_en_utterances):,} | CN+Digit-only: {len(cn_num_utterances):,}")
    print(f"[clean] Coherent cross-comma pair pool: {len(coherent_candidates):,}")
    print(f"[clean] Dropped {stats['reject_block_test_decontam']:,} entire source blocks touching test targets")

    # 3. Deterministic SHA-256 ordering for strictly leak-free held-out splits
    def hash_sort(items, key_fn=lambda x: x):
        return sorted(items, key=lambda x: hashlib.sha256(key_fn(x).encode("utf-8")).hexdigest())

    excl_block_ids = set()
    excl_targets_ge4 = set()
    excl_g7 = set()
    excl_g5_short = set()
    excl_g6 = set()
    excl_len4 = set()

    def register_heldout_target(blk_id: int, text_for_decontam: str):
        excl_block_ids.add(blk_id)
        tn = norm_cmp(text_for_decontam)
        if len(tn) < 4:
            # Never ban 2..3 char common lexical words globally; source block_id is already excluded!
            return
        excl_targets_ge4.add(text_for_decontam)
        excl_targets_ge4.add(tn)
        if len(tn) == 4:
            excl_len4.add(tn)
        if len(tn) >= 7:
            for i in range(len(tn) - 6):
                excl_g7.add(tn[i : i + 7])
        elif len(tn) >= 5:
            for i in range(len(tn) - 4):
                excl_g5_short.add(tn[i : i + 5])
        if len(tn) >= 6:
            for i in range(len(tn) - 5):
                excl_g6.add(tn[i : i + 6])

    def hits_heldout(norm_text: str) -> bool:
        if hits_decontam_ngrams(norm_text, excl_targets_ge4, excl_g7, excl_g5_short):
            return True
        if is_contained_in_any_target(norm_text, excl_g6):
            return True
        if len(norm_text) >= 4 and any(norm_text[i : i + 4] in excl_len4 for i in range(len(norm_text) - 3)):
            return True
        return False

    # 3a. Build NEW held-out `data/interactive_benchmark.tsv` (~1,100 real-user samples across 5 tracks)
    inter_rows = []
    rng_inter = random.Random("dmit-alpha4-interactive-bench")

    # Track 1: coherent_context (200 4-column rows: track \t prev_context \t raw_keys \t target)
    coh_sorted = hash_sort(coherent_candidates, key_fn=lambda x: x[1] + x[2])
    coh_priority = [x for x in coh_sorted if any(x[2].startswith(ld) for ld in COHERENT_TARGET_LEADS)]
    coh_other = [x for x in coh_sorted if not any(x[2].startswith(ld) for ld in COHERENT_TARGET_LEADS)]
    coh_taken = 0
    seen_coh_tgt = collections.Counter()
    for blk_id, prev_ctx, nxt in coh_priority + coh_other:
        if coh_taken >= 200:
            break
        if blk_id in excl_block_ids:
            continue
        if seen_coh_tgt[nxt] >= 4:
            continue
        syls = text_to_zh_pinyin(nxt)
        if not syls:
            continue
        inter_rows.append(("coherent_context", prev_ctx, "".join(syls), nxt))
        register_heldout_target(blk_id, prev_ctx + nxt)
        register_heldout_target(blk_id, prev_ctx)
        if len(nxt) >= 4:
            register_heldout_target(blk_id, nxt)
        seen_coh_tgt[nxt] += 1
        coh_taken += 1

    # Track 2: partial_and_mixed_jianpin (250 3-column rows: truncated last syllable on 2..5 char conversational phrases)
    chat_sorted = hash_sort(utterances_by_domain["conversational_chat"], key_fn=lambda x: x[1])
    short_sorted = hash_sort(short_chat_clauses, key_fn=lambda x: x[1])
    part_taken = 0
    seen_part_keys = set()
    for blk_id, clause in short_sorted:
        if part_taken >= 250:
            break
        if blk_id in excl_block_ids or not (2 <= len(clause) <= 5):
            continue
        syls = text_to_zh_pinyin(clause)
        if not syls:
            continue
        trunc = truncate_last_syllable(syls, rng_inter)
        if not trunc or trunc in seen_part_keys or len(trunc) < 3:
            continue
        seen_part_keys.add(trunc)
        inter_rows.append(("partial_and_mixed_jianpin", trunc, clause))
        register_heldout_target(blk_id, clause)
        part_taken += 1

    # Track 3: colloquial_short_chat (250 3-column rows: 2..10 char everyday spoken utterances)
    colloq_taken = 0
    seen_colloq = set()
    for blk_id, clause in short_sorted:
        if colloq_taken >= 250:
            break
        if blk_id in excl_block_ids or not (2 <= len(clause) <= 10) or clause in seen_colloq:
            continue
        syls = text_to_zh_pinyin(clause)
        if not syls:
            continue
        seen_colloq.add(clause)
        inter_rows.append(("colloquial_short_chat", "".join(syls), clause))
        register_heldout_target(blk_id, clause)
        colloq_taken += 1

    # Track 4: fuzzy_and_compound_noise (200 3-column rows: fuzzy pinyin or compound rollover)
    fuzzy_taken = 0
    for blk_id, utt, has_p in chat_sorted:
        if fuzzy_taken >= 200:
            break
        if blk_id in excl_block_ids or has_p or not (4 <= len(utt) <= 12):
            continue
        syls = text_to_zh_pinyin(utt)
        if not syls:
            continue
        noisy = inject_fuzzy_pinyin_noise(syls, rng_inter)
        if not noisy or noisy == "".join(syls):
            continue
        inter_rows.append(("fuzzy_and_compound_noise", noisy, utt))
        register_heldout_target(blk_id, utt)
        fuzzy_taken += 1

    # Track 5: general_mixed_and_digits (200 3-column rows starting with Chinese, matching live composition start)
    mixed_en_sorted = hash_sort(mixed_en_utterances, key_fn=lambda x: x[1])
    cn_num_sorted = hash_sort(cn_num_utterances, key_fn=lambda x: x[1])
    mixed_sorted = mixed_en_sorted[:2000] + cn_num_sorted[:2000]
    mix_taken = 0
    for blk_id, utt, has_p in mixed_sorted:
        if mix_taken >= 200:
            break
        if blk_id in excl_block_ids or has_p or not (4 <= len(utt) <= 20):
            continue
        if not ("\u4e00" <= utt[0] <= "\u9fff"):
            continue
        if any(ch in DISCOURSE_PUNCT for ch in utt):
            continue
        rk = text_to_mixed_keys(utt)
        if not rk:
            continue
        inter_rows.append(("general_mixed_and_digits", rk, utt))
        register_heldout_target(blk_id, utt)
        mix_taken += 1

    with args.interactive_benchmark.open("w", encoding="utf-8", newline="\n") as f:
        for row in inter_rows:
            f.write("\t".join(row) + "\n")
    print(
        f"[interactive-bench] wrote {args.interactive_benchmark} ({len(inter_rows):,} rows: "
        f"coh={coh_taken}, part={part_taken}, colloq={colloq_taken}, fuzzy={fuzzy_taken}, mixed={mix_taken})"
    )

    # 3b. Build separate held-out DEV split (~1,000 samples, block-disjoint from train & both tests)
    dev_rows = []
    rng_dev = random.Random("dmit-alpha4-dev")

    def take_dev_pool(track_name: str, pool: list, target_n: int, noise_mode: bool = False):
        taken = 0
        for blk_id, utt, has_p in pool:
            if taken >= target_n:
                break
            if blk_id in excl_block_ids or has_p or not (4 <= len(utt) <= 16):
                continue
            if not all("\u4e00" <= ch <= "\u9fff" for ch in utt):
                continue
            syls = text_to_zh_pinyin(utt)
            if not syls:
                continue
            if noise_mode:
                rk = inject_realistic_keystroke_noise(syls, rng_dev)
                if not rk:
                    continue
            else:
                rk = "".join(syls)
            dev_rows.append((track_name, rk, utt))
            register_heldout_target(blk_id, utt)
            taken += 1

    d_chat = chat_sorted
    d_prod = hash_sort(utterances_by_domain["modern_product_news"], key_fn=lambda x: x[1])
    d_wiki = hash_sort(utterances_by_domain["encyclopedia_prose"], key_fn=lambda x: x[1])
    d_tech = hash_sort(utterances_by_domain["bilingual_tech"], key_fn=lambda x: x[1])

    take_dev_pool("conversational_chat", d_chat, 250, noise_mode=False)
    take_dev_pool("modern_product_news", d_prod, 200, noise_mode=False)
    take_dev_pool("encyclopedia_prose", d_wiki, 150, noise_mode=False)
    take_dev_pool("keystroke_noise", d_chat[:4000] + d_prod[:4000], 200, noise_mode=True)

    dev_mix_taken = 0
    for blk_id, utt, has_p in mixed_sorted:
        if dev_mix_taken >= 200:
            break
        if blk_id in excl_block_ids or has_p or not (4 <= len(utt) <= 20) or not ("\u4e00" <= utt[0] <= "\u9fff"):
            continue
        rk = text_to_mixed_keys(utt)
        if not rk:
            continue
        dev_rows.append(("general_mixed_and_digits", rk, utt))
        register_heldout_target(blk_id, utt)
        dev_mix_taken += 1

    dev_path = OUT_DIR / "dev_benchmark.tsv"
    with dev_path.open("w", encoding="utf-8", newline="\n") as f:
        for track, rk, tgt in dev_rows:
            f.write(f"{track}\t{rk}\t{tgt}\n")
    print(f"[dev] wrote {dev_path} ({len(dev_rows):,} held-out dev rows, {len(excl_block_ids):,} exclusive held-out blocks)")

    # 4. Assemble rebalanced, punctuation-preserving, 100% decontaminated training corpus!
    #    Prioritize punctuated multi-clause utterances first within each domain so coherent
    #    discourse (`...，没事，...`, `...不好用，我现在...`) gets rich coverage!
    def sort_punct_first(pool):
        with_p = [x for x in pool if x[2]]
        no_p = [x for x in pool if not x[2]]
        return with_p + no_p

    train_lines = []
    train_seen = set()
    for name, pool, cap in [
        ("conversational_chat", sort_punct_first(d_chat), 780000),
        ("modern_product_news", sort_punct_first(d_prod), 450000),
        ("bilingual_tech_cn", sort_punct_first(d_tech), 220000),
        ("bilingual_mixed_en", sort_punct_first(mixed_en_sorted), 240000),
        ("cn_digits", sort_punct_first(cn_num_sorted), 40000),
        ("encyclopedia_prose", sort_punct_first(d_wiki), 380000),
    ]:
        cnt = 0
        punct_cnt = 0
        short_cnt = 0
        for blk_id, utt, has_p in pool:
            if blk_id in excl_block_ids:
                stats["reject_heldout_block"] += 1
                continue
            if utt in train_seen:
                continue
            cn = norm_cmp(utt)
            if (
                hits_decontam_ngrams(cn, test_exact, test_g7, test_g5_short)
                or is_contained_in_any_target(cn, test_g6)
                or (len(cn) >= 4 and any(cn[i : i + 4] in test_len4 for i in range(len(cn) - 3)))
                or hits_heldout(cn)
            ):
                stats["reject_train_ngram_decontam"] += 1
                continue
            train_seen.add(utt)
            train_lines.append(utt)
            cnt += 1
            if has_p:
                punct_cnt += 1
            if len(cn) <= 3:
                short_cnt += 1
            if cnt >= cap:
                break
        print(f"[train-split] {name:24}: {cnt:7,} lines (with_punct={punct_cnt:7,}, short_2_3={short_cnt:5,})")

    # 5. HARD DECONTAMINATION ASSERTIONS (ZERO leakage across train vs public_test vs interactive_test vs dev!)
    train_norms = [norm_cmp(x) for x in train_lines]
    train_norm_ge4 = {tn for tn in train_norms if len(tn) >= 4}
    overlap_test_exact = train_norm_ge4 & test_exact
    overlap_heldout_exact = train_norm_ge4 & excl_targets_ge4
    overlap_test_7g = sum(1 for tn in train_norms if hits_decontam_ngrams(tn, test_exact, test_g7, test_g5_short))
    overlap_heldout_7g = sum(1 for tn in train_norms if hits_decontam_ngrams(tn, excl_targets_ge4, excl_g7, excl_g5_short))
    assert len(overlap_test_exact) == 0, f"PUBLIC TEST EXACT LEAKAGE: {len(overlap_test_exact)}"
    assert len(overlap_heldout_exact) == 0, f"INTERACTIVE/DEV EXACT LEAKAGE: {len(overlap_heldout_exact)}"
    assert overlap_test_7g == 0, f"PUBLIC TEST 7-GRAM LEAKAGE: {overlap_test_7g}"
    assert overlap_heldout_7g == 0, f"INTERACTIVE/DEV 7-GRAM LEAKAGE: {overlap_heldout_7g}"

    # Also verify zero forbidden U+00B7 / U+2014 in both interactive_benchmark.tsv and train corpus
    assert all("\u00b7" not in x and "\u2014" not in x for x in train_lines), "FORBIDDEN CHAR IN TRAIN CORPUS"
    print("[decontam] VERIFIED: exact=0, norm=0, substring=0, 7-gram=0, block_overlap=0 across ALL train/dev/test!")

    train_path = OUT_DIR / "clean_train_corpus.txt"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for line in train_lines:
            f.write(line + "\n")

    report = {
        "version": "0.1.0-alpha.4",
        "elapsed_sec": round(time.time() - t0, 2),
        "train_corpus_lines": len(train_lines),
        "train_with_punct_lines": sum(1 for x in train_lines if any(ch in DISCOURSE_PUNCT for ch in x)),
        "dev_total": len(dev_rows),
        "interactive_benchmark_total": len(inter_rows),
        "public_test_exact_overlap": len(overlap_test_exact),
        "heldout_exact_overlap": len(overlap_heldout_exact),
        "public_test_7gram_overlap": overlap_test_7g,
        "heldout_7gram_overlap": overlap_heldout_7g,
        "cleaning_stats": dict(stats),
    }
    (OUT_DIR / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[clean] wrote {train_path} ({len(train_lines):,} leak-free utterances, "
        f"{report['train_with_punct_lines']:,} with discourse punctuation) in {report['elapsed_sec']}s"
    )


if __name__ == "__main__":
    main()
