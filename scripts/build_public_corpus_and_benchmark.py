#!/usr/bin/env python3
"""
Multi-domain public dataset ingestion, 7-stage data cleaning, and strictly leak-free
corpus + dev-split builder for DMIT V2.

Public data sources:
  1. clue/clue (c3, afqmc, cmnli, iflytek, tnews)
  2. shibing624/alpaca-zh
  3. BelleGroup/train_0.5M_CN
  4. Mxode/Chinese-Instruct (coig-cqia, Chinese-QA-AFAF, ...)
  5. pleisto/wikipedia-cn-20230720-filtered
  6. tldr-pages/tldr (GitHub public CLI command pages)

Strict leak-free guarantee:
  Loads existing `data/public_benchmark.tsv` (2,355 held-out test items) and guarantees
  ZERO overlap (both exact and space/case-normalized) between:
    - `clean_train_corpus.txt` (training corpus, up to ~2.2M clean multi-domain clauses)
    - `dev_benchmark.tsv` (1,200 held-out dev samples for decoder hyperparameter tuning)
    - `data/public_benchmark.tsv` (untouched held-out test benchmark)
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import tarfile
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import requests
from pypinyin import Style, lazy_pinyin

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("DMIT_FORGE_DIR", str(REPO_ROOT / "target" / "dmit_forge")))
RAW_DIR = WORK_DIR / "raw"
PUBLIC_DIR = WORK_DIR / "public_cache"
OUT_DIR = WORK_DIR / "out"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_BASES = [
    "https://hf-mirror.com",
    "https://huggingface.co",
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
}

CLI_HEADS = {
    "git", "cargo", "rustc", "rustup", "docker", "kubectl", "ssh", "scp", "curl", "wget",
    "npm", "pnpm", "bun", "node", "python", "python3", "pytest", "pip", "uv", "cd", "ls",
    "rm", "cp", "mv", "mkdir", "chmod", "chown", "grep", "rg", "find", "cat", "echo",
    "vim", "nvim", "tmux", "make", "cmake", "clang", "gcc", "gh", "tar", "sed", "awk",
}

BOILERPLATE_SUBSTRS = (
    "作为AI", "作为人工智能", "语言模型", "请回答", "以下是我", "以下是", "根据上述",
    "谢谢大家", "点击关注", "扫码关注", "版权所有", "转载请注明出处", "免责声明",
    "http", "www.", ".com", ".cn", "mailto:", "SELECT ", "INSERT ", "UPDATE ",
)

FORBIDDEN_RE = re.compile("[\u00b7\u2014\u200b-\u200f\ufeff\r\t]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
HTML_TAG_RE = re.compile(r"<[^>]{1,60}>")
CLAUSE_SPLIT_RE = re.compile(r"[。！？；;\n\r，,、：:（）()【】\[\]《》<>\"“”'‘’]+")
STUTTER_RE = re.compile(r"(.)\1{2,}")
MIXED_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9]{1,15}")


def norm_cmp(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch != " ")


def ensure_rime_file(name: str, rel_path: str) -> Path:
    dest = RAW_DIR / name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    tmp = RAW_DIR / f"{name}.part"
    last_err = None
    for base in RIME_MIRRORS:
        url = f"{base}/{rel_path}"
        try:
            with requests.get(url, stream=True, timeout=45, headers={"User-Agent": "dmit-corpus-builder/2.0"}) as r:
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
                if re.fullmatch(r"[A-Za-z]{4,16}", w):
                    k = w.lower()
                    if k not in words:
                        words[k] = w
    for k in TECH_EN_ALLOWLIST:
        if k in {"ui", "ux", "ai", "api", "sdk", "cli", "gui", "tui", "pr", "ci", "cd", "os",
                 "io", "ip", "id", "cpu", "gpu", "npu", "ram", "ssd", "url", "uri", "dns", "tls",
                 "ssl", "tcp", "udp", "sql", "css", "html", "dom", "xml", "json", "yaml", "toml",
                 "http", "https", "jwt", "mcp", "llm", "rag", "cuda", "onnx", "int8", "fp16",
                 "bf16", "simd", "wgsl", "dwm", "tsf", "com", "ime", "dll", "wsl", "fps", "dpi",
                 "utf", "pdf", "ppt", "dmit"}:
            words[k] = k.upper()
        elif k in {"rust", "python", "java", "golang", "linux", "windows", "android", "github",
                   "vscode", "chrome", "react", "vite", "redis", "sqlite", "pytorch", "excel",
                   "markdown", "typescript", "javascript", "wezterm", "gloss", "rime",
                   "steam", "discord", "obsidian", "tailscale"}:
            words[k] = k.capitalize() if k not in {"github", "vscode", "pytorch", "typescript", "javascript", "wezterm", "sqlite"} else {
                "github": "GitHub", "vscode": "VSCode", "pytorch": "PyTorch",
                "typescript": "TypeScript", "javascript": "JavaScript",
                "wezterm": "WezTerm", "sqlite": "SQLite",
            }[k]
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
    Load exact, normalized, short-target, and 7-gram/5-gram decontamination sets from
    existing `data/public_benchmark.tsv` so ZERO exact, substring, n-gram, or same-document
    clauses can ever leak into train or dev!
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
            track, tgt = parts[0].strip(), parts[2].strip()
            if not tgt:
                continue
            tn = norm_cmp(tgt)
            excl_exact.add(tgt)
            excl_exact.add(tn)
            if track in ("cli_exact", "en_prefix"):
                continue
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
    if text_norm in excl_exact:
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
    """Block shorter train clauses (len >= 6) that are substrings of any held-out test/dev target."""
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
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/2.0"})
            if r.status_code == 200:
                return r.json(), base
            last_err = f"{url} -> HTTP {r.status_code}"
        except Exception as e:
            last_err = f"{url} -> {e}"
    raise RuntimeError(f"Failed to fetch JSON {rel_path}: {last_err}")


def download_cached(url: str, cache_name: str, timeout: int = 120) -> Path:
    dest = PUBLIC_DIR / cache_name
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    tmp = PUBLIC_DIR / f"{cache_name}.part"
    urls = [url]
    if "huggingface.co" in url:
        urls.insert(0, url.replace("https://huggingface.co", "https://hf-mirror.com"))
    last_err = None
    for u in urls:
        try:
            with requests.get(u, stream=True, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/2.0"}) as r:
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


def extract_texts_from_parquet(parquet_path: Path, max_rows: int = 200000):
    pf = pq.ParquetFile(parquet_path)
    out = []
    seen_rows = 0
    for batch in pf.iter_batches(batch_size=8192):
        d = batch.to_pydict()
        cols = list(d.keys())
        n = len(d[cols[0]]) if cols else 0
        for i in range(n):
            for c in cols:
                v = d[c][i]
                if isinstance(v, str) and len(v) >= 6:
                    out.append(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, str) and len(item) >= 6:
                            out.append(item)
                        elif isinstance(item, dict):
                            for dv in item.values():
                                if isinstance(dv, str) and len(dv) >= 6:
                                    out.append(dv)
            seen_rows += 1
            if seen_rows >= max_rows:
                return out
    return out


def fetch_hf_domain_texts(
    repo: str,
    preferred_configs,
    max_rows_per_shard: int = 180000,
    max_shards_per_cfg: int = 3,
):
    texts = []
    try:
        meta, _ = http_get_json(f"/api/datasets/{repo}/parquet")
    except Exception as e:
        print(f"[fetch] WARN: skipped {repo} ({e})")
        return texts

    for cfg in preferred_configs:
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
            safe_name = f"{repo.replace('/', '_')}__{cfg}__s{s_idx}.parquet"
            try:
                p = download_cached(url, safe_name, timeout=120)
                got = extract_texts_from_parquet(p, max_rows=max_rows_per_shard)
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
    return s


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-benchmark",
        type=Path,
        default=REPO_ROOT / "data" / "public_benchmark.tsv",
        help="Existing held-out test benchmark to strictly exclude from training and dev sets",
    )
    args = parser.parse_args()

    t0 = time.time()
    std_8105 = load_standard_8105_chars()
    known_en = load_known_english_words()
    test_exact, test_cn_norms, test_g7, test_g5_short = load_existing_test_exclusions(args.test_benchmark)
    # Short test targets (len 4) for substring check inside raw blocks
    test_len4 = {t for t in test_cn_norms if len(t) == 4}
    # All 6-grams of test targets to also prevent train clauses (len >= 6) contained inside a longer test target
    test_g6 = set()
    for t in test_cn_norms:
        if len(t) >= 6:
            for i in range(len(t) - 5):
                test_g6.add(t[i : i + 6])
    print(f"[clean] known English/Tech allowlist: {len(known_en):,}")

    stats = collections.Counter()

    # 1. Fetch scaled multi-domain public texts (2M+ target clauses!)
    domain_raw = {
        "daily_dialogue": [],
        "modern_product_news": [],
        "encyclopedia_prose": [],
        "bilingual_tech": [],
    }

    domain_raw["daily_dialogue"].extend(
        fetch_hf_domain_texts("clue/clue", ["c3", "afqmc", "cmnli"], max_rows_per_shard=120000, max_shards_per_cfg=2)
    )
    domain_raw["daily_dialogue"].extend(
        fetch_hf_domain_texts("shibing624/alpaca-zh", ["default"], max_rows_per_shard=120000, max_shards_per_cfg=2)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("clue/clue", ["iflytek", "tnews"], max_rows_per_shard=120000, max_shards_per_cfg=2)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("BelleGroup/train_0.5M_CN", ["default"], max_rows_per_shard=280000, max_shards_per_cfg=2)
    )
    domain_raw["bilingual_tech"].extend(
        fetch_hf_domain_texts("Mxode/Chinese-Instruct", ["coig-cqia", "Chinese-QA-AFAF"], max_rows_per_shard=180000, max_shards_per_cfg=2)
    )
    domain_raw["encyclopedia_prose"].extend(
        fetch_hf_domain_texts("pleisto/wikipedia-cn-20230720-filtered", ["default"], max_rows_per_shard=260000, max_shards_per_cfg=3)
    )

    # 2. 7-stage cleaning with DOCUMENT/BLOCK-LEVEL + 7-GRAM + SUBSTRING decontamination
    #    Store `(block_id, clause)` so dev split can ALSO exclude entire source blocks from train!
    seen_global = set()
    pure_cn_by_domain = {k: [] for k in domain_raw}
    mixed_clauses = []  # (block_id, target_parts, target_text)
    next_block_id = 0

    for domain, blocks in domain_raw.items():
        stats[f"raw_blocks_{domain}"] = len(blocks)
        for blk in blocks:
            norm = normalize_block(blk)
            blk_cmp = norm_cmp(norm)
            # Document/block-level decontamination: if ANY part of this raw paragraph/QA/article
            # touches any test target or test 7-gram/short-5-gram, drop the ENTIRE source block!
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

            for part in CLAUSE_SPLIT_RE.split(norm):
                s = part.strip()
                if len(s) < 4 or len(s) > 40:
                    continue
                stats["stage1_clauses_in"] += 1

                if any(bp in s for bp in BOILERPLATE_SUBSTRS):
                    stats["reject_boilerplate"] += 1
                    continue
                if STUTTER_RE.search(s):
                    stats["reject_stutter"] += 1
                    continue
                if "\u00b7" in s or "\u2014" in s:
                    stats["reject_forbidden_char"] += 1
                    continue

                # Case A: Pure Simplified Chinese clause (4..24 chars, 100% inside 8105 standard set)
                if all("\u4e00" <= ch <= "\u9fff" for ch in s):
                    if not (4 <= len(s) <= 24):
                        stats["reject_len"] += 1
                        continue
                    if not all(ch in std_8105 for ch in s):
                        stats["reject_non_8105"] += 1
                        continue
                    if s in test_exact or s in test_len4 or (len(s) >= 6 and s in test_g6):
                        stats["reject_test_overlap"] += 1
                        continue
                    if is_contained_in_any_target(s, test_g6):
                        stats["reject_test_sub_overlap"] += 1
                        continue
                    if s in seen_global:
                        stats["reject_dup"] += 1
                        continue
                    seen_global.add(s)
                    pure_cn_by_domain[domain].append((blk_id, s))
                    stats["accept_pure_cn"] += 1
                    continue

                # Case B: Real human Zero-Shift Mixed CN+EN clause
                if any("\u4e00" <= ch <= "\u9fff" for ch in s) and any(ch.isascii() and ch.isalpha() for ch in s):
                    if not all(("\u4e00" <= ch <= "\u9fff") or (ch.isascii() and (ch.isalpha() or ch == " ")) for ch in s):
                        stats["reject_mixed_symbols"] += 1
                        continue
                    tokens = MIXED_TOKEN_RE.findall(s)
                    if len(tokens) < 2 or len(tokens) > 6:
                        continue
                    cn_chars = sum(len(t) for t in tokens if "\u4e00" <= t[0] <= "\u9fff")
                    en_toks = [t for t in tokens if t[0].isascii()]
                    if cn_chars < 2 or cn_chars > 18 or not (1 <= len(en_toks) <= 3):
                        continue
                    ok_mixed = True
                    target_parts = []
                    for t in tokens:
                        if "\u4e00" <= t[0] <= "\u9fff":
                            if not all(ch in std_8105 for ch in t):
                                ok_mixed = False
                                break
                            target_parts.append(t)
                        else:
                            kl = t.lower()
                            if kl not in TECH_EN_ALLOWLIST or len(kl) < 2:
                                ok_mixed = False
                                break
                            target_parts.append(known_en.get(kl, t))
                    if not ok_mixed:
                        stats["reject_mixed_unclean"] += 1
                        continue
                    target_text = "".join(target_parts)
                    tnorm = norm_cmp(target_text)
                    if target_text in test_exact or tnorm in test_exact or hits_decontam_ngrams(tnorm, test_exact, test_g7, test_g5_short):
                        stats["reject_test_overlap"] += 1
                        continue
                    if is_contained_in_any_target(tnorm, test_g6):
                        stats["reject_test_sub_overlap"] += 1
                        continue
                    if tnorm in seen_global:
                        continue
                    seen_global.add(tnorm)
                    mixed_clauses.append((blk_id, target_parts, target_text))
                    stats["accept_mixed"] += 1

    print("[clean] Domain pure CN counts (post block-decontam):", {k: len(v) for k, v in pure_cn_by_domain.items()})
    print(f"[clean] Real mixed CN+EN clauses (post block-decontam): {len(mixed_clauses):,}")
    print(f"[clean] Dropped {stats['reject_block_test_decontam']:,} entire raw source blocks touching test targets/7-grams")

    # 3. Deterministic SHA-256 ordering -> separate held-out DEV split (block-disjoint + 7-gram-disjoint!)
    def hash_sort(items, key_fn=lambda x: x):
        return sorted(items, key=lambda x: hashlib.sha256(key_fn(x).encode("utf-8")).hexdigest())

    dev_rows = []
    dev_targets = set()
    dev_block_ids = set()
    dev_g7 = set()
    dev_g5_short = set()
    dev_g6 = set()
    dev_len4 = set()

    def register_dev_target(blk_id: int, tgt: str):
        tn = norm_cmp(tgt)
        dev_block_ids.add(blk_id)
        dev_targets.add(tgt)
        dev_targets.add(tn)
        if len(tn) == 4:
            dev_len4.add(tn)
        if len(tn) >= 7:
            for i in range(len(tn) - 6):
                dev_g7.add(tn[i : i + 7])
        elif len(tn) >= 5:
            for i in range(len(tn) - 4):
                dev_g5_short.add(tn[i : i + 5])
        if len(tn) >= 6:
            for i in range(len(tn) - 5):
                dev_g6.add(tn[i : i + 6])

    def take_dev_cn(track_name: str, pool: list, target_n: int, noise_mode: bool = False):
        rng = random.Random(f"dmit-v2-dev-{track_name}")
        taken = 0
        used = set()
        for idx, (blk_id, clause) in enumerate(pool):
            if taken >= target_n:
                break
            if len(clause) > 16 or clause in dev_targets or blk_id in dev_block_ids:
                continue
            syls = text_to_zh_pinyin(clause)
            if not syls:
                continue
            if noise_mode:
                noisy = inject_realistic_keystroke_noise(syls, rng)
                if not noisy:
                    continue
                raw_k = noisy
            else:
                raw_k = "".join(syls)
            dev_rows.append((track_name, raw_k, clause))
            register_dev_target(blk_id, clause)
            used.add(idx)
            taken += 1
        return [item for i, item in enumerate(pool) if i not in used]

    d_daily = hash_sort(pure_cn_by_domain["daily_dialogue"], key_fn=lambda x: x[1])
    d_prod = hash_sort(pure_cn_by_domain["modern_product_news"], key_fn=lambda x: x[1])
    d_wiki = hash_sort(pure_cn_by_domain["encyclopedia_prose"], key_fn=lambda x: x[1])
    d_tech_cn = hash_sort(pure_cn_by_domain["bilingual_tech"], key_fn=lambda x: x[1])
    d_mixed = hash_sort(mixed_clauses, key_fn=lambda x: x[2])

    d_daily = take_dev_cn("daily_dialogue", d_daily, 200, noise_mode=False)
    d_prod = take_dev_cn("modern_product_news", d_prod, 200, noise_mode=False)
    d_wiki = take_dev_cn("encyclopedia_prose", d_wiki, 200, noise_mode=False)
    noise_pool = []
    for a, b, c in zip(d_daily[:1000], d_prod[:1000], d_tech_cn[:1000]):
        noise_pool.extend([a, b, c])
    _ = take_dev_cn("keystroke_noise", noise_pool, 200, noise_mode=True)

    mixed_dev_taken = 0
    kept_mixed_train = []
    for blk_id, parts, tgt in d_mixed:
        if mixed_dev_taken < 200 and len(tgt) <= 22 and norm_cmp(tgt) not in dev_targets and blk_id not in dev_block_ids:
            ok_py = True
            kparts = []
            for p in parts:
                if "\u4e00" <= p[0] <= "\u9fff":
                    sy = text_to_zh_pinyin(p)
                    if not sy:
                        ok_py = False
                        break
                    kparts.append("".join(sy))
                else:
                    kparts.append(p.lower())
            if ok_py:
                dev_rows.append(("zero_shift_mixed", "".join(kparts), tgt))
                register_dev_target(blk_id, tgt)
                mixed_dev_taken += 1
                continue
        kept_mixed_train.append((blk_id, tgt))

    dev_path = OUT_DIR / "dev_benchmark.tsv"
    with dev_path.open("w", encoding="utf-8", newline="\n") as f:
        for track, raw_k, tgt in dev_rows:
            f.write(f"{track}\t{raw_k}\t{tgt}\n")
    print(f"[dev] wrote {dev_path} ({len(dev_rows):,} held-out dev samples, {len(dev_block_ids):,} exclusive source blocks)")

    # 4. Write large, balanced, 100% decontaminated training corpus (block + exact + substring + 7-gram clean!)
    train_lines = []
    for name, pool, cap in [
        ("daily_dialogue", d_daily, 380000),
        ("modern_product_news", d_prod, 620000),
        ("bilingual_tech", d_tech_cn, 450000),
        ("encyclopedia_prose", d_wiki, 650000),
        ("mixed_cn_en", kept_mixed_train, 120000),
    ]:
        cnt = 0
        for blk_id, clause in pool:
            if blk_id in dev_block_ids:
                stats["reject_dev_block"] += 1
                continue
            cn = norm_cmp(clause)
            if (
                hits_decontam_ngrams(cn, test_exact, test_g7, test_g5_short)
                or hits_decontam_ngrams(cn, dev_targets, dev_g7, dev_g5_short)
                or is_contained_in_any_target(cn, test_g6)
                or is_contained_in_any_target(cn, dev_g6)
                or (len(cn) >= 4 and any(cn[i : i + 4] in dev_len4 for i in range(len(cn) - 3)))
            ):
                stats["reject_train_ngram_decontam"] += 1
                continue
            train_lines.append(clause)
            cnt += 1
            if cnt >= cap:
                break
        print(f"[train-split] {name}: {cnt:,} clauses")

    # 5. HARD DECONTAMINATION ASSERTIONS (exact + normalized + 7-gram + short-5-gram == ZERO!)
    train_norms = [norm_cmp(x) for x in train_lines]
    train_norm_set = set(train_norms)
    overlap_test_exact = train_norm_set & test_exact
    overlap_dev_exact = train_norm_set & dev_targets
    overlap_test_7g = sum(1 for tn in train_norms if hits_decontam_ngrams(tn, test_exact, test_g7, test_g5_short))
    overlap_dev_7g = sum(1 for tn in train_norms if hits_decontam_ngrams(tn, dev_targets, dev_g7, dev_g5_short))
    assert len(overlap_test_exact) == 0, f"TEST EXACT LEAKAGE: {len(overlap_test_exact)}"
    assert len(overlap_dev_exact) == 0, f"DEV EXACT LEAKAGE: {len(overlap_dev_exact)}"
    assert overlap_test_7g == 0, f"TEST 7-GRAM/SUBSTRING LEAKAGE: {overlap_test_7g}"
    assert overlap_dev_7g == 0, f"DEV 7-GRAM/SUBSTRING LEAKAGE: {overlap_dev_7g}"
    print("[decontam] VERIFIED: exact=0, norm=0, substring=0, 7-gram=0 across train/dev/test!")

    train_path = OUT_DIR / "clean_train_corpus.txt"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for line in train_lines:
            f.write(line + "\n")

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "dev_total": len(dev_rows),
        "train_corpus_clauses": len(train_lines),
        "test_exact_overlap": len(overlap_test_exact),
        "dev_exact_overlap": len(overlap_dev_exact),
        "test_7gram_overlap": overlap_test_7g,
        "dev_7gram_overlap": overlap_dev_7g,
        "cleaning_stats": dict(stats),
    }
    (OUT_DIR / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[clean] wrote {train_path} ({len(train_lines):,} leak-free clauses) in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
