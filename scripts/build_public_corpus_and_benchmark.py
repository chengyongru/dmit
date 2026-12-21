#!/usr/bin/env python3
"""
Multi-domain public dataset ingestion, 7-stage data cleaning, and leak-free
6-track IME recall benchmark builder for DMIT.

Public data sources:
  1. clue/clue (c3, afqmc, cmnli, iflytek, tnews)
  2. shibing624/alpaca-zh
  3. BelleGroup/train_0.5M_CN
  4. Mxode/Chinese-Instruct (coig-cqia, Chinese-QA-AFAF)
  5. pleisto/wikipedia-cn-20230720-filtered
  6. tldr-pages/tldr (GitHub public CLI command pages)

Outputs:
  - /home/hr/dmit_forge/out/public_benchmark.tsv (2,400 held-out samples across 6 tracks)
  - /home/hr/dmit_forge/out/clean_train_corpus.txt (strictly disjoint cleaned multi-domain clauses)
  - /home/hr/dmit_forge/out/cleaning_report.json (stage-by-stage cleaning telemetry)
"""

import collections
import hashlib
import io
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

WORK_DIR = Path(os.environ.get("DMIT_FORGE_DIR", "/home/hr/dmit_forge"))
RAW_DIR = WORK_DIR / "raw"
PUBLIC_DIR = WORK_DIR / "public_cache"
OUT_DIR = WORK_DIR / "out"
PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_BASES = [
    "https://hf-mirror.com",
    "https://huggingface.co",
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


def load_standard_8105_chars() -> set:
    path = RAW_DIR / "8105.dict.yaml"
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
    """Return lowercase_key -> canonical_surface from en.dict.yaml + TECH_EN_ALLOWLIST."""
    words = {}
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
                   "word", "markdown", "typescript", "javascript", "wezterm", "gloss", "rime",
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


def http_get_json(rel_path: str, timeout: int = 15):
    last_err = None
    for base in HF_BASES:
        url = f"{base}{rel_path}"
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/1.0"})
            if r.status_code == 200:
                return r.json(), base
            last_err = f"{url} -> HTTP {r.status_code}"
        except Exception as e:
            last_err = f"{url} -> {e}"
    raise RuntimeError(f"Failed to fetch JSON {rel_path}: {last_err}")


def download_cached(url: str, cache_name: str, timeout: int = 60) -> Path:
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
            with requests.get(u, stream=True, timeout=timeout, headers={"User-Agent": "dmit-corpus-builder/1.0"}) as r:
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


def extract_texts_from_parquet(parquet_path: Path, max_rows: int = 80000):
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


def fetch_hf_domain_texts(repo: str, preferred_configs, max_rows_per_shard: int = 60000):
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
        chosen_url = None
        for sp in ("train", "validation", "test"):
            if sp in splits and splits[sp]:
                chosen_url = splits[sp][0]
                break
        if not chosen_url:
            continue
        safe_name = f"{repo.replace('/', '_')}__{cfg}.parquet"
        try:
            p = download_cached(chosen_url, safe_name, timeout=75)
            got = extract_texts_from_parquet(p, max_rows=max_rows_per_shard)
            print(f"[fetch] {repo}/{cfg}: {len(got):,} raw text blocks")
            texts.extend(got)
        except Exception as e:
            print(f"[fetch] WARN: failed shard {repo}/{cfg} ({e})")
    return texts


def fetch_tldr_cli_commands():
    """Fetch real public CLI commands from tldr-pages/tldr GitHub tarball."""
    dest = PUBLIC_DIR / "tldr-main.tar.gz"
    if not dest.exists() or dest.stat().st_size < 10000:
        for url in [
            "https://codeload.github.com/tldr-pages/tldr/tar.gz/refs/heads/main",
            "https://ghfast.top/https://github.com/tldr-pages/tldr/archive/refs/heads/main.tar.gz",
        ]:
            try:
                p = download_cached(url, "tldr-main.tar.gz", timeout=45)
                if p.exists() and p.stat().st_size > 10000:
                    break
            except Exception as e:
                print(f"[fetch] tldr mirror failed ({e})")

    cmds = []
    if not dest.exists():
        print("[fetch] WARN: tldr archive unavailable, using curated CLI fallback")
        return cmds

    placeholders = {
        "path/to/file": "README.md",
        "path/to/directory": "src",
        "path/to/source": "src",
        "path/to/destination": "dist",
        "branch_name": "main",
        "branch": "main",
        "remote_name": "origin",
        "remote": "origin",
        "commit": "HEAD",
        "commit_hash": "HEAD",
        "tag_name": "v0.1.0",
        "filename": "main.rs",
        "file": "Cargo.toml",
        "pattern": "TODO",
        "search_pattern": "error",
        "package_name": "requests",
        "package": "serde",
        "image": "alpine",
        "container": "app",
        "command": "bash",
        "username": "admin",
        "user": "admin",
        "hostname": "192.168.1.10",
        "host": "127.0.0.1",
        "port": "8080",
        "url": "https://example.com",
    }

    with tarfile.open(dest, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if not ("/pages/common/" in member.name or "/pages/linux/" in member.name):
                continue
            if not member.name.endswith(".md"):
                continue
            f = tf.extractfile(member)
            if not f:
                continue
            body = f.read().decode("utf-8", errors="ignore")
            for line in body.splitlines():
                s = line.strip()
                if not (s.startswith("`") and s.endswith("`") and len(s) >= 6):
                    continue
                cmd = s[1:-1].strip()
                # Replace simple {{placeholder}} tokens cleanly
                def repl(m):
                    inner = m.group(1).strip().split("|")[0].strip()
                    return placeholders.get(inner, "")
                if "{{" in cmd:
                    cmd = re.sub(r"\{\{([^}]+)\}\}", repl, cmd)
                    cmd = re.sub(r"\s+", " ", cmd).strip()
                if "{{" in cmd or "}}" in cmd or "`" in cmd:
                    continue
                if not cmd.isascii() or len(cmd) < 5 or len(cmd) > 40:
                    continue
                head = cmd.split()[0]
                if head not in CLI_HEADS:
                    continue
                if any(ch in cmd for ch in ("\u00b7", "\u2014", "\t", "\n", "\r", "|", ">", "<", ";", "$")):
                    continue
                cmds.append(cmd)
    print(f"[fetch] tldr-pages/tldr: {len(cmds):,} raw CLI commands")
    return cmds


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
    """Inject 1 realistic biomechanical fast-typing slip (rollover, double-tap, or vowel-drop)."""
    # Candidate rollover rules (canonical -> noisy)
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
    # Check multi-syllable vowel-drop opportunities first (`bu+shi` -> `b+shi`, `dou+bu+shi` -> `dou+b+shi`)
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
    t0 = time.time()
    std_8105 = load_standard_8105_chars()
    known_en = load_known_english_words()
    print(f"[clean] known English/Tech allowlist: {len(known_en):,}")

    stats = collections.Counter()

    # 1. Fetch multi-domain public texts
    domain_raw = {
        "daily_dialogue": [],
        "modern_product_news": [],
        "encyclopedia_prose": [],
        "bilingual_tech": [],
    }

    domain_raw["daily_dialogue"].extend(
        fetch_hf_domain_texts("clue/clue", ["c3", "afqmc", "cmnli"], max_rows_per_shard=35000)
    )
    domain_raw["daily_dialogue"].extend(
        fetch_hf_domain_texts("shibing624/alpaca-zh", ["default"], max_rows_per_shard=45000)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("clue/clue", ["iflytek", "tnews"], max_rows_per_shard=40000)
    )
    domain_raw["modern_product_news"].extend(
        fetch_hf_domain_texts("BelleGroup/train_0.5M_CN", ["default"], max_rows_per_shard=65000)
    )
    domain_raw["bilingual_tech"].extend(
        fetch_hf_domain_texts("Mxode/Chinese-Instruct", ["coig-cqia", "Chinese-QA-AFAF"], max_rows_per_shard=55000)
    )
    domain_raw["encyclopedia_prose"].extend(
        fetch_hf_domain_texts("pleisto/wikipedia-cn-20230720-filtered", ["default"], max_rows_per_shard=55000)
    )
    raw_cli = fetch_tldr_cli_commands()

    # 2. 7-stage cleaning into Pure CN clauses and Zero-Shift Mixed CN+EN clauses
    seen_global = set()
    pure_cn_by_domain = {k: [] for k in domain_raw}
    mixed_clauses = []  # (raw_keys_lower, target_text)

    for domain, blocks in domain_raw.items():
        stats[f"raw_blocks_{domain}"] = len(blocks)
        for blk in blocks:
            norm = normalize_block(blk)
            for part in CLAUSE_SPLIT_RE.split(norm):
                s = part.strip()
                if len(s) < 4 or len(s) > 36:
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

                # Case A: Pure Simplified Chinese clause (4..16 chars, 100% inside 8105 standard set)
                if all("\u4e00" <= ch <= "\u9fff" for ch in s):
                    if not (4 <= len(s) <= 16):
                        stats["reject_len"] += 1
                        continue
                    if not all(ch in std_8105 for ch in s):
                        stats["reject_non_8105"] += 1
                        continue
                    if s in seen_global:
                        stats["reject_dup"] += 1
                        continue
                    seen_global.add(s)
                    pure_cn_by_domain[domain].append(s)
                    stats["accept_pure_cn"] += 1
                    continue

                # Case B: Real human Zero-Shift Mixed CN+EN clause
                if any("\u4e00" <= ch <= "\u9fff" for ch in s) and any(ch.isascii() and ch.isalpha() for ch in s):
                    # Reject digits or weird symbols in mixed clauses
                    if not all(("\u4e00" <= ch <= "\u9fff") or ch.isascii() and (ch.isalpha() or ch == " ") for ch in s):
                        stats["reject_mixed_symbols"] += 1
                        continue
                    tokens = MIXED_TOKEN_RE.findall(s)
                    if len(tokens) < 2 or len(tokens) > 5:
                        continue
                    cn_chars = sum(len(t) for t in tokens if "\u4e00" <= t[0] <= "\u9fff")
                    en_toks = [t for t in tokens if t[0].isascii()]
                    if cn_chars < 2 or cn_chars > 14 or not (1 <= len(en_toks) <= 2):
                        continue
                    # Every CJK char must be in standard 8105; every EN token must be in TECH_EN_ALLOWLIST
                    ok_mixed = True
                    formatted_parts = []
                    keys_parts = []
                    for t in tokens:
                        if "\u4e00" <= t[0] <= "\u9fff":
                            if not all(ch in std_8105 for ch in t):
                                ok_mixed = False
                                break
                            syls = text_to_zh_pinyin(t)
                            if not syls:
                                ok_mixed = False
                                break
                            formatted_parts.append(("cn", t))
                            keys_parts.append("".join(syls))
                        else:
                            kl = t.lower()
                            if kl not in TECH_EN_ALLOWLIST or len(kl) < 2:
                                ok_mixed = False
                                break
                            # Use canonical casing from allowlist
                            formatted_parts.append(("en", known_en.get(kl, t)))
                            keys_parts.append(kl)
                    if not ok_mixed:
                        stats["reject_mixed_unclean"] += 1
                        continue
                    # Reconstruct cleanly spaced target text matching DMIT's auto_space_cjk_latin
                    target_buf = []
                    prev_k = None
                    for kind, txt in formatted_parts:
                        if prev_k is not None and (prev_k != kind or kind == "en"):
                            target_buf.append(" ")
                        target_buf.append(txt)
                        prev_k = kind
                    target_text = "".join(target_buf)
                    raw_keys = "".join(keys_parts)
                    if target_text in seen_global or len(raw_keys) > 48:
                        continue
                    seen_global.add(target_text)
                    mixed_clauses.append((raw_keys, target_text))
                    stats["accept_mixed"] += 1

    print("[clean] Domain pure CN counts:", {k: len(v) for k, v in pure_cn_by_domain.items()})
    print(f"[clean] Real mixed CN+EN clauses: {len(mixed_clauses):,}")

    # 3. Deterministic SHA-256 hash ordering -> strict leak-free held-out benchmark split!
    def hash_sort(items, key_fn=lambda x: x):
        return sorted(items, key=lambda x: hashlib.sha256(key_fn(x).encode("utf-8")).hexdigest())

    bench_rows = []  # (track, raw_keys, target_text)
    bench_targets = set()

    def take_cn_track(track_name: str, pool: list, target_n: int, noise_mode: bool = False):
        rng = random.Random(f"dmit-{track_name}-2026")
        taken = 0
        used_indices = set()
        for idx, clause in enumerate(pool):
            if taken >= target_n:
                break
            if clause in bench_targets:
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
            bench_rows.append((track_name, raw_k, clause))
            bench_targets.add(clause)
            used_indices.add(idx)
            taken += 1
        return [c for i, c in enumerate(pool) if i not in used_indices]

    d_daily = hash_sort(pure_cn_by_domain["daily_dialogue"])
    d_prod = hash_sort(pure_cn_by_domain["modern_product_news"])
    d_wiki = hash_sort(pure_cn_by_domain["encyclopedia_prose"])
    d_tech_cn = hash_sort(pure_cn_by_domain["bilingual_tech"])
    d_mixed = hash_sort(mixed_clauses, key_fn=lambda x: x[1])

    d_daily = take_cn_track("daily_dialogue", d_daily, 400, noise_mode=False)
    d_prod = take_cn_track("modern_product_news", d_prod, 400, noise_mode=False)
    d_wiki = take_cn_track("encyclopedia_prose", d_wiki, 400, noise_mode=False)

    # Keystroke noise track drawn evenly from held-out daily + product + tech_cn
    noise_pool = []
    for a, b, c in zip(d_daily[:1500], d_prod[:1500], d_tech_cn[:1500]):
        noise_pool.extend([a, b, c])
    _ = take_cn_track("keystroke_noise", noise_pool, 400, noise_mode=True)

    # Zero-shift mixed CN+EN track (400 real human bilingual clauses)
    mixed_taken = 0
    kept_mixed_train = []
    for raw_k, tgt in d_mixed:
        if mixed_taken < 400 and tgt not in bench_targets:
            bench_rows.append(("zero_shift_mixed", raw_k, tgt))
            bench_targets.add(tgt)
            mixed_taken += 1
        else:
            kept_mixed_train.append(tgt)

    # CLI exact track (250 real tldr-pages CLI commands)
    cli_dedup = hash_sort(list(set(raw_cli)))
    for cmd in cli_dedup[:250]:
        bench_rows.append(("cli_exact", cmd, cmd))
        bench_targets.add(cmd)

    # English prefix completion track (150 real 4-6 char prefixes -> target word from known_en)
    prefix_rng = random.Random(20261221)
    en_candidates = sorted(
        [
            w for k, w in known_en.items()
            if k.isalpha() and 7 <= len(k) <= 13 and k in TECH_EN_ALLOWLIST
            or (k.isalpha() and 7 <= len(k) <= 12 and k.startswith((
                "docum", "confi", "imple", "inter", "progr", "devel", "compi", "archi",
                "algor", "funct", "struc", "memor", "threa", "proce", "serve", "clien",
                "datab", "netwo", "secur", "perfo", "optim", "bench", "rende", "windo",
                "keybo", "short", "insta", "packa", "modul", "libra", "frame", "syste",
                "scree", "layou", "desig", "examp", "featu", "reque", "respo", "messa",
                "stora", "conne", "excep", "versi", "relea", "updat", "searc", "filte",
                "suppo", "manag", "contr", "gener", "trans", "analy", "verif", "quant",
            )))
        ]
    )
    en_candidates = hash_sort(list(set(en_candidates)))
    seen_pref = set()
    pref_taken = 0
    for word in en_candidates:
        if pref_taken >= 150:
            break
        wl = word.lower()
        plen = 5 if len(wl) >= 8 else 4
        pref = wl[:plen]
        if pref in seen_pref or pref in CANONICAL_SYLLABLES:
            continue
        seen_pref.add(pref)
        bench_rows.append(("en_prefix", pref, word))
        pref_taken += 1

    # Write held-out benchmark TSV (zero U+00B7 / U+2014!)
    bench_path = OUT_DIR / "public_benchmark.tsv"
    with bench_path.open("w", encoding="utf-8", newline="\n") as f:
        for track, raw_k, tgt in bench_rows:
            assert "\u00b7" not in raw_k and "\u2014" not in raw_k
            assert "\u00b7" not in tgt and "\u2014" not in tgt
            f.write(f"{track}\t{raw_k}\t{tgt}\n")

    track_counts = collections.Counter(t for t, _, _ in bench_rows)
    print(f"[bench] wrote {bench_path} ({len(bench_rows):,} held-out samples): {dict(track_counts)}")

    # 4. Write strictly leak-free cleaned multi-domain training corpus (capped at ~320k diverse clauses)
    train_lines = []
    for pool, cap in [
        (d_daily, 85000),
        (d_prod, 85000),
        (d_tech_cn, 85000),
        (d_wiki, 55000),
        (kept_mixed_train, 25000),
    ]:
        cnt = 0
        for clause in pool:
            if clause in bench_targets:
                continue
            train_lines.append(clause)
            cnt += 1
            if cnt >= cap:
                break

    # Verify ZERO leakage between train_lines and bench_targets
    overlap = set(train_lines) & bench_targets
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping items!"

    train_path = OUT_DIR / "clean_train_corpus.txt"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for line in train_lines:
            f.write(line + "\n")

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "benchmark_total": len(bench_rows),
        "benchmark_tracks": dict(track_counts),
        "train_corpus_clauses": len(train_lines),
        "leakage_overlap": len(overlap),
        "cleaning_stats": dict(stats),
    }
    report_path = OUT_DIR / "cleaning_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[clean] wrote {train_path} ({len(train_lines):,} leak-free clauses) in {report['elapsed_sec']}s")
    print("[clean] stats:", json.dumps(dict(stats), ensure_ascii=False))


if __name__ == "__main__":
    main()
