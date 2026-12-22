#!/usr/bin/env python3
"""
Forge DMIT V2 production binary lexicon (`DMITLEX2`: full-vocab CSR Kneser-Ney Bigram LM +
dedicated English prefix index) and train V2 0%-UNK CJK-char + English-word hybrid
2-layer INT8 Self-Normalized GRU Micro-LM (`DMITMLM2`) on CUDA GPU.

Binary formats:
  1. DMITLEX2 (data/dmit_lexicon.bin)
  2. DMITMLM2 (data/dmit_microlm_int8.bin)
"""

import collections
import math
import os
import random
import re
import struct
import time
from pathlib import Path

import jieba
import numpy as np
import requests
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.environ.get("DMIT_FORGE_DIR", str(REPO_ROOT / "target" / "dmit_forge")))
RAW_DIR = WORK_DIR / "raw"
OUT_DIR = WORK_DIR / "out"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

RIME_MIRRORS = [
    "https://raw.githubusercontent.com/iDvel/rime-ice/main",
    "https://cdn.jsdelivr.net/gh/iDvel/rime-ice@main",
    "https://fastly.jsdelivr.net/gh/iDvel/rime-ice@main",
]
RIME_FILES = [
    ("8105.dict.yaml", "cn_dicts/8105.dict.yaml"),
    ("base.dict.yaml", "cn_dicts/base.dict.yaml"),
    ("ext.dict.yaml", "cn_dicts/ext.dict.yaml"),
]

FLAG_CHINESE = 1 << 0
FLAG_ENGLISH = 1 << 1
FLAG_TECH_CLI = 1 << 2
FLAG_MULTI_CHAR = 1 << 3

# V2 Decoupled Token Spaces:
#   - Lexicon Word-LM token IDs: up to 65,535 words (all 8105 chars + ~54k Chinese words + ~3.5k English words)
#   - Micro-LM Char+EN Hybrid token IDs: 12,288 (0% UNK on all 8105 standard Simplified Chinese chars + ~4,179 EN words!)
LEX_WORD_VOCAB = 65535
MLM_VOCAB_SIZE = 12288
MLM_DIM = 192
MLM_LAYERS = 2

TOK_BOS = 0
TOK_UNK_CN = 1
TOK_UNK_EN = 2
TOK_NUM = 3


def download_file(name: str, rel_path: str) -> Path:
    dest = RAW_DIR / name
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[fetch] cached {name} ({dest.stat().st_size:,} bytes)")
        return dest
    tmp = RAW_DIR / f"{name}.part"
    last_err = None
    for base in RIME_MIRRORS:
        url = f"{base}/{rel_path}"
        print(f"[fetch] trying {url} ...")
        try:
            with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "dmit-forge/2.0"}) as r:
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}"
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
            last_err = str(e)
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Failed to download {name} from all mirrors: {last_err}")


def normalize_syllable(s: str) -> str:
    s = s.strip().lower().replace("ü", "v")
    return re.sub(r"[^a-z]", "", s)


def parse_rime_dict(path: Path, max_len: int = 6):
    entries = []
    in_body = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            word = parts[0].strip()
            if not word or len(word) > max_len:
                continue
            if not all("\u4e00" <= ch <= "\u9fff" for ch in word):
                continue
            syls = [normalize_syllable(x) for x in parts[1].strip().split()]
            if len(syls) != len(word) or any(not x for x in syls):
                continue
            weight = 1
            if len(parts) >= 3:
                w_str = parts[2].strip().rstrip("%")
                try:
                    weight = max(1, int(float(w_str)))
                except ValueError:
                    weight = 1
            entries.append((word, syls, weight))
    return entries


# Curated English + Developer + Bilingual Tech/CLI vocabulary
# Tuple: (lowercase_key, surface_display, relative_weight, is_tech_cli)
TECH_AND_CLI_WORDS = [
    # Core CLI & shell commands
    ("git", "git", 90000, True),
    ("status", "status", 65000, True),
    ("diff", "diff", 65000, True),
    ("commit", "commit", 70000, True),
    ("push", "push", 60000, True),
    ("pull", "pull", 55000, True),
    ("fetch", "fetch", 45000, True),
    ("merge", "merge", 50000, True),
    ("rebase", "rebase", 55000, True),
    ("checkout", "checkout", 50000, True),
    ("switch", "switch", 42000, True),
    ("branch", "branch", 55000, True),
    ("stash", "stash", 45000, True),
    ("reset", "reset", 45000, True),
    ("revert", "revert", 40000, True),
    ("cherry", "cherry", 30000, True),
    ("clone", "clone", 50000, True),
    ("init", "init", 45000, True),
    ("log", "log", 55000, True),
    ("add", "add", 55000, True),
    ("tag", "tag", 40000, True),
    ("remote", "remote", 45000, True),
    ("origin", "origin", 45000, True),
    ("main", "main", 75000, True),
    ("master", "master", 45000, True),
    ("head", "head", 40000, True),
    ("cargo", "cargo", 85000, True),
    ("rustc", "rustc", 55000, True),
    ("rustup", "rustup", 45000, True),
    ("clippy", "clippy", 45000, True),
    ("rust", "Rust", 85000, True),
    ("python", "Python", 85000, True),
    ("java", "Java", 85000, True),
    ("swift", "Swift", 70000, True),
    ("kotlin", "Kotlin", 65000, True),
    ("pytest", "pytest", 55000, True),
    ("pip", "pip", 55000, True),
    ("uv", "uv", 50000, True),
    ("npm", "npm", 70000, True),
    ("pnpm", "pnpm", 60000, True),
    ("bun", "bun", 55000, True),
    ("node", "node", 65000, True),
    ("deno", "deno", 40000, True),
    ("docker", "docker", 80000, True),
    ("compose", "compose", 60000, True),
    ("kubectl", "kubectl", 50000, True),
    ("helm", "helm", 35000, True),
    ("ssh", "ssh", 80000, True),
    ("scp", "scp", 55000, True),
    ("curl", "curl", 65000, True),
    ("wget", "wget", 45000, True),
    ("grep", "grep", 55000, True),
    ("rg", "rg", 45000, True),
    ("find", "find", 50000, True),
    ("ls", "ls", 60000, True),
    ("cd", "cd", 70000, True),
    ("pwd", "pwd", 45000, True),
    ("cat", "cat", 50000, True),
    ("echo", "echo", 50000, True),
    ("mkdir", "mkdir", 50000, True),
    ("rm", "rm", 50000, True),
    ("cp", "cp", 45000, True),
    ("mv", "mv", 45000, True),
    ("chmod", "chmod", 45000, True),
    ("chown", "chown", 40000, True),
    ("sudo", "sudo", 65000, True),
    ("vim", "vim", 60000, True),
    ("nvim", "nvim", 55000, True),
    ("tmux", "tmux", 55000, True),
    ("make", "make", 55000, True),
    ("cmake", "cmake", 50000, True),
    ("clang", "clang", 75000, True),
    ("gcc", "gcc", 60000, True),
    ("llvm", "LLVM", 55000, True),
    ("wasm", "WASM", 55000, True),
    ("run", "run", 75000, True),
    ("test", "test", 80000, True),
    ("build", "build", 75000, True),
    ("check", "check", 65000, True),
    ("bench", "bench", 50000, True),
    ("clean", "clean", 50000, True),
    ("watch", "watch", 45000, True),
    ("serve", "serve", 45000, True),
    ("start", "start", 60000, True),
    ("stop", "stop", 55000, True),
    ("restart", "restart", 50000, True),
    ("install", "install", 70000, True),
    ("update", "update", 60000, True),
    ("upgrade", "upgrade", 50000, True),
    ("publish", "publish", 48000, True),
    ("release", "release", 75000, True),
    ("debug", "debug", 70000, True),
    ("dev", "dev", 65000, True),
    ("prod", "prod", 50000, True),
    ("stat", "stat", 45000, True),
    ("up", "up", 55000, True),
    ("down", "down", 50000, True),
    ("exec", "exec", 50000, True),
    ("ps", "ps", 45000, True),
    ("kill", "kill", 50000, True),
    ("top", "top", 50000, True),
    ("htop", "htop", 45000, True),
    ("gh", "gh", 55000, True),
    ("pr", "PR", 85000, True),
    ("mr", "MR", 45000, True),
    ("ci", "CI", 70000, True),
    # Programming / systems / AI / daily tech concepts
    ("bug", "bug", 95000, True),
    ("fix", "fix", 75000, True),
    ("feat", "feat", 60000, True),
    ("refactor", "refactor", 55000, True),
    ("docs", "docs", 55000, True),
    ("chore", "chore", 45000, True),
    ("ai", "AI", 85000, True),
    ("id", "ID", 80000, True),
    ("os", "OS", 75000, True),
    ("ip", "IP", 75000, True),
    ("io", "IO", 68000, True),
    ("api", "API", 95000, True),
    ("sdk", "SDK", 65000, True),
    ("cli", "CLI", 75000, True),
    ("gui", "GUI", 65000, True),
    ("tui", "TUI", 60000, True),
    ("ui", "UI", 85000, True),
    ("ux", "UX", 60000, True),
    ("dom", "DOM", 60000, True),
    ("css", "CSS", 70000, True),
    ("html", "HTML", 75000, True),
    ("json", "JSON", 85000, True),
    ("yaml", "YAML", 70000, True),
    ("toml", "TOML", 65000, True),
    ("xml", "XML", 60000, True),
    ("sql", "SQL", 75000, True),
    ("mysql", "MySQL", 70000, True),
    ("sqlite", "SQLite", 65000, True),
    ("redis", "Redis", 65000, True),
    ("nginx", "Nginx", 65000, True),
    ("kafka", "Kafka", 60000, True),
    ("spark", "Spark", 60000, True),
    ("http", "HTTP", 75000, True),
    ("https", "HTTPS", 65000, True),
    ("grpc", "gRPC", 55000, True),
    ("tcp", "TCP", 65000, True),
    ("udp", "UDP", 55000, True),
    ("quic", "QUIC", 55000, True),
    ("dns", "DNS", 60000, True),
    ("tls", "TLS", 55000, True),
    ("ssl", "SSL", 60000, True),
    ("url", "URL", 75000, True),
    ("uri", "URI", 45000, True),
    ("jwt", "JWT", 55000, True),
    ("oauth", "OAuth", 60000, True),
    ("mcp", "MCP", 75000, True),
    ("llm", "LLM", 85000, True),
    ("vlm", "VLM", 60000, True),
    ("rag", "RAG", 65000, True),
    ("rl", "RL", 65000, True),
    ("lora", "LoRA", 65000, True),
    ("sft", "SFT", 55000, True),
    ("gpu", "GPU", 85000, True),
    ("cpu", "CPU", 85000, True),
    ("npu", "NPU", 60000, True),
    ("ram", "RAM", 68000, True),
    ("vram", "VRAM", 60000, True),
    ("ssd", "SSD", 55000, True),
    ("cuda", "CUDA", 75000, True),
    ("onnx", "ONNX", 65000, True),
    ("pytorch", "PyTorch", 75000, True),
    ("torch", "torch", 65000, True),
    ("tensor", "tensor", 55000, True),
    ("token", "token", 85000, True),
    ("tokens", "tokens", 65000, True),
    ("prompt", "prompt", 80000, True),
    ("agent", "Agent", 80000, True),
    ("agents", "agents", 60000, True),
    ("model", "model", 75000, True),
    ("weight", "weight", 55000, True),
    ("weights", "weights", 55000, True),
    ("int8", "INT8", 65000, True),
    ("fp16", "FP16", 60000, True),
    ("bf16", "BF16", 60000, True),
    ("simd", "SIMD", 60000, True),
    ("avx", "AVX", 55000, True),
    ("wgpu", "wgpu", 80000, True),
    ("wgsl", "WGSL", 70000, True),
    ("webgpu", "WebGPU", 70000, True),
    ("vulkan", "Vulkan", 65000, True),
    ("metal", "Metal", 60000, True),
    ("dx12", "DX12", 55000, True),
    ("dwm", "DWM", 65000, True),
    ("tsf", "TSF", 75000, True),
    ("com", "COM", 65000, True),
    ("ime", "IME", 75000, True),
    ("dll", "DLL", 75000, True),
    ("exe", "exe", 70000, True),
    ("win32", "Win32", 65000, True),
    ("windows", "Windows", 85000, True),
    ("macos", "macOS", 75000, True),
    ("linux", "Linux", 80000, True),
    ("wsl", "WSL", 65000, True),
    ("github", "GitHub", 90000, True),
    ("vscode", "VSCode", 75000, True),
    ("chrome", "Chrome", 75000, True),
    ("wezterm", "WezTerm", 85000, True),
    ("komorebi", "komorebi", 90000, True),
    ("nanobot", "nanobot", 90000, True),
    ("gloss", "Gloss", 80000, True),
    ("dmit", "DMIT", 90000, True),
    ("rime", "Rime", 75000, True),
    ("tailscale", "Tailscale", 75000, True),
    ("obsidian", "Obsidian", 60000, True),
    ("discord", "Discord", 65000, True),
    ("steam", "Steam", 70000, True),
    ("lol", "LOL", 75000, True),
    ("shader", "shader", 80000, True),
    ("buffer", "buffer", 80000, True),
    ("cache", "cache", 75000, True),
    ("kernel", "kernel", 70000, True),
    ("thread", "thread", 65000, True),
    ("mutex", "mutex", 65000, True),
    ("atomic", "atomic", 60000, True),
    ("async", "async", 75000, True),
    ("await", "await", 65000, True),
    ("tokio", "Tokio", 65000, True),
    ("egui", "egui", 65000, True),
    ("tauri", "Tauri", 70000, True),
    ("react", "React", 75000, True),
    ("vite", "Vite", 65000, True),
    ("typescript", "TypeScript", 75000, True),
    ("javascript", "JavaScript", 75000, True),
    ("golang", "Golang", 60000, True),
    ("zig", "Zig", 60000, True),
    ("struct", "struct", 70000, True),
    ("enum", "enum", 65000, True),
    ("trait", "trait", 65000, True),
    ("impl", "impl", 65000, True),
    ("fn", "fn", 55000, True),
    ("pub", "pub", 55000, True),
    ("let", "let", 55000, True),
    ("mut", "mut", 55000, True),
    ("const", "const", 65000, True),
    ("static", "static", 60000, True),
    ("unsafe", "unsafe", 60000, True),
    ("match", "match", 60000, True),
    ("return", "return", 65000, True),
    ("import", "import", 65000, True),
    ("export", "export", 60000, True),
    ("class", "class", 65000, True),
    ("function", "function", 65000, True),
    ("string", "string", 80000, True),
    ("vec", "Vec", 60000, True),
    ("slice", "slice", 60000, True),
    ("option", "Option", 60000, True),
    ("result", "Result", 65000, True),
    ("error", "error", 75000, True),
    ("panic", "panic", 65000, True),
    ("null", "null", 65000, True),
    ("none", "none", 60000, True),
    ("true", "true", 65000, True),
    ("false", "false", 65000, True),
    ("config", "config", 75000, True),
    ("schema", "schema", 65000, True),
    ("parser", "parser", 65000, True),
    ("lexer", "lexer", 60000, True),
    ("compiler", "compiler", 70000, True),
    ("runtime", "runtime", 75000, True),
    ("sandbox", "sandbox", 70000, True),
    ("socket", "socket", 65000, True),
    ("stream", "stream", 65000, True),
    ("queue", "queue", 65000, True),
    ("stack", "stack", 65000, True),
    ("heap", "heap", 60000, True),
    ("tree", "tree", 60000, True),
    ("graph", "graph", 60000, True),
    ("hash", "hash", 65000, True),
    ("trie", "trie", 60000, True),
    ("fst", "FST", 70000, True),
    ("gru", "GRU", 65000, True),
    ("viterbi", "Viterbi", 65000, True),
    ("lattice", "lattice", 60000, True),
    ("mmap", "mmap", 65000, True),
    ("ipc", "IPC", 65000, True),
    ("rpc", "RPC", 60000, True),
    ("cdp", "CDP", 60000, True),
    ("fps", "FPS", 70000, True),
    ("dpi", "DPI", 65000, True),
    ("utf", "UTF", 60000, True),
    ("ascii", "ASCII", 65000, True),
    ("shift", "Shift", 80000, True),
    ("ctrl", "Ctrl", 75000, True),
    ("alt", "Alt", 70000, True),
    ("tab", "Tab", 65000, True),
    ("esc", "Esc", 65000, True),
    ("enter", "Enter", 65000, True),
    ("space", "space", 65000, True),
    ("backspace", "Backspace", 65000, True),
    ("readme", "README", 70000, True),
    ("license", "license", 55000, True),
    ("demo", "demo", 75000, True),
    ("lint", "lint", 70000, True),
    ("swarm", "swarm", 65000, True),
    ("review", "review", 70000, True),
    ("case", "case", 65000, False),
    ("email", "email", 70000, False),
    ("mvp", "MVP", 65000, True),
    ("todo", "TODO", 65000, True),
    ("issue", "issue", 75000, True),
    ("repo", "repo", 75000, True),
    ("star", "star", 65000, True),
    ("fork", "fork", 65000, True),
    ("crate", "crate", 65000, True),
    ("module", "module", 60000, True),
    ("plugin", "plugin", 65000, True),
    ("hook", "hook", 65000, True),
    ("proxy", "proxy", 65000, True),
    ("port", "port", 65000, True),
    ("host", "host", 65000, True),
    ("local", "local", 65000, True),
    ("cloud", "cloud", 65000, True),
    ("server", "server", 70000, True),
    ("client", "client", 70000, True),
    ("worker", "worker", 60000, True),
    ("daemon", "daemon", 65000, True),
    ("service", "service", 65000, True),
    ("process", "process", 65000, True),
    ("memory", "memory", 70000, True),
    ("latency", "latency", 70000, True),
    ("benchmark", "benchmark", 65000, True),
    ("profile", "profile", 60000, True),
    ("trace", "trace", 60000, True),
    ("metric", "metric", 55000, True),
    ("align", "align", 80000, True),
    ("alignment", "alignment", 55000, True),
    ("again", "again", 80000, False),
    ("design", "design", 80000, False),
    ("domain", "domain", 75000, False),
    ("sign", "sign", 65000, False),
    ("train", "train", 80000, True),
    ("brain", "brain", 70000, False),
    ("plain", "plain", 65000, False),
    ("launch", "launch", 70000, True),
    ("batch", "batch", 65000, True),
    ("layer", "layer", 65000, True),
    ("frame", "frame", 65000, True),
    ("event", "event", 65000, True),
    ("input", "input", 75000, True),
    ("output", "output", 70000, True),
    ("state", "state", 70000, True),
    ("store", "store", 65000, True),
    ("query", "query", 65000, True),
    ("index", "index", 65000, True),
    ("search", "search", 70000, True),
    ("filter", "filter", 65000, True),
    ("parse", "parse", 65000, True),
    ("format", "format", 65000, True),
    ("render", "render", 65000, True),
    ("window", "window", 70000, True),
    ("panel", "panel", 60000, True),
    ("focus", "focus", 65000, True),
    ("cursor", "cursor", 65000, True),
    ("scroll", "scroll", 60000, True),
    ("layout", "layout", 65000, True),
    ("theme", "theme", 60000, True),
    ("dark", "dark", 65000, False),
    ("light", "light", 65000, False),
    ("font", "font", 65000, True),
    ("icon", "icon", 60000, True),
    ("file", "file", 70000, True),
    ("path", "path", 65000, True),
    ("dir", "dir", 55000, True),
    ("folder", "folder", 60000, True),
    ("link", "link", 65000, True),
    ("sync", "sync", 65000, True),
    ("lock", "lock", 65000, True),
    ("retry", "retry", 60000, True),
    ("timeout", "timeout", 65000, True),
    ("fallback", "fallback", 60000, True),
    ("rollback", "rollback", 60000, True),
    ("deploy", "deploy", 65000, True),
    ("setup", "setup", 70000, True),
    ("script", "script", 65000, True),
    ("shell", "shell", 65000, True),
    ("pwsh", "pwsh", 60000, True),
    ("bash", "bash", 65000, True),
    ("zsh", "zsh", 60000, True),
    ("code", "code", 80000, True),
    ("codex", "Codex", 65000, True),
    ("claude", "Claude", 75000, True),
    ("openai", "OpenAI", 70000, True),
    ("gemini", "Gemini", 70000, True),
    ("deepseek", "DeepSeek", 75000, True),
    ("qwen", "Qwen", 75000, True),
    ("chatgpt", "ChatGPT", 75000, True),
    ("web", "web", 70000, True),
    ("webui", "WebUI", 70000, True),
    ("app", "app", 85000, True),
    ("ios", "iOS", 75000, True),
    ("android", "Android", 75000, True),
    ("iphone", "iPhone", 70000, True),
    ("ipad", "iPad", 65000, True),
    ("mac", "Mac", 72000, True),
    ("macbook", "MacBook", 65000, True),
    ("wifi", "WiFi", 75000, True),
    ("pdf", "PDF", 82000, True),
    ("ppt", "PPT", 72000, True),
    ("excel", "Excel", 72000, True),
    ("word", "Word", 70000, True),
    ("markdown", "Markdown", 70000, True),
    ("cool", "cool", 70000, False),
    ("nice", "nice", 65000, False),
    ("good", "good", 70000, False),
    ("ok", "OK", 75000, False),
    ("yes", "yes", 65000, False),
    ("no", "no", 50000, False),
    ("try", "try", 70000, False),
    ("use", "use", 65000, False),
    ("take", "take", 55000, False),
    ("text", "text", 70000, True),
    ("work", "work", 65000, False),
    ("time", "time", 65000, False),
    ("type", "type", 70000, True),
    ("typing", "typing", 65000, False),
    ("fast", "fast", 65000, False),
    ("slow", "slow", 55000, False),
    ("new", "new", 65000, False),
    ("old", "old", 55000, False),
    ("open", "open", 70000, False),
    ("close", "close", 65000, False),
    ("read", "read", 65000, True),
    ("write", "write", 65000, True),
    ("save", "save", 65000, True),
    ("load", "load", 65000, True),
    ("copy", "copy", 65000, True),
    ("paste", "paste", 60000, True),
    ("help", "help", 75000, True),
    ("info", "info", 65000, True),
    ("warn", "warn", 55000, True),
    ("list", "list", 65000, True),
    ("show", "show", 65000, True),
    ("view", "view", 65000, True),
    ("edit", "edit", 65000, True),
    ("delete", "delete", 65000, True),
    ("create", "create", 65000, True),
    ("remove", "remove", 60000, True),
    ("hello", "hello", 75000, False),
    ("world", "world", 75000, False),
    ("please", "please", 65000, False),
    ("thanks", "thanks", 70000, False),
    ("sorry", "sorry", 65000, False),
    ("with", "with", 60000, False),
    ("from", "from", 65000, False),
    ("into", "into", 55000, False),
    ("this", "this", 65000, False),
    ("that", "that", 65000, False),
    ("what", "what", 65000, False),
    ("when", "when", 60000, False),
    ("where", "where", 60000, False),
    ("which", "which", 60000, False),
    ("about", "about", 60000, False),
    ("after", "after", 55000, False),
    ("before", "before", 55000, False),
    ("always", "always", 55000, False),
    ("never", "never", 60000, False),
    ("twice", "twice", 65000, False),
    ("once", "once", 65000, False),
    ("zero", "zero", 65000, False),
    ("one", "one", 65000, False),
    ("two", "two", 65000, False),
    ("alpha", "alpha", 60000, True),
    ("beta", "beta", 60000, True),
    ("nightly", "nightly", 55000, True),
    ("stable", "stable", 65000, True),
    ("preview", "preview", 60000, True),
    ("version", "version", 70000, True),
    ("target", "target", 65000, True),
    ("system", "system", 65000, True),
    ("native", "native", 65000, True),
    ("global", "global", 60000, True),
    ("default", "default", 65000, True),
    ("custom", "custom", 60000, True),
    ("feature", "feature", 65000, True),
    ("features", "features", 60000, True),
    ("flag", "flag", 60000, True),
    ("flags", "flags", 55000, True),
    ("args", "args", 60000, True),
    ("env", "env", 65000, True),
    ("home", "home", 60000, False),
    ("user", "user", 65000, True),
    ("root", "root", 65000, True),
    ("admin", "admin", 65000, True),
    ("auth", "auth", 65000, True),
    ("login", "login", 70000, True),
    ("logout", "logout", 55000, True),
    ("key", "key", 65000, True),
    ("keys", "keys", 55000, True),
    ("idempotent", "idempotent", 60000, True),
    ("deterministic", "deterministic", 55000, True),
    ("concurrent", "concurrent", 55000, True),
    ("parallel", "parallel", 60000, True),
    ("pipeline", "pipeline", 65000, True),
    ("workflow", "workflow", 65000, True),
    ("gateway", "gateway", 65000, True),
    ("session", "session", 65000, True),
    ("context", "context", 70000, True),
    ("screen", "screen", 65000, True),
    ("mouse", "mouse", 60000, False),
    ("keyboard", "keyboard", 65000, True),
    ("shortcut", "shortcut", 60000, True),
    ("hotkey", "hotkey", 60000, True),
    ("english", "English", 70000, False),
    ("chinese", "Chinese", 70000, False),
    ("pinyin", "pinyin", 70000, True),
    ("unicode", "Unicode", 60000, True),
    ("emoji", "emoji", 65000, False),
    ("video", "video", 65000, False),
    ("audio", "audio", 65000, False),
    ("image", "image", 65000, True),
    ("dataset", "dataset", 65000, True),
    ("corpus", "corpus", 60000, True),
    ("vocab", "vocab", 60000, True),
    ("vector", "vector", 65000, True),
    ("matrix", "matrix", 65000, True),
    ("gradient", "gradient", 60000, True),
    ("loss", "loss", 65000, True),
    ("epoch", "epoch", 60000, True),
    ("checkpoint", "checkpoint", 60000, True),
    ("inference", "inference", 65000, True),
    ("quantize", "quantize", 55000, True),
    ("quantization", "quantization", 65000, True),
    ("compile", "compile", 65000, True),
    ("linker", "linker", 55000, True),
    ("binary", "binary", 65000, True),
    ("source", "source", 65000, True),
    ("package", "package", 65000, True),
    ("installer", "installer", 65000, True),
    ("registry", "registry", 60000, True),
    ("driver", "driver", 60000, True),
    ("device", "device", 65000, True),
    ("adapter", "adapter", 60000, True),
    ("surface", "surface", 60000, True),
    ("texture", "texture", 60000, True),
    ("pixel", "pixel", 65000, True),
]

TECH_CN_BOOST = [
    ("幂等", ["mi", "deng"], 35000),
    ("幂等的", ["mi", "deng", "de"], 25000),
    ("内存泄漏", ["nei", "cun", "xie", "lou"], 65000),
    ("死锁", ["si", "suo"], 75000),
    ("线程", ["xian", "cheng"], 55000),
    ("多线程", ["duo", "xian", "cheng"], 75000),
    ("协程", ["xie", "cheng"], 50000),
    ("指针", ["zhi", "zhen"], 50000),
    ("空指针", ["kong", "zhi", "zhen"], 38000),
    ("句柄", ["ju", "bing"], 40000),
    ("异常", ["yi", "chang"], 52000),
    ("指针异常", ["zhi", "zhen", "yi", "chang"], 42000),
    ("释放", ["shi", "fang"], 62000),
    ("文件", ["wen", "jian"], 90000),
    ("文件句柄", ["wen", "jian", "ju", "bing"], 40000),
    ("白名单", ["bai", "ming", "dan"], 60000),
    ("黑名单", ["hei", "ming", "dan"], 45000),
    ("输入法", ["shu", "ru", "fa"], 80000),
    ("中英混输", ["zhong", "ying", "hun", "shu"], 50000),
    ("着色器", ["zhuo", "se", "qi"], 40000),
    ("缓冲区", ["huan", "chong", "qu"], 45000),
    ("编译器", ["bian", "yi", "qi"], 50000),
    ("编译", ["bian", "yi"], 60000),
    ("热重载", ["re", "chong", "zai"], 40000),
    ("回滚", ["hui", "gun"], 50000),
    ("提交", ["ti", "jiao"], 70000),
    ("分支", ["fen", "zhi"], 60000),
    ("仓库", ["cang", "ku"], 60000),
    ("依赖", ["yi", "lai"], 65000),
    ("容器", ["rong", "qi"], 60000),
    ("接口", ["jie", "kou"], 70000),
    ("配置", ["pei", "zhi"], 75000),
    ("终端", ["zhong", "duan"], 65000),
    ("内核", ["nei", "he"], 65000),
    ("沙箱", ["sha", "xiang"], 55000),
    ("挂载", ["gua", "zai"], 50000),
    ("拉取", ["la", "qu"], 55000),
    ("合并", ["he", "bing"], 60000),
    ("重构", ["chong", "gou"], 55000),
    ("调试", ["tiao", "shi"], 60000),
    ("部署", ["bu", "shu"], 65000),
    ("延迟", ["yan", "chi"], 65000),
    ("延时", ["yan", "shi"], 50000),
    ("吞吐量", ["tun", "tu", "liang"], 45000),
    ("打包", ["da", "bao"], 95000),
    ("安装包", ["an", "zhuang", "bao"], 95000),
    ("注册表", ["zhu", "ce", "biao"], 50000),
    ("快捷键", ["kuai", "jie", "jian"], 65000),
    ("候选框", ["hou", "xuan", "kuang"], 55000),
    ("候选词", ["hou", "xuan", "ci"], 55000),
    ("退格", ["tui", "ge"], 45000),
    ("全拼", ["quan", "pin"], 55000),
    ("双拼", ["shuang", "pin"], 55000),
    ("双屏", ["shuang", "ping"], 60000),
    ("显卡", ["xian", "ka"], 65000),
    ("核显", ["he", "xian"], 50000),
    ("独显", ["du", "xian"], 50000),
    ("显存", ["xian", "cun"], 55000),
    ("算力", ["suan", "li"], 60000),
    ("权重", ["quan", "zhong"], 65000),
    ("量化", ["liang", "hua"], 55000),
    ("推理", ["tui", "li"], 65000),
    ("微调", ["wei", "tiao"], 55000),
    ("大模型", ["da", "mo", "xing"], 80000),
    ("小模型", ["xiao", "mo", "xing"], 65000),
    ("输入体验", ["shu", "ru", "ti", "yan"], 55000),
    ("良好的", ["liang", "hao", "de"], 75000),
    ("良好", ["liang", "hao"], 85000),
    ("两个人", ["liang", "ge", "ren"], 90000),
    ("程序", ["cheng", "xu"], 85000),
    ("程序员", ["cheng", "xu", "yuan"], 75000),
    ("电脑", ["dian", "nao"], 90000),
    ("想法", ["xiang", "fa"], 85000),
    ("另外", ["ling", "wai"], 85000),
    ("东西", ["dong", "xi"], 95000),
    ("什么", ["shen", "me"], 120000),
    ("这个", ["zhe", "ge"], 130000),
    ("广场", ["guang", "chang"], 70000),
    ("试试看", ["shi", "shi", "kan"], 65000),
    ("看看", ["kan", "kan"], 90000),
    ("代码", ["dai", "ma"], 95000),
    ("今天下午", ["jin", "tian", "xia", "wu"], 70000),
    ("我现在", ["wo", "xian", "zai"], 140000),
    ("函数", ["han", "shu"], 80000),
    ("修复", ["xiu", "fu"], 75000),
    ("帮我", ["bang", "wo"], 90000),
    ("加一个", ["jia", "yi", "ge"], 75000),
    ("有一个", ["you", "yi", "ge"], 85000),
    ("有个", ["you", "ge"], 90000),
    ("一个", ["yi", "ge"], 130000),
    ("我在写", ["wo", "zai", "xie"], 75000),
    ("我在看", ["wo", "zai", "kan"], 75000),
    ("我在用", ["wo", "zai", "yong"], 75000),
    ("我在", ["wo", "zai"], 100000),
    ("我们", ["wo", "men"], 140000),
    ("可以", ["ke", "yi"], 140000),
    ("没有", ["mei", "you"], 140000),
    ("不是", ["bu", "shi"], 130000),
    ("需要", ["xu", "yao"], 120000),
    ("问题", ["wen", "ti"], 120000),
    ("粘连", ["zhan", "lian"], 50000),
    ("粘连问题", ["zhan", "lian", "wen", "ti"], 45000),
    ("切窗口", ["qie", "chuang", "kou"], 45000),
    ("中英文", ["zhong", "ying", "wen"], 75000),
    ("手动切换", ["shou", "dong", "qie", "huan"], 55000),
    ("切换", ["qie", "huan"], 75000),
    ("生产级别", ["sheng", "chan", "ji", "bie"], 50000),
    ("验证", ["yan", "zheng"], 75000),
    ("极速", ["ji", "su"], 55000),
    ("打磨", ["da", "mo"], 58000),
    ("打磨一下", ["da", "mo", "yi", "xia"], 95000),
    ("补全", ["bu", "quan"], 55000),
    ("自动补全", ["zi", "dong", "bu", "quan"], 48000),
    ("单词", ["dan", "ci"], 75000),
    ("可能", ["ke", "neng"], 150000),
    ("都不是", ["dou", "bu", "shi"], 120000),
    ("很重要", ["hen", "zhong", "yao"], 85000),
    ("重要", ["zhong", "yao"], 110000),
    ("还是要", ["hai", "shi", "yao"], 85000),
    ("还是", ["hai", "shi"], 125000),
    ("一下", ["yi", "xia"], 280000),
    ("极端场景", ["ji", "duan", "chang", "jing"], 45000),
    ("日常", ["ri", "chang"], 75000),
    ("没事", ["mei", "shi"], 180000),
    ("其实", ["qi", "shi"], 150000),
    ("现在", ["xian", "zai"], 180000),
    ("这里", ["zhe", "li"], 120000),
    ("刚才", ["gang", "cai"], 95000),
    ("不过", ["bu", "guo"], 110000),
    ("算了", ["suan", "le"], 85000),
    ("行吧", ["xing", "ba"], 75000),
    ("好的", ["hao", "de"], 130000),
    ("没问题", ["mei", "wen", "ti"], 105000),
    ("不好用", ["bu", "hao", "yong"], 75000),
    ("好用", ["hao", "yong"], 90000),
]


def load_google_20k_ranks():
    """Fetch real-world Google Trillion-Word English frequency ranks (first20hours/google-10000-english, MIT)."""
    dest = RAW_DIR / "google_20k.txt"
    if not dest.exists() or dest.stat().st_size < 1024:
        url = "https://raw.githubusercontent.com/first20hours/google-10000-english/master/20k.txt"
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "dmit-forge/2.0"})
            if r.status_code == 200 and len(r.content) > 10000:
                dest.write_bytes(r.content)
                print(f"[fetch] saved google_20k.txt ({len(r.content):,} bytes)")
        except Exception as e:
            print(f"[fetch] WARN: google_20k.txt skipped ({e})")
    ranks = {}
    if dest.exists():
        for idx, line in enumerate(dest.read_text(encoding="utf-8", errors="ignore").splitlines()):
            w = line.strip().lower()
            if w and w.isalpha() and w not in ranks:
                ranks[w] = idx
        print(f"[lexicon] loaded {len(ranks):,} Google English frequency ranks")
    return ranks


def load_english_base():
    """Load FULL A-Z English vocabulary from rime-ice en.dict.yaml + Google 20k Zipf ranks + curated tech."""
    en_entries = {}
    g20k = load_google_20k_ranks()
    try:
        en_path = download_file("en.dict.yaml", "en_dicts/en.dict.yaml")
        in_body = False
        with en_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if not in_body:
                    if s == "...":
                        in_body = True
                    continue
                parts = s.split("\t")
                word = parts[0].strip()
                if not word or not word.isascii():
                    continue
                if not re.fullmatch(r"[A-Za-z]{2,18}", word):
                    continue
                key = word.lower()
                if len(key) <= 3:
                    continue
                if key in g20k:
                    w = int(45000.0 / (1.0 + g20k[key] / 350.0))
                else:
                    w = 250
                if len(parts) >= 3:
                    try:
                        w = max(w, min(25000, int(float(parts[2].strip()))))
                    except ValueError:
                        pass
                surf = word.lower() if not word.isupper() else word
                if key not in en_entries or w > en_entries[key][1]:
                    en_entries[key] = (surf, w, False)
        print(f"[lexicon] loaded FULL A-Z {len(en_entries):,} base English words from en.dict.yaml")
    except Exception as e:
        print(f"[lexicon] WARN: en.dict.yaml skipped ({e})")

    # Also ensure every 4+ letter word in google_20k is present even if missing from en.dict.yaml
    for key, rank in g20k.items():
        if len(key) >= 4 and key not in en_entries:
            w = int(45000.0 / (1.0 + rank / 350.0))
            en_entries[key] = (key, w, False)

    for key, surface, weight, is_cli in TECH_AND_CLI_WORDS:
        prev = en_entries.get(key)
        if prev is None or weight >= prev[1] or is_cli:
            en_entries[key] = (surface, max(weight, prev[1] if prev else 0), is_cli)

    return en_entries


def load_clean_public_corpus(path: Path):
    if not path.exists():
        return []
    lines = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    print(f"[corpus] loaded {len(lines):,} cleaned public multi-domain clauses from {path.name}")
    return lines


DISCOURSE_PUNCT_LIST = ["，", "。", "？", "！", "、", "：", "；"]
DISCOURSE_PUNCT_SET = set(DISCOURSE_PUNCT_LIST)
CLAUSE_PART_RE = re.compile(r"[\u4e00-\u9fff]+|[，。！？、：；]|[0-9]+|[A-Za-z][A-Za-z0-9]{1,15}")


def segment_clause_to_words(clause: str, valid_cn_words: set, en_lower_to_surf: dict):
    tokens = []
    for part in CLAUSE_PART_RE.findall(clause):
        c0 = part[0]
        if "\u4e00" <= c0 <= "\u9fff":
            for w in jieba.cut(part, cut_all=False):
                if w in valid_cn_words:
                    tokens.append(w)
                else:
                    for ch in w:
                        tokens.append(ch)
        elif c0 in DISCOURSE_PUNCT_SET:
            tokens.append(part)
        elif c0.isdigit():
            tokens.append("<NUM>")
        else:
            kl = part.lower()
            tokens.append(en_lower_to_surf.get(kl, part))
    return tokens


def encode_clause_char_hybrid(clause: str, char_to_tok: dict, en_lower_to_tok: dict):
    """Encode a punctuated mixed CN+EN+Digit utterance into V2 0%-UNK char+punct+en token IDs."""
    ids = []
    for part in CLAUSE_PART_RE.findall(clause):
        c0 = part[0]
        if "\u4e00" <= c0 <= "\u9fff":
            for ch in part:
                ids.append(char_to_tok.get(ch, TOK_UNK_CN))
        elif c0 in DISCOURSE_PUNCT_SET:
            ids.append(char_to_tok.get(part, TOK_UNK_CN))
        elif c0.isdigit():
            ids.append(TOK_NUM)
        else:
            ids.append(en_lower_to_tok.get(part.lower(), TOK_UNK_EN))
    return ids


class SelfNormalizedGRU(nn.Module):
    def __init__(self, vocab_size: int, dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.num_layers = num_layers
        self.emb = nn.Embedding(vocab_size, dim)
        self.gru = nn.GRU(
            dim,
            dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(dim, vocab_size)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.normal_(self.out.weight, std=0.05)
        nn.init.constant_(self.out.bias, -math.log(vocab_size))

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.gru(e)
        return self.out(h)


def quantize_row_int8(tensor: torch.Tensor):
    arr = tensor.detach().cpu().float().numpy()
    assert arr.ndim == 2
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q


def export_microlm_v2(
    model: SelfNormalizedGRU,
    char_to_tok: dict,
    en_lower_to_tok: dict,
    out_path: Path,
):
    char_items = sorted((ord(ch), tid) for ch, tid in char_to_tok.items())
    en_items = sorted((k.encode("ascii"), tid) for k, tid in en_lower_to_tok.items())

    en_keys_blob = bytearray()
    en_map_packed = bytearray()
    for kb, tid in en_items:
        off = len(en_keys_blob)
        en_keys_blob.extend(kb)
        en_map_packed.extend(struct.pack("<IHH", off, len(kb), tid))
    en_keys_len = len(en_keys_blob)
    while len(en_keys_blob) % 4 != 0:
        en_keys_blob.append(0)

    char_map_packed = bytearray()
    for cp, tid in char_items:
        char_map_packed.extend(struct.pack("<IHH", cp, tid, 0))

    with out_path.open("wb") as f:
        f.write(b"DMITMLM2")
        f.write(
            struct.pack(
                "<IIIIIIIIII",
                2,
                model.vocab_size,
                model.dim,
                model.num_layers,
                len(char_items),
                len(en_items),
                en_keys_len,
                0,
                0,
                0,
            )
        )
        f.write(char_map_packed)
        f.write(en_map_packed)
        f.write(en_keys_blob)

        def write_qmat(t: torch.Tensor):
            scales, q = quantize_row_int8(t)
            f.write(scales.tobytes())
            f.write(q.tobytes())

        write_qmat(model.emb.weight)
        for l in range(model.num_layers):
            write_qmat(getattr(model.gru, f"weight_ih_l{l}"))
            f.write(getattr(model.gru, f"bias_ih_l{l}").detach().cpu().float().numpy().tobytes())
            write_qmat(getattr(model.gru, f"weight_hh_l{l}"))
            f.write(getattr(model.gru, f"bias_hh_l{l}").detach().cpu().float().numpy().tobytes())
        write_qmat(model.out.weight)
        f.write(model.out.bias.detach().cpu().float().numpy().tobytes())

    print(
        f"[export] wrote DMITMLM2 {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB) "
        f"| V={model.vocab_size} D={model.dim} L={model.num_layers} "
        f"| chars={len(char_items):,} en={len(en_items):,}"
    )


def export_lexicon_v2(
    entries,
    num_word_tokens: int,
    bow_q8: list,
    csr_bigrams: list,
    out_path: Path,
):
    """
    Export DMITLEX2 binary:
      - entries sorted by (key_bytes ASC, log_prob_q8 DESC, word_bytes ASC)
      - bow_q8[num_word_tokens] (4-byte padded)
      - bigram_offsets[num_word_tokens + 1]
      - bigrams[num_bigrams] = (next_tok: u16, log_prob_q8: i16)
      - en_indices[num_en_indices] = u32 indices into entries sorted by (key_bytes ASC, log_prob_q8 DESC)
      - keys_blob, words_blob
    """
    entries.sort(key=lambda e: (e[0], -e[4], e[1]))

    keys_blob = bytearray()
    words_blob = bytearray()
    key_cache = {}
    word_cache = {}

    packed_entries = bytearray()
    en_indices = []
    valid_idx = 0
    for key_b, word_b, flags, syl_count, lp_q8, tok_id in entries:
        if len(key_b) > 255 or len(word_b) > 255:
            continue
        k_off = key_cache.get(key_b)
        if k_off is None:
            k_off = len(keys_blob)
            key_cache[key_b] = k_off
            keys_blob.extend(key_b)
        w_off = word_cache.get(word_b)
        if w_off is None:
            w_off = len(words_blob)
            word_cache[word_b] = w_off
            words_blob.extend(word_b)
        packed_entries.extend(
            struct.pack(
                "<IIBBBBhH",
                k_off,
                w_off,
                len(key_b),
                len(word_b),
                flags,
                syl_count,
                max(-32000, min(32000, lp_q8)),
                tok_id,
            )
        )
        if (flags & FLAG_ENGLISH) != 0:
            en_indices.append(valid_idx)
        valid_idx += 1

    num_entries = valid_idx

    # Pack bow_q8 padded to 4 bytes
    packed_bow = bytearray()
    for b in bow_q8:
        packed_bow.extend(struct.pack("<h", max(-32000, min(32000, b))))
    while len(packed_bow) % 4 != 0:
        packed_bow.append(0)

    # Pack CSR bigrams grouped by prev_tok
    by_prev = [[] for _ in range(num_word_tokens)]
    for p_tok, n_tok, lp_q8 in csr_bigrams:
        if 0 <= p_tok < num_word_tokens:
            by_prev[p_tok].append((n_tok, lp_q8))

    packed_offsets = bytearray()
    packed_bigrams = bytearray()
    cur_off = 0
    for p_tok in range(num_word_tokens):
        packed_offsets.extend(struct.pack("<I", cur_off))
        row = by_prev[p_tok]
        if row:
            row.sort(key=lambda x: x[0])
            for n_tok, lp_q8 in row:
                packed_bigrams.extend(
                    struct.pack("<Hh", n_tok, max(-32000, min(32000, lp_q8)))
                )
            cur_off += len(row)
    packed_offsets.extend(struct.pack("<I", cur_off))
    num_bigrams = cur_off

    packed_en_idx = struct.pack(f"<{len(en_indices)}I", *en_indices) if en_indices else b""

    with out_path.open("wb") as f:
        f.write(b"DMITLEX2")
        f.write(
            struct.pack(
                "<IIIIIIIIII",
                2,
                num_entries,
                num_word_tokens,
                num_bigrams,
                len(en_indices),
                len(keys_blob),
                len(words_blob),
                0,
                0,
                0,
            )
        )
        f.write(packed_entries)
        f.write(packed_bow)
        f.write(packed_offsets)
        f.write(packed_bigrams)
        f.write(packed_en_idx)
        f.write(keys_blob)
        f.write(words_blob)

    print(
        f"[export] wrote DMITLEX2 {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB) "
        f"| entries={num_entries:,} word_toks={num_word_tokens:,} "
        f"bigrams={num_bigrams:,} en_idx={len(en_indices):,}"
    )


def main():
    t0 = time.time()
    print(f"[forge-v2] torch={torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[forge-v2] GPU={torch.cuda.get_device_name(0)}")

    # 1. Fetch & parse rime-ice Chinese dictionaries (up to 6-char idioms!)
    cn_base_map = {}  # (key, word) -> (syl_count, weight)
    cn_ext_map = {}
    std_8105 = set()

    for fname, url in RIME_FILES:
        p = download_file(fname, url)
        max_len = 1 if fname == "8105.dict.yaml" else 6
        parsed = parse_rime_dict(p, max_len=max_len)
        print(f"[parse] {fname}: {len(parsed):,} valid entries")
        if fname == "8105.dict.yaml":
            for word, syls, weight in parsed:
                std_8105.add(word)
                key = "".join(syls)
                prev = cn_base_map.get((key, word))
                if prev is None or weight > prev[1]:
                    cn_base_map[(key, word)] = (len(syls), weight)
        elif fname == "base.dict.yaml":
            for word, syls, weight in parsed:
                key = "".join(syls)
                if len(key) > 40 or not all(ch in std_8105 for ch in word):
                    continue
                prev = cn_base_map.get((key, word))
                if prev is None or weight > prev[1]:
                    cn_base_map[(key, word)] = (len(syls), weight)
        else:
            for word, syls, weight in parsed:
                key = "".join(syls)
                if len(key) > 40 or len(word) < 2 or not all(ch in std_8105 for ch in word):
                    continue
                prev = cn_ext_map.get((key, word))
                if prev is None or weight > prev[1]:
                    cn_ext_map[(key, word)] = (len(syls), weight)

    # 2. Load FULL A-Z English + Tech/CLI vocabulary
    en_entries = load_english_base()
    en_lower_to_surf = {k: surf for k, (surf, _, _) in en_entries.items()}
    print(f"[lexicon] total English/Tech entries: {len(en_entries):,}")

    # 3. Load & segment large strictly leak-free public multi-domain corpus
    public_clauses = load_clean_public_corpus(OUT_DIR / "clean_train_corpus.txt")
    if not public_clauses:
        raise RuntimeError(f"Missing {OUT_DIR / 'clean_train_corpus.txt'}; run build_public_corpus_and_benchmark.py first")

    valid_cn_all = {w for (_, w) in cn_base_map} | {w for (_, w) in cn_ext_map} | {w for w, _, _ in TECH_CN_BOOST}
    for w, _, _ in TECH_CN_BOOST:
        jieba.add_word(w, freq=50000)

    corpus_word_counts = collections.Counter()
    en_emp_counts = collections.Counter()
    public_word_seqs = []

    t_seg = time.time()
    for idx, cl in enumerate(public_clauses):
        toks = segment_clause_to_words(cl, valid_cn_all, en_lower_to_surf)
        if len(toks) >= 1:
            public_word_seqs.append(toks)
            for t in toks:
                if t in DISCOURSE_PUNCT_SET or t == "<NUM>":
                    continue
                corpus_word_counts[t] += 1
                if t.isascii():
                    en_emp_counts[t.lower()] += 1
        if (idx + 1) % 400000 == 0:
            print(f"[corpus] segmented {idx + 1:,} / {len(public_clauses):,} clauses ({time.time() - t_seg:.1f}s)")
    print(
        f"[corpus] segmented {len(public_word_seqs):,} real clauses into "
        f"{len(corpus_word_counts):,} unique empirical words in {time.time() - t_seg:.1f}s"
    )

    # Admit ext.dict.yaml when attested in the 2M+ corpus (count >= 1) so real modern/wiki terms enter
    cn_map = dict(cn_base_map)
    ext_admitted = 0
    for (key, word), (sc, wt) in cn_ext_map.items():
        emp_c = corpus_word_counts.get(word, 0)
        if emp_c >= 1:
            prev = cn_map.get((key, word))
            capped_wt = max(min(wt, 20000), emp_c * 200)
            if prev is None or capped_wt > prev[1]:
                cn_map[(key, word)] = (sc, capped_wt)
                ext_admitted += 1
    print(f"[lexicon] empirically cleaned ext.dict.yaml: kept {ext_admitted:,} / {len(cn_ext_map):,} entries")

    # Calibrate English weights empirically + keep top 45k English words across ALL letters A-Z
    for k, (surf, wt, is_cli) in list(en_entries.items()):
        ec = en_emp_counts.get(k, 0)
        if ec > 0:
            en_entries[k] = (surf, max(wt, min(95000, 1500 + ec * 180)), is_cli)
    if len(en_entries) > 45000:
        ranked_en = sorted(en_entries.items(), key=lambda kv: (-int(kv[1][2]), -kv[1][1], kv[0]))[:45000]
        en_entries = dict(ranked_en)
    print(f"[lexicon] retained {len(en_entries):,} A-Z English entries")

    # Bayesian smoothed calibration blending empirical segmented corpus counts with rime-ice prior
    # Apportion polyphone empirical counts strictly by rime-ice reading share!
    word_base_sum = collections.defaultdict(float)
    for (_, word), (_, base_wt) in cn_map.items():
        word_base_sum[word] += float(base_wt)

    total_emp = sum(c for w, c in corpus_word_counts.items() if not w.isascii()) + 1.0
    total_base = sum(wt for (_, wt) in cn_map.values()) + 1.0

    word_best_weight = {}
    calibrated_cn_map = {}
    for (key, word), (sc, base_wt) in cn_map.items():
        reading_share = float(base_wt) / max(1.0, word_base_sum[word])
        emp_cnt = corpus_word_counts.get(word, 0) * reading_share
        p_emp = (emp_cnt + 0.15 * reading_share) / total_emp
        p_base = (base_wt + 1.0) / total_base
        # Single chars blend 65% empirical + 35% rime-ice prior so admin nouns (`县`) don't crush `现`/`先`;
        # multi-char words blend 80% empirical + 20% rime-ice prior for natural conversational frequencies.
        emp_w = 0.65 if len(word) == 1 else 0.80
        p_blend = emp_w * p_emp + (1.0 - emp_w) * p_base
        calibrated_cn_map[(key, word)] = (sc, p_blend)
        if p_blend > word_best_weight.get(word, 0.0):
            word_best_weight[word] = p_blend
    cn_map = calibrated_cn_map

    # Gentle floor boost for essential modern/tech/conversational terms not frequent in formal corpora
    for word, syls, weight in TECH_CN_BOOST:
        key = "".join(syls)
        floor_p = float(weight) * 1.2e-9
        prev = cn_map.get((key, word))
        new_p = max(floor_p, prev[1] if prev else 0.0)
        cn_map[(key, word)] = (len(syls), new_p)
        word_best_weight[word] = max(word_best_weight.get(word, 0.0), new_p)

    # Retain ALL 8105 single chars, rich 2-char phrases, and top 180k 3-6 char phrases
    single_cn = [(k, w, sc, p) for (k, w), (sc, p) in cn_map.items() if len(w) == 1]
    two_char_cn = [
        (k, w, sc, p)
        for (k, w), (sc, p) in cn_map.items()
        if len(w) == 2 and (corpus_word_counts.get(w, 0) >= 1 or p >= 2.0e-7)
    ]
    longer_cn = [(k, w, sc, p) for (k, w), (sc, p) in cn_map.items() if len(w) >= 3]
    longer_cn.sort(key=lambda x: -x[3])
    longer_cn = longer_cn[:180000]
    all_cn = single_cn + two_char_cn + longer_cn
    print(
        f"[lexicon] kept {len(single_cn):,} single chars + {len(two_char_cn):,} 2-char "
        f"+ {len(longer_cn):,} 3-6-char phrases (total CN={len(all_cn):,})"
    )

    # 4. Assign V2 Lexicon Word Token IDs (up to 65,535 -> 4x larger than V1!)
    word_to_lex_tok = {"<NUM>": TOK_NUM}
    next_id = 4

    # Reserve 7 first-class discourse punctuation tokens (`，。？！、：；`) for coherent cross-clause Kneser-Ney Bigrams!
    punct_tok_set = set()
    for p_ch in DISCOURSE_PUNCT_LIST:
        word_to_lex_tok[p_ch] = next_id
        punct_tok_set.add(next_id)
        next_id += 1

    # Reserve ~3,500 IDs for curated Tech/CLI + top English words
    en_sorted = sorted(en_entries.items(), key=lambda kv: (-int(kv[1][2]), -kv[1][1], kv[0]))
    for key, (surf, wt, is_cli) in en_sorted[:3500]:
        if surf not in word_to_lex_tok and next_id < LEX_WORD_VOCAB:
            word_to_lex_tok[surf] = next_id
            next_id += 1

    # Reserve ALL 8,105 standard single Chinese characters (so 0 single chars are UNK in word-LM!)
    for ch in sorted(std_8105):
        if ch not in word_to_lex_tok and next_id < LEX_WORD_VOCAB:
            word_to_lex_tok[ch] = next_id
            next_id += 1

    # Reserve all TECH_CN_BOOST
    for w, _, _ in TECH_CN_BOOST:
        if w not in word_to_lex_tok and next_id < LEX_WORD_VOCAB:
            word_to_lex_tok[w] = next_id
            next_id += 1

    # Fill remaining up to 65,535 with highest-frequency Chinese words (empirical + prior)
    cn_ranked = sorted(word_best_weight.items(), key=lambda kv: (-corpus_word_counts.get(kv[0], 0), -kv[1]))
    for w, _ in cn_ranked:
        if w not in word_to_lex_tok and next_id < LEX_WORD_VOCAB:
            word_to_lex_tok[w] = next_id
            next_id += 1
    num_word_tokens = next_id
    print(f"[lex-vocab] assigned {num_word_tokens:,} / {LEX_WORD_VOCAB:,} word token IDs")

    # 5. Compute True Kneser-Ney Bigram LM strictly from decontaminated real public corpus
    #    (ZERO hardcoded test-sentence memorization!)
    t_kn = time.time()
    bi_counts = collections.Counter()
    prev_total = collections.Counter()
    prev_unique = collections.Counter()
    cont_unique = collections.Counter()

    for seq in public_word_seqs:
        prev = TOK_BOS
        for w in seq:
            tid = word_to_lex_tok.get(w, TOK_UNK_EN if w.isascii() else TOK_UNK_CN)
            if prev != TOK_UNK_CN and prev != TOK_UNK_EN and tid != TOK_UNK_CN and tid != TOK_UNK_EN:
                bi_counts[(prev, tid)] += 1
                # Also teach cold-start `TOK_BOS -> subclause_head` from every post-punctuation clause!
                if prev in punct_tok_set and tid not in punct_tok_set:
                    bi_counts[(TOK_BOS, tid)] += 1
            prev = tid

    # Compute exact Kneser-Ney statistics
    for (p_t, n_t), cnt in bi_counts.items():
        prev_total[p_t] += cnt
        prev_unique[p_t] += 1
        cont_unique[n_t] += 1

    total_bi_types = max(1, sum(cont_unique.values()))
    discount = 0.75

    # Normalized unigram probability table for all lexicon entries (NO +1.15*(sc-1) hack!)
    cn_p_sum = sum(p for _, _, _, p in all_cn) + 1e-12
    tok_p_uni = {}
    lex_entries = []
    for key, word, sc, p in all_cn:
        p_norm = max(1e-10, p / cn_p_sum)
        lp = math.log(p_norm)
        flags = FLAG_CHINESE | (FLAG_MULTI_CHAR if sc >= 2 else 0)
        tok_id = word_to_lex_tok.get(word, TOK_UNK_CN)
        if tok_id not in tok_p_uni or p_norm > tok_p_uni[tok_id]:
            tok_p_uni[tok_id] = p_norm
        lex_entries.append((key.encode("ascii"), word.encode("utf-8"), flags, sc, int(round(lp * 256.0)), tok_id))

    en_total_w = sum(wt for _, wt, _ in en_entries.values()) + 1.0
    for key, (surf, wt, is_cli) in en_entries.items():
        # Place English probabilities on a clean, comparable scale relative to Chinese tokens
        p_en = (wt + 1.0) / en_total_w
        lp = math.log(max(1e-10, p_en)) - 1.6
        if is_cli:
            lp += 1.4
        lp += 0.30 * min(len(key), 8)
        flags = FLAG_ENGLISH | (FLAG_TECH_CLI if is_cli else 0)
        tok_id = word_to_lex_tok.get(surf, TOK_UNK_EN)
        p_en_eff = math.exp(max(-20.0, min(-0.5, lp)))
        if tok_id not in tok_p_uni or p_en_eff > tok_p_uni[tok_id]:
            tok_p_uni[tok_id] = p_en_eff
        lex_entries.append((key.encode("ascii"), surf.encode("utf-8"), flags, 0, int(round(lp * 256.0)), tok_id))

    # Export 7 punctuation metadata entries (`flags = 0`, keys `~p1..~p7`) so `Lexicon::from_bytes_v2`
    # discovers their Kneser-Ney `token_id` automatically without ever colliding with a-z pinyin/English!
    for p_idx, p_ch in enumerate(DISCOURSE_PUNCT_LIST, start=1):
        p_tid = word_to_lex_tok[p_ch]
        tok_p_uni[p_tid] = 0.02
        lex_entries.append((f"~p{p_idx}".encode("ascii"), p_ch.encode("utf-8"), 0, 0, -1024, p_tid))

    # Backoff weights bow[prev_tok] = ln(lambda(prev_tok))
    bow_q8 = [0] * num_word_tokens
    lambda_map = [0.5] * num_word_tokens
    for p_t in range(num_word_tokens):
        c_tot = prev_total.get(p_t, 0)
        n_uniq = prev_unique.get(p_t, 0)
        if c_tot > 0 and n_uniq > 0:
            lam = (discount * n_uniq) / float(c_tot)
            lam = max(0.02, min(0.95, lam))
            lambda_map[p_t] = lam
            bow_q8[p_t] = int(round(math.log(lam) * 256.0))
        else:
            lambda_map[p_t] = 1.0
            bow_q8[p_t] = 0

    # Keep top 1,100,000 word bigrams with count >= 2 (compact 4 bytes each = 4.4 MB!)
    csr_bigrams = []
    for (p_t, n_t), cnt in bi_counts.most_common(1_100_000):
        if cnt < 2:
            break
        c_tot = prev_total[p_t]
        lam = lambda_map[p_t]
        p_cont = cont_unique[n_t] / float(total_bi_types)
        p_u = tok_p_uni.get(n_t, 1e-7)
        # Blend continuation prob with unigram prob for smooth Kneser-Ney interpolation
        p_lower = 0.65 * p_cont + 0.35 * p_u
        p_kn = max(0.0, cnt - discount) / float(c_tot) + lam * p_lower
        lp_kn = math.log(max(1e-10, p_kn))
        csr_bigrams.append((p_t, n_t, int(round(lp_kn * 256.0))))

    print(
        f"[kn-lm] built {len(csr_bigrams):,} CSR Kneser-Ney bigrams (from {len(bi_counts):,} observed types) "
        f"in {time.time() - t_kn:.1f}s"
    )
    export_lexicon_v2(lex_entries, num_word_tokens, bow_q8, csr_bigrams, OUT_DIR / "dmit_lexicon.bin")

    # 6. Build V2 0%-UNK Char+EN Hybrid Vocabulary for Micro-LM (`MLM_VOCAB_SIZE = 12,288`)
    char_to_tok = {}
    en_lower_to_tok = {}
    mlm_next = 4

    # First: ALL 8,105 standard Simplified Chinese characters + 7 discourse punctuation chars
    for ch in sorted(std_8105):
        if mlm_next < MLM_VOCAB_SIZE:
            char_to_tok[ch] = mlm_next
            mlm_next += 1
    for p_ch in DISCOURSE_PUNCT_LIST:
        if p_ch not in char_to_tok and mlm_next < MLM_VOCAB_SIZE:
            char_to_tok[p_ch] = mlm_next
            mlm_next += 1

    # Second: Fill remaining ~4,179 slots with curated Tech/CLI + top English words (lowercase keys)
    for key, (surf, wt, is_cli) in en_sorted:
        if mlm_next >= MLM_VOCAB_SIZE:
            break
        if key not in en_lower_to_tok:
            en_lower_to_tok[key] = mlm_next
            mlm_next += 1

    print(
        f"[mlm-vocab] assigned {mlm_next:,} / {MLM_VOCAB_SIZE:,} tokens "
        f"({len(char_to_tok):,} CJK chars + {len(en_lower_to_tok):,} EN words)"
    )

    # 7. Encode ALL strictly decontaminated punctuated multi-clause utterances + standalone sub-clauses
    #    ZERO hardcoded test sentences!
    t_enc = time.time()
    rng = random.Random(20261222)
    mlm_seqs = []
    mixed_upsampled = 0
    sub_added = 0
    punct_split_re = re.compile(r"[，。！？、：；]+")
    for cl in public_clauses:
        ids = encode_clause_char_hybrid(cl, char_to_tok, en_lower_to_tok)
        if 2 <= len(ids) <= 44:
            mlm_seqs.append(ids)
            if any(ch.isascii() and ch.isalpha() for ch in cl):
                mlm_seqs.append(ids)
                mlm_seqs.append(ids)
                mixed_upsampled += 1
            elif any(ch.isascii() and ch.isdigit() for ch in cl):
                mlm_seqs.append(ids)
            if any(ch in DISCOURSE_PUNCT_SET for ch in cl) and rng.random() < 0.35:
                for sub in punct_split_re.split(cl):
                    sub = sub.strip()
                    if 2 <= len(sub) <= 20:
                        s_ids = encode_clause_char_hybrid(sub, char_to_tok, en_lower_to_tok)
                        if 2 <= len(s_ids) <= 24:
                            mlm_seqs.append(s_ids)
                            sub_added += 1
    print(f"[mlm-data] upsampled {mixed_upsampled:,} mixed CN+EN+Num utterances 2x; added {sub_added:,} standalone sub-clauses")

    rng.shuffle(mlm_seqs)
    n_seqs = len(mlm_seqs)
    max_seq = 40
    print(f"[mlm-data] encoded {n_seqs:,} char+punct+en sequences in {time.time() - t_enc:.1f}s")

    x_arr = np.full((n_seqs, max_seq), TOK_BOS, dtype=np.int32)
    y_arr = np.full((n_seqs, max_seq), -100, dtype=np.int32)
    for i, seq in enumerate(mlm_seqs):
        s = seq[:max_seq]
        prev = TOK_BOS
        for j, t in enumerate(s):
            x_arr[i, j] = prev
            y_arr[i, j] = t
            prev = t

    split = int(n_seqs * 0.985)
    x_train = torch.from_numpy(x_arr[:split])
    y_train = torch.from_numpy(y_arr[:split])
    x_val = torch.from_numpy(x_arr[split:])
    y_val = torch.from_numpy(y_arr[split:])

    # 8. Train V2 2-Layer 256-dim Self-Normalized Char+EN GRU on CUDA GPU (bf16 autocast!)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = SelfNormalizedGRU(MLM_VOCAB_SIZE, MLM_DIM, num_layers=MLM_LAYERS, dropout=0.1).to(device)

    batch_size = 512
    epochs = 6
    alpha_sn = 0.12
    total_steps = epochs * ((split + batch_size - 1) // batch_size)
    warmup_steps = max(200, total_steps // 20)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"[train] SelfNormalizedGRU(V={MLM_VOCAB_SIZE}, D={MLM_DIM}, L={MLM_LAYERS}) "
        f"on {device} | train={split:,} val={n_seqs - split:,} epochs={epochs} bs={batch_size} ..."
    )

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(split)
        ep_ce = 0.0
        ep_sn = 0.0
        steps = 0

        for start in range(0, split, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].to(device, dtype=torch.long, non_blocking=True)
            yb = y_train[idx].to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            flat_logits = logits.reshape(-1, MLM_VOCAB_SIZE).float()
            flat_y = yb.reshape(-1)
            mask = flat_y != -100
            valid_logits = flat_logits[mask]
            valid_y = flat_y[mask]

            log_z = torch.logsumexp(valid_logits, dim=-1)
            target_logits = valid_logits.gather(1, valid_y.unsqueeze(1)).squeeze(1)
            ce_loss = (log_z - target_logits).mean()
            sn_loss = (log_z ** 2).mean()
            loss = ce_loss + alpha_sn * sn_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_ce += ce_loss.item()
            ep_sn += log_z.abs().mean().item()
            steps += 1

        model.eval()
        with torch.no_grad():
            v_ce = 0.0
            v_logz = 0.0
            v_cnt = 0
            for start in range(0, x_val.size(0), batch_size):
                xb = x_val[start : start + batch_size].to(device, dtype=torch.long)
                yb = y_val[start : start + batch_size].to(device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits = model(xb)
                fl = logits.reshape(-1, MLM_VOCAB_SIZE).float()
                fy = yb.reshape(-1)
                mask = fy != -100
                vl = fl[mask]
                vy = fy[mask]
                lz = torch.logsumexp(vl, dim=-1)
                tl = vl.gather(1, vy.unsqueeze(1)).squeeze(1)
                v_ce += (lz - tl).sum().item()
                v_logz += lz.abs().sum().item()
                v_cnt += vy.numel()

        val_ppl = math.exp(min(20.0, v_ce / max(1, v_cnt)))
        val_abs_lz = v_logz / max(1, v_cnt)
        print(
            f"[train] epoch {ep}/{epochs} ({time.time() - ep_t0:.1f}s) | "
            f"train_ce={ep_ce/steps:.3f} | val_ppl={val_ppl:.2f} | val_|logZ|={val_abs_lz:.3f}",
            flush=True,
        )

    # 9. Quick sanity check on key homophone / bilingual disambiguation before export
    model.eval()
    with torch.no_grad():
        def score_sentence(text: str) -> float:
            ids = encode_clause_char_hybrid(text, char_to_tok, en_lower_to_tok)
            inp = torch.tensor([[TOK_BOS] + ids[:-1]], dtype=torch.long, device=device)
            logits = model(inp)[0]
            return sum(logits[i, t].item() for i, t in enumerate(ids))

        pairs = [
            ("喝下午茶会加重消化负担", "和下午茶回家中消化负担"),
            ("意思是你们俩就做个夫妻吧", "意思是你们俩就做各服七八"),
            ("你的眼睛就会被灼伤", "你的眼睛就会被桌上"),
            ("我爱你", "我AI你"),
            ("AI技术", "爱技术"),
            ("这个函数是幂等的", "这个函数是迷瞪的"),
            ("以后作为独立资产上传，没事", "以后作为独立资产上传，美食"),
            ("其实这个输入法还是不够好用，我现在", "其实这个输入法还是不够好用，我先在"),
            ("周末去成都吃当地特色美食", "周末去成都吃当地特色没事"),
        ]
        for good, bad in pairs:
            sg, sb = score_sentence(good), score_sentence(bad)
            print(f"[verify] `{good}` ({sg:.2f}) vs `{bad}` ({sb:.2f}) | delta={sg - sb:+.2f}")

    export_microlm_v2(model, char_to_tok, en_lower_to_tok, OUT_DIR / "dmit_microlm_int8.bin")
    print(f"[forge-v2] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
