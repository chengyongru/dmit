#!/usr/bin/env python3
"""
Forge DMIT production binary lexicon (data/dmit_lexicon.bin) and train
INT8 Self-Normalized GRU Micro-LM (data/dmit_microlm_int8.bin) on NVIDIA RTX 5090.

Binary formats:
  1. DMITLEX1 (dmit_lexicon.bin)
  2. DMITMLM1 (dmit_microlm_int8.bin)
"""

import collections
import math
import os
import random
import re
import struct
import subprocess
import time
from pathlib import Path

import jieba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK_DIR = Path(os.environ.get("DMIT_FORGE_DIR", "/home/hr/dmit_forge"))
RAW_DIR = WORK_DIR / "raw"
OUT_DIR = WORK_DIR / "out"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

RIME_MIRRORS = [
    "https://cdn.jsdelivr.net/gh/iDvel/rime-ice@main",
    "https://fastly.jsdelivr.net/gh/iDvel/rime-ice@main",
    "https://raw.githubusercontent.com/iDvel/rime-ice/main",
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

VOCAB_SIZE = 16384
MODEL_DIM = 192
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
            res = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "8",
                    "--max-time",
                    "45",
                    "--speed-limit",
                    "8192",
                    "--speed-time",
                    "10",
                    "-o",
                    str(tmp),
                    url,
                ],
                capture_output=True,
                text=True,
                timeout=55,
            )
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1024:
                tmp.replace(dest)
                print(f"[fetch] saved {name} ({dest.stat().st_size:,} bytes)")
                return dest
            last_err = res.stderr.strip() or f"exit {res.returncode}"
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
            # Keep clean CJK characters only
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


# High-signal English + Developer + CLI vocabulary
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
    ("head", "HEAD", 40000, True),
    ("cargo", "cargo", 85000, True),
    ("rustc", "rustc", 55000, True),
    ("rustup", "rustup", 45000, True),
    ("clippy", "clippy", 45000, True),
    ("rust", "Rust", 85000, True),
    ("python", "Python", 80000, True),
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
    ("cd", "cd", 70000, True),
    # Programming / systems / AI concepts
    ("bug", "bug", 95000, True),
    ("fix", "fix", 75000, True),
    ("feat", "feat", 60000, True),
    ("refactor", "refactor", 55000, True),
    ("docs", "docs", 55000, True),
    ("chore", "chore", 45000, True),
    ("ai", "AI", 90000, True),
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
    ("html", "HTML", 70000, True),
    ("json", "JSON", 85000, True),
    ("yaml", "YAML", 70000, True),
    ("toml", "TOML", 65000, True),
    ("xml", "XML", 55000, True),
    ("sql", "SQL", 70000, True),
    ("sqlite", "SQLite", 65000, True),
    ("redis", "Redis", 60000, True),
    ("http", "HTTP", 75000, True),
    ("https", "HTTPS", 65000, True),
    ("grpc", "gRPC", 55000, True),
    ("tcp", "TCP", 65000, True),
    ("udp", "UDP", 55000, True),
    ("quic", "QUIC", 55000, True),
    ("dns", "DNS", 60000, True),
    ("tls", "TLS", 55000, True),
    ("ssl", "SSL", 55000, True),
    ("url", "URL", 70000, True),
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
    ("ram", "RAM", 65000, True),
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
    ("agent", "Agent", 85000, True),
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
    ("steam", "Steam", 65000, True),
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
    ("javascript", "JavaScript", 70000, True),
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
    ("none", "None", 60000, True),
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
    ("shift", "Shift", 85000, True),
    ("ctrl", "Ctrl", 75000, True),
    ("alt", "Alt", 70000, True),
    ("tab", "Tab", 70000, True),
    ("esc", "Esc", 65000, True),
    ("enter", "Enter", 70000, True),
    ("space", "Space", 70000, True),
    ("backspace", "Backspace", 65000, True),
    ("readme", "README", 70000, True),
    ("license", "LICENSE", 55000, True),
    ("demo", "demo", 75000, True),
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
    ("match", "match", 65000, True),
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
    ("shell", "shell", 70000, True),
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
    ("web", "Web", 65000, True),
    ("webui", "WebUI", 70000, True),
    ("app", "App", 82000, True),
    ("ios", "iOS", 72000, True),
    ("android", "Android", 70000, True),
    ("iphone", "iPhone", 70000, False),
    ("ipad", "iPad", 65000, False),
    ("mac", "Mac", 72000, True),
    ("macbook", "MacBook", 65000, False),
    ("wifi", "WiFi", 65000, False),
    ("pdf", "PDF", 80000, True),
    ("ppt", "PPT", 70000, True),
    ("excel", "Excel", 65000, False),
    ("word", "Word", 65000, False),
    ("markdown", "Markdown", 70000, True),
    ("cool", "cool", 70000, False),
    ("nice", "nice", 65000, False),
    ("good", "good", 70000, False),
    ("ok", "OK", 75000, False),
    ("yes", "yes", 65000, False),
    ("no", "no", 50000, False),
    ("try", "try", 70000, False),
    ("use", "use", 65000, False),
    ("make", "make", 65000, False),
    ("take", "take", 55000, False),
    ("text", "text", 70000, True),
    ("word", "word", 65000, False),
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
    ("dont", "don't", 50000, False),
    ("twice", "twice", 65000, False),
    ("once", "once", 65000, False),
    ("zero", "zero", 65000, False),
    ("one", "one", 60000, False),
    ("two", "two", 60000, False),
    ("true", "true", 65000, True),
    ("false", "false", 65000, True),
    ("alpha", "alpha", 60000, True),
    ("beta", "beta", 60000, True),
    ("nightly", "nightly", 55000, True),
    ("stable", "stable", 65000, True),
    ("preview", "preview", 60000, True),
    ("version", "version", 70000, True),
    ("target", "target", 65000, True),
    ("system", "system", 65000, True),
    ("native", "native", 65000, True),
    ("local", "local", 65000, True),
    ("global", "global", 60000, True),
    ("default", "default", 65000, True),
    ("custom", "custom", 60000, True),
    ("feature", "feature", 65000, True),
    ("features", "features", 60000, True),
    ("option", "option", 60000, True),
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
    ("window", "window", 70000, True),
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
    ("model", "model", 75000, True),
    ("dataset", "dataset", 65000, True),
    ("corpus", "corpus", 60000, True),
    ("vocab", "vocab", 60000, True),
    ("vector", "vector", 65000, True),
    ("matrix", "matrix", 65000, True),
    ("layer", "layer", 65000, True),
    ("gradient", "gradient", 60000, True),
    ("loss", "loss", 65000, True),
    ("epoch", "epoch", 60000, True),
    ("checkpoint", "checkpoint", 60000, True),
    ("inference", "inference", 65000, True),
    ("quantize", "quantize", 55000, True),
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
    ("vector", "vector", 65000, True),
]

# Also ensure critical Chinese technical terms exist with solid weights
TECH_CN_BOOST = [
    ("幂等", ["mi", "deng"], 35000),
    ("幂等的", ["mi", "deng", "de"], 25000),
    ("内存泄漏", ["nei", "cun", "xie", "lou"], 45000),
    ("死锁", ["si", "suo"], 45000),
    ("线程", ["xian", "cheng"], 55000),
    ("多线程", ["duo", "xian", "cheng"], 45000),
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
    ("打包", ["da", "bao"], 65000),
    ("安装包", ["an", "zhuang", "bao"], 65000),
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
    ("我现在", ["wo", "xian", "zai"], 85000),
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
]


def load_english_base():
    """Load ~10k common English words from rime-ice en_dicts if available, plus curated tech terms."""
    en_entries = {}
    # Optional download of rime-ice en.dict.yaml for broad real English coverage
    try:
        en_path = download_file("en.dict.yaml", "en_dicts/en.dict.yaml")
        in_body = False
        count = 0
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
                # Filter out short 2-3 letter ambiguous English words that collide violently with top Mandarin syllables
                # unless explicitly curated in TECH_AND_CLI_WORDS
                if len(key) <= 3:
                    continue
                w = 800
                if len(parts) >= 3:
                    try:
                        w = max(50, int(float(parts[2].strip())))
                    except ValueError:
                        w = 800
                if key not in en_entries or w > en_entries[key][1]:
                    en_entries[key] = (word, min(w, 25000), False)
                count += 1
                if count >= 22000:
                    break
        print(f"[lexicon] loaded {len(en_entries):,} base English words from rime-ice en.dict.yaml")
    except Exception as e:
        print(f"[lexicon] optional en.dict.yaml skipped ({e}), using curated vocabulary")

    for key, surface, weight, is_cli in TECH_AND_CLI_WORDS:
        prev = en_entries.get(key)
        if prev is None or weight >= prev[1]:
            en_entries[key] = (surface, weight, is_cli)

    return en_entries


def load_clean_public_corpus(path: Path):
    """Load strictly leak-free cleaned public multi-domain clauses."""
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


def segment_clause_to_words(clause: str, valid_cn_words: set, en_lower_to_surf: dict):
    """Segment a mixed CN+EN clause into lexicon-aligned word tokens using jieba + English regex."""
    tokens = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9.+-]{1,15}", clause):
        if "\u4e00" <= part[0] <= "\u9fff":
            for w in jieba.cut(part, cut_all=False):
                if w in valid_cn_words:
                    tokens.append(w)
                else:
                    for ch in w:
                        tokens.append(ch)
        else:
            kl = part.lower()
            tokens.append(en_lower_to_surf.get(kl, part))
    return tokens


def build_training_sentences(cn_words, en_entries, word_to_tok, public_tokenized=None):
    """Build real multi-domain public training sequences + curated bilingual/CLI disambiguation probes."""
    rng = random.Random(20261221)
    sentences = []

    if public_tokenized:
        for toks in public_tokenized:
            ids = [word_to_tok.get(w, TOK_UNK_EN if w.isascii() else TOK_UNK_CN) for w in toks]
            if len(ids) >= 2:
                sentences.append(ids)
        print(f"[corpus] added {len(sentences):,} real cleaned public multi-domain training sequences")

    # Group Chinese words by frequency rank for natural collocation sampling
    cn_ranked = [w for w, _ in sorted(cn_words.items(), key=lambda kv: -kv[1]) if w in word_to_tok]
    top_cn = cn_ranked[:3500]
    mid_cn = cn_ranked[3500:] if len(cn_ranked) > 3500 else top_cn
    tech_en = [surf for k, (surf, wt, is_cli) in en_entries.items() if is_cli and surf in word_to_tok]
    common_en = [surf for k, (surf, wt, is_cli) in en_entries.items() if not is_cli and surf in word_to_tok]
    if not common_en:
        common_en = tech_en

    # 1. Explicit high-signal bilingual, homophone-disambiguation, and CLI templates (heavily reinforced)
    gold_patterns = [
        # Homophone disambiguation in tech vs daily contexts
        ["这个", "函数", "是", "幂等", "的"],
        ["保证", "接口", "是", "幂等", "的"],
        ["接口", "需要", "支持", "幂等"],
        ["这个", "API", "是", "幂等", "的"],
        ["检查", "内存泄漏", "和", "死锁"],
        ["定位", "内存泄漏", "问题"],
        ["避免", "多线程", "死锁"],
        ["这个", "线程", "安全", "吗"],
        ["使用", "协程", "降低", "延迟"],
        ["修复", "空指针", "异常"],
        ["指针", "异常"],
        ["捕获", "指针", "异常"],
        ["一场", "大雨"],
        ["下班", "回家"],
        ["打磨", "一下", "UI"],
        ["还是要", "打磨", "一下", "UI"],
        ["可能", "都不是", "很重要"],
        ["单词", "自动补全"],
        ["没有", "补全", "单词", "的", "功能"],
        ["释放", "文件", "句柄"],
        ["这个", "句柄", "没有", "关闭"],
        ["编译", "通过", "了"],
        ["编译", "着色器", "失败"],
        ["修改", "shader", "的", "buffer", "对齐"],
        ["这个", "shader", "的", "buffer", "不对齐"],
        ["我在", "写", "Rust", "和", "shader"],
        ["我在写", "Rust", "代码"],
        ["我在看", "wgpu", "的", "shader"],
        ["我在用", "WezTerm", "和", "komorebi"],
        ["帮我", "加一个", "komorebi", "白名单"],
        ["这个", "PR", "有个", "bug"],
        ["提交", "一个", "PR"],
        ["提交", "一个", "commit"],
        ["修复", "这个", "bug"],
        ["拉取", "最新", "分支"],
        ["合并", "到", "main", "分支"],
        ["回滚", "刚才", "的", "提交"],
        ["打包", "Windows", "安装包"],
        ["上传", "release", "安装包"],
        ["配置", "JSON", "文件"],
        ["解析", "YAML", "配置"],
        ["测试", "输入法", "体验"],
        ["中英混输", "非常", "流畅"],
        ["不需要", "手动切换", "中英文"],
        ["解决", "粘连问题"],
        ["我们", "试试看", "这个", "输入法"],
        ["今天下午", "看看", "代码"],
        ["良好的", "输入体验"],
        ["良好", "的", "习惯"],
        ["两个人", "的", "想法"],
        ["双屏", "显示", "效果", "很好"],
        ["这台", "电脑", "程序", "跑得", "很快"],
        ["另外", "一个", "东西"],
        ["这是", "什么", "问题"],
        ["我现在", "打开", "终端"],
        ["查看", "候选框", "延迟"],
        ["不要", "让我", "按", "Shift"],
        ["不要", "再", "按", "Backspace"],
        ["开启", "热重载", "功能"],
        ["加载", "INT8", "量化", "权重"],
        ["训练", "小模型", "推理", "很快"],
        ["用", "RTX", "显卡", "训练", "模型"],
        ["普通", "核显", "也能", "流畅", "运行"],
        ["验证", "日常", "和", "极端场景"],
        ["达到", "生产级别", "质量"],
        ["创建", "GitHub", "仓库", "保存", "代码", "和", "权重"],
        ["运行", "benchmark", "测试", "latency"],
        ["优化", "memory", "和", "cache"],
        # Pure CLI & English collocations
        ["git", "status"],
        ["git", "diff"],
        ["git", "commit"],
        ["git", "push", "origin", "main"],
        ["git", "pull", "origin", "main"],
        ["git", "checkout", "main"],
        ["git", "branch"],
        ["git", "log"],
        ["git", "stash"],
        ["git", "clone"],
        ["cargo", "test", "release"],
        ["cargo", "run", "release"],
        ["cargo", "build", "release"],
        ["cargo", "check"],
        ["cargo", "clippy"],
        ["docker", "compose", "up"],
        ["docker", "compose", "down"],
        ["docker", "build"],
        ["docker", "ps"],
        ["npm", "run", "build"],
        ["npm", "run", "dev"],
        ["npm", "install"],
        ["pnpm", "install"],
        ["python", "test"],
        ["pytest", "test"],
        ["clang", "build"],
        ["clang", "compiler"],
        ["text", "align"],
        ["main", "branch"],
        ["try", "again"],
        ["hello", "world"],
        ["open", "source"],
        ["local", "model"],
        ["memory", "align"],
        ["string", "format"],
        ["system", "design"],
        ["domain", "name"],
        ["train", "model"],
        ["launch", "app"],
        ["plain", "text"],
        ["read", "write"],
        ["input", "output"],
        ["debug", "mode"],
        ["release", "build"],
    ]

    # Repeat gold patterns cleanly so key technical/bilingual/CLI collocations stay crisp
    gold_reps = 220 if public_tokenized else 400
    for _ in range(gold_reps):
        for pat in gold_patterns:
            toks = [word_to_tok.get(w, TOK_UNK_EN if w.isascii() else TOK_UNK_CN) for w in pat]
            if len(toks) >= 2:
                sentences.append(toks)

    # 2. Compositional Chinese + Mixed Tech sentence templates (small supplement when real public corpus is present)
    subjects = ["我", "我们", "你", "他", "系统", "程序", "引擎", "模型", "输入法", "终端", "代码", "服务", "客户端", "浏览器"]
    verbs_cn = ["写", "看", "用", "修", "改", "测", "跑", "查", "加", "删", "加载", "编译", "提交", "合并", "回滚", "配置", "调试", "部署", "优化", "验证", "支持", "解决", "保存", "上传", "打开", "关闭", "切换"]
    objs_cn = ["代码", "问题", "配置", "文件", "接口", "分支", "仓库", "内存", "线程", "协程", "指针", "句柄", "延迟", "权重", "模型", "词库", "候选框", "白名单", "安装包", "程序", "电脑", "想法", "东西", "功能", "架构", "逻辑", "数据", "缓存", "体验", "状态", "网络", "日志"]
    adjs_cn = ["很好的", "良好的", "极快的", "稳定的", "干净的", "简单的", "复杂的", "正常的", "最新的", "本地的", "原生的", "轻量的", "流畅的", "正确的", "准确的"]
    adverbs = ["现在", "今天", "刚才", "直接", "自动", "完全", "可以", "需要", "已经", "正在", "马上", "先", "再", "不要", "应该", "确实"]
    connectors = ["和", "或者", "但是", "所以", "然后", "而且", "因为", "如果"]

    def tok(w):
        if w in word_to_tok:
            return word_to_tok[w]
        return TOK_UNK_EN if w.isascii() else TOK_UNK_CN

    synth_count = 35000 if public_tokenized else 120000
    for _ in range(synth_count):
        mode = rng.random()
        if mode < 0.42:
            # Natural Chinese sentence
            s = [rng.choice(subjects)]
            if rng.random() < 0.65:
                s.append(rng.choice(adverbs))
            s.append(rng.choice(verbs_cn))
            if rng.random() < 0.45:
                s.append(rng.choice(["这个", "一个", "那个", "新的", "所有"]))
            if rng.random() < 0.35:
                s.append(rng.choice(adjs_cn))
            s.append(rng.choice(objs_cn))
            if rng.random() < 0.35:
                s.append(rng.choice(connectors))
                s.append(rng.choice(verbs_cn))
                s.append(rng.choice(objs_cn))
            if rng.random() < 0.4:
                s.append(rng.choice(["了", "吗", "吧", "的"]))
        elif mode < 0.78:
            # Mixed Chinese + Tech English sentence (core DMIT use-case!)
            en1 = rng.choice(tech_en)
            s = [rng.choice(subjects)]
            if rng.random() < 0.6:
                s.append(rng.choice(adverbs))
            s.append(rng.choice(verbs_cn))
            if rng.random() < 0.5:
                s.append(rng.choice(["这个", "一个", "本地"]))
            s.append(en1)
            if rng.random() < 0.55:
                s.append("的")
                s.append(rng.choice(objs_cn + tech_en))
            if rng.random() < 0.35:
                s.append("和")
                s.append(rng.choice(tech_en))
        elif mode < 0.90:
            # Multi-word English / CLI phrases
            if rng.random() < 0.5:
                head = rng.choice(["git", "cargo", "docker", "npm", "pnpm", "python", "ssh", "curl", "clang"])
                args = rng.sample(tech_en, k=rng.randint(1, 3))
                s = [head] + args
            else:
                pool = tech_en + common_en
                s = [rng.choice(pool) for _ in range(rng.randint(2, 5))]
        else:
            # Broad rime-ice phrase vocabulary sampling so all 16k tokens get rich embeddings
            k_len = rng.randint(3, 6)
            s = [rng.choice(top_cn if rng.random() < 0.7 else mid_cn) for _ in range(k_len)]

        sentences.append([tok(w) for w in s])

    rng.shuffle(sentences)
    return sentences


class SelfNormalizedGRU(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim)
        self.gru = nn.GRU(dim, dim, num_layers=1, batch_first=True)
        self.out = nn.Linear(dim, vocab_size)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.normal_(self.out.weight, std=0.05)
        nn.init.constant_(self.out.bias, -math.log(vocab_size))

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.gru(e)
        logits = self.out(h)
        return logits


def quantize_row_int8(tensor: torch.Tensor):
    arr = tensor.detach().cpu().float().numpy()
    assert arr.ndim == 2
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr / scales[:, None]), -127, 127).astype(np.int8)
    return scales, q


def export_microlm_int8(model: SelfNormalizedGRU, out_path: Path):
    with out_path.open("wb") as f:
        f.write(b"DMITMLM1")
        f.write(struct.pack("<IIIIII", 1, model.vocab_size, model.dim, 0, 0, 0))

        def write_qmat(t: torch.Tensor):
            scales, q = quantize_row_int8(t)
            f.write(scales.tobytes())
            f.write(q.tobytes())

        write_qmat(model.emb.weight)
        write_qmat(model.gru.weight_ih_l0)
        f.write(model.gru.bias_ih_l0.detach().cpu().float().numpy().tobytes())
        write_qmat(model.gru.weight_hh_l0)
        f.write(model.gru.bias_hh_l0.detach().cpu().float().numpy().tobytes())
        write_qmat(model.out.weight)
        f.write(model.out.bias.detach().cpu().float().numpy().tobytes())

    print(f"[export] wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB)")


def export_lexicon(entries, bigrams, out_path: Path):
    # entries: list of (key_bytes, word_bytes, flags, syl_count, log_prob_q8, token_id)
    # Sort strictly by (key_bytes ASC, log_prob_q8 DESC, word_bytes ASC)
    entries.sort(key=lambda e: (e[0], -e[4], e[1]))

    keys_blob = bytearray()
    words_blob = bytearray()
    key_cache = {}
    word_cache = {}

    packed_entries = bytearray()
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

    num_entries = len(packed_entries) // 16

    # Sort bigrams by (prev_tok, next_tok)
    bigrams_sorted = sorted(bigrams.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    packed_bigrams = bytearray()
    for (p_tok, n_tok), bonus_q8 in bigrams_sorted:
        packed_bigrams.extend(
            struct.pack("<HHhH", p_tok, n_tok, max(-32000, min(32000, bonus_q8)), 0)
        )
    num_bigrams = len(bigrams_sorted)

    with out_path.open("wb") as f:
        f.write(b"DMITLEX1")
        f.write(
            struct.pack(
                "<IIIIII",
                1,
                num_entries,
                num_bigrams,
                len(keys_blob),
                len(words_blob),
                0,
            )
        )
        f.write(packed_entries)
        f.write(packed_bigrams)
        f.write(keys_blob)
        f.write(words_blob)

    print(
        f"[export] wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB) "
        f"| entries={num_entries:,} bigrams={num_bigrams:,}"
    )


def main():
    t0 = time.time()
    print(f"[forge] torch={torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[forge] GPU={torch.cuda.get_device_name(0)}")

    # 1. Fetch & parse rime-ice Chinese dictionaries with 8105 standard Simplified filtering
    cn_base_map = {}  # (key, word) -> (syl_count, weight)
    cn_ext_map = {}   # (key, word) -> (syl_count, weight)
    std_8105 = set()

    for fname, url in RIME_FILES:
        p = download_file(fname, url)
        max_len = 1 if fname == "8105.dict.yaml" else 5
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
                if len(key) > 32 or not all(ch in std_8105 for ch in word):
                    continue
                prev = cn_base_map.get((key, word))
                if prev is None or weight > prev[1]:
                    cn_base_map[(key, word)] = (len(syls), weight)
        else:
            for word, syls, weight in parsed:
                key = "".join(syls)
                if len(key) > 32 or len(word) < 2 or not all(ch in std_8105 for ch in word):
                    continue
                prev = cn_ext_map.get((key, word))
                if prev is None or weight > prev[1]:
                    cn_ext_map[(key, word)] = (len(syls), weight)

    # 2. Load English + Tech/CLI vocabulary
    en_entries = load_english_base()
    en_lower_to_surf = {k: surf for k, (surf, _, _) in en_entries.items()}
    print(f"[lexicon] total English/Tech entries: {len(en_entries):,}")

    # 2.5 Empirical calibration using strictly leak-free cleaned public multi-domain corpus!
    public_clauses = load_clean_public_corpus(OUT_DIR / "clean_train_corpus.txt")
    valid_cn_all = {w for (_, w) in cn_base_map} | {w for (_, w) in cn_ext_map} | {w for w, _, _ in TECH_CN_BOOST}
    for w, _, _ in TECH_CN_BOOST:
        jieba.add_word(w, freq=50000)

    corpus_word_counts = collections.Counter()
    public_tokenized = []
    if public_clauses:
        t_seg = time.time()
        for cl in public_clauses:
            toks = segment_clause_to_words(cl, valid_cn_all, en_lower_to_surf)
            if len(toks) >= 2:
                public_tokenized.append(toks)
                corpus_word_counts.update(toks)
        print(
            f"[corpus] segmented {len(public_tokenized):,} real clauses into "
            f"{len(corpus_word_counts):,} unique empirical words in {time.time() - t_seg:.1f}s"
        )

    # Admit ext.dict.yaml ONLY if empirically attested in the cleaned multi-domain public corpus (count >= 2)
    # so fantasy/web-novel noise like "大魔" cannot pollute real candidates!
    cn_map = dict(cn_base_map)
    ext_admitted = 0
    for (key, word), (sc, wt) in cn_ext_map.items():
        emp_c = corpus_word_counts.get(word, 0)
        if not public_clauses or emp_c >= 2:
            prev = cn_map.get((key, word))
            capped_wt = max(min(wt, 25000), emp_c * 350)
            if prev is None or capped_wt > prev[1]:
                cn_map[(key, word)] = (sc, capped_wt)
                ext_admitted += 1
    print(f"[lexicon] empirically cleaned ext.dict.yaml: kept {ext_admitted:,} / {len(cn_ext_map):,} entries")

    # Calibrate English word weights empirically from cleaned public corpus
    # so common words (`document`, `response`, `interface`) outrank obscure words in prefix completion.
    en_emp_counts = collections.Counter()
    for cl in public_clauses:
        for w in re.findall(r"[A-Za-z]{3,16}", cl):
            en_emp_counts[w.lower()] += 1
    for k, (surf, wt, is_cli) in list(en_entries.items()):
        ec = en_emp_counts.get(k, 0)
        if ec > 0:
            en_entries[k] = (surf, max(wt, min(95000, 1200 + ec * 240)), is_cli)

    # Bayesian smoothed calibration blending rime-ice base weights with real multi-domain empirical counts.
    # For polyphone chars/words (`没` mei vs mo, `还` hai vs huan), apportion empirical count by
    # rime-ice reading share so rare readings never steal common readings' frequency!
    word_base_sum = collections.defaultdict(float)
    for (_, word), (_, base_wt) in cn_map.items():
        word_base_sum[word] += float(base_wt)

    total_emp = sum(corpus_word_counts.values()) + 1.0
    total_base = sum(wt for (_, wt) in cn_map.values()) + 1.0
    word_best_weight = {}
    calibrated_cn_map = {}
    for (key, word), (sc, base_wt) in cn_map.items():
        reading_share = float(base_wt) / max(1.0, word_base_sum[word])
        emp_cnt = corpus_word_counts.get(word, 0) * reading_share
        if public_clauses:
            p_emp = (emp_cnt + 0.25 * reading_share) / total_emp
            p_base = (base_wt + 1.0) / total_base
            blended_wt = max(1.0, (0.65 * p_emp + 0.35 * p_base) * total_base)
        else:
            blended_wt = float(base_wt)
        calibrated_cn_map[(key, word)] = (sc, blended_wt)
        if blended_wt > word_best_weight.get(word, 0.0):
            word_best_weight[word] = blended_wt
    cn_map = calibrated_cn_map

    # Boost essential technical & modern daily words
    for word, syls, weight in TECH_CN_BOOST:
        key = "".join(syls)
        prev = cn_map.get((key, word))
        new_w = max(float(weight), prev[1] if prev else 0.0)
        cn_map[(key, word)] = (len(syls), new_w)
        word_best_weight[word] = max(word_best_weight.get(word, 0.0), new_w)

    # Retain all single chars, all everyday 2-char phrases (emp>=1 or base>=25), and top 110k 3-5-char phrases
    single_cn = [(k, w, sc, wt) for (k, w), (sc, wt) in cn_map.items() if len(w) == 1]
    two_char_cn = [
        (k, w, sc, wt)
        for (k, w), (sc, wt) in cn_map.items()
        if len(w) == 2 and (corpus_word_counts.get(w, 0) >= 1 or wt >= 30.0)
    ]
    longer_cn = [(k, w, sc, wt) for (k, w), (sc, wt) in cn_map.items() if len(w) >= 3]
    longer_cn.sort(key=lambda x: -x[3])
    longer_cn = longer_cn[:110000]
    all_cn = single_cn + two_char_cn + longer_cn
    print(f"[lexicon] kept {len(single_cn):,} single chars + {len(two_char_cn):,} 2-char + {len(longer_cn):,} 3-5-char phrases")

    # 3. Assign Micro-LM token IDs (V = 16,384)
    # 0=BOS, 1=UNK_CN, 2=UNK_EN, 3=NUM
    word_to_tok = {}
    next_id = 4

    # First reserve IDs for all curated tech/CLI & top English words (~2,200)
    en_sorted = sorted(en_entries.items(), key=lambda kv: (-int(kv[1][2]), -kv[1][1], kv[0]))
    for key, (surf, wt, is_cli) in en_sorted[:2200]:
        if surf not in word_to_tok and next_id < VOCAB_SIZE:
            word_to_tok[surf] = next_id
            next_id += 1

    # Then all top single Chinese chars (top 5,000) and top Chinese words/tech terms to fill 16,384
    cn_sorted_words = sorted(word_best_weight.items(), key=lambda kv: -kv[1])
    for w, _, _ in TECH_CN_BOOST:
        if w not in word_to_tok and next_id < VOCAB_SIZE:
            word_to_tok[w] = next_id
            next_id += 1
    for w, _ in cn_sorted_words:
        if w not in word_to_tok and next_id < VOCAB_SIZE:
            word_to_tok[w] = next_id
            next_id += 1
    print(f"[vocab] assigned {next_id:,} / {VOCAB_SIZE:,} tokens")

    # 4. Build training sentences & compute clean bigram transition bonuses
    sentences = build_training_sentences(word_best_weight, en_entries, word_to_tok, public_tokenized=public_tokenized)
    print(f"[corpus] generated {len(sentences):,} training sequences")

    bigram_counts = collections.Counter()
    unigram_counts = collections.Counter()
    for seq in sentences:
        prev = TOK_BOS
        for t in seq:
            unigram_counts[t] += 1
            if prev != TOK_UNK_CN and prev != TOK_UNK_EN and t != TOK_UNK_CN and t != TOK_UNK_EN:
                bigram_counts[(prev, t)] += 1
            prev = t

    total_toks = sum(unigram_counts.values()) + 1
    bigrams = {}
    for (p_t, n_t), cnt in bigram_counts.most_common(45000):
        if cnt < 3:
            break
        # Pointwise mutual information style transition bonus (clamped to [0.15, 4.5] nats)
        p_xy = cnt / total_toks
        p_x = (unigram_counts[p_t] + 10) / total_toks
        p_y = (unigram_counts[n_t] + 10) / total_toks
        pmi = math.log(max(1e-9, p_xy / (p_x * p_y)))
        if pmi > 0.15:
            bonus = min(4.5, pmi * 0.55)
            bigrams[(p_t, n_t)] = int(round(bonus * 256.0))

    # 5. Prepare binary lexicon entries with calibrated unigram log-probs
    cn_total_w = sum(wt for _, _, _, wt in all_cn) + 1.0
    lex_entries = []
    for key, word, sc, wt in all_cn:
        # Multi-char phrases get a natural word-cohesion boost so "良好的" beats 3 disconnected single chars
        lp = math.log((wt + 1.0) / cn_total_w)
        if sc >= 2:
            lp += 1.15 * (sc - 1)
        flags = FLAG_CHINESE | (FLAG_MULTI_CHAR if sc >= 2 else 0)
        tok_id = word_to_tok.get(word, TOK_UNK_CN)
        lex_entries.append((key.encode("ascii"), word.encode("utf-8"), flags, sc, int(round(lp * 256.0)), tok_id))

    en_total_w = sum(wt for _, wt, _ in en_entries.values()) + 1.0
    for key, (surf, wt, is_cli) in en_entries.items():
        # Calibrate English log-prob cleanly relative to Chinese syllable length
        lp = math.log((wt + 1.0) / en_total_w) - 1.2
        if is_cli:
            lp += 2.1
        # Length scaling so valid multi-letter English words beat forced multi-char typo pinyin
        lp += 0.45 * min(len(key), 8)
        flags = FLAG_ENGLISH | (FLAG_TECH_CLI if is_cli else 0)
        tok_id = word_to_tok.get(surf, TOK_UNK_EN)
        lex_entries.append((key.encode("ascii"), surf.encode("utf-8"), flags, 0, int(round(lp * 256.0)), tok_id))

    export_lexicon(lex_entries, bigrams, OUT_DIR / "dmit_lexicon.bin")

    # 6. Train Self-Normalized GRU Micro-LM on RTX 5090
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SelfNormalizedGRU(VOCAB_SIZE, MODEL_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    # Pack sequences into fixed-length padded tensors (max_len = 14)
    max_seq = 14
    n_seqs = len(sentences)
    x_arr = np.full((n_seqs, max_seq), TOK_BOS, dtype=np.int64)
    y_arr = np.full((n_seqs, max_seq), -100, dtype=np.int64)
    for i, seq in enumerate(sentences):
        seq = seq[:max_seq]
        prev = TOK_BOS
        for j, t in enumerate(seq):
            x_arr[i, j] = prev
            y_arr[i, j] = t
            prev = t

    split = int(n_seqs * 0.96)
    x_train = torch.from_numpy(x_arr[:split])
    y_train = torch.from_numpy(y_arr[:split])
    x_val = torch.from_numpy(x_arr[split:]).to(device)
    y_val = torch.from_numpy(y_arr[split:]).to(device)

    batch_size = 1024
    epochs = 8
    alpha_sn = 0.15
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-4)

    print(f"[train] training SelfNormalizedGRU(V={VOCAB_SIZE}, D={MODEL_DIM}) on {device} for {epochs} epochs ...")
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(split)
        ep_ce = 0.0
        ep_sn = 0.0
        steps = 0
        for start in range(0, split, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].to(device, non_blocking=True)
            yb = y_train[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)  # [B, T, V]
            flat_logits = logits.reshape(-1, VOCAB_SIZE)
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

            ep_ce += ce_loss.item()
            ep_sn += log_z.abs().mean().item()
            steps += 1

        # Validation
        model.eval()
        with torch.no_grad():
            v_ce = 0.0
            v_logz = 0.0
            v_cnt = 0
            for start in range(0, x_val.size(0), batch_size):
                xb = x_val[start : start + batch_size]
                yb = y_val[start : start + batch_size]
                logits = model(xb).reshape(-1, VOCAB_SIZE)
                fy = yb.reshape(-1)
                mask = fy != -100
                vl = logits[mask]
                vy = fy[mask]
                lz = torch.logsumexp(vl, dim=-1)
                tl = vl.gather(1, vy.unsqueeze(1)).squeeze(1)
                v_ce += (lz - tl).sum().item()
                v_logz += lz.abs().sum().item()
                v_cnt += vy.numel()
        val_ppl = math.exp(min(20.0, v_ce / max(1, v_cnt)))
        val_abs_lz = v_logz / max(1, v_cnt)
        scheduler.step()
        print(
            f"[train] epoch {ep}/{epochs} | train_ce={ep_ce/steps:.3f} | "
            f"val_ppl={val_ppl:.2f} | val_|logZ|={val_abs_lz:.3f}"
        )

    # 7. Verify key semantic disambiguation directly on the trained model before export
    model.eval()
    with torch.no_grad():
        def score_next(ctx_words, cand_word):
            ids = [TOK_BOS] + [word_to_tok.get(w, TOK_UNK_CN) for w in ctx_words]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(inp)[0, -1]
            cid = word_to_tok.get(cand_word, TOK_UNK_CN)
            return logits[cid].item()

        s_mideng = score_next(["这个", "函数", "是"], "幂等")
        s_mideng_alt = score_next(["这个", "函数", "是"], "迷瞪")
        s_git_status = score_next(["git"], "status")
        s_git_cn = score_next(["git"], "是")
        print(
            f"[verify] P(幂等|这个函数是)={s_mideng:.2f} vs P(迷瞪)={s_mideng_alt:.2f} | "
            f"P(status|git)={s_git_status:.2f} vs P(是|git)={s_git_cn:.2f}"
        )

    export_microlm_int8(model, OUT_DIR / "dmit_microlm_int8.bin")
    print(f"[forge] ALL DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
