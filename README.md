# DMIT — Don't Make Me Input Twice

> Zero-Shift, rollover-tolerant, sub-millisecond Windows 11 native TSF input method written in Rust.

**DMIT** (*pronounced like "dammit!"*) exists for one reason: stop hitting `Shift` to toggle Chinese/English and stop smashing `Backspace` ten times when fast typing transposes adjacent keys (`liang` → `laing`).

No cloud uploads. No floating status-bar clutter. No bloated LLM jitter. Just pure typing feel.

## Core Design (First-Principles Hybrid Engine)

1. **Layer 1 — Deterministic FST + Biomechanical Rollover Automaton (`< 0.15 ms`)**
   - Full Pinyin (`全拼`) over ~415 canonical syllables with precomputed cross-hand rollover transposition edges (`laing → liang`, `shaung → shuang`, `xaing → xiang`, `zhagn → zhang`, `chegn → cheng`, `dain → dian`, `sehn → shen`, `zeh → zhe`).
   - Unified co-axial Chinese + English + CLI/code DAG: type `wozaixierustheshader`, `zhegepryougebug`, `git status`, `cargo test --release`, `foo_bar.rs`, or `3.14` without ever pressing `Shift`.
   - Zero-intercept passthrough for uppercase starts, digits, and leading code symbols (`:wq`, `/search`, `--help`, `3.14`).
2. **Layer 2 — Pure-Rust INT8 Self-Normalized GRU Micro-LM (`data/dmit_microlm_int8.bin`)**
   - Trained with Self-Normalized Cross-Entropy ($\mathcal{L}_{\text{CE}} + \alpha (\log Z)^2$) so scoring a candidate edge takes a single 192-element INT8 dot product (`~1 µs`) on CPU with zero external runtime DLLs.
   - Resolves technical & bilingual homophone context (`这个函数是幂等的` vs `迷瞪`, `内存泄漏和死锁`, `git status`).
3. **1-Key Undo / In-Place Re-decode (`Ctrl + ;`, "后悔药")**
   - Accidentally committed raw `woxianzai` or Chinese `输入` when you wanted `shuru`? Press `Ctrl + ;` once to flip the previous commit in-place via `ITfEditSession`.
4. **Native Windows 11 TSF + DWM Rounded Dark Popup**
   - Panic-guarded COM DLL (`dmit_tsf.dll`) with OS shared read-only `MapViewOfFile` memory mapping across processes and `WS_EX_NOACTIVATE` non-focus-stealing candidate window.
   - Registers `GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT` for Windows 11 Terminal, Notepad, browsers, and Win32/Electron apps.

## Quick Start

### Install (Windows 11 x64 Pre-release)

Download `dmit_0.1.0-alpha.1_x64-setup.exe` from [Releases](../../releases) and run it (Administrator required once to register the 64-bit TSF COM processor and UWP read permissions).

- Select **DMIT (Don't Make Me Input Twice)** via `Win + Space`.
- Or open **DMIT Workbench** from the Start Menu to test typing, inspect microsecond latency, and verify behavior immediately.

### Build & Verify From Source

```powershell
# Run full workspace tests (unit + everyday/extreme verification + live COM DLL test)
cargo test --release --workspace

# Run standalone production verification & latency benchmark
cargo run --release -p dmit-workbench -- --verify-production

# Launch interactive typing workbench
cargo run --release -p dmit-workbench

# Build Inno Setup 6 installer into dist/
.\scripts\build_installer.ps1
```

## Key Shortcuts

| Key | Behavior |
| --- | --- |
| `a-z` | Start zero-Shift unified composition |
| `Space` / `1-5` | Commit active / numbered candidate (auto-appends space for ASCII/CLI words) |
| `Enter` | Always commit exact verbatim ASCII |
| `Tab` / `↑` `↓` `←` `→` | Cycle candidates |
| `Esc` | Cancel composition |
| `Ctrl + ;` | In-place flip last commit between decoded Chinese and raw ASCII ("后悔药") |

## License

MIT — see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
