# DMIT - Don't Make Me Input Twice

> Zero-Shift, rollover-tolerant, sub-millisecond Windows 11 native TSF input method written in Rust.

**DMIT** (*pronounced like "dammit!"*) exists for one reason: stop hitting `Shift` to toggle Chinese/English and stop smashing `Backspace` ten times when fast typing transposes adjacent keys (`liang` -> `laing`) or slips on vowels (`keneengdoubshi` -> `可能都不是`).

No cloud uploads. No floating status-bar clutter. No bloated LLM jitter. Just pure typing feel.

## Quick Start

### Install (Windows 11 x64 Pre-release)

Download `dmit_0.1.0-alpha.2_x64-setup.exe` from [Releases](../../releases) and run it (Administrator required once to register the 64-bit TSF COM processor and UWP read permissions).

- Select **DMIT (Don't Make Me Input Twice)** via `Win + Space`.
- Or open **DMIT Workbench** from the Start Menu to test typing, inspect microsecond latency, and verify behavior immediately.

### Build & Verify From Source

```powershell
# Run repo-wide style lint (forbids middle dot and em-dash everywhere)
.\scripts\lint.ps1

# Run full workspace tests (lint + unit + everyday/extreme verification + live COM DLL test)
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
| `Tab` / `Up` `Down` `Left` `Right` | Cycle candidates |
| `Esc` | Cancel composition |
| `Ctrl + ;` | In-place flip last commit between decoded Chinese and raw ASCII ("后悔药") |

## License

MIT-NC (Non-Commercial) - see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
