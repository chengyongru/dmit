# DMIT - Don't Make Me Input Twice

> Zero-Shift, rollover-tolerant, sub-millisecond Windows 11 native TSF input method written in Rust.

**DMIT** (*pronounced like "dammit!"*) exists for one reason: stop hitting `Shift` to toggle Chinese/English and stop smashing `Backspace` ten times when fast typing transposes adjacent keys (`liang` -> `laing`) or slips on vowels (`keneengdoubshi` -> `可能都不是`).

No cloud uploads. No floating status-bar clutter. No bloated LLM jitter. Just pure typing feel.

## Quick Start

### Install (Windows 11 x64 Pre-release)

Download `dmit_0.1.0-alpha.6_x64-setup.exe` from [Releases](../../releases) and run it (Administrator required once to register both 64-bit and 32-bit WOW64 TSF COM processors and UWP read permissions).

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
| `a-z` | Start zero-Shift unified composition (full pinyin, mixed CN/EN, and initial-letter 简拼 like `hhhh`, `wsm`, `bzd`) |
| `Space` / `1-5` / Click pill | Commit active, numbered, or clicked candidate |
| `Enter` | Always commit exact verbatim ASCII |
| `Tab` / `Shift + Tab` / Arrow keys | Cycle candidates forward / backward (`Home` / `End` jump to first / last) |
| `PageUp` / `PageDown` / `-` / `=` / Mouse wheel | Flip candidate pages (or click page arrows) |
| `Esc` | Cancel composition |
| `Ctrl + ;` | In-place flip last commit between decoded Chinese and raw ASCII ("后悔药") |

## Vim / Neovim / VSCodeVim Integration (Zero-Shift Normal/Insert Bridge)

DMIT ships with `dmit-ctl.exe`, a zero-flash (<3 ms) `im-select`-compatible controller scoped **per top-level window** (`1033` = 100% Passthrough for Normal mode, `2052` = Zero-Shift Bilingual for Insert mode). Putting Vim in Normal mode never affects Chinese input in other apps like WeChat.

**VSCode / Cursor / Antigravity (`settings.json` with VSCodeVim):**
```json
{
  "vim.autoSwitchInputMethod.enable": true,
  "vim.autoSwitchInputMethod.defaultIM": "1033",
  "vim.autoSwitchInputMethod.obtainIMCmd": "C:\\Program Files\\DMIT\\dmit-ctl.exe",
  "vim.autoSwitchInputMethod.switchIMCmd": "C:\\Program Files\\DMIT\\dmit-ctl.exe {im}"
}
```

**Neovim (`init.lua`):**
```lua
local dmit_ctl = vim.fn.has("wsl") == 1
  and "/mnt/c/Program Files/DMIT/dmit-ctl.exe"
  or "C:/Program Files/DMIT/dmit-ctl.exe"
local grp = vim.api.nvim_create_augroup("DmitIme", { clear = true })
vim.api.nvim_create_autocmd({ "VimEnter", "InsertLeave" }, {
  group = grp,
  callback = function() vim.system({ dmit_ctl, "1033" }) end,
})
vim.api.nvim_create_autocmd("FocusGained", {
  group = grp,
  callback = function()
    local m = vim.fn.mode():sub(1, 1)
    if m ~= "i" and m ~= "R" and m ~= "t" then
      vim.system({ dmit_ctl, "1033" })
    else
      vim.system({ dmit_ctl, "2052" })
    end
  end,
})
vim.api.nvim_create_autocmd({ "InsertEnter", "FocusLost", "VimLeave" }, {
  group = grp,
  callback = function() vim.system({ dmit_ctl, "2052" }) end,
})
```

> **Tip / Recovery:** Run `dmit-ctl clear` (or `dmit-ctl reset`) at any time to clear all per-window and global passthrough overrides and instantly restore Zero-Shift Bilingual (`2052`) everywhere (for example if an editor exits unexpectedly without firing `VimLeave`). Plugins can also pass `--hwnd <decimal_or_0xhex>` (e.g. `dmit-ctl --hwnd 0x12340 1033`) to target a specific window without focus races.

## License

MITNC-1.0 (MIT + NO CLAUDE) - see [LICENSE](./LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
