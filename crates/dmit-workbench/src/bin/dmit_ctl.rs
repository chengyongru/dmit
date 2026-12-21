//! Ultra-fast (<3ms), zero-console-flash DMIT mode controller (`dmit-ctl.exe`).
//! Drop-in compatible with `im-select` (`1033` = Passthrough / Vim Normal mode,
//! `2052` = Zero-Shift Bilingual / Vim Insert mode) and scoped per top-level window so
//! Vim Normal mode never disables Chinese input in WeChat or other windows.

#![windows_subsystem = "windows"]

use dmit_core::ipc_mode::{
    ModeTable, GLOBAL_BILINGUAL, GLOBAL_NONE, GLOBAL_PASSTHROUGH, IPC_MODE_SIZE, IPC_SHM_NAME,
    IPC_STATE_FILENAME, MODE_BILINGUAL, MODE_PASSTHROUGH,
};
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, HWND, INVALID_HANDLE_VALUE};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, GetFileType, ReadFile, SetFilePointer, WriteFile, FILE_ATTRIBUTE_NORMAL,
    FILE_BEGIN, FILE_GENERIC_READ, FILE_GENERIC_WRITE, FILE_SHARE_DELETE, FILE_SHARE_READ,
    FILE_SHARE_WRITE, FILE_TYPE_UNKNOWN, OPEN_ALWAYS, OPEN_EXISTING,
};
use windows::Win32::System::Console::{
    AttachConsole, FreeConsole, GetStdHandle, WriteConsoleW, ATTACH_PARENT_PROCESS,
    STD_OUTPUT_HANDLE,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
    PAGE_READWRITE,
};
use windows::Win32::System::SystemInformation::GetTickCount64;
use windows::Win32::UI::WindowsAndMessaging::{
    GetAncestor, GetForegroundWindow, IsWindow, GA_ROOT,
};

fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn current_boot_id() -> u64 {
    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let uptime_secs = unsafe { GetTickCount64() / 1000 };
    unix_secs.saturating_sub(uptime_secs) / 60
}

fn current_root_hwnd() -> u64 {
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return 0;
        }
        let root = GetAncestor(fg, GA_ROOT);
        if !root.0.is_null() {
            root.0 as usize as u64
        } else {
            fg.0 as usize as u64
        }
    }
}

fn resolve_target_hwnd(explicit: Option<u64>) -> u64 {
    match explicit {
        Some(0) => 0,
        Some(h) => unsafe {
            let hw = HWND(h as usize as *mut c_void);
            if IsWindow(Some(hw)).as_bool() {
                let root = GetAncestor(hw, GA_ROOT);
                if !root.0.is_null() {
                    return root.0 as usize as u64;
                }
            }
            h
        },
        None => current_root_hwnd(),
    }
}

/// Resolve the UWP-readable IPC state file in the exact same priority order as `mode_bridge.rs`:
///   1. `DMIT_DATA_DIR` env var -> `<dir>\dmit_mode.state`
///   2. `%ProgramData%\DMIT\dmit_mode.state` if `%ProgramData%\DMIT` exists
///   3. `<exe_dir>\data\dmit_mode.state` (portable fallback)
fn locate_state_file() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("DMIT_DATA_DIR") {
        if !env_dir.is_empty() {
            let p = PathBuf::from(env_dir);
            if p.exists() {
                return Some(p.join(IPC_STATE_FILENAME));
            }
        }
    }
    if let Ok(prog_data) =
        std::env::var("ProgramData").or_else(|_| std::env::var("ALLUSERSPROFILE"))
    {
        if !prog_data.is_empty() {
            let d = PathBuf::from(prog_data).join("DMIT");
            if d.exists() {
                return Some(d.join(IPC_STATE_FILENAME));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for dir in [
                parent.join("data"),
                parent.join("..\\..\\data"),
                parent.join("..\\..\\..\\data"),
            ] {
                if dir.exists() {
                    return Some(dir.join(IPC_STATE_FILENAME));
                }
            }
            return Some(parent.join(IPC_STATE_FILENAME));
        }
    }
    None
}

fn read_shm() -> Option<ModeTable> {
    let name = wide_null(IPC_SHM_NAME);
    unsafe {
        let hmap = OpenFileMappingW(FILE_MAP_ALL_ACCESS.0, false, PCWSTR(name.as_ptr())).ok()?;
        let view = MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, IPC_MODE_SIZE);
        let res = if !view.Value.is_null() {
            let slice = std::slice::from_raw_parts(view.Value as *const u8, IPC_MODE_SIZE);
            let parsed = ModeTable::from_bytes(slice);
            let _ = UnmapViewOfFile(view);
            parsed
        } else {
            None
        };
        let _ = CloseHandle(hmap);
        res
    }
}

fn write_shm(raw: &[u8; IPC_MODE_SIZE]) {
    let name = wide_null(IPC_SHM_NAME);
    unsafe {
        let hmap = OpenFileMappingW(FILE_MAP_ALL_ACCESS.0, false, PCWSTR(name.as_ptr()))
            .or_else(|_| {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    None,
                    PAGE_READWRITE,
                    0,
                    IPC_MODE_SIZE as u32,
                    PCWSTR(name.as_ptr()),
                )
            });
        if let Ok(hmap) = hmap {
            let view = MapViewOfFile(hmap, FILE_MAP_ALL_ACCESS, 0, 0, IPC_MODE_SIZE);
            if !view.Value.is_null() {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), view.Value as *mut u8, IPC_MODE_SIZE);
                let _ = UnmapViewOfFile(view);
            }
            let _ = CloseHandle(hmap);
        }
    }
}

fn read_state_file(path: &Path) -> Option<ModeTable> {
    let wpath = wide_null(&path.to_string_lossy());
    unsafe {
        let hfile = CreateFileW(
            PCWSTR(wpath.as_ptr()),
            FILE_GENERIC_READ.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        .ok()?;
        let mut buf = [0u8; IPC_MODE_SIZE];
        let mut got = 0u32;
        let ok = ReadFile(hfile, Some(&mut buf), Some(&mut got), None).is_ok();
        let _ = CloseHandle(hfile);
        if ok && (got as usize) >= IPC_MODE_SIZE {
            ModeTable::from_bytes(&buf)
        } else {
            None
        }
    }
}

fn write_state_file(path: &Path, raw: &[u8; IPC_MODE_SIZE]) {
    let wpath = wide_null(&path.to_string_lossy());
    unsafe {
        // Open in-place with full sharing so UWP readers (Windows Terminal) never hit lock conflicts
        // and inherited `ALL APPLICATION PACKAGES:(RX)` permissions remain intact.
        if let Ok(hfile) = CreateFileW(
            PCWSTR(wpath.as_ptr()),
            FILE_GENERIC_WRITE.0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            None,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            None,
        ) {
            let _ = SetFilePointer(hfile, 0, None, FILE_BEGIN);
            let mut written = 0u32;
            let _ = WriteFile(hfile, Some(raw.as_slice()), Some(&mut written), None);
            let _ = CloseHandle(hfile);
        }
    }
}

fn load_table(state_file: Option<&Path>) -> ModeTable {
    let shm_tbl = read_shm();
    let file_tbl = state_file.and_then(read_state_file);
    let mut tbl = match (shm_tbl, file_tbl) {
        (Some(a), Some(b)) => {
            if a.seq >= b.seq {
                a
            } else {
                b
            }
        }
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => ModeTable::default(),
    };
    tbl.sanitize_boot_id(current_boot_id());
    tbl
}

fn prune_dead_windows(tbl: &mut ModeTable) {
    tbl.prune_windows(|h| unsafe { IsWindow(Some(HWND(h as usize as *mut c_void))).as_bool() });
}

fn save_table(tbl: &mut ModeTable, state_file: Option<&Path>) {
    tbl.sanitize_boot_id(current_boot_id());
    let raw = tbl.to_bytes();
    write_shm(&raw);
    if let Some(p) = state_file {
        write_state_file(p, &raw);
    }
}

/// Write a single line to stdout with zero console flash:
/// - When stdout is piped/redirected (Vim/Neovim/VSCodeVim/scripts), writes directly and NEVER calls `AttachConsole`.
/// - When run interactively in PowerShell/CMD with no inherited stdout handle, attaches to parent console transiently.
fn write_stdout_line(s: &str) {
    unsafe {
        let has_valid_stdout = match GetStdHandle(STD_OUTPUT_HANDLE) {
            Ok(h) if !h.is_invalid() => GetFileType(h) != FILE_TYPE_UNKNOWN,
            _ => false,
        };
        if has_valid_stdout {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{s}");
            let _ = out.flush();
            return;
        }
        if AttachConsole(ATTACH_PARENT_PROCESS).is_ok() {
            if let Ok(h) = GetStdHandle(STD_OUTPUT_HANDLE) {
                if !h.is_invalid() {
                    let line = format!("{s}\r\n");
                    let wide: Vec<u16> = line.encode_utf16().collect();
                    let mut written = 0u32;
                    if WriteConsoleW(h, &wide, Some(&mut written), None).is_err() {
                        let bytes = line.as_bytes();
                        let _ = WriteFile(h, Some(bytes), Some(&mut written), None);
                    }
                }
            }
            let _ = FreeConsole();
        }
    }
}

fn parse_hwnd_arg(s: &str) -> Option<u64> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u64>().ok()
    }
}

fn parse_mode_arg(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "1033" | "en" | "eng" | "english" | "off" | "0" | "normal" | "passthrough" | "ascii" => {
            Some(MODE_PASSTHROUGH)
        }
        "2052" | "cn" | "zh" | "chinese" | "on" | "1" | "insert" | "bilingual" | "dmit" => {
            Some(MODE_BILINGUAL)
        }
        _ => None,
    }
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut hwnd_override: Option<u64> = None;
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        let a = &raw_args[i];
        if a == "--hwnd" {
            let Some(val) = raw_args.get(i + 1) else {
                return;
            };
            let Some(parsed) = parse_hwnd_arg(val) else {
                return;
            };
            hwnd_override = Some(parsed);
            i += 2;
            continue;
        } else if let Some(val) = a.strip_prefix("--hwnd=") {
            let Some(parsed) = parse_hwnd_arg(val) else {
                return;
            };
            hwnd_override = Some(parsed);
            i += 1;
            continue;
        }
        args.push(a.clone());
        i += 1;
    }

    let state_file = locate_state_file();
    let hwnd = resolve_target_hwnd(hwnd_override);

    // No args or `status`: print `1033` (passthrough) or `2052` (bilingual) for im-select compatibility.
    if args.is_empty() || args[0].eq_ignore_ascii_case("status") {
        let tbl = load_table(state_file.as_deref());
        let code = if tbl.is_passthrough_for(hwnd) {
            "1033"
        } else {
            "2052"
        };
        write_stdout_line(code);
        return;
    }

    if args[0].eq_ignore_ascii_case("clear") || args[0].eq_ignore_ascii_case("reset") {
        let mut tbl = load_table(state_file.as_deref());
        tbl.clear_all();
        save_table(&mut tbl, state_file.as_deref());
        write_stdout_line("2052");
        return;
    }

    if args[0] == "--global" {
        let mut tbl = load_table(state_file.as_deref());
        prune_dead_windows(&mut tbl);
        let val = args.get(1).map(|s| s.as_str()).unwrap_or("auto");
        match val.to_ascii_lowercase().as_str() {
            "auto" | "clear" | "none" => tbl.set_global_mode(GLOBAL_NONE),
            other => match parse_mode_arg(other) {
                Some(MODE_PASSTHROUGH) => tbl.set_global_mode(GLOBAL_PASSTHROUGH),
                Some(MODE_BILINGUAL) => tbl.set_global_mode(GLOBAL_BILINGUAL),
                _ => return,
            },
        }
        save_table(&mut tbl, state_file.as_deref());
        return;
    }

    if args[0].eq_ignore_ascii_case("toggle") {
        let mut tbl = load_table(state_file.as_deref());
        prune_dead_windows(&mut tbl);
        let next = if tbl.is_passthrough_for(hwnd) {
            MODE_BILINGUAL
        } else {
            MODE_PASSTHROUGH
        };
        tbl.set_window_mode(hwnd, next);
        save_table(&mut tbl, state_file.as_deref());
        write_stdout_line(if next == MODE_PASSTHROUGH { "1033" } else { "2052" });
        return;
    }

    if let Some(mode) = parse_mode_arg(&args[0]) {
        let mut tbl = load_table(state_file.as_deref());
        prune_dead_windows(&mut tbl);
        tbl.set_window_mode(hwnd, mode);
        save_table(&mut tbl, state_file.as_deref());
    }
}
