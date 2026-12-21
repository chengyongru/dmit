//! Standard Windows TSF conversion-mode compartments (`OPENCLOSE` / `CONVERSION`) +
//! lock-free per-window IPC bridge (`Local\DMIT_MODE_SHM_V1` for Win32/Electron,
//! `dmit_mode.state` fallback for UWP AppContainer hosts like Windows Terminal).

use dmit_core::ipc_mode::{ModeTable, IPC_MODE_SIZE, IPC_SHM_NAME, IPC_STATE_FILENAME};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows::Win32::Security::{GetTokenInformation, TokenIsAppContainer, TOKEN_QUERY};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, ReadFile, FILE_ATTRIBUTE_NORMAL, FILE_GENERIC_READ, FILE_SHARE_DELETE,
    FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, FILE_MAP_READ,
    FILE_MAP_WRITE, PAGE_READWRITE,
};
use windows::Win32::System::SystemInformation::GetTickCount64;
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows::Win32::System::Variant::{VARIANT, VT_I4, VT_INT, VT_UI4, VT_UINT};
use windows::Win32::UI::TextServices::{ITfCompartmentMgr, ITfThreadMgr};
use windows::Win32::UI::WindowsAndMessaging::{GetAncestor, GetForegroundWindow, GA_ROOT};
use windows_core::{Interface, GUID};

/// Standard Windows TSF `GUID_COMPARTMENT_KEYBOARD_OPENCLOSE`
const GUID_COMPARTMENT_KEYBOARD_OPENCLOSE: GUID =
    GUID::from_u128(0x58273aad_01bb_4164_95c6_755ba0b5162d);

/// Standard Windows TSF `GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION`
const GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION: GUID =
    GUID::from_u128(0xccf05dd8_4a87_11d7_a6e2_00065b84435c);

const TF_CONVERSIONMODE_NATIVE: i32 = 0x0001;

fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Detect once whether the host process runs inside a UWP AppContainer (e.g. Windows Terminal).
fn is_appcontainer() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| unsafe {
        let mut token = HANDLE::default();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() {
            return false;
        }
        let mut is_ac: u32 = 0;
        let mut ret_len: u32 = 0;
        let ok = GetTokenInformation(
            token,
            TokenIsAppContainer,
            Some((&mut is_ac as *mut u32).cast::<c_void>()),
            std::mem::size_of::<u32>() as u32,
            &mut ret_len,
        )
        .is_ok();
        let _ = CloseHandle(token);
        ok && is_ac != 0
    })
}

/// Stable OS boot identifier (`(SystemTime::now() - GetTickCount64())` rounded to 60s buckets)
/// so both `dmit-tsf` and `dmit-ctl` agree on the current boot and ignore pre-reboot stale HWNDs.
pub fn current_boot_id() -> u64 {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let uptime_ms = unsafe { GetTickCount64() };
    let boot_secs = now_ms.saturating_sub(uptime_ms) / 1000;
    (boot_secs / 60).max(1)
}

/// Clear pre-reboot stale slots while tolerating +/-1 bucket rounding jitter across processes.
fn sanitize_for_current_boot(tbl: &mut ModeTable) {
    let cur_min = current_boot_id();
    if tbl.boot_id == 0 {
        return;
    }
    let matches_boot = if tbl.boot_id >= 1_000_000_000_000 {
        tbl.boot_id.abs_diff(cur_min.saturating_mul(60_000)) <= 60_000
    } else if tbl.boot_id >= 100_000_000 {
        tbl.boot_id.abs_diff(cur_min.saturating_mul(60)) <= 60
    } else {
        tbl.boot_id.abs_diff(cur_min) <= 1
    };
    if !matches_boot {
        tbl.sanitize_boot_id(cur_min);
    }
}

/// Top-level root HWND of the currently focused foreground window.
pub fn current_root_hwnd() -> u64 {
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

struct ShmView {
    ptr: *const u8,
    _handle: isize,
}

unsafe impl Send for ShmView {}
unsafe impl Sync for ShmView {}

/// Process-lifetime Win32 named shared-memory mapping (`Local\DMIT_MODE_SHM_V1`) for ~50ns reads.
/// Opens existing mappings with `FILE_MAP_READ` (never `FILE_MAP_ALL_ACCESS`) so an elevated
/// Admin process never blocks Medium-integrity readers with `ERROR_ACCESS_DENIED`, and never
/// caches permanent `None` on failure so callers fall back cleanly to `read_state_file`.
fn get_or_init_shm(state_file: Option<&Path>) -> Option<&'static ShmView> {
    if is_appcontainer() {
        return None;
    }
    static SHM: OnceLock<ShmView> = OnceLock::new();
    if let Some(view) = SHM.get() {
        return Some(view);
    }

    unsafe {
        let name = wide_null(IPC_SHM_NAME);
        let (hmap, created_fresh) =
            match OpenFileMappingW(FILE_MAP_READ.0, false, PCWSTR(name.as_ptr())) {
                Ok(h) => (h, false),
                Err(_) => {
                    if GetLastError() != ERROR_FILE_NOT_FOUND {
                        return None;
                    }
                    let Ok(h) = CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        None,
                        PAGE_READWRITE,
                        0,
                        IPC_MODE_SIZE as u32,
                        PCWSTR(name.as_ptr()),
                    ) else {
                        return None;
                    };
                    let already = GetLastError() == ERROR_ALREADY_EXISTS;
                    (h, !already)
                }
            };

        if created_fresh {
            // Seed brand-new SHM section from disk state file (sanitized for current boot).
            let wr_view = MapViewOfFile(hmap, FILE_MAP_WRITE, 0, 0, IPC_MODE_SIZE);
            if !wr_view.Value.is_null() {
                let mut tbl = state_file.and_then(read_state_file).unwrap_or_default();
                sanitize_for_current_boot(&mut tbl);
                if tbl.boot_id == 0 {
                    tbl.boot_id = current_boot_id();
                }
                let seed = tbl.to_bytes();
                std::ptr::copy_nonoverlapping(
                    seed.as_ptr(),
                    wr_view.Value as *mut u8,
                    IPC_MODE_SIZE,
                );
                let _ = UnmapViewOfFile(wr_view);
            }
        }

        let ro_view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, IPC_MODE_SIZE);
        if ro_view.Value.is_null() {
            let _ = CloseHandle(hmap);
            return None;
        }

        let candidate = ShmView {
            ptr: ro_view.Value as *const u8,
            _handle: hmap.0 as isize,
        };
        if SHM.set(candidate).is_err() {
            let _ = UnmapViewOfFile(ro_view);
            let _ = CloseHandle(hmap);
        }
        SHM.get()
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
        let mut read_bytes = 0u32;
        let ok = ReadFile(hfile, Some(&mut buf), Some(&mut read_bytes), None).is_ok();
        let _ = CloseHandle(hfile);
        if ok && (read_bytes as usize) >= IPC_MODE_SIZE {
            ModeTable::from_bytes(&buf)
        } else {
            None
        }
    }
}

/// State file lookup order:
///   1. `DMIT_DATA_DIR` env var -> `<dir>\dmit_mode.state` (keeps unit tests isolated)
///   2. `%ProgramData%\DMIT\dmit_mode.state` when `%ProgramData%\DMIT` exists (shared,
///      user-writable, and AppContainer-readable even when installed under Program Files)
///   3. `crate::locate_data_dir().join("dmit_mode.state")` (portable installation fallback)
pub fn default_state_file_path() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("DMIT_DATA_DIR") {
        if !env_dir.is_empty() {
            return Some(PathBuf::from(env_dir).join(IPC_STATE_FILENAME));
        }
    }
    if let Ok(pd) = std::env::var("ProgramData") {
        if !pd.is_empty() {
            let dmit_pd = PathBuf::from(pd).join("DMIT");
            if dmit_pd.is_dir() {
                return Some(dmit_pd.join(IPC_STATE_FILENAME));
            }
        }
    }
    crate::locate_data_dir().map(|d| d.join(IPC_STATE_FILENAME))
}

/// Strictly extract an integer value from a TSF compartment `VARIANT`.
/// IMPORTANT: `i32::try_from(&VARIANT)` in `windows-rs` calls `VariantToInt32`, which coerces
/// `VT_EMPTY` (uninitialized compartment) into `Ok(0)`! Treating `VT_EMPTY` as `0` would make
/// every freshly activated window appear closed/alphanumeric and permanently block Chinese input.
fn variant_to_strict_i32(v: &VARIANT) -> Option<i32> {
    if v.is_empty() {
        return None;
    }
    match v.vt() {
        VT_I4 | VT_INT | VT_UI4 | VT_UINT => i32::try_from(v).ok(),
        _ => None,
    }
}

/// Initialize standard Windows TSF Open/Close & Conversion compartments on TIP activation
/// so every newly opened window starts in Zero-Shift Bilingual (Open + Native) mode and
/// external switchers (`im-select`, `VSCodeVim`, `gvim`, `IdeaVim`) see valid Native state.
pub fn init_tsf_compartments(tm: &ITfThreadMgr, tid: u32) {
    unsafe {
        let Ok(cmgr) = tm.cast::<ITfCompartmentMgr>() else {
            return;
        };
        for (guid, default_val) in [
            (&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, 1i32),
            (
                &GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION,
                TF_CONVERSIONMODE_NATIVE,
            ),
        ] {
            if let Ok(comp) = cmgr.GetCompartment(guid) {
                let v = VARIANT::from(default_val);
                let _ = comp.SetValue(tid, &v);
            }
        }
    }
}

/// Read standard Windows TSF `OPENCLOSE` / `CONVERSION` compartments.
/// Returns `true` ONLY when the host app or Windows explicitly set this thread to Closed (`0`)
/// or non-Native Alpha (`(conv & TF_CONVERSIONMODE_NATIVE) == 0`). Uninitialized (`VT_EMPTY`)
/// compartments always default to `false` (Zero-Shift Bilingual).
pub fn is_tsf_compartment_passthrough(tm: &ITfThreadMgr) -> bool {
    unsafe {
        let Ok(cmgr) = tm.cast::<ITfCompartmentMgr>() else {
            return false;
        };
        if let Ok(comp) = cmgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE) {
            if let Ok(v) = comp.GetValue() {
                if let Some(open) = variant_to_strict_i32(&v) {
                    if open == 0 {
                        return true;
                    }
                }
            }
        }
        if let Ok(comp) = cmgr.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_INPUTMODE_CONVERSION) {
            if let Ok(v) = comp.GetValue() {
                if let Some(conv) = variant_to_strict_i32(&v) {
                    if (conv & TF_CONVERSIONMODE_NATIVE) == 0 {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Unified zero-overhead passthrough check combining:
///   1. Standard Windows TSF compartments (`OPENCLOSE` / `CONVERSIONMODE`), and
///   2. Per-window IPC bridge (`Local\DMIT_MODE_SHM_V1` for Win32/Electron, `dmit_mode.state` for UWP).
pub fn is_passthrough_active(tm: Option<&ITfThreadMgr>, state_file: Option<&Path>) -> bool {
    if let Some(thread_mgr) = tm {
        if is_tsf_compartment_passthrough(thread_mgr) {
            return true;
        }
    }

    let hwnd = current_root_hwnd();
    if let Some(shm) = get_or_init_shm(state_file) {
        let mut copy = [0u8; IPC_MODE_SIZE];
        unsafe {
            std::ptr::copy_nonoverlapping(shm.ptr, copy.as_mut_ptr(), IPC_MODE_SIZE);
        }
        if let Some(mut tbl) = ModeTable::from_bytes(&copy) {
            sanitize_for_current_boot(&mut tbl);
            return tbl.is_passthrough_for(hwnd);
        }
    }

    if let Some(path) = state_file {
        if let Some(mut tbl) = read_state_file(path) {
            sanitize_for_current_boot(&mut tbl);
            return tbl.is_passthrough_for(hwnd);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use dmit_core::ipc_mode::MODE_PASSTHROUGH;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::TextServices::CLSID_TF_ThreadMgr;

    #[test]
    fn empty_variant_never_triggers_passthrough_zero() {
        // Regression test: `VariantToInt32(&VT_EMPTY)` returns `Ok(0)` in Win32 PropSys,
        // which previously made every newly opened window appear closed/alphanumeric!
        let empty = VARIANT::default();
        assert_eq!(variant_to_strict_i32(&empty), None);
        assert_eq!(variant_to_strict_i32(&VARIANT::from(0i32)), Some(0));
        assert_eq!(variant_to_strict_i32(&VARIANT::from(1i32)), Some(1));
    }

    #[test]
    fn boot_id_sanitization_rejects_stale_prereboot_slots() {
        let cur = current_boot_id();
        assert!(cur > 0);

        let mut same_boot = ModeTable::default();
        same_boot.boot_id = cur;
        same_boot.set_window_mode(0x1234, MODE_PASSTHROUGH);
        sanitize_for_current_boot(&mut same_boot);
        assert!(same_boot.is_passthrough_for(0x1234));

        let mut stale_boot = ModeTable::default();
        stale_boot.boot_id = cur.saturating_sub(100);
        stale_boot.set_window_mode(0x1234, MODE_PASSTHROUGH);
        sanitize_for_current_boot(&mut stale_boot);
        assert!(!stale_boot.is_passthrough_for(0x1234));
    }

    #[test]
    fn real_windows_tsf_thread_mgr_starts_bilingual_and_honors_explicit_openclose() {
        unsafe {
            let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let need_uninit = hr.is_ok();
            let tm: ITfThreadMgr = CoCreateInstance(&CLSID_TF_ThreadMgr, None, CLSCTX_INPROC_SERVER)
                .expect("CoCreateInstance CLSID_TF_ThreadMgr");
            let tid = tm.Activate().expect("ITfThreadMgr::Activate");

            // Fresh Windows 11 ITfThreadMgr (uninitialized compartments) MUST NOT passthrough!
            assert!(
                !is_tsf_compartment_passthrough(&tm),
                "fresh ITfThreadMgr must default to bilingual, not passthrough"
            );

            // After TIP init_tsf_compartments, MUST remain bilingual
            init_tsf_compartments(&tm, tid);
            assert!(
                !is_tsf_compartment_passthrough(&tm),
                "initialized ITfThreadMgr must be bilingual"
            );

            // Explicitly closing OPENCLOSE to 0 MUST trigger passthrough
            let cmgr: ITfCompartmentMgr = tm.cast().expect("QI ITfCompartmentMgr");
            let open_comp = cmgr
                .GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE)
                .expect("GetCompartment OPENCLOSE");
            open_comp
                .SetValue(tid, &VARIANT::from(0i32))
                .expect("SetValue OPENCLOSE=0");
            assert!(
                is_tsf_compartment_passthrough(&tm),
                "explicit OPENCLOSE=0 must trigger passthrough"
            );

            // Re-opening to 1 MUST restore bilingual
            open_comp
                .SetValue(tid, &VARIANT::from(1i32))
                .expect("SetValue OPENCLOSE=1");
            assert!(
                !is_tsf_compartment_passthrough(&tm),
                "explicit OPENCLOSE=1 must restore bilingual"
            );

            let _ = tm.Deactivate();
            if need_uninit {
                CoUninitialize();
            }
        }
    }
}
