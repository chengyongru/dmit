//! Live COM DLL integration test for `dmit_tsf.dll`.
//! Verifies exported symbols, dynamic LoadLibraryW, DllGetClassObject, IClassFactory,
//! ITfTextInputProcessor / ITfTextInputProcessorEx / ITfKeyEventSink / ITfDisplayAttributeProvider
//! QI, dotted-underline display attribute metadata, and clean refcount unload.

use dmit_tsf::tip::GUID_DISPLAY_ATTR_INPUT;
use dmit_tsf::CLSID_DMIT_TIP;
use std::ffi::c_void;
use std::path::PathBuf;
use windows::core::{PCSTR, PCWSTR};
use windows::Win32::Foundation::{FreeLibrary, S_FALSE, S_OK};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, IClassFactory, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::UI::TextServices::{
    ITfCompositionSink, ITfDisplayAttributeInfo, ITfDisplayAttributeProvider, ITfKeyEventSink,
    ITfTextInputProcessor, ITfTextInputProcessorEx, ITfTextLayoutSink, ITfThreadMgrEventSink,
    TF_ATTR_INPUT, TF_DISPLAYATTRIBUTE, TF_LS_DOT,
};
use windows_core::{Interface, GUID, HRESULT};

type FnDllGetClassObject =
    unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
type FnDllCanUnloadNow = unsafe extern "system" fn() -> HRESULT;

fn locate_built_dll() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    #[cfg(target_pointer_width = "32")]
    {
        for p in [
            root.join("target").join("release").join("dmit_tsf_x86.dll"),
            root.join("target")
                .join("i686-pc-windows-gnullvm")
                .join("release")
                .join("dmit_tsf.dll"),
        ] {
            if p.exists() {
                return p;
            }
        }
    }
    for profile in ["release", "debug"] {
        let p = root.join("target").join(profile).join("dmit_tsf.dll");
        if p.exists() {
            return p;
        }
    }
    panic!("dmit_tsf.dll not found in target/release or target/debug");
}

#[test]
fn tsf_dll_exports_and_com_lifecycle_work_cleanly() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    std::env::set_var("DMIT_DATA_DIR", root.join("data"));
    std::env::set_var("DMIT_DISABLE_USER_HISTORY", "1");

    let dll_path = locate_built_dll();
    let wpath: Vec<u16> = dll_path
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    unsafe {
        let hmod = LoadLibraryW(PCWSTR(wpath.as_ptr())).expect("LoadLibraryW dmit_tsf.dll");

        // Verify all 4 mandatory COM/TSF exports exist
        for sym in [
            b"DllGetClassObject\0".as_slice(),
            b"DllCanUnloadNow\0".as_slice(),
            b"DllRegisterServer\0".as_slice(),
            b"DllUnregisterServer\0".as_slice(),
        ] {
            assert!(
                GetProcAddress(hmod, PCSTR(sym.as_ptr())).is_some(),
                "missing DLL export {:?}",
                std::str::from_utf8(sym)
            );
        }

        let get_cls: FnDllGetClassObject = std::mem::transmute(
            GetProcAddress(hmod, PCSTR(b"DllGetClassObject\0".as_ptr())).unwrap(),
        );
        let can_unload: FnDllCanUnloadNow = std::mem::transmute(
            GetProcAddress(hmod, PCSTR(b"DllCanUnloadNow\0".as_ptr())).unwrap(),
        );

        let mut factory_raw: *mut c_void = std::ptr::null_mut();
        let hr = get_cls(&CLSID_DMIT_TIP, &IClassFactory::IID, &mut factory_raw);
        assert_eq!(hr, S_OK, "DllGetClassObject failed: {:?}", hr);
        assert!(!factory_raw.is_null());

        let factory: IClassFactory = IClassFactory::from_raw(factory_raw);
        // Active class factory holds a refcount
        assert_eq!(can_unload(), S_FALSE);

        // Instantiate Text Input Processor via COM IClassFactory
        let tip: ITfTextInputProcessor = factory
            .CreateInstance(None)
            .expect("CreateInstance ITfTextInputProcessor");
        let _tip_ex: ITfTextInputProcessorEx = tip.cast().expect("QI ITfTextInputProcessorEx");
        let key_sink: ITfKeyEventSink = tip.cast().expect("QI ITfKeyEventSink");
        let _comp_sink: ITfCompositionSink = tip.cast().expect("QI ITfCompositionSink");
        let _tm_sink: ITfThreadMgrEventSink = tip.cast().expect("QI ITfThreadMgrEventSink");
        let _layout_sink: ITfTextLayoutSink = tip.cast().expect("QI ITfTextLayoutSink");

        // Verify ITfDisplayAttributeProvider returns GUID_DISPLAY_ATTR_INPUT with TF_LS_DOT
        let da_prov: ITfDisplayAttributeProvider =
            tip.cast().expect("QI ITfDisplayAttributeProvider");
        let attr_info = da_prov
            .GetDisplayAttributeInfo(&GUID_DISPLAY_ATTR_INPUT)
            .expect("GetDisplayAttributeInfo GUID_DISPLAY_ATTR_INPUT");
        assert_eq!(
            attr_info.GetGUID().expect("GetGUID"),
            GUID_DISPLAY_ATTR_INPUT
        );
        let mut da = TF_DISPLAYATTRIBUTE::default();
        attr_info
            .GetAttributeInfo(&mut da)
            .expect("GetAttributeInfo");
        assert_eq!(da.lsStyle, TF_LS_DOT, "expected dotted underline TF_LS_DOT");
        assert_eq!(da.bAttr, TF_ATTR_INPUT, "expected TF_ATTR_INPUT");

        let enum_da = da_prov
            .EnumDisplayAttributeInfo()
            .expect("EnumDisplayAttributeInfo");
        let mut items: [Option<ITfDisplayAttributeInfo>; 2] = [None, None];
        let mut fetched = 0u32;
        let _ = enum_da.Next(&mut items, &mut fetched);
        assert_eq!(fetched, 1, "expected exactly 1 display attribute info");
        assert_eq!(
            items[0].as_ref().unwrap().GetGUID().expect("enum GetGUID"),
            GUID_DISPLAY_ATTR_INPUT
        );
        let mut tail: [Option<ITfDisplayAttributeInfo>; 1] = [None];
        let mut tail_fetched = 99u32;
        let _ = enum_da.Next(&mut tail, &mut tail_fetched);
        assert_eq!(tail_fetched, 0, "expected enumerator exhausted");
        drop(tail);
        drop(items);
        drop(enum_da);
        drop(attr_info);
        drop(da_prov);

        // Verify OnTestKeyDown handles lowercase 'j' (eaten = TRUE in bilingual mode)
        let vk_j = windows::Win32::Foundation::WPARAM(b'J' as usize);
        let lp_zero = windows::Win32::Foundation::LPARAM(0);
        let eat_lower = key_sink
            .OnTestKeyDown(None, vk_j, lp_zero)
            .expect("OnTestKeyDown");
        // Without Shift pressed, VK_J translates to lowercase 'j' and is intercepted!
        assert!(
            eat_lower.as_bool(),
            "expected lowercase 'j' to be intercepted by zero-Shift TIP"
        );

        // Live IPC bridge verification with `dmit-ctl.exe` (Vim Normal <-> Insert passthrough)
        let ctl_path = {
            let sibling = dll_path.with_file_name("dmit-ctl.exe");
            if sibling.exists() {
                sibling
            } else {
                root.join("target").join("release").join("dmit-ctl.exe")
            }
        };
        if ctl_path.exists() {
            let status_pass = std::process::Command::new(&ctl_path)
                .args(["--global", "1033"])
                .status()
                .expect("run dmit-ctl --global 1033");
            assert!(status_pass.success());

            let eat_in_normal = key_sink
                .OnTestKeyDown(None, vk_j, lp_zero)
                .expect("OnTestKeyDown passthrough");
            assert!(
                !eat_in_normal.as_bool(),
                "expected 'j' to pass straight through in Vim Normal (1033) mode"
            );

            let status_auto = std::process::Command::new(&ctl_path)
                .args(["--global", "auto"])
                .status()
                .expect("run dmit-ctl --global auto");
            assert!(status_auto.success());

            let eat_restored = key_sink
                .OnTestKeyDown(None, vk_j, lp_zero)
                .expect("OnTestKeyDown restored");
            assert!(
                eat_restored.as_bool(),
                "expected 'j' to be intercepted again after returning to bilingual (2052) mode"
            );

            // Also verify per-window mode when a foreground window is active
            let out_1033 = std::process::Command::new(&ctl_path)
                .arg("1033")
                .status()
                .expect("run dmit-ctl 1033");
            assert!(out_1033.success());
            let query = std::process::Command::new(&ctl_path)
                .output()
                .expect("query dmit-ctl status");
            let code = String::from_utf8_lossy(&query.stdout).trim().to_string();
            if code == "1033" {
                let eat_win_normal = key_sink
                    .OnTestKeyDown(None, vk_j, lp_zero)
                    .expect("OnTestKeyDown per-window passthrough");
                assert!(
                    !eat_win_normal.as_bool(),
                    "expected per-window 1033 to pass 'j' straight through"
                );
            }
            let _ = std::process::Command::new(&ctl_path).arg("2052").status();
            let _ = std::fs::remove_file(root.join("data").join("dmit_mode.state"));
        }

        drop(_layout_sink);
        drop(_tm_sink);
        drop(_comp_sink);
        drop(key_sink);
        drop(_tip_ex);
        drop(factory);

        // Even after IClassFactory is dropped, live ITfTextInputProcessor MUST keep DLL pinned!
        assert_eq!(
            can_unload(),
            S_FALSE,
            "DllCanUnloadNow must return S_FALSE while ITfTextInputProcessor is still alive"
        );

        drop(tip);

        assert_eq!(
            can_unload(),
            S_OK,
            "DLL refcount leaked after releasing COM objects"
        );
        let _ = FreeLibrary(hmod);
    }
}

#[test]
fn registered_com_activation_works_via_registry() {
    if std::env::var("DMIT_VERIFY_REGISTERED_COM").as_deref() != Ok("1") {
        return;
    }
    unsafe {
        let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let need_uninit = hr.is_ok();
        let tip: ITfTextInputProcessor =
            CoCreateInstance(&CLSID_DMIT_TIP, None, CLSCTX_INPROC_SERVER)
                .expect("CoCreateInstance CLSID_DMIT_TIP via Windows registry");
        let key_sink: ITfKeyEventSink = tip.cast().expect("QI ITfKeyEventSink");
        let vk_j = windows::Win32::Foundation::WPARAM(b'J' as usize);
        let lp_zero = windows::Win32::Foundation::LPARAM(0);
        let eat_lower = key_sink
            .OnTestKeyDown(None, vk_j, lp_zero)
            .expect("OnTestKeyDown via registered COM server");
        assert!(
            eat_lower.as_bool(),
            "expected registered COM TIP to intercept lowercase 'j' in bilingual mode"
        );
        drop(key_sink);
        drop(tip);
        if need_uninit {
            CoUninitialize();
        }
    }
}
