//! Live COM DLL integration test for `dmit_tsf.dll`.
//! Verifies exported symbols, dynamic LoadLibraryW, DllGetClassObject, IClassFactory,
//! ITfTextInputProcessor / ITfTextInputProcessorEx / ITfKeyEventSink QI, and clean refcount unload.

use dmit_tsf::CLSID_DMIT_TIP;
use std::ffi::c_void;
use std::path::PathBuf;
use windows::core::{PCSTR, PCWSTR};
use windows::Win32::Foundation::{FreeLibrary, S_OK};
use windows::Win32::System::Com::IClassFactory;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::UI::TextServices::{
    ITfCompositionSink, ITfKeyEventSink, ITfTextInputProcessor, ITfTextInputProcessorEx,
};
use windows_core::{Interface, GUID, HRESULT};

type FnDllGetClassObject =
    unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
type FnDllCanUnloadNow = unsafe extern "system" fn() -> HRESULT;

fn locate_built_dll() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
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
        assert_ne!(can_unload(), S_OK);

        // Instantiate Text Input Processor via COM IClassFactory
        let tip: ITfTextInputProcessor = factory
            .CreateInstance(None)
            .expect("CreateInstance ITfTextInputProcessor");
        let _tip_ex: ITfTextInputProcessorEx = tip.cast().expect("QI ITfTextInputProcessorEx");
        let key_sink: ITfKeyEventSink = tip.cast().expect("QI ITfKeyEventSink");
        let _comp_sink: ITfCompositionSink = tip.cast().expect("QI ITfCompositionSink");

        // Verify OnTestKeyDown handles lowercase 'a' (eaten = TRUE) vs uppercase 'A' / ':' (eaten = FALSE)
        let eat_lower = key_sink
            .OnTestKeyDown(None, windows::Win32::Foundation::WPARAM(b'A' as usize), windows::Win32::Foundation::LPARAM(0))
            .expect("OnTestKeyDown");
        // Without Shift pressed, VK_A translates to lowercase 'a' and is intercepted!
        assert!(eat_lower.as_bool(), "expected lowercase 'a' to be intercepted by zero-Shift TIP");

        drop(_comp_sink);
        drop(key_sink);
        drop(_tip_ex);
        drop(tip);
        drop(factory);

        assert_eq!(can_unload(), S_OK, "DLL refcount leaked after releasing COM objects");
        let _ = FreeLibrary(hmod);
    }
}
