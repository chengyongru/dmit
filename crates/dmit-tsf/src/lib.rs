//! DMIT Windows 11 TSF DLL - Panic-guarded COM entrypoints, read-only OS shared memory-mapped
//! lexicon & INT8 Micro-LM loader, and Windows 11 Immersive/Systray profile registration.

pub mod candidate_ui;
pub mod mode_bridge;
pub mod tip;

use dmit_core::DmitEngine;
use std::borrow::Cow;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use tip::DmitTextService;
use windows::core::{PCWSTR, PWSTR};
use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG, HMODULE,
    MAX_PATH, S_FALSE, S_OK, TRUE,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, GetFileSizeEx, FILE_ATTRIBUTE_NORMAL, FILE_GENERIC_READ, FILE_SHARE_READ,
    OPEN_EXISTING,
};
use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
#[cfg(target_pointer_width = "64")]
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
use windows::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
use windows::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, FILE_MAP_READ, PAGE_READONLY,
};
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_LOCAL_MACHINE,
    KEY_WOW64_32KEY, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SAM_FLAGS, REG_SZ,
};
use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
use windows::Win32::UI::TextServices::ITfTextInputProcessor;
#[cfg(target_pointer_width = "64")]
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, CLSID_TF_InputProcessorProfiles, GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
    GUID_TFCAT_TIP_KEYBOARD, ITfCategoryMgr, ITfInputProcessorProfiles,
};
use windows_core::{implement, Interface, Ref, Result, BOOL, GUID, HRESULT};

/// Unique COM CLSID for DMIT Text Input Processor: `{6B4A8D12-5F3E-4C91-9A2B-D017F4E8C310}`
pub const CLSID_DMIT_TIP: GUID = GUID::from_u128(0x6b4a8d12_5f3e_4c91_9a2b_d017f4e8c310);
pub const CLSID_DMIT_STR: &str = "{6B4A8D12-5F3E-4C91-9A2B-D017F4E8C310}";

/// Unique Language Profile GUID (Simplified Chinese 0x0804): `{E28C5F41-9A7D-4138-B6F2-88C1A09D547E}`
pub const GUID_DMIT_PROFILE: GUID = GUID::from_u128(0xe28c5f41_9a7d_4138_b6f2_88c1a09d547e);

/// Windows 11 Modern / UWP / Windows Terminal / SysTray capability categories
#[cfg(target_pointer_width = "64")]
const GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT: GUID =
    GUID::from_u128(0x13a016df_560b_46cd_947a_4c3af1e0e35d);
#[cfg(target_pointer_width = "64")]
const GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT: GUID =
    GUID::from_u128(0x25504fb4_7bab_4bc1_9c69_cf81890f0ef5);
#[cfg(target_pointer_width = "64")]
const GUID_TFCAT_TIPCAP_UIELEMENTENABLED: GUID =
    GUID::from_u128(0x49d2f9ce_1f5e_11d7_a6d3_00065b84435c);

#[cfg(target_pointer_width = "64")]
const LANGID_ZH_CN: u16 = 0x0804;

static DLL_HMODULE: AtomicIsize = AtomicIsize::new(0);
static DLL_REF_COUNT: AtomicUsize = AtomicUsize::new(0);
static SHARED_ENGINE: OnceLock<std::result::Result<Arc<DmitEngine>, String>> = OnceLock::new();

pub(crate) fn dll_hmodule() -> HMODULE {
    let raw = DLL_HMODULE.load(Ordering::Relaxed);
    if raw != 0 {
        HMODULE(raw as *mut c_void)
    } else {
        unsafe { GetModuleHandleW(PCWSTR::null()).unwrap_or_default() }
    }
}

pub(crate) fn inc_dll_ref() {
    DLL_REF_COUNT.fetch_add(1, Ordering::SeqCst);
}

pub(crate) fn dec_dll_ref() {
    let _ = DLL_REF_COUNT.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
        Some(cur.saturating_sub(1))
    });
}

fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn current_dll_path() -> Option<PathBuf> {
    let raw = DLL_HMODULE.load(Ordering::Relaxed);
    let hmod = if raw == 0 {
        None
    } else {
        Some(HMODULE(raw as *mut c_void))
    };
    let mut buf = vec![0u16; MAX_PATH as usize * 2];
    let len = unsafe { GetModuleFileNameW(hmod, &mut buf) } as usize;
    if len == 0 {
        return None;
    }
    let s = String::from_utf16_lossy(&buf[..len]);
    Some(PathBuf::from(s))
}

/// Read-only Win32 shared memory-mapped view so all Windows apps share the same physical RAM pages.
fn mmap_readonly_static(path: &Path) -> std::result::Result<&'static [u8], String> {
    let wpath = wide_null(&path.to_string_lossy());
    unsafe {
        let hfile = CreateFileW(
            PCWSTR(wpath.as_ptr()),
            FILE_GENERIC_READ.0,
            FILE_SHARE_READ,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        .map_err(|e| format!("CreateFileW({}) failed: {e}", path.display()))?;

        let mut fsize: i64 = 0;
        GetFileSizeEx(hfile, &mut fsize)
            .map_err(|e| format!("GetFileSizeEx failed: {e}"))?;
        if fsize <= 0 {
            let _ = windows::Win32::Foundation::CloseHandle(hfile);
            return Err("empty data file".into());
        }

        let hmap = CreateFileMappingW(hfile, None, PAGE_READONLY, 0, 0, PCWSTR::null())
            .map_err(|e| format!("CreateFileMappingW failed: {e}"))?;
        let view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, fsize as usize);
        let _ = windows::Win32::Foundation::CloseHandle(hmap);
        let _ = windows::Win32::Foundation::CloseHandle(hfile);

        if view.Value.is_null() {
            return Err("MapViewOfFile returned null".into());
        }
        // Intentionally process-lifetime static view (unmapped automatically by OS on process exit).
        Ok(std::slice::from_raw_parts(
            view.Value as *const u8,
            fsize as usize,
        ))
    }
}

pub(crate) fn locate_data_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("DMIT_DATA_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("dmit_lexicon.bin").exists() {
            return Some(p);
        }
    }
    if let Some(dll_path) = current_dll_path() {
        if let Some(parent) = dll_path.parent() {
            for cand in [
                parent.join("data"),
                parent.join("..\\..\\data"),
                parent.join("..\\..\\..\\data"),
            ] {
                if cand.join("dmit_lexicon.bin").exists() {
                    return Some(cand);
                }
            }
        }
    }
    let cwd = PathBuf::from("data");
    if cwd.join("dmit_lexicon.bin").exists() {
        return Some(cwd);
    }
    None
}

pub fn shared_engine() -> std::result::Result<Arc<DmitEngine>, String> {
    SHARED_ENGINE
        .get_or_init(|| {
            let dir = locate_data_dir()
                .ok_or_else(|| "cannot locate data/dmit_lexicon.bin".to_string())?;
            let lex_slice = mmap_readonly_static(&dir.join("dmit_lexicon.bin"))?;
            let mlm_path = dir.join("dmit_microlm_int8.bin");
            let mlm_cow = if mlm_path.exists() {
                Some(Cow::Borrowed(mmap_readonly_static(&mlm_path)?))
            } else {
                None
            };
            let engine = DmitEngine::from_bytes(Cow::Borrowed(lex_slice), mlm_cow)?;
            Ok(Arc::new(engine))
        })
        .clone()
}

#[implement(IClassFactory)]
struct DmitClassFactory;

impl Drop for DmitClassFactory {
    fn drop(&mut self) {
        dec_dll_ref();
    }
}

impl IClassFactory_Impl for DmitClassFactory_Impl {
    fn CreateInstance(
        &self,
        punkouter: Ref<windows_core::IUnknown>,
        riid: *const GUID,
        ppvobject: *mut *mut c_void,
    ) -> Result<()> {
        if ppvobject.is_null() || riid.is_null() {
            return Err(E_INVALIDARG.into());
        }
        unsafe {
            *ppvobject = std::ptr::null_mut();
        }
        if punkouter.is_some() {
            return Err(CLASS_E_NOAGGREGATION.into());
        }
        let engine = shared_engine().map_err(|_| windows_core::Error::from(E_FAIL))?;
        let tip_obj: ITfTextInputProcessor = DmitTextService::new(engine).into();
        let hr = unsafe { tip_obj.query(riid, ppvobject) };
        hr.ok()
    }

    fn LockServer(&self, flock: BOOL) -> Result<()> {
        if flock.as_bool() {
            inc_dll_ref();
        } else {
            dec_dll_ref();
        }
        Ok(())
    }
}

#[no_mangle]
pub unsafe extern "system" fn DllMain(
    hinst_dll: HMODULE,
    fdw_reason: u32,
    _lpv_reserved: *mut c_void,
) -> BOOL {
    if fdw_reason == DLL_PROCESS_ATTACH {
        DLL_HMODULE.store(hinst_dll.0 as isize, Ordering::SeqCst);
    }
    TRUE
}

#[no_mangle]
pub unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if rclsid.is_null() || riid.is_null() || ppv.is_null() {
            return E_INVALIDARG;
        }
        *ppv = std::ptr::null_mut();
        if *rclsid != CLSID_DMIT_TIP {
            return CLASS_E_CLASSNOTAVAILABLE;
        }
        inc_dll_ref();
        let factory: IClassFactory = DmitClassFactory.into();
        factory.query(riid, ppv)
    }))
    .unwrap_or(E_FAIL)
}

#[no_mangle]
pub unsafe extern "system" fn DllCanUnloadNow() -> HRESULT {
    if DLL_REF_COUNT.load(Ordering::SeqCst) == 0 {
        S_OK
    } else {
        S_FALSE
    }
}

fn reg_set_sz(hkey: HKEY, name: Option<&str>, value: &str) -> std::result::Result<(), String> {
    let wname = name.map(wide_null);
    let wval = wide_null(value);
    let bytes = unsafe {
        std::slice::from_raw_parts(wval.as_ptr() as *const u8, wval.len() * 2)
    };
    let status = unsafe {
        RegSetValueExW(
            hkey,
            match &wname {
                Some(v) => PCWSTR(v.as_ptr()),
                None => PCWSTR::null(),
            },
            Some(0),
            REG_SZ,
            Some(bytes),
        )
    };
    if status.is_ok() {
        Ok(())
    } else {
        Err(format!("RegSetValueExW failed: {:?}", status))
    }
}

fn register_com_server_with_sam(dll_path: &str, extra_sam: u32) -> std::result::Result<(), String> {
    let clsid_subkey = format!("SOFTWARE\\Classes\\CLSID\\{CLSID_DMIT_STR}");
    let inproc_subkey = format!("{clsid_subkey}\\InProcServer32");

    let w_clsid = wide_null(&clsid_subkey);
    let w_inproc = wide_null(&inproc_subkey);
    let sam = REG_SAM_FLAGS(KEY_WRITE.0 | extra_sam);

    unsafe {
        let mut h_clsid = HKEY::default();
        let st = RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(w_clsid.as_ptr()),
            Some(0),
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            sam,
            None,
            &mut h_clsid,
            None,
        );
        if st.is_err() {
            return Err(format!("RegCreateKeyExW CLSID failed: {:?}", st));
        }
        let r1 = reg_set_sz(h_clsid, None, "DMIT Input Method");
        let _ = RegCloseKey(h_clsid);
        r1?;

        let mut h_inproc = HKEY::default();
        let st2 = RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(w_inproc.as_ptr()),
            Some(0),
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            sam,
            None,
            &mut h_inproc,
            None,
        );
        if st2.is_err() {
            return Err(format!("RegCreateKeyExW InProcServer32 failed: {:?}", st2));
        }
        let r2 = reg_set_sz(h_inproc, None, dll_path);
        let r3 = reg_set_sz(h_inproc, Some("ThreadingModel"), "Apartment");
        let _ = RegCloseKey(h_inproc);
        r2?;
        r3?;
    }
    Ok(())
}

fn unregister_com_server() {
    let clsid_subkey = format!("SOFTWARE\\Classes\\CLSID\\{CLSID_DMIT_STR}");
    let w_clsid = wide_null(&clsid_subkey);
    unsafe {
        let _ = RegDeleteTreeW(HKEY_LOCAL_MACHINE, PCWSTR(w_clsid.as_ptr()));
    }
    #[cfg(target_pointer_width = "64")]
    {
        let wow_subkey = format!("SOFTWARE\\WOW6432Node\\Classes\\CLSID\\{CLSID_DMIT_STR}");
        let w_wow = wide_null(&wow_subkey);
        unsafe {
            let _ = RegDeleteTreeW(HKEY_LOCAL_MACHINE, PCWSTR(w_wow.as_ptr()));
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn DllRegisterServer() -> HRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(dll_path) = current_dll_path() else {
            return E_FAIL;
        };
        let dll_str = dll_path.to_string_lossy().to_string();
        if register_com_server_with_sam(&dll_str, 0).is_err() {
            return E_FAIL;
        }

        // On 32-bit WOW64, only register the 32-bit CLSID InProcServer32 so we do not overwrite
        // the 64-bit TSF profile IconFile or duplicate global category entries.
        #[cfg(target_pointer_width = "32")]
        {
            let _ = KEY_WOW64_32KEY;
            return S_OK;
        }

        #[cfg(target_pointer_width = "64")]
        {
            let x86_dll = dll_path.with_file_name("dmit_tsf_x86.dll");
            if x86_dll.exists() {
                let x86_str = x86_dll.to_string_lossy().to_string();
                let _ = register_com_server_with_sam(&x86_str, KEY_WOW64_32KEY.0);
            }

            let profiles: Result<ITfInputProcessorProfiles> =
                CoCreateInstance(&CLSID_TF_InputProcessorProfiles, None, CLSCTX_INPROC_SERVER);
            let Ok(profiles) = profiles else {
                return E_FAIL;
            };

            if profiles.Register(&CLSID_DMIT_TIP).is_err() {
                return E_FAIL;
            }
            let desc: Vec<u16> = "DMIT (Don't Make Me Input Twice)".encode_utf16().collect();
            let icon_file: Vec<u16> = dll_str.encode_utf16().collect();
            if profiles
                .AddLanguageProfile(
                    &CLSID_DMIT_TIP,
                    LANGID_ZH_CN,
                    &GUID_DMIT_PROFILE,
                    &desc,
                    &icon_file,
                    0,
                )
                .is_err()
            {
                return E_FAIL;
            }
            let _ = profiles.EnableLanguageProfile(
                &CLSID_DMIT_TIP,
                LANGID_ZH_CN,
                &GUID_DMIT_PROFILE,
                true,
            );
            let _ = profiles.EnableLanguageProfileByDefault(
                &CLSID_DMIT_TIP,
                LANGID_ZH_CN,
                &GUID_DMIT_PROFILE,
                true,
            );

            if let Ok(cat_mgr) = CoCreateInstance::<_, ITfCategoryMgr>(
                &CLSID_TF_CategoryMgr,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                for cat in [
                    GUID_TFCAT_TIP_KEYBOARD,
                    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
                    GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
                    GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
                    GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
                ] {
                    let _ = cat_mgr.RegisterCategory(&CLSID_DMIT_TIP, &cat, &CLSID_DMIT_TIP);
                }
            }
            S_OK
        }
    }))
    .unwrap_or(E_FAIL)
}

#[no_mangle]
pub unsafe extern "system" fn DllUnregisterServer() -> HRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(target_pointer_width = "64")]
        {
            if let Ok(cat_mgr) = CoCreateInstance::<_, ITfCategoryMgr>(
                &CLSID_TF_CategoryMgr,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                for cat in [
                    GUID_TFCAT_TIP_KEYBOARD,
                    GUID_TFCAT_TIPCAP_IMMERSIVESUPPORT,
                    GUID_TFCAT_TIPCAP_SYSTRAYSUPPORT,
                    GUID_TFCAT_TIPCAP_UIELEMENTENABLED,
                    GUID_TFCAT_DISPLAYATTRIBUTEPROVIDER,
                ] {
                    let _ = cat_mgr.UnregisterCategory(&CLSID_DMIT_TIP, &cat, &CLSID_DMIT_TIP);
                }
            }
            if let Ok(profiles) = CoCreateInstance::<_, ITfInputProcessorProfiles>(
                &CLSID_TF_InputProcessorProfiles,
                None,
                CLSCTX_INPROC_SERVER,
            ) {
                let _ = profiles.RemoveLanguageProfile(
                    &CLSID_DMIT_TIP,
                    LANGID_ZH_CN,
                    &GUID_DMIT_PROFILE,
                );
                let _ = profiles.Unregister(&CLSID_DMIT_TIP);
            }
        }
        unregister_com_server();
        S_OK
    }))
    .unwrap_or(E_FAIL)
}

// Keep unused PWSTR import clean if needed
#[allow(dead_code)]
fn _keep_pwstr(_: PWSTR) {}
