//! Windows 11 TSF Text Input Processor (`ITfTextInputProcessorEx` + `ITfKeyEventSink` +
//! `ITfCompositionSink` + `ITfDisplayAttributeProvider` + `ITfThreadMgrEventSink` +
//! `ITfTextLayoutSink` + resilient `ITfEditSession` for preedit, commit, caret rect & `Ctrl+;` flip).

use crate::candidate_ui::{CandidatePopup, PopupEvent};
use crate::mode_bridge;
use dmit_core::{DmitEngine, DmitSession, KeyAction, KeyInput};
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use windows::Win32::Foundation::{
    E_INVALIDARG, FALSE, LPARAM, POINT, RECT, S_FALSE, TRUE, WPARAM,
};
use windows::Win32::Graphics::Gdi::{ClientToScreen, MonitorFromPoint, MONITOR_DEFAULTTONEAREST};
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, GetKeyboardState, ToUnicode, VK_BACK, VK_CAPITAL, VK_CONTROL, VK_DELETE, VK_DOWN,
    VK_END, VK_ESCAPE, VK_HOME, VK_LEFT, VK_LMENU, VK_LWIN, VK_MENU, VK_NEXT, VK_NUMPAD0,
    VK_NUMPAD9, VK_OEM_1, VK_PRIOR, VK_RETURN, VK_RIGHT, VK_RMENU, VK_RWIN, VK_SHIFT, VK_SPACE,
    VK_TAB, VK_UP,
};
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, GUID_PROP_ATTRIBUTE, IEnumTfDisplayAttributeInfo,
    IEnumTfDisplayAttributeInfo_Impl, ITfCategoryMgr, ITfComposition, ITfCompositionSink,
    ITfCompositionSink_Impl, ITfContext, ITfContextComposition, ITfContextView,
    ITfDisplayAttributeInfo, ITfDisplayAttributeInfo_Impl, ITfDisplayAttributeProvider,
    ITfDisplayAttributeProvider_Impl, ITfDocumentMgr, ITfEditSession, ITfEditSession_Impl,
    ITfInsertAtSelection, ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfRange,
    ITfSource, ITfTextInputProcessor, ITfTextInputProcessorEx, ITfTextInputProcessorEx_Impl,
    ITfTextInputProcessor_Impl, ITfTextLayoutSink, ITfTextLayoutSink_Impl, ITfThreadMgr,
    ITfThreadMgrEventSink, ITfThreadMgrEventSink_Impl, TfLayoutCode,
    INSERT_TEXT_AT_SELECTION_FLAGS, TF_AE_END, TF_ANCHOR_END, TF_ANCHOR_START, TF_ATTR_INPUT,
    TF_CT_NONE, TF_DA_COLOR, TF_DISPLAYATTRIBUTE, TF_ES_ASYNC, TF_ES_ASYNCDONTCARE, TF_ES_READ,
    TF_ES_READWRITE, TF_ES_SYNC, TF_E_SYNCHRONOUS, TF_IAS_QUERYONLY, TF_INVALID_COOKIE,
    TF_LC_DESTROY, TF_LS_DOT, TF_MOD_CONTROL, TF_PRESERVEDKEY, TF_SELECTION, TF_SELECTIONSTYLE,
    TS_SD_READONLY,
};
use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, GetGUIThreadInfo, GUITHREADINFO};
use windows_core::{
    implement, ComObject, IUnknown, IUnknownImpl, Interface, Ref, Result, BOOL, BSTR, GUID,
};

pub const GUID_PRESERVED_FLIP: GUID = GUID::from_u128(0x7c9a3e21_84b0_4b62_9d55_1e4a6f22c801);
pub const GUID_DISPLAY_ATTR_INPUT: GUID = GUID::from_u128(0x9a41e820_73c1_4a8b_8c32_5d91b4e0a712);

const PRESERVED_FLIP_KEY: TF_PRESERVEDKEY = TF_PRESERVEDKEY {
    uVKey: VK_OEM_1.0 as u32, // `;` key
    uModifiers: TF_MOD_CONTROL,
};

fn default_input_display_attribute() -> TF_DISPLAYATTRIBUTE {
    TF_DISPLAYATTRIBUTE {
        crText: TF_DA_COLOR {
            r#type: TF_CT_NONE,
            ..Default::default()
        },
        crBk: TF_DA_COLOR {
            r#type: TF_CT_NONE,
            ..Default::default()
        },
        lsStyle: TF_LS_DOT,
        fBoldLine: FALSE,
        crLine: TF_DA_COLOR {
            r#type: TF_CT_NONE,
            ..Default::default()
        },
        bAttr: TF_ATTR_INPUT,
    }
}

fn same_com_ptr(a: &ITfContext, b: &ITfContext) -> bool {
    if a.as_raw() == b.as_raw() {
        return true;
    }
    match (a.cast::<IUnknown>(), b.cast::<IUnknown>()) {
        (Ok(ua), Ok(ub)) => ua.as_raw() == ub.as_raw(),
        _ => false,
    }
}

fn has_valid_rect(r: RECT) -> bool {
    r.bottom > r.top
        && r.right >= r.left
        && !(r.left == 0 && r.top == 0 && r.right <= 2 && r.bottom <= 2)
        && r.left > -16000
        && r.top > -16000
}

fn dpi_scale_for_point(x: i32, y: i32) -> f32 {
    unsafe {
        let hmon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
        let mut dpi_x = 0u32;
        let mut dpi_y = 0u32;
        if GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y).is_ok() && dpi_x >= 72
        {
            (dpi_x as f32) / 96.0
        } else {
            1.0
        }
    }
}

unsafe fn set_collapsed_selection(ctx: &ITfContext, ec: u32, range: ITfRange) {
    let _ = range.Collapse(ec, TF_ANCHOR_END);
    let mut sel = TF_SELECTION {
        range: std::mem::ManuallyDrop::new(Some(range)),
        style: TF_SELECTIONSTYLE {
            ase: TF_AE_END,
            fInterimChar: FALSE,
        },
    };
    let _ = ctx.SetSelection(ec, std::slice::from_ref(&sel));
    std::mem::ManuallyDrop::drop(&mut sel.range);
}

/// Query single-line start-anchor screen rect via 1-char start subrange first (avoids 0-width host
/// quirks AND avoids multiline wrapped full-range bounding boxes), falling back to collapsed start.
unsafe fn query_start_anchor_rect(ctx: &ITfContext, ec: u32, range: &ITfRange) -> Option<RECT> {
    let view = ctx.GetActiveView().ok()?;
    if let Ok(sub) = range.Clone() {
        let _ = sub.Collapse(ec, TF_ANCHOR_START);
        let mut shifted = 0i32;
        if sub.ShiftEnd(ec, 1, &mut shifted, std::ptr::null()).is_ok() && shifted > 0 {
            let mut rc = RECT::default();
            let mut clipped = FALSE;
            if view.GetTextExt(ec, &sub, &mut rc, &mut clipped).is_ok() && has_valid_rect(rc) {
                return Some(rc);
            }
        }
        let _ = sub.Collapse(ec, TF_ANCHOR_START);
        let mut rc = RECT::default();
        let mut clipped = FALSE;
        if view.GetTextExt(ec, &sub, &mut rc, &mut clipped).is_ok() && has_valid_rect(rc) {
            return Some(rc);
        }
    }
    None
}

#[implement(ITfDisplayAttributeInfo)]
struct DmitDisplayAttrInfo {
    attr: RefCell<TF_DISPLAYATTRIBUTE>,
}

impl DmitDisplayAttrInfo {
    fn new() -> Self {
        crate::inc_dll_ref();
        Self {
            attr: RefCell::new(default_input_display_attribute()),
        }
    }
}

impl Drop for DmitDisplayAttrInfo {
    fn drop(&mut self) {
        crate::dec_dll_ref();
    }
}

impl ITfDisplayAttributeInfo_Impl for DmitDisplayAttrInfo_Impl {
    fn GetGUID(&self) -> Result<GUID> {
        Ok(GUID_DISPLAY_ATTR_INPUT)
    }

    fn GetDescription(&self) -> Result<BSTR> {
        Ok(BSTR::from("DMIT Input Preedit"))
    }

    fn GetAttributeInfo(&self, pda: *mut TF_DISPLAYATTRIBUTE) -> Result<()> {
        if pda.is_null() {
            return Err(E_INVALIDARG.into());
        }
        unsafe {
            *pda = *self.attr.borrow();
        }
        Ok(())
    }

    fn SetAttributeInfo(&self, pda: *const TF_DISPLAYATTRIBUTE) -> Result<()> {
        if pda.is_null() {
            return Err(E_INVALIDARG.into());
        }
        unsafe {
            *self.attr.borrow_mut() = *pda;
        }
        Ok(())
    }

    fn Reset(&self) -> Result<()> {
        *self.attr.borrow_mut() = default_input_display_attribute();
        Ok(())
    }
}

#[implement(IEnumTfDisplayAttributeInfo)]
struct DmitEnumDisplayAttrInfo {
    index: RefCell<usize>,
}

impl DmitEnumDisplayAttrInfo {
    fn new(index: usize) -> Self {
        crate::inc_dll_ref();
        Self {
            index: RefCell::new(index),
        }
    }
}

impl Drop for DmitEnumDisplayAttrInfo {
    fn drop(&mut self) {
        crate::dec_dll_ref();
    }
}

impl IEnumTfDisplayAttributeInfo_Impl for DmitEnumDisplayAttrInfo_Impl {
    fn Clone(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        let cur = *self.index.borrow();
        Ok(DmitEnumDisplayAttrInfo::new(cur).into())
    }

    fn Next(
        &self,
        ulcount: u32,
        rginfo: *mut Option<ITfDisplayAttributeInfo>,
        pcfetched: *mut u32,
    ) -> Result<()> {
        if ulcount > 0 && rginfo.is_null() {
            return Err(E_INVALIDARG.into());
        }
        if ulcount > 1 && pcfetched.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let mut idx = self.index.borrow_mut();
        let mut fetched = 0u32;
        if ulcount > 0 && *idx == 0 {
            let info: ITfDisplayAttributeInfo = DmitDisplayAttrInfo::new().into();
            unsafe {
                rginfo.write(Some(info));
            }
            *idx = 1;
            fetched = 1;
        }
        if !pcfetched.is_null() {
            unsafe {
                *pcfetched = fetched;
            }
        }
        if fetched == ulcount {
            Ok(())
        } else {
            Err(windows_core::Error::from_hresult(S_FALSE))
        }
    }

    fn Reset(&self) -> Result<()> {
        *self.index.borrow_mut() = 0;
        Ok(())
    }

    fn Skip(&self, ulcount: u32) -> Result<()> {
        let mut idx = self.index.borrow_mut();
        let remaining = 1usize.saturating_sub(*idx);
        let req = ulcount as usize;
        if req <= remaining {
            *idx += req;
            Ok(())
        } else {
            *idx = 1;
            Err(windows_core::Error::from_hresult(S_FALSE))
        }
    }
}

struct TipInner {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    input_attr_atom: u32,
    composition: Option<ITfComposition>,
    composition_ctx: Option<ITfContext>,
    comp_gen: u64,
    thread_mgr_event_cookie: u32,
    layout_sink_ctx: Option<ITfContext>,
    layout_sink_cookie: u32,
    session: DmitSession,
    popup: Option<CandidatePopup>,
    popup_alive: Arc<AtomicBool>,
    last_caret_rect: Option<RECT>,
    state_path: Option<PathBuf>,
}

#[implement(
    ITfTextInputProcessor,
    ITfTextInputProcessorEx,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfDisplayAttributeProvider,
    ITfThreadMgrEventSink,
    ITfTextLayoutSink
)]
pub struct DmitTextService {
    inner: RefCell<TipInner>,
}

impl DmitTextService {
    pub fn new(engine: Arc<DmitEngine>) -> Self {
        crate::inc_dll_ref();
        let mut session = DmitSession::new(engine);
        if std::env::var_os("DMIT_DISABLE_USER_HISTORY").is_none() {
            session.enable_persistent_history();
        }
        Self {
            inner: RefCell::new(TipInner {
                thread_mgr: None,
                client_id: 0,
                input_attr_atom: 0,
                composition: None,
                composition_ctx: None,
                comp_gen: 0,
                thread_mgr_event_cookie: TF_INVALID_COOKIE,
                layout_sink_ctx: None,
                layout_sink_cookie: TF_INVALID_COOKIE,
                session,
                popup: None,
                popup_alive: Arc::new(AtomicBool::new(false)),
                last_caret_rect: None,
                state_path: mode_bridge::default_state_file_path(),
            }),
        }
    }

    fn is_ctrl_only_down() -> bool {
        unsafe {
            let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
            let alt = GetKeyState(VK_MENU.0 as i32) < 0
                || GetKeyState(VK_LMENU.0 as i32) < 0
                || GetKeyState(VK_RMENU.0 as i32) < 0;
            let win = GetKeyState(VK_LWIN.0 as i32) < 0 || GetKeyState(VK_RWIN.0 as i32) < 0;
            ctrl && !alt && !win
        }
    }

    fn is_context_readonly(ctx: &ITfContext) -> bool {
        unsafe {
            ctx.GetStatus()
                .map(|st| (st.dwDynamicFlags & TS_SD_READONLY) != 0)
                .unwrap_or(false)
        }
    }

    fn translate_vk(wparam: WPARAM, lparam: LPARAM) -> Option<KeyInput> {
        let vk = wparam.0 as u16;
        let shift_down = unsafe {
            // Never intercept when Ctrl, Alt, or Win is held (shortcuts pass through cleanly!)
            let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
            let alt = GetKeyState(VK_MENU.0 as i32) < 0
                || GetKeyState(VK_LMENU.0 as i32) < 0
                || GetKeyState(VK_RMENU.0 as i32) < 0;
            let win = GetKeyState(VK_LWIN.0 as i32) < 0 || GetKeyState(VK_RWIN.0 as i32) < 0;
            if ctrl || alt || win {
                return None;
            }
            GetKeyState(VK_SHIFT.0 as i32) < 0
        };

        match vk {
            x if x == VK_SPACE.0 => Some(KeyInput::Space),
            x if x == VK_RETURN.0 => Some(KeyInput::Enter),
            x if x == VK_BACK.0 => Some(KeyInput::Backspace),
            x if x == VK_DELETE.0 => Some(KeyInput::Delete),
            x if x == VK_HOME.0 => Some(KeyInput::Home),
            x if x == VK_END.0 => Some(KeyInput::End),
            x if x == VK_ESCAPE.0 => Some(KeyInput::Escape),
            x if x == VK_TAB.0 => Some(if shift_down {
                KeyInput::ShiftTab
            } else {
                KeyInput::Tab
            }),
            x if x == VK_UP.0 => Some(KeyInput::Up),
            x if x == VK_DOWN.0 => Some(KeyInput::Down),
            x if x == VK_LEFT.0 => Some(KeyInput::Left),
            x if x == VK_RIGHT.0 => Some(KeyInput::Right),
            x if x == VK_PRIOR.0 => Some(KeyInput::PageUp),
            x if x == VK_NEXT.0 => Some(KeyInput::PageDown),
            x if (VK_NUMPAD0.0..=VK_NUMPAD9.0).contains(&x) => {
                let d = (b'0' + (x - VK_NUMPAD0.0) as u8) as char;
                Some(KeyInput::LiteralDigit(d))
            }
            _ => {
                unsafe {
                    let mut kb = [0u8; 256];
                    if GetKeyboardState(&mut kb).is_err() {
                        return None;
                    }
                    // Explicitly sync both set AND cleared Shift/Caps state from live keyboard
                    if shift_down {
                        kb[VK_SHIFT.0 as usize] |= 0x80;
                    } else {
                        kb[VK_SHIFT.0 as usize] &= !0x80;
                    }
                    if (GetKeyState(VK_CAPITAL.0 as i32) & 1) != 0 {
                        kb[VK_CAPITAL.0 as usize] |= 0x01;
                    } else {
                        kb[VK_CAPITAL.0 as usize] &= !0x01;
                    }
                    let scan = ((lparam.0 >> 16) & 0xFF) as u32;
                    let mut buf = [0u16; 4];
                    // wFlags = 0x04: do not mutate OS keyboard dead-key state
                    let n = ToUnicode(vk as u32, scan, Some(&kb), &mut buf, 0x04);
                    if n == 1 {
                        let ch = char::from_u32(buf[0] as u32)?;
                        if !ch.is_control() {
                            return Some(KeyInput::Char(ch));
                        }
                    }
                }
                None
            }
        }
    }

    fn will_eat_key(&self, key: &KeyInput) -> bool {
        let inner = self.inner.borrow();
        if inner.session.is_composing() {
            return match key {
                KeyInput::PageUp | KeyInput::PageDown => !inner.session.candidates().is_empty(),
                _ => true,
            };
        }
        match key {
            KeyInput::Char(ch) => {
                ch.is_ascii_lowercase() || inner.session.will_transform_idle_punct(*ch)
            }
            _ => false,
        }
    }

    fn observe_idle_passthrough(&self, key: &KeyInput) {
        let mut inner = self.inner.borrow_mut();
        if inner.session.is_composing() {
            return;
        }
        match key {
            KeyInput::Char(ch) | KeyInput::LiteralDigit(ch) => {
                inner.session.observe_idle_passthrough_char(*ch);
            }
            KeyInput::Space => {
                inner.session.observe_idle_passthrough_char(' ');
            }
            KeyInput::Enter => {
                inner.session.observe_idle_passthrough_nav(true);
            }
            KeyInput::Backspace
            | KeyInput::Delete
            | KeyInput::Home
            | KeyInput::End
            | KeyInput::Escape
            | KeyInput::Tab
            | KeyInput::ShiftTab
            | KeyInput::Up
            | KeyInput::Down
            | KeyInput::Left
            | KeyInput::Right
            | KeyInput::PageUp
            | KeyInput::PageDown => {
                inner.session.observe_idle_passthrough_nav(false);
            }
            KeyInput::FlipLastCommit => {}
        }
    }
}

impl Drop for DmitTextService {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        inner.popup_alive.store(false, Ordering::SeqCst);
        if let Some(popup) = inner.popup.take() {
            popup.set_event_callback(None);
            popup.hide();
            drop(popup);
        }
        crate::dec_dll_ref();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditSessionOutcome {
    RanSync,
    QueuedAsync,
    Failed,
}

impl DmitTextService_Impl {
    fn activate_common(&self, ptim: Ref<ITfThreadMgr>, tid: u32) -> Result<()> {
        let Some(tm) = ptim.as_ref() else {
            return Ok(());
        };
        mode_bridge::init_tsf_compartments(tm, tid);

        let input_attr_atom = unsafe {
            CoCreateInstance::<_, ITfCategoryMgr>(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)
                .and_then(|cat_mgr| cat_mgr.RegisterGUID(&GUID_DISPLAY_ATTR_INPUT))
                .unwrap_or(0)
        };

        let tm_event_cookie = unsafe {
            let sink: ITfThreadMgrEventSink = self.to_interface();
            tm.cast::<ITfSource>()
                .and_then(|src| src.AdviseSink(&ITfThreadMgrEventSink::IID, &sink))
                .unwrap_or(TF_INVALID_COOKIE)
        };

        let (state_path, alive) = {
            let mut inner = self.inner.borrow_mut();
            inner.thread_mgr = Some(tm.clone());
            inner.client_id = tid;
            inner.input_attr_atom = input_attr_atom;
            inner.thread_mgr_event_cookie = tm_event_cookie;
            inner.popup_alive.store(true, Ordering::SeqCst);
            if inner.popup.is_none() {
                inner.popup = CandidatePopup::new();
            }
            (inner.state_path.clone(), inner.popup_alive.clone())
        };

        // Wire mouse click & scroll wheel callback on CandidatePopup without creating a COM cycle.
        {
            let raw_tip = self as *const DmitTextService_Impl;
            let inner = self.inner.borrow();
            if let Some(popup) = &inner.popup {
                popup.set_event_callback(Some(Box::new(move |ev: PopupEvent| {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if !alive.load(Ordering::Acquire) {
                            return;
                        }
                        // SAFETY: `alive` is set to false and the popup is destroyed in `Deactivate`
                        // and `Drop for DmitTextService` before `DmitTextService_Impl` is freed.
                        let tip_obj: ComObject<DmitTextService> =
                            unsafe { (&*raw_tip).to_object() };
                        tip_obj.handle_popup_event(ev);
                    }));
                })));
            }
        }

        // Pre-warm SHM & standard TSF compartments so Vim / im-select integration is instant
        let _ = mode_bridge::is_passthrough_active(Some(tm), state_path.as_deref());

        unsafe {
            let key_mgr: ITfKeystrokeMgr = tm.cast()?;
            let sink: ITfKeyEventSink = self.to_interface();
            key_mgr.AdviseKeyEventSink(tid, &sink, true)?;
            let desc: Vec<u16> = "DMIT Flip Last Commit".encode_utf16().collect();
            let _ = key_mgr.PreserveKey(tid, &GUID_PRESERVED_FLIP, &PRESERVED_FLIP_KEY, &desc);
        }
        Ok(())
    }

    fn handle_popup_event(&self, ev: PopupEvent) {
        let (comp_ctx, tm_opt) = {
            let inner = self.inner.borrow();
            if !inner.session.is_composing() {
                return;
            }
            (inner.composition_ctx.clone(), inner.thread_mgr.clone())
        };
        let ctx_opt = comp_ctx.or_else(|| {
            tm_opt.and_then(|tm| unsafe { tm.GetFocus().ok().and_then(|dm| dm.GetTop().ok()) })
        });
        let Some(ctx) = ctx_opt else {
            return;
        };
        if DmitTextService::is_context_readonly(&ctx) {
            return;
        }
        let action = {
            let mut inner = self.inner.borrow_mut();
            match ev {
                PopupEvent::SelectCandidate(idx) => inner.session.select_candidate_index(idx),
                PopupEvent::PrevPage => inner.session.prev_page(),
                PopupEvent::NextPage => inner.session.next_page(),
            }
        };
        if !matches!(action, KeyAction::PassThrough) {
            let _ = self.execute_action(&ctx, action);
        }
    }

    fn unadvise_layout_sink(&self) {
        let (old_ctx, cookie) = {
            let mut inner = self.inner.borrow_mut();
            let ctx = inner.layout_sink_ctx.take();
            let c = std::mem::replace(&mut inner.layout_sink_cookie, TF_INVALID_COOKIE);
            (ctx, c)
        };
        if let Some(ctx) = old_ctx {
            if cookie != TF_INVALID_COOKIE {
                unsafe {
                    if let Ok(src) = ctx.cast::<ITfSource>() {
                        let _ = src.UnadviseSink(cookie);
                    }
                }
            }
        }
    }

    fn advise_layout_sink(&self, ctx: &ITfContext) {
        let already_same = {
            let inner = self.inner.borrow();
            inner.layout_sink_cookie != TF_INVALID_COOKIE
                && inner
                    .layout_sink_ctx
                    .as_ref()
                    .map(|c| same_com_ptr(c, ctx))
                    .unwrap_or(false)
        };
        if already_same {
            return;
        }
        self.unadvise_layout_sink();
        let sink: ITfTextLayoutSink = self.to_interface();
        let cookie = unsafe {
            ctx.cast::<ITfSource>()
                .and_then(|src| src.AdviseSink(&ITfTextLayoutSink::IID, &sink))
                .unwrap_or(TF_INVALID_COOKIE)
        };
        if cookie != TF_INVALID_COOKIE {
            let mut inner = self.inner.borrow_mut();
            inner.layout_sink_ctx = Some(ctx.clone());
            inner.layout_sink_cookie = cookie;
        }
    }

    fn request_edit_session(
        ctx: &ITfContext,
        tid: u32,
        session_obj: &ITfEditSession,
        executed: &Arc<AtomicBool>,
        caller_returned: &Arc<AtomicBool>,
        try_sync_first: bool,
    ) -> EditSessionOutcome {
        if try_sync_first {
            let sync_res = unsafe {
                ctx.RequestEditSession(tid, session_obj, TF_ES_SYNC | TF_ES_READWRITE)
            };
            if executed.load(Ordering::Acquire) {
                return EditSessionOutcome::RanSync;
            }
            let need_async = match sync_res {
                Ok(phr) => phr == TF_E_SYNCHRONOUS || phr.is_err(),
                Err(_) => true,
            };
            if !need_async {
                return EditSessionOutcome::Failed;
            }
        }

        let async_res = unsafe {
            ctx.RequestEditSession(tid, session_obj, TF_ES_ASYNC | TF_ES_READWRITE)
        };
        if executed.load(Ordering::Acquire) {
            return EditSessionOutcome::RanSync;
        }
        match async_res {
            Ok(phr) if phr.is_ok() => {
                caller_returned.store(true, Ordering::Release);
                EditSessionOutcome::QueuedAsync
            }
            _ => EditSessionOutcome::Failed,
        }
    }

    fn cancel_active_composition(&self, sync_first: bool) {
        let (tid, attr_atom, comp_opt, ctx_opt, gen_now) = {
            let mut inner = self.inner.borrow_mut();
            inner.comp_gen = inner.comp_gen.wrapping_add(1);
            inner.last_caret_rect = None;
            let comp = inner.composition.take();
            let ctx = inner.composition_ctx.take();
            (
                inner.client_id,
                inner.input_attr_atom,
                comp,
                ctx,
                inner.comp_gen,
            )
        };
        self.unadvise_layout_sink();

        if let (Some(comp), Some(ctx)) = (comp_opt, ctx_opt) {
            let sink: ITfCompositionSink = self.to_interface();
            let executed = Arc::new(AtomicBool::new(false));
            let caller_returned = Arc::new(AtomicBool::new(false));
            let session_obj: ITfEditSession = DmitEditSession {
                tip: None,
                ctx: ctx.clone(),
                sink,
                op: EditOp::Cancel,
                input_attr_atom: attr_atom,
                expected_gen: gen_now,
                composition: RefCell::new(Some(comp)),
                caret_rect: RefCell::new(RECT::default()),
                rect_from_real_caret: RefCell::new(false),
                result_comp: Arc::new(std::sync::Mutex::new(None)),
                result_rect: Arc::new(std::sync::Mutex::new(RECT::default())),
                result_from_caret: Arc::new(AtomicBool::new(false)),
                result_replace_ok: Arc::new(AtomicBool::new(false)),
                executed: executed.clone(),
                caller_returned: caller_returned.clone(),
            }
            .into();
            let _ = Self::request_edit_session(
                &ctx,
                tid,
                &session_obj,
                &executed,
                &caller_returned,
                sync_first,
            );
        }
    }

    fn resolve_popup_rect(
        &self,
        pic: &ITfContext,
        mut rect: RECT,
        mut from_real_caret: bool,
    ) -> (RECT, bool) {
        if !has_valid_rect(rect) {
            from_real_caret = false;
        }

        // Fallback 1: last-known-good REAL caret rect during active composition
        // (prevents Electron TF_E_NOLAYOUT mouse teleport)
        if !has_valid_rect(rect) {
            if let Some(prev_r) = self.inner.borrow().last_caret_rect {
                if has_valid_rect(prev_r) {
                    rect = prev_r;
                    from_real_caret = true;
                }
            }
        }

        // Fallback 2: Win32 GUITHREADINFO caret ONLY when rcCaret has positive height
        // (rejects dummy 0x0 Electron carets)
        if !has_valid_rect(rect) {
            unsafe {
                let mut gti = GUITHREADINFO {
                    cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                    ..Default::default()
                };
                if GetGUIThreadInfo(0, &mut gti).is_ok()
                    && !gti.hwndCaret.0.is_null()
                    && gti.rcCaret.bottom > gti.rcCaret.top
                {
                    let mut tl = POINT {
                        x: gti.rcCaret.left,
                        y: gti.rcCaret.top,
                    };
                    let mut br = POINT {
                        x: gti.rcCaret.right,
                        y: gti.rcCaret.bottom,
                    };
                    let _ = ClientToScreen(gti.hwndCaret, &mut tl);
                    let _ = ClientToScreen(gti.hwndCaret, &mut br);
                    let cand = RECT {
                        left: tl.x,
                        top: tl.y,
                        right: br.x,
                        bottom: br.y,
                    };
                    if has_valid_rect(cand) {
                        rect = cand;
                        from_real_caret = true;
                    }
                }
            }
        }

        // Fallback 3: active TSF view screen bounds (DPI-scaled & clamped; never saved to last_caret_rect)
        if !has_valid_rect(rect) {
            unsafe {
                if let Ok(view) = pic.GetActiveView() {
                    if let Ok(view_rc) = view.GetScreenExt() {
                        if view_rc.bottom > view_rc.top {
                            let scale = dpi_scale_for_point(view_rc.left, view_rc.top);
                            let off_x = (16.0 * scale).round() as i32;
                            let off_top = (36.0 * scale).round() as i32;
                            let caret_h = (22.0 * scale).round() as i32;
                            let max_top = (view_rc.bottom - caret_h).max(view_rc.top);
                            let top = (view_rc.bottom - off_top).clamp(view_rc.top, max_top);
                            let bottom = (top + caret_h).clamp(view_rc.top + 1, view_rc.bottom);
                            let left = (view_rc.left + off_x)
                                .clamp(view_rc.left, view_rc.right.max(view_rc.left));
                            rect = RECT {
                                left,
                                top,
                                right: left + 2,
                                bottom,
                            };
                        }
                    }
                }
            }
        }

        // Fallback 4: mouse cursor (DPI-scaled; never saved to last_caret_rect)
        if !has_valid_rect(rect) {
            unsafe {
                let mut pt = POINT::default();
                if GetCursorPos(&mut pt).is_ok() {
                    let scale = dpi_scale_for_point(pt.x, pt.y);
                    let caret_h = (22.0 * scale).round() as i32;
                    rect = RECT {
                        left: pt.x,
                        top: pt.y,
                        right: pt.x + 2,
                        bottom: pt.y + caret_h,
                    };
                }
            }
        }

        if rect.bottom <= rect.top {
            let scale = dpi_scale_for_point(rect.left, rect.top);
            rect.bottom = rect.top + (22.0 * scale).round() as i32;
        }

        (rect, from_real_caret)
    }

    fn execute_action(&self, pic: &ITfContext, action: KeyAction) -> Result<()> {
        if matches!(action, KeyAction::PassThrough) {
            return Ok(());
        }

        // If an active composition exists on a DIFFERENT ITfContext, end it cleanly on the old context first.
        let diff_ctx = {
            let inner = self.inner.borrow();
            match (&inner.composition, &inner.composition_ctx) {
                (Some(_), Some(old_ctx)) => !same_com_ptr(old_ctx, pic),
                _ => false,
            }
        };
        if diff_ctx {
            self.cancel_active_composition(true);
        }

        let (
            tid,
            attr_atom,
            comp_opt,
            gen_before,
            preedit,
            inline_text,
            candidates,
            selected,
            decode_us,
            inline_digits,
        ) = {
            let inner = self.inner.borrow();
            let pre = inner.session.preedit().to_string();
            let cands = inner.session.candidates().to_vec();
            let sel = inner.session.selected_idx();
            let inline = cands
                .get(sel)
                .map(|c| c.text.clone())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| pre.clone());
            (
                inner.client_id,
                inner.input_attr_atom,
                inner.composition.clone(),
                inner.comp_gen,
                pre,
                inline,
                cands,
                sel,
                inner.session.last_decode_us(),
                inner.session.inline_digits_active(),
            )
        };

        let is_replace_last = matches!(action, KeyAction::ReplaceLastCommit { .. });
        let is_commit_or_cancel = matches!(action, KeyAction::Commit(_) | KeyAction::Cancel);
        let op = match action {
            KeyAction::UpdateUi => EditOp::UpdatePreedit(inline_text),
            KeyAction::Commit(text) => EditOp::Commit(text),
            KeyAction::Cancel => EditOp::Cancel,
            KeyAction::ReplaceLastCommit {
                delete_utf16_len,
                expected_prev,
                replacement,
            } => EditOp::ReplaceLast {
                delete_utf16_len,
                expected_prev,
                replacement,
            },
            KeyAction::PassThrough => return Ok(()),
        };

        let show_popup = matches!(op, EditOp::UpdatePreedit(_)) && !preedit.is_empty();
        let res_comp = Arc::new(std::sync::Mutex::new(comp_opt.clone()));
        let res_rect = Arc::new(std::sync::Mutex::new(RECT::default()));
        let res_from_caret = Arc::new(AtomicBool::new(false));
        let res_replace_ok = Arc::new(AtomicBool::new(false));
        let executed = Arc::new(AtomicBool::new(false));
        let caller_returned = Arc::new(AtomicBool::new(false));

        let sink: ITfCompositionSink = self.to_interface();
        let session_obj: ITfEditSession = DmitEditSession {
            tip: Some(self.to_object()),
            ctx: pic.clone(),
            sink,
            op,
            input_attr_atom: attr_atom,
            expected_gen: gen_before,
            composition: RefCell::new(comp_opt),
            caret_rect: RefCell::new(RECT::default()),
            rect_from_real_caret: RefCell::new(false),
            result_comp: res_comp.clone(),
            result_rect: res_rect.clone(),
            result_from_caret: res_from_caret.clone(),
            result_replace_ok: res_replace_ok.clone(),
            executed: executed.clone(),
            caller_returned: caller_returned.clone(),
        }
        .into();

        let outcome = Self::request_edit_session(
            pic,
            tid,
            &session_obj,
            &executed,
            &caller_returned,
            true,
        );

        if is_replace_last {
            match outcome {
                EditSessionOutcome::RanSync => {
                    if !res_replace_ok.load(Ordering::Acquire) {
                        self.inner.borrow_mut().session.revert_last_flip();
                    }
                }
                EditSessionOutcome::Failed => {
                    self.inner.borrow_mut().session.revert_last_flip();
                }
                EditSessionOutcome::QueuedAsync => {
                    // Deferred to DmitEditSession::DoEditSession completion hook.
                }
            }
            return Ok(());
        }

        if is_commit_or_cancel {
            {
                let mut inner = self.inner.borrow_mut();
                inner.composition = None;
                inner.composition_ctx = None;
                inner.last_caret_rect = None;
            }
            self.unadvise_layout_sink();
            let inner = self.inner.borrow();
            if let Some(popup) = &inner.popup {
                popup.hide();
            }
            return Ok(());
        }

        // UpdatePreedit path: if OnCompositionTerminated fired during RequestEditSession,
        // do NOT overwrite `inner.composition` or re-show the popup!
        if self.inner.borrow().comp_gen != gen_before {
            return Ok(());
        }

        let (raw_rect, raw_from_caret) = if outcome == EditSessionOutcome::RanSync {
            (
                res_rect.lock().map(|g| *g).unwrap_or_default(),
                res_from_caret.load(Ordering::Acquire),
            )
        } else {
            (RECT::default(), false)
        };

        let (rect, from_real_caret) = if show_popup {
            self.resolve_popup_rect(pic, raw_rect, raw_from_caret)
        } else {
            (RECT::default(), false)
        };

        let mut should_advise_layout = false;
        let mut should_unadvise_layout = false;
        {
            let mut inner = self.inner.borrow_mut();
            if inner.comp_gen != gen_before {
                return Ok(());
            }
            if outcome == EditSessionOutcome::RanSync {
                let new_comp = res_comp.lock().ok().and_then(|g| g.clone());
                should_advise_layout = new_comp.is_some();
                should_unadvise_layout = new_comp.is_none();
                inner.composition = new_comp;
                inner.composition_ctx = if should_advise_layout {
                    Some(pic.clone())
                } else {
                    None
                };
            }
            if show_popup {
                if from_real_caret && has_valid_rect(rect) {
                    inner.last_caret_rect = Some(rect);
                }
            } else {
                inner.last_caret_rect = None;
            }
        }

        if should_advise_layout {
            self.advise_layout_sink(pic);
        } else if should_unadvise_layout {
            self.unadvise_layout_sink();
        }

        let inner = self.inner.borrow();
        if let Some(popup) = &inner.popup {
            if show_popup {
                popup.set_inline_digits_hint(inline_digits);
                popup.update_and_show(
                    rect.left,
                    rect.top,
                    rect.bottom,
                    &preedit,
                    &candidates,
                    selected,
                    decode_us,
                );
            } else {
                popup.hide();
            }
        }
        Ok(())
    }
}

impl ITfTextInputProcessor_Impl for DmitTextService_Impl {
    fn Activate(&self, ptim: Ref<ITfThreadMgr>, tid: u32) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = self.activate_common(ptim, tid);
        }));
        Ok(())
    }

    fn Deactivate(&self) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // End any active composition cleanly on its context BEFORE releasing thread_mgr.
            self.cancel_active_composition(true);

            let (tm_opt, tid, tm_cookie, popup_opt) = {
                let mut inner = self.inner.borrow_mut();
                inner.popup_alive.store(false, Ordering::SeqCst);
                let popup = inner.popup.take();
                let tm = inner.thread_mgr.take();
                let cookie =
                    std::mem::replace(&mut inner.thread_mgr_event_cookie, TF_INVALID_COOKIE);
                let tid = inner.client_id;
                inner.composition = None;
                inner.composition_ctx = None;
                inner.last_caret_rect = None;
                inner.session.on_focus_change();
                (tm, tid, cookie, popup)
            };

            if let Some(popup) = popup_opt {
                popup.set_event_callback(None);
                popup.hide();
                drop(popup);
            }

            if let Some(tm) = tm_opt {
                unsafe {
                    if tm_cookie != TF_INVALID_COOKIE {
                        if let Ok(src) = tm.cast::<ITfSource>() {
                            let _ = src.UnadviseSink(tm_cookie);
                        }
                    }
                    if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
                        let _ = km.UnpreserveKey(&GUID_PRESERVED_FLIP, &PRESERVED_FLIP_KEY);
                        let _ = km.UnadviseKeyEventSink(tid);
                    }
                }
            }
        }));
        Ok(())
    }
}

impl ITfTextInputProcessorEx_Impl for DmitTextService_Impl {
    fn ActivateEx(&self, ptim: Ref<ITfThreadMgr>, tid: u32, _dwflags: u32) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = self.activate_common(ptim, tid);
        }));
        Ok(())
    }
}

impl ITfDisplayAttributeProvider_Impl for DmitTextService_Impl {
    fn EnumDisplayAttributeInfo(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        Ok(DmitEnumDisplayAttrInfo::new(0).into())
    }

    fn GetDisplayAttributeInfo(&self, guid: *const GUID) -> Result<ITfDisplayAttributeInfo> {
        if guid.is_null() {
            return Err(E_INVALIDARG.into());
        }
        let g = unsafe { *guid };
        if g == GUID_DISPLAY_ATTR_INPUT {
            Ok(DmitDisplayAttrInfo::new().into())
        } else {
            Err(E_INVALIDARG.into())
        }
    }
}

impl ITfThreadMgrEventSink_Impl for DmitTextService_Impl {
    fn OnInitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnUninitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnSetFocus(
        &self,
        _pdimfocus: Ref<ITfDocumentMgr>,
        _pdimprevfocus: Ref<ITfDocumentMgr>,
    ) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.cancel_active_composition(true);
            let mut inner = self.inner.borrow_mut();
            if let Some(popup) = &inner.popup {
                popup.hide();
            }
            inner.session.on_focus_change();
            inner.last_caret_rect = None;
        }));
        Ok(())
    }

    fn OnPushContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        Ok(())
    }

    fn OnPopContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        Ok(())
    }
}

impl ITfTextLayoutSink_Impl for DmitTextService_Impl {
    fn OnLayoutChange(
        &self,
        pic: Ref<ITfContext>,
        lcode: TfLayoutCode,
        _pview: Ref<ITfContextView>,
    ) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if lcode == TF_LC_DESTROY {
                return;
            }
            let Some(ctx) = pic.as_ref() else {
                return;
            };
            let (tid, comp_opt, gen_now) = {
                let inner = self.inner.borrow();
                if !inner.session.is_composing() {
                    return;
                }
                (inner.client_id, inner.composition.clone(), inner.comp_gen)
            };
            let Some(comp) = comp_opt else {
                return;
            };
            let sess: ITfEditSession = LayoutRepositionSession {
                tip: self.to_object(),
                ctx: ctx.clone(),
                comp,
                expected_gen: gen_now,
            }
            .into();
            unsafe {
                let _ = ctx.RequestEditSession(tid, &sess, TF_ES_ASYNCDONTCARE | TF_ES_READ);
            }
        }));
        Ok(())
    }
}

impl ITfKeyEventSink_Impl for DmitTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !fforeground.as_bool() {
                self.cancel_active_composition(true);
                let mut inner = self.inner.borrow_mut();
                if let Some(popup) = &inner.popup {
                    popup.hide();
                }
                inner.session.on_focus_change();
                inner.last_caret_rect = None;
            }
        }));
        Ok(())
    }

    fn OnTestKeyDown(
        &self,
        pic: Ref<ITfContext>,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Result<BOOL> {
        let eaten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(ctx) = pic.as_ref() {
                if DmitTextService::is_context_readonly(ctx) {
                    return false;
                }
            }
            let (passthrough, was_composing) = {
                let inner = self.inner.borrow();
                (
                    mode_bridge::is_passthrough_active(
                        inner.thread_mgr.as_ref(),
                        inner.state_path.as_deref(),
                    ),
                    inner.session.is_composing(),
                )
            };
            if passthrough {
                if was_composing {
                    {
                        let mut inner = self.inner.borrow_mut();
                        if let Some(popup) = &inner.popup {
                            popup.hide();
                        }
                        inner.session.reset_composition();
                    }
                    // Never invoke synchronous edit session inside OnTestKeyDown!
                    self.cancel_active_composition(false);
                }
                return false;
            }

            // While composing, handle Ctrl+Enter (eat & commit in OnKeyDown) and Ctrl+S/C/V/X/A/Z
            // (async-cancel preedit and let the shortcut pass through), while leaving Ctrl+; to OnPreservedKey.
            if was_composing && DmitTextService::is_ctrl_only_down() {
                let vk = wparam.0 as u16;
                if vk == VK_RETURN.0 {
                    return true;
                }
                if vk == b'S' as u16
                    || vk == b'C' as u16
                    || vk == b'V' as u16
                    || vk == b'X' as u16
                    || vk == b'A' as u16
                    || vk == b'Z' as u16
                {
                    {
                        let mut inner = self.inner.borrow_mut();
                        if let Some(popup) = &inner.popup {
                            popup.hide();
                        }
                        inner.session.reset_composition();
                    }
                    self.cancel_active_composition(false);
                }
                return false;
            }

            let Some(key) = DmitTextService::translate_vk(wparam, lparam) else {
                return false;
            };
            let eat = self.will_eat_key(&key);
            if !eat && !was_composing {
                self.observe_idle_passthrough(&key);
            }
            eat
        }))
        .unwrap_or(false);
        Ok(if eaten { TRUE } else { FALSE })
    }

    fn OnTestKeyUp(
        &self,
        _pic: Ref<ITfContext>,
        _wparam: WPARAM,
        _lparam: LPARAM,
    ) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnKeyDown(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        let eaten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(ctx) = pic.as_ref() else {
                return false;
            };
            if DmitTextService::is_context_readonly(ctx) {
                return false;
            }
            let (passthrough, was_composing) = {
                let inner = self.inner.borrow();
                (
                    mode_bridge::is_passthrough_active(
                        inner.thread_mgr.as_ref(),
                        inner.state_path.as_deref(),
                    ),
                    inner.session.is_composing(),
                )
            };
            if passthrough {
                if was_composing {
                    {
                        let mut inner = self.inner.borrow_mut();
                        if let Some(popup) = &inner.popup {
                            popup.hide();
                        }
                        inner.session.reset_composition();
                    }
                    self.cancel_active_composition(true);
                }
                return false;
            }

            // Ctrl+Enter while composing: cleanly commit active candidate before releasing control.
            if was_composing
                && DmitTextService::is_ctrl_only_down()
                && (wparam.0 as u16) == VK_RETURN.0
            {
                let action = {
                    let mut inner = self.inner.borrow_mut();
                    let sel = inner.session.selected_idx();
                    let a = inner.session.select_candidate_index(sel);
                    if matches!(a, KeyAction::PassThrough) {
                        inner.session.handle_key(KeyInput::Enter)
                    } else {
                        a
                    }
                };
                if matches!(action, KeyAction::PassThrough) {
                    return false;
                }
                let _ = self.execute_action(ctx, action);
                return true;
            }

            let Some(key) = DmitTextService::translate_vk(wparam, lparam) else {
                return false;
            };
            let action = {
                let mut inner = self.inner.borrow_mut();
                inner.session.handle_key(key)
            };
            if matches!(action, KeyAction::PassThrough) {
                return false;
            }
            let _ = self.execute_action(ctx, action);
            true
        }))
        .unwrap_or(false);
        Ok(if eaten { TRUE } else { FALSE })
    }

    fn OnKeyUp(&self, _pic: Ref<ITfContext>, _wparam: WPARAM, _lparam: LPARAM) -> Result<BOOL> {
        Ok(FALSE)
    }

    fn OnPreservedKey(&self, pic: Ref<ITfContext>, rguid: *const GUID) -> Result<BOOL> {
        let eaten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if rguid.is_null() {
                return false;
            }
            let guid = unsafe { *rguid };
            if guid != GUID_PRESERVED_FLIP {
                return false;
            }
            let Some(ctx) = pic.as_ref() else {
                return false;
            };
            if DmitTextService::is_context_readonly(ctx) {
                return false;
            }
            let passthrough = {
                let inner = self.inner.borrow();
                mode_bridge::is_passthrough_active(
                    inner.thread_mgr.as_ref(),
                    inner.state_path.as_deref(),
                )
            };
            if passthrough {
                return false;
            }
            let action = {
                let mut inner = self.inner.borrow_mut();
                inner.session.handle_key(KeyInput::FlipLastCommit)
            };
            if matches!(action, KeyAction::PassThrough) {
                return false;
            }
            let _ = self.execute_action(ctx, action);
            true
        }))
        .unwrap_or(false);
        Ok(if eaten { TRUE } else { FALSE })
    }
}

impl ITfCompositionSink_Impl for DmitTextService_Impl {
    fn OnCompositionTerminated(
        &self,
        _ecwrite: u32,
        _pcomposition: Ref<ITfComposition>,
    ) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            {
                let mut inner = self.inner.borrow_mut();
                inner.comp_gen = inner.comp_gen.wrapping_add(1);
                inner.composition = None;
                inner.composition_ctx = None;
                inner.last_caret_rect = None;
                inner.session.reset_composition();
                if let Some(popup) = &inner.popup {
                    popup.hide();
                }
            }
            self.unadvise_layout_sink();
        }));
        Ok(())
    }
}

#[implement(ITfEditSession)]
struct LayoutRepositionSession {
    tip: ComObject<DmitTextService>,
    ctx: ITfContext,
    comp: ITfComposition,
    expected_gen: u64,
}

impl ITfEditSession_Impl for LayoutRepositionSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            let Ok(range) = self.comp.GetRange() else {
                return;
            };
            let Some(rc) = query_start_anchor_rect(&self.ctx, ec, &range) else {
                return;
            };
            let mut inner = self.tip.get().inner.borrow_mut();
            if inner.comp_gen != self.expected_gen || !inner.session.is_composing() {
                return;
            }
            inner.last_caret_rect = Some(rc);
            if let Some(popup) = &inner.popup {
                popup.reposition(rc.left, rc.top, rc.bottom);
            }
        }));
        Ok(())
    }
}

enum EditOp {
    UpdatePreedit(String),
    Commit(String),
    Cancel,
    ReplaceLast {
        delete_utf16_len: usize,
        expected_prev: String,
        replacement: String,
    },
}

#[implement(ITfEditSession)]
struct DmitEditSession {
    tip: Option<ComObject<DmitTextService>>,
    ctx: ITfContext,
    sink: ITfCompositionSink,
    op: EditOp,
    input_attr_atom: u32,
    expected_gen: u64,
    composition: RefCell<Option<ITfComposition>>,
    caret_rect: RefCell<RECT>,
    rect_from_real_caret: RefCell<bool>,
    result_comp: Arc<std::sync::Mutex<Option<ITfComposition>>>,
    result_rect: Arc<std::sync::Mutex<RECT>>,
    result_from_caret: Arc<AtomicBool>,
    result_replace_ok: Arc<AtomicBool>,
    executed: Arc<AtomicBool>,
    caller_returned: Arc<AtomicBool>,
}

impl ITfEditSession_Impl for DmitEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            self.executed.store(true, Ordering::Release);
            let mut comp_guard = self.composition.borrow_mut();
            match &self.op {
                EditOp::UpdatePreedit(text) => {
                    let utf16: Vec<u16> = text.encode_utf16().collect();
                    if comp_guard.is_none() {
                        if let (Ok(insert), Ok(ctx_comp)) = (
                            self.ctx.cast::<ITfInsertAtSelection>(),
                            self.ctx.cast::<ITfContextComposition>(),
                        ) {
                            if let Ok(range) =
                                insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[])
                            {
                                if let Ok(comp) = ctx_comp.StartComposition(ec, &range, &self.sink)
                                {
                                    *comp_guard = Some(comp);
                                }
                            }
                        }
                    }
                    if let Some(comp) = comp_guard.as_ref() {
                        if let Ok(range) = comp.GetRange() {
                            // 1. Snapshot insertion-point / start-anchor rect BEFORE SetText
                            //    (guards against hosts that return TF_E_NOLAYOUT immediately after SetText).
                            let pre_rect = query_start_anchor_rect(&self.ctx, ec, &range);

                            // 2. Write inline preedit text and attach dotted-underline display attribute.
                            let _ = range.SetText(ec, 0, &utf16);
                            if self.input_attr_atom != 0 {
                                if let Ok(prop) = self.ctx.GetProperty(&GUID_PROP_ATTRIBUTE) {
                                    let val = VARIANT::from(self.input_attr_atom as i32);
                                    let _ = prop.SetValue(ec, &range, &val);
                                }
                            }

                            // 3. Query 1-char start subrange AFTER SetText (never full multiline range),
                            //    falling back to pre-SetText anchor rect.
                            if let Some(rc) =
                                query_start_anchor_rect(&self.ctx, ec, &range).or(pre_rect)
                            {
                                *self.caret_rect.borrow_mut() = rc;
                                *self.rect_from_real_caret.borrow_mut() = true;
                            }

                            set_collapsed_selection(&self.ctx, ec, range);
                        }
                    }
                }
                EditOp::Commit(text) => {
                    let utf16: Vec<u16> = text.encode_utf16().collect();
                    if let Some(comp) = comp_guard.take() {
                        if let Ok(range) = comp.GetRange() {
                            if let Ok(prop) = self.ctx.GetProperty(&GUID_PROP_ATTRIBUTE) {
                                let _ = prop.Clear(ec, &range);
                            }
                            let _ = range.SetText(ec, 0, &utf16);
                            if let Ok(prop) = self.ctx.GetProperty(&GUID_PROP_ATTRIBUTE) {
                                let _ = prop.Clear(ec, &range);
                            }
                            set_collapsed_selection(&self.ctx, ec, range);
                        }
                        let _ = comp.EndComposition(ec);
                    } else if let Ok(insert) = self.ctx.cast::<ITfInsertAtSelection>() {
                        if let Ok(range) = insert.InsertTextAtSelection(
                            ec,
                            INSERT_TEXT_AT_SELECTION_FLAGS(0),
                            &utf16,
                        ) {
                            set_collapsed_selection(&self.ctx, ec, range);
                        }
                    }
                }
                EditOp::Cancel => {
                    if let Some(comp) = comp_guard.take() {
                        if let Ok(range) = comp.GetRange() {
                            if let Ok(prop) = self.ctx.GetProperty(&GUID_PROP_ATTRIBUTE) {
                                let _ = prop.Clear(ec, &range);
                            }
                            let _ = range.SetText(ec, 0, &[]);
                        }
                        let _ = comp.EndComposition(ec);
                    }
                }
                EditOp::ReplaceLast {
                    delete_utf16_len,
                    expected_prev,
                    replacement,
                } => {
                    // Safely replace the immediately preceding commit in-place ("后悔药")
                    let mut replaced = false;
                    let mut sels = [TF_SELECTION::default()];
                    let mut fetched = 0u32;
                    if self.ctx.GetSelection(ec, 0, &mut sels, &mut fetched).is_ok() && fetched > 0
                    {
                        if let Some(range) = sels[0].range.as_ref() {
                            if let Ok(cloned) = range.Clone() {
                                let _ = cloned.Collapse(ec, TF_ANCHOR_START);
                                let mut shifted = 0i32;
                                let neg = -(*delete_utf16_len as i32);
                                if cloned
                                    .ShiftStart(ec, neg, &mut shifted, std::ptr::null())
                                    .is_ok()
                                    && (-shifted) as usize == *delete_utf16_len
                                {
                                    let mut buf = vec![0u16; *delete_utf16_len + 4];
                                    let mut got = 0u32;
                                    if cloned.GetText(ec, 0, &mut buf, &mut got).is_ok() {
                                        let actual = String::from_utf16_lossy(&buf[..got as usize]);
                                        if actual == *expected_prev {
                                            let repl16: Vec<u16> =
                                                replacement.encode_utf16().collect();
                                            if cloned.SetText(ec, 0, &repl16).is_ok() {
                                                set_collapsed_selection(&self.ctx, ec, cloned);
                                                replaced = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        std::mem::ManuallyDrop::drop(&mut sels[0].range);
                    }
                    self.result_replace_ok.store(replaced, Ordering::Release);
                }
            }

            let final_comp = comp_guard.clone();
            let final_rect = *self.caret_rect.borrow();
            let final_from_caret = *self.rect_from_real_caret.borrow();
            drop(comp_guard);

            if let Ok(mut rc) = self.result_comp.lock() {
                *rc = final_comp.clone();
            }
            if let Ok(mut rr) = self.result_rect.lock() {
                *rr = final_rect;
            }
            self.result_from_caret
                .store(final_from_caret, Ordering::Release);

            // Async fallback completion path (runs only when RequestEditSession fell back to TF_ES_ASYNC)
            if self.caller_returned.load(Ordering::Acquire) {
                if let Some(tip) = self.tip.as_ref() {
                    match &self.op {
                        EditOp::UpdatePreedit(_) => {
                            let should_advise = {
                                let mut inner = tip.get().inner.borrow_mut();
                                if inner.comp_gen != self.expected_gen
                                    || !inner.session.is_composing()
                                {
                                    false
                                } else {
                                    let has_comp = final_comp.is_some();
                                    inner.composition = final_comp;
                                    inner.composition_ctx = if has_comp {
                                        Some(self.ctx.clone())
                                    } else {
                                        None
                                    };
                                    if final_from_caret && has_valid_rect(final_rect) {
                                        inner.last_caret_rect = Some(final_rect);
                                        if let Some(popup) = &inner.popup {
                                            popup.reposition(
                                                final_rect.left,
                                                final_rect.top,
                                                final_rect.bottom,
                                            );
                                        }
                                    }
                                    has_comp
                                }
                            };
                            if should_advise {
                                tip.advise_layout_sink(&self.ctx);
                            }
                        }
                        EditOp::ReplaceLast { .. } => {
                            if !self.result_replace_ok.load(Ordering::Acquire) {
                                tip.get().inner.borrow_mut().session.revert_last_flip();
                            }
                        }
                        EditOp::Commit(_) | EditOp::Cancel => {}
                    }
                }
            }
        }));
        Ok(())
    }
}
