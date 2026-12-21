//! Windows 11 TSF Text Input Processor (`ITfTextInputProcessorEx` + `ITfKeyEventSink` +
//! `ITfCompositionSink` + synchronous `ITfEditSession` for preedit, commit, caret rect & `Ctrl+;` flip).

use crate::candidate_ui::CandidatePopup;
use dmit_core::{DmitEngine, DmitSession, KeyAction, KeyInput};
use std::cell::RefCell;
use std::sync::Arc;
use windows::Win32::Foundation::{FALSE, LPARAM, POINT, RECT, TRUE, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, GetKeyboardState, ToUnicode, VK_BACK, VK_CAPITAL, VK_CONTROL, VK_DOWN, VK_ESCAPE,
    VK_LEFT, VK_LMENU, VK_LWIN, VK_MENU, VK_OEM_1, VK_RETURN, VK_RIGHT, VK_RMENU, VK_RWIN,
    VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::TextServices::{
    ITfComposition, ITfCompositionSink, ITfCompositionSink_Impl, ITfContext, ITfContextComposition,
    ITfEditSession, ITfEditSession_Impl, ITfInsertAtSelection, ITfKeyEventSink,
    ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfTextInputProcessor, ITfTextInputProcessorEx,
    ITfTextInputProcessorEx_Impl, ITfTextInputProcessor_Impl, ITfThreadMgr,
    INSERT_TEXT_AT_SELECTION_FLAGS, TF_ES_READWRITE, TF_ES_SYNC, TF_IAS_QUERYONLY,
    TF_MOD_CONTROL, TF_PRESERVEDKEY, TF_SELECTION,
};
use windows::Win32::UI::WindowsAndMessaging::{GetCursorPos, GetGUIThreadInfo, GUITHREADINFO};
use windows_core::{implement, Interface, IUnknownImpl, Ref, Result, BOOL, GUID};

pub const GUID_PRESERVED_FLIP: GUID = GUID::from_u128(0x7c9a3e21_84b0_4b62_9d55_1e4a6f22c801);

const PRESERVED_FLIP_KEY: TF_PRESERVEDKEY = TF_PRESERVEDKEY {
    uVKey: VK_OEM_1.0 as u32, // `;` key
    uModifiers: TF_MOD_CONTROL,
};

struct TipInner {
    thread_mgr: Option<ITfThreadMgr>,
    client_id: u32,
    composition: Option<ITfComposition>,
    session: DmitSession,
    popup: Option<CandidatePopup>,
    last_caret_rect: Option<RECT>,
}

#[implement(
    ITfTextInputProcessor,
    ITfTextInputProcessorEx,
    ITfKeyEventSink,
    ITfCompositionSink
)]
pub struct DmitTextService {
    inner: RefCell<TipInner>,
}

impl DmitTextService {
    pub fn new(engine: Arc<DmitEngine>) -> Self {
        Self {
            inner: RefCell::new(TipInner {
                thread_mgr: None,
                client_id: 0,
                composition: None,
                session: DmitSession::new(engine),
                popup: None,
                last_caret_rect: None,
            }),
        }
    }

    fn translate_vk(wparam: WPARAM, lparam: LPARAM) -> Option<KeyInput> {
        let vk = wparam.0 as u16;
        unsafe {
            // Never intercept when Ctrl, Alt, or Win is held (shortcuts pass through cleanly!)
            let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
            let alt = GetKeyState(VK_MENU.0 as i32) < 0
                || GetKeyState(VK_LMENU.0 as i32) < 0
                || GetKeyState(VK_RMENU.0 as i32) < 0;
            let win = GetKeyState(VK_LWIN.0 as i32) < 0 || GetKeyState(VK_RWIN.0 as i32) < 0;
            if ctrl || alt || win {
                return None;
            }
        }

        match vk {
            x if x == VK_SPACE.0 => Some(KeyInput::Space),
            x if x == VK_RETURN.0 => Some(KeyInput::Enter),
            x if x == VK_BACK.0 => Some(KeyInput::Backspace),
            x if x == VK_ESCAPE.0 => Some(KeyInput::Escape),
            x if x == VK_TAB.0 => Some(KeyInput::Tab),
            x if x == VK_UP.0 => Some(KeyInput::Up),
            x if x == VK_DOWN.0 => Some(KeyInput::Down),
            x if x == VK_LEFT.0 => Some(KeyInput::Left),
            x if x == VK_RIGHT.0 => Some(KeyInput::Right),
            _ => {
                unsafe {
                    let mut kb = [0u8; 256];
                    if GetKeyboardState(&mut kb).is_err() {
                        return None;
                    }
                    // Ensure Shift/Caps state reflects live keyboard
                    if GetKeyState(VK_SHIFT.0 as i32) < 0 {
                        kb[VK_SHIFT.0 as usize] |= 0x80;
                    }
                    if (GetKeyState(VK_CAPITAL.0 as i32) & 1) != 0 {
                        kb[VK_CAPITAL.0 as usize] |= 0x01;
                    }
                    let scan = ((lparam.0 >> 16) & 0xFF) as u32;
                    let mut buf = [0u16; 4];
                    let n = ToUnicode(vk as u32, scan, Some(&kb), &mut buf, 0);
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
        let composing = inner.session.is_composing();
        if composing {
            return true;
        }
        match key {
            KeyInput::Char(ch) => {
                if ch.is_ascii_lowercase() {
                    return true;
                }
                // Let session handle smart Chinese punctuation right after a Chinese commit
                matches!(ch, '.' | ',' | ';' | ':' | '?' | '!' | '"' | '(' | ')')
            }
            _ => false,
        }
    }
}

impl DmitTextService_Impl {
    fn activate_common(&self, ptim: Ref<ITfThreadMgr>, tid: u32) -> Result<()> {
        let Some(tm) = ptim.as_ref() else {
            return Ok(());
        };
        {
            let mut inner = self.inner.borrow_mut();
            inner.thread_mgr = Some(tm.clone());
            inner.client_id = tid;
            if inner.popup.is_none() {
                inner.popup = CandidatePopup::new();
            }
        }
        unsafe {
            let key_mgr: ITfKeystrokeMgr = tm.cast()?;
            let sink: ITfKeyEventSink = self.to_interface();
            key_mgr.AdviseKeyEventSink(tid, &sink, true)?;
            let desc: Vec<u16> = "DMIT Flip Last Commit".encode_utf16().collect();
            let _ = key_mgr.PreserveKey(tid, &GUID_PRESERVED_FLIP, &PRESERVED_FLIP_KEY, &desc);
        }
        Ok(())
    }

    fn execute_action(&self, pic: &ITfContext, action: KeyAction) -> Result<()> {
        if matches!(action, KeyAction::PassThrough) {
            return Ok(());
        }

        let (tid, comp_opt, preedit, preedit_display, candidates, selected, decode_us) = {
            let inner = self.inner.borrow();
            (
                inner.client_id,
                inner.composition.clone(),
                inner.session.preedit().to_string(),
                inner.session.preedit_display(),
                inner.session.candidates().to_vec(),
                inner.session.selected_idx(),
                inner.session.last_decode_us(),
            )
        };

        let op = match action {
            KeyAction::UpdateUi => EditOp::UpdatePreedit(preedit.clone()),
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

        let sink: ITfCompositionSink = self.to_interface();
        let session_obj: ITfEditSession = DmitEditSession {
            ctx: pic.clone(),
            sink,
            op,
            composition: RefCell::new(comp_opt),
            caret_rect: RefCell::new(RECT::default()),
            result_comp: res_comp.clone(),
            result_rect: res_rect.clone(),
        }
        .into();

        unsafe {
            let _ = pic.RequestEditSession(tid, &session_obj, TF_ES_SYNC | TF_ES_READWRITE);
        }

        let new_comp = res_comp.lock().ok().and_then(|g| g.clone());
        let mut rect = res_rect.lock().map(|g| *g).unwrap_or_default();
        let has_valid_rect = |r: RECT| !(r.left == 0 && r.top == 0 && r.right == 0 && r.bottom == 0);

        // Fallback 1: last-known-good caret rect during active composition (prevents Electron TF_E_NOLAYOUT mouse teleport)
        if !has_valid_rect(rect) {
            if let Some(prev_r) = self.inner.borrow().last_caret_rect {
                rect = prev_r;
            }
        }
        // Fallback 2: Win32 GUITHREADINFO caret ONLY when rcCaret has positive height (rejects dummy 0x0 Electron carets)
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
                    rect.left = tl.x;
                    rect.top = tl.y;
                    rect.right = br.x;
                    rect.bottom = br.y;
                }
            }
        }
        // Fallback 3: active TSF view screen bounds before resorting to mouse cursor
        if !has_valid_rect(rect) {
            unsafe {
                if let Ok(view) = pic.GetActiveView() {
                    if let Ok(view_rc) = view.GetScreenExt() {
                        if view_rc.bottom > view_rc.top {
                            rect.left = view_rc.left + 16;
                            rect.top = view_rc.bottom - 36;
                            rect.right = rect.left + 2;
                            rect.bottom = view_rc.bottom - 12;
                        }
                    }
                }
            }
        }
        if !has_valid_rect(rect) {
            unsafe {
                let mut pt = POINT::default();
                if GetCursorPos(&mut pt).is_ok() {
                    rect.left = pt.x;
                    rect.top = pt.y;
                    rect.bottom = pt.y + 22;
                }
            }
        }
        if rect.bottom <= rect.top {
            rect.bottom = rect.top + 22;
        }

        let mut inner = self.inner.borrow_mut();
        inner.composition = new_comp;
        if show_popup {
            inner.last_caret_rect = Some(rect);
        } else {
            inner.last_caret_rect = None;
        }
        if let Some(popup) = &inner.popup {
            if show_popup {
                popup.update_and_show(
                    rect.left,
                    rect.top,
                    rect.bottom,
                    &preedit_display,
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
            let mut inner = self.inner.borrow_mut();
            if let Some(popup) = &inner.popup {
                popup.hide();
            }
            if let Some(tm) = inner.thread_mgr.take() {
                unsafe {
                    if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
                        let _ = km.UnpreserveKey(&GUID_PRESERVED_FLIP, &PRESERVED_FLIP_KEY);
                        let _ = km.UnadviseKeyEventSink(inner.client_id);
                    }
                }
            }
            inner.composition = None;
            inner.popup = None;
            inner.session.on_focus_change();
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

impl ITfKeyEventSink_Impl for DmitTextService_Impl {
    fn OnSetFocus(&self, fforeground: BOOL) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if !fforeground.as_bool() {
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
        _pic: Ref<ITfContext>,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Result<BOOL> {
        let eaten = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(key) = DmitTextService::translate_vk(wparam, lparam) else {
                return false;
            };
            self.will_eat_key(&key)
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
            let mut inner = self.inner.borrow_mut();
            inner.composition = None;
            inner.session.reset_composition();
            if let Some(popup) = &inner.popup {
                popup.hide();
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
    ctx: ITfContext,
    sink: ITfCompositionSink,
    op: EditOp,
    composition: RefCell<Option<ITfComposition>>,
    caret_rect: RefCell<RECT>,
    result_comp: Arc<std::sync::Mutex<Option<ITfComposition>>>,
    result_rect: Arc<std::sync::Mutex<RECT>>,
}

impl ITfEditSession_Impl for DmitEditSession_Impl {
    fn DoEditSession(&self, ec: u32) -> Result<()> {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            let mut comp_guard = self.composition.borrow_mut();
            match &self.op {
                EditOp::UpdatePreedit(text) => {
                    let utf16: Vec<u16> = text.encode_utf16().collect();
                    if comp_guard.is_none() {
                        if let (Ok(insert), Ok(ctx_comp)) = (
                            self.ctx.cast::<ITfInsertAtSelection>(),
                            self.ctx.cast::<ITfContextComposition>(),
                        ) {
                            if let Ok(range) = insert.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[]) {
                                if let Ok(comp) = ctx_comp.StartComposition(ec, &range, &self.sink) {
                                    *comp_guard = Some(comp);
                                }
                            }
                        }
                    }
                    if let Some(comp) = comp_guard.as_ref() {
                        if let Ok(range) = comp.GetRange() {
                            let _ = range.SetText(ec, 0, &utf16);
                            // Query GetTextExt on the non-empty composition range BEFORE collapsing
                            // so popup anchors stably at preedit start without 0-width host quirks.
                            if let Ok(view) = self.ctx.GetActiveView() {
                                let mut rc = RECT::default();
                                let mut clipped = FALSE;
                                if view.GetTextExt(ec, &range, &mut rc, &mut clipped).is_ok() {
                                    *self.caret_rect.borrow_mut() = rc;
                                }
                            }
                            let _ = range.Collapse(ec, windows::Win32::UI::TextServices::TF_ANCHOR_END);
                            let mut sel = TF_SELECTION {
                                range: std::mem::ManuallyDrop::new(Some(range)),
                                style: windows::Win32::UI::TextServices::TF_SELECTIONSTYLE {
                                    ase: windows::Win32::UI::TextServices::TF_AE_END,
                                    fInterimChar: FALSE,
                                },
                            };
                            let _ = self.ctx.SetSelection(ec, &[sel.clone()]);
                            std::mem::ManuallyDrop::drop(&mut sel.range);
                        }
                    }
                }
                EditOp::Commit(text) => {
                    let utf16: Vec<u16> = text.encode_utf16().collect();
                    if let Some(comp) = comp_guard.take() {
                        if let Ok(range) = comp.GetRange() {
                            let _ = range.SetText(ec, 0, &utf16);
                            let _ = range.Collapse(ec, windows::Win32::UI::TextServices::TF_ANCHOR_END);
                            let mut sel = TF_SELECTION {
                                range: std::mem::ManuallyDrop::new(Some(range)),
                                style: windows::Win32::UI::TextServices::TF_SELECTIONSTYLE {
                                    ase: windows::Win32::UI::TextServices::TF_AE_END,
                                    fInterimChar: FALSE,
                                },
                            };
                            let _ = self.ctx.SetSelection(ec, &[sel.clone()]);
                            std::mem::ManuallyDrop::drop(&mut sel.range);
                        }
                        let _ = comp.EndComposition(ec);
                    } else if let Ok(insert) = self.ctx.cast::<ITfInsertAtSelection>() {
                        if let Ok(range) = insert.InsertTextAtSelection(
                            ec,
                            INSERT_TEXT_AT_SELECTION_FLAGS(0),
                            &utf16,
                        ) {
                            let _ = range.Collapse(ec, windows::Win32::UI::TextServices::TF_ANCHOR_END);
                            let mut sel = TF_SELECTION {
                                range: std::mem::ManuallyDrop::new(Some(range)),
                                style: windows::Win32::UI::TextServices::TF_SELECTIONSTYLE {
                                    ase: windows::Win32::UI::TextServices::TF_AE_END,
                                    fInterimChar: FALSE,
                                },
                            };
                            let _ = self.ctx.SetSelection(ec, &[sel.clone()]);
                            std::mem::ManuallyDrop::drop(&mut sel.range);
                        }
                    }
                }
                EditOp::Cancel => {
                    if let Some(comp) = comp_guard.take() {
                        if let Ok(range) = comp.GetRange() {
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
                    let mut sels = [TF_SELECTION::default()];
                    let mut fetched = 0u32;
                    if self.ctx.GetSelection(ec, 0, &mut sels, &mut fetched).is_ok() && fetched > 0 {
                        if let Some(range) = sels[0].range.as_ref() {
                            if let Ok(cloned) = range.Clone() {
                                let _ = cloned.Collapse(ec, windows::Win32::UI::TextServices::TF_ANCHOR_START);
                                let mut shifted = 0i32;
                                let neg = -(*delete_utf16_len as i32);
                                if cloned.ShiftStart(ec, neg, &mut shifted, std::ptr::null()).is_ok()
                                    && (-shifted) as usize == *delete_utf16_len
                                {
                                    let mut buf = vec![0u16; *delete_utf16_len + 4];
                                    let mut got = 0u32;
                                    if cloned.GetText(ec, 0, &mut buf, &mut got).is_ok() {
                                        let actual = String::from_utf16_lossy(&buf[..got as usize]);
                                        if actual == *expected_prev {
                                            let repl16: Vec<u16> = replacement.encode_utf16().collect();
                                            let _ = cloned.SetText(ec, 0, &repl16);
                                            let _ = cloned.Collapse(ec, windows::Win32::UI::TextServices::TF_ANCHOR_END);
                                            let mut sel = TF_SELECTION {
                                                range: std::mem::ManuallyDrop::new(Some(cloned)),
                                                style: windows::Win32::UI::TextServices::TF_SELECTIONSTYLE {
                                                    ase: windows::Win32::UI::TextServices::TF_AE_END,
                                                    fInterimChar: FALSE,
                                                },
                                            };
                                            let _ = self.ctx.SetSelection(ec, &[sel.clone()]);
                                            std::mem::ManuallyDrop::drop(&mut sel.range);
                                        }
                                    }
                                }
                            }
                        }
                        std::mem::ManuallyDrop::drop(&mut sels[0].range);
                    }
                }
            }
            if let Ok(mut rc) = self.result_comp.lock() {
                *rc = comp_guard.clone();
            }
            if let Ok(mut rr) = self.result_rect.lock() {
                *rr = *self.caret_rect.borrow();
            }
        }));
        Ok(())
    }
}
