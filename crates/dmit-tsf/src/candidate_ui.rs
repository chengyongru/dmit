//! Native Windows 11 DWM rounded dark candidate popup (`WS_EX_NOACTIVATE`).
//! Zero focus stealing, zero floating desktop status bar clutter, ClearType Microsoft YaHei UI.

use dmit_core::Candidate;
use std::cell::RefCell;
use std::sync::Once;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
    DWMWCP_ROUND,
};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreatePen,
    CreateSolidBrush, DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, GetMonitorInfoW,
    InvalidateRect, MonitorFromPoint, Rectangle, RoundRect, SelectObject, SetBkMode, SetTextColor,
    CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DT_LEFT,
    DT_NOPREFIX, DT_SINGLELINE, DT_VCENTER, FF_DONTCARE, FW_MEDIUM, FW_NORMAL, FW_SEMIBOLD,
    MONITORINFO, MONITOR_DEFAULTTONEAREST, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID, SRCCOPY,
    TRANSPARENT,
};
use windows::Win32::Foundation::POINT;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetWindowLongPtrW, RegisterClassExW,
    SetWindowLongPtrW, SetWindowPos, ShowWindow, CS_HREDRAW, CS_VREDRAW, GWLP_USERDATA,
    HWND_TOPMOST, SWP_NOACTIVATE, SWP_SHOWWINDOW, SW_HIDE, WM_ERASEBKGND, WM_PAINT, WNDCLASSEXW,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};

static REGISTER_CLASS: Once = Once::new();
const CLASS_NAME_W: &[u16] = &[
    b'D' as u16, b'm' as u16, b'i' as u16, b't' as u16, b'C' as u16, b'a' as u16, b'n' as u16,
    b'd' as u16, b'P' as u16, b'o' as u16, b'p' as u16, b'u' as u16, b'p' as u16, 0,
];

#[derive(Clone, Default)]
pub struct PopupModel {
    pub preedit: String,
    pub candidates: Vec<(String, bool)>, // (display text, had_rollover)
    pub selected: usize,
    pub decode_us: u64,
}

struct WindowData {
    model: RefCell<PopupModel>,
}

pub struct CandidatePopup {
    hwnd: HWND,
    data_ptr: *mut WindowData,
}

impl CandidatePopup {
    pub fn new() -> Option<Self> {
        unsafe {
            let hinst: HINSTANCE = GetModuleHandleW(PCWSTR::null()).ok()?.into();
            REGISTER_CLASS.call_once(|| {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(popup_wnd_proc),
                    hInstance: hinst,
                    lpszClassName: PCWSTR(CLASS_NAME_W.as_ptr()),
                    ..Default::default()
                };
                let _ = RegisterClassExW(&wc);
            });

            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                PCWSTR(CLASS_NAME_W.as_ptr()),
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                320,
                72,
                None,
                None,
                Some(hinst),
                None,
            )
            .ok()?;

            // Enable Windows 11 rounded corners + immersive dark backdrop border
            let corner = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&corner as *const _) as *const _,
                std::mem::size_of_val(&corner) as u32,
            );
            let dark: i32 = 1;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark as *const _) as *const _,
                std::mem::size_of_val(&dark) as u32,
            );

            let data = Box::new(WindowData {
                model: RefCell::new(PopupModel::default()),
            });
            let data_ptr = Box::into_raw(data);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, data_ptr as isize);

            Some(Self { hwnd, data_ptr })
        }
    }

    pub fn update_and_show(
        &self,
        anchor_x: i32,
        anchor_y: i32,
        preedit: &str,
        candidates: &[Candidate],
        selected: usize,
        decode_us: u64,
    ) {
        if preedit.is_empty() || candidates.is_empty() {
            self.hide();
            return;
        }

        let items: Vec<(String, bool)> = candidates
            .iter()
            .take(5)
            .map(|c| (c.text.clone(), c.had_rollover))
            .collect();

        // Estimate crisp horizontal layout width
        let mut cand_w: i32 = 24;
        for (txt, _) in &items {
            let units: i32 = txt
                .chars()
                .map(|c| if c.is_ascii() { 9 } else { 17 })
                .sum();
            cand_w += units + 40;
        }
        let header_w = (preedit.len() as i32) * 9 + 130;
        let width = cand_w.max(header_w).clamp(240, 760);
        let height = 74;

        unsafe {
            if let Some(wd) = self.data_ptr.as_ref() {
                *wd.model.borrow_mut() = PopupModel {
                    preedit: preedit.to_string(),
                    candidates: items,
                    selected: selected.min(candidates.len().saturating_sub(1)),
                    decode_us,
                };
            }

            // Clamp position cleanly inside active monitor work area
            let mut x = anchor_x;
            let mut y = anchor_y + 6;
            let hmon = MonitorFromPoint(POINT { x: anchor_x, y: anchor_y }, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            if GetMonitorInfoW(hmon, &mut mi).as_bool() {
                let wr = mi.rcWork;
                if x + width > wr.right - 8 {
                    x = (wr.right - width - 8).max(wr.left + 8);
                }
                if x < wr.left + 8 {
                    x = wr.left + 8;
                }
                if y + height > wr.bottom - 8 {
                    y = (anchor_y - height - 26).max(wr.top + 8);
                }
            }

            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }

    pub fn hide(&self) {
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_HIDE);
        }
    }
}

impl Drop for CandidatePopup {
    fn drop(&mut self) {
        unsafe {
            SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
            let _ = DestroyWindow(self.hwnd);
            if !self.data_ptr.is_null() {
                drop(Box::from_raw(self.data_ptr));
                self.data_ptr = std::ptr::null_mut();
            }
        }
    }
}

fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

unsafe extern "system" fn popup_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let rc = ps.rcPaint;
            let w = (rc.right - rc.left).max(1);
            let h = (rc.bottom - rc.top).max(1);

            // Double buffer to eliminate any flicker on rapid keystrokes
            let mem_dc = CreateCompatibleDC(Some(hdc));
            let bmp = CreateCompatibleBitmap(hdc, w, h);
            let old_bmp = SelectObject(mem_dc, bmp.into());

            // Slate dark surface (#12161F) with crisp hairline border (#2C394E)
            let bg_brush = CreateSolidBrush(rgb(18, 22, 31));
            let full_rc = RECT {
                left: 0,
                top: 0,
                right: w,
                bottom: h,
            };
            FillRect(mem_dc, &full_rc, bg_brush);
            let border_pen = CreatePen(PS_SOLID, 1, rgb(44, 57, 78));
            let old_pen = SelectObject(mem_dc, border_pen.into());
            let old_brush = SelectObject(mem_dc, bg_brush.into());
            let _ = Rectangle(mem_dc, 0, 0, w, h);

            let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let model = wd.model.borrow();
                SetBkMode(mem_dc, TRANSPARENT);

                let font_face = wide("Microsoft YaHei UI");
                let mono_face = wide("Consolas");
                let header_font = CreateFontW(
                    -13,
                    0,
                    0,
                    0,
                    FW_MEDIUM.0 as i32,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_DEFAULT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    CLEARTYPE_QUALITY,
                    (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                    PCWSTR(mono_face.as_ptr()),
                );
                let cand_font = CreateFontW(
                    -16,
                    0,
                    0,
                    0,
                    FW_NORMAL.0 as i32,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_DEFAULT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    CLEARTYPE_QUALITY,
                    (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                    PCWSTR(font_face.as_ptr()),
                );
                let active_font = CreateFontW(
                    -16,
                    0,
                    0,
                    0,
                    FW_SEMIBOLD.0 as i32,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_DEFAULT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    CLEARTYPE_QUALITY,
                    (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32,
                    PCWSTR(font_face.as_ptr()),
                );

                // Top header row: raw preedit + microsecond latency badge
                let old_font = SelectObject(mem_dc, header_font.into());
                SetTextColor(mem_dc, rgb(148, 179, 214));
                let mut head_rc = RECT {
                    left: 12,
                    top: 6,
                    right: w - 92,
                    bottom: 26,
                };
                let mut pre_w: Vec<u16> = model.preedit.encode_utf16().collect();
                let _ = DrawTextW(
                    mem_dc,
                    &mut pre_w,
                    &mut head_rc,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX,
                );

                SetTextColor(mem_dc, rgb(92, 114, 140));
                let badge = format!("{:.2}ms · DMIT", (model.decode_us as f32) / 1000.0);
                let mut badge_w: Vec<u16> = badge.encode_utf16().collect();
                let mut badge_rc = RECT {
                    left: w - 102,
                    top: 6,
                    right: w - 10,
                    bottom: 26,
                };
                let _ = DrawTextW(
                    mem_dc,
                    &mut badge_w,
                    &mut badge_rc,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX,
                );

                // Divider line
                let div_pen = CreatePen(PS_SOLID, 1, rgb(32, 41, 56));
                SelectObject(mem_dc, div_pen.into());
                let _ = windows::Win32::Graphics::Gdi::MoveToEx(mem_dc, 10, 29, None);
                let _ = windows::Win32::Graphics::Gdi::LineTo(mem_dc, w - 10, 29);

                // Bottom row: Horizontal candidate pills
                let pill_brush = CreateSolidBrush(rgb(32, 74, 135));
                let pill_pen = CreatePen(PS_SOLID, 1, rgb(66, 138, 232));
                let mut x_cur = 10i32;

                for (idx, (txt, had_rollover)) in model.candidates.iter().enumerate() {
                    let is_sel = idx == model.selected;
                    let label = if *had_rollover {
                        format!("{}. {}*", idx + 1, txt)
                    } else {
                        format!("{}. {}", idx + 1, txt)
                    };
                    let est_w: i32 = label
                        .chars()
                        .map(|c| if c.is_ascii() { 9 } else { 17 })
                        .sum::<i32>()
                        + 18;
                    let pill_rc = RECT {
                        left: x_cur,
                        top: 35,
                        right: (x_cur + est_w).min(w - 8),
                        bottom: 66,
                    };
                    if pill_rc.left >= w - 18 {
                        break;
                    }

                    if is_sel {
                        SelectObject(mem_dc, pill_brush.into());
                        SelectObject(mem_dc, pill_pen.into());
                        let _ = RoundRect(
                            mem_dc,
                            pill_rc.left,
                            pill_rc.top,
                            pill_rc.right,
                            pill_rc.bottom,
                            8,
                            8,
                        );
                        SelectObject(mem_dc, active_font.into());
                        SetTextColor(mem_dc, rgb(245, 250, 255));
                    } else {
                        SelectObject(mem_dc, cand_font.into());
                        SetTextColor(mem_dc, rgb(198, 208, 222));
                    }

                    let mut text_rc = RECT {
                        left: pill_rc.left + 8,
                        top: pill_rc.top,
                        right: pill_rc.right - 4,
                        bottom: pill_rc.bottom,
                    };
                    let mut lw: Vec<u16> = label.encode_utf16().collect();
                    let _ = DrawTextW(
                        mem_dc,
                        &mut lw,
                        &mut text_rc,
                        DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX,
                    );
                    x_cur = pill_rc.right + 6;
                }

                SelectObject(mem_dc, old_font);
                let _ = DeleteObject(pill_brush.into());
                let _ = DeleteObject(pill_pen.into());
                let _ = DeleteObject(div_pen.into());
                let _ = DeleteObject(header_font.into());
                let _ = DeleteObject(cand_font.into());
                let _ = DeleteObject(active_font.into());
            }

            let _ = BitBlt(hdc, 0, 0, w, h, Some(mem_dc), 0, 0, SRCCOPY);

            SelectObject(mem_dc, old_pen);
            SelectObject(mem_dc, old_brush);
            SelectObject(mem_dc, old_bmp);
            let _ = DeleteObject(border_pen.into());
            let _ = DeleteObject(bg_brush.into());
            let _ = DeleteObject(bmp.into());
            let _ = DeleteDC(mem_dc);

            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
