//! Gloss-aligned Windows 11 Native Liquid Glass Candidate Popup (`WS_EX_NOACTIVATE`).
//! Single-row 46 DIP Liquid Glass pill bar with:
//!   - 5-per-page pagination + compact `< 1/N >` control and full mouse interactivity
//!   - Strict achromatic Neutral Quartz (Light), Smoked-Quartz (Dark), and System High Contrast palettes
//!   - Windows 11 DWM `DWMSBT_TRANSIENTWINDOW` + `DWMWCP_ROUND` + suppressed native DWM border (`DWMWA_COLOR_NONE`)
//!     with graceful opaque fallback when Acrylic or DWM rounded corners are unavailable
//!   - Zero-allocation steady-state `WM_PAINT` with immediate `D2DERR_RECREATE_TARGET` recovery
//!   - Selection-stable pill widths, tail-safe middle elision, overhang-safe measurement, and integer DIP snapping
//!   - Mixed-DPI multi-monitor midpoint selection and vertical anchor hysteresis

use dmit_core::Candidate;
use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;
use std::sync::Once;
use windows::core::{HRESULT, PCWSTR};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_GRADIENT_STOP, D2D1_PIXEL_FORMAT, D2D_RECT_F,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1DCRenderTarget, ID2D1Factory, ID2D1LinearGradientBrush,
    ID2D1SolidColorBrush, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_EXTEND_MODE_CLAMP,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT, D2D1_GAMMA_2_2,
    D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE, D2D1_ROUNDED_RECT,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout,
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_LINE_METRICS, DWRITE_OVERHANG_METRICS, DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_METRICS,
    DWRITE_TEXT_RANGE, DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER,
    DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dwm::{
    DwmExtendFrameIntoClientArea, DwmSetWindowAttribute, DWMSBT_NONE, DWMSBT_TRANSIENTWINDOW,
    DWMWA_BORDER_COLOR, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DWM_SYSTEMBACKDROP_TYPE,
    DWM_WINDOW_CORNER_PREFERENCE,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, EndPaint,
    GetMonitorInfoW, GetSysColor, InvalidateRect, MonitorFromPoint, ScreenToClient, SelectObject,
    UpdateWindow, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, COLOR_GRAYTEXT, COLOR_HIGHLIGHT,
    COLOR_HIGHLIGHTTEXT, COLOR_WINDOW, COLOR_WINDOWFRAME, COLOR_WINDOWTEXT, DIB_RGB_COLORS,
    HBITMAP, HDC, HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTONEAREST, PAINTSTRUCT, SRCCOPY,
    SYS_COLOR_INDEX,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};
use windows::Win32::UI::Controls::{MARGINS, WM_MOUSELEAVE};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    ReleaseCapture, SetCapture, TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetClientRect, GetCursorPos, LoadCursorW,
    RegisterClassExW, SetCursor, SetWindowPos, ShowWindow, SystemParametersInfoW, CS_HREDRAW,
    CS_VREDRAW, GWLP_USERDATA, HCURSOR, HTCLIENT, HWND_TOPMOST, IDC_ARROW, IDC_HAND, MA_NOACTIVATE,
    SPI_GETHIGHCONTRAST, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
    SWP_SHOWWINDOW, SW_HIDE, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, WM_CAPTURECHANGED, WM_DPICHANGED,
    WM_ERASEBKGND, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEACTIVATE, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    WM_PAINT, WM_SETCURSOR, WM_SETTINGCHANGE, WM_SYSCOLORCHANGE, WM_THEMECHANGED, WNDCLASSEXW,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows_numerics::Vector2;

static REGISTER_CLASS: Once = Once::new();
const CLASS_NAME_W: &[u16] = &[
    b'D' as u16, b'm' as u16, b'i' as u16, b't' as u16, b'G' as u16, b'l' as u16, b'a' as u16,
    b's' as u16, b's' as u16, b'P' as u16, b'o' as u16, b'p' as u16, b'u' as u16, b'p' as u16, 0,
];

const PAGE_SIZE: usize = 5;

#[cfg(target_pointer_width = "64")]
#[inline]
unsafe fn get_window_userdata(hwnd: HWND) -> isize {
    windows::Win32::UI::WindowsAndMessaging::GetWindowLongPtrW(hwnd, GWLP_USERDATA)
}

#[cfg(target_pointer_width = "32")]
#[inline]
unsafe fn get_window_userdata(hwnd: HWND) -> isize {
    windows::Win32::UI::WindowsAndMessaging::GetWindowLongW(hwnd, GWLP_USERDATA) as isize
}

#[cfg(target_pointer_width = "64")]
#[inline]
unsafe fn set_window_userdata(hwnd: HWND, val: isize) {
    windows::Win32::UI::WindowsAndMessaging::SetWindowLongPtrW(hwnd, GWLP_USERDATA, val);
}

#[cfg(target_pointer_width = "32")]
#[inline]
unsafe fn set_window_userdata(hwnd: HWND, val: isize) {
    windows::Win32::UI::WindowsAndMessaging::SetWindowLongW(hwnd, GWLP_USERDATA, val as i32);
}
const WHEEL_DELTA: i32 = 120;

/// Shared corner radius matching Windows 11 `DWMWCP_ROUND` (`8.0 DIP`) across live & preview.
const SHELL_CORNER_R: f32 = 8.0;
const TRACK_CORNER_R: f32 = 7.0;
const PILL_CORNER_R: f32 = 4.5;
const D2DERR_RECREATE_TARGET: HRESULT = HRESULT(0x8899000C_u32 as i32);
const DWMWA_COLOR_NONE: u32 = 0xFFFFFFFE;

/// Win32 ABI-compatible `HIGHCONTRASTW` struct (avoids extra Win32_UI_Accessibility feature).
#[repr(C)]
struct HighContrastW {
    cb_size: u32,
    dw_flags: u32,
    lpsz_default_scheme: *mut u16,
}

const HCF_HIGHCONTRASTON: u32 = 0x0000_0001;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopupEvent {
    SelectCandidate(usize),
    PrevPage,
    NextPage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiTheme {
    Light,
    Dark,
    HighContrast,
}

impl UiTheme {
    pub fn detect_system() -> Self {
        unsafe {
            let mut hc = HighContrastW {
                cb_size: std::mem::size_of::<HighContrastW>() as u32,
                dw_flags: 0,
                lpsz_default_scheme: std::ptr::null_mut(),
            };
            if SystemParametersInfoW(
                SPI_GETHIGHCONTRAST,
                hc.cb_size,
                Some((&mut hc as *mut HighContrastW).cast::<c_void>()),
                SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
            )
            .is_ok()
                && (hc.dw_flags & HCF_HIGHCONTRASTON) != 0
            {
                return UiTheme::HighContrast;
            }

            let subkey = wide("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize");
            let val_name = wide("AppsUseLightTheme");
            let mut val: u32 = 1;
            let mut size: u32 = std::mem::size_of::<u32>() as u32;
            let status = RegGetValueW(
                HKEY_CURRENT_USER,
                PCWSTR(subkey.as_ptr()),
                PCWSTR(val_name.as_ptr()),
                RRF_RT_REG_DWORD,
                None,
                Some((&mut val as *mut u32).cast::<c_void>()),
                Some(&mut size),
            );
            if status.is_ok() && val == 0 {
                UiTheme::Dark
            } else {
                UiTheme::Light
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoverTarget {
    None,
    Pill(usize),
    PrevPage,
    NextPage,
}

/// Strictly achromatic (`R == G == B`) Gloss Neutral Quartz (Light), Smoked-Quartz (Dark),
/// and System High Contrast palette.
#[derive(Clone, Copy)]
struct GlossPalette {
    shell_bg: D2D1_COLOR_F,
    sheen_top: D2D1_COLOR_F,
    rim_top: D2D1_COLOR_F,
    rim_mid: D2D1_COLOR_F,
    rim_bottom: D2D1_COLOR_F,
    outer_edge: D2D1_COLOR_F,
    track_bg: D2D1_COLOR_F,
    track_rim_top: D2D1_COLOR_F,
    track_rim_mid: D2D1_COLOR_F,
    track_rim_bottom: D2D1_COLOR_F,
    sep_fg: D2D1_COLOR_F,
    active_shadow_contact: D2D1_COLOR_F,
    active_shadow_ambient: D2D1_COLOR_F,
    active_bg: D2D1_COLOR_F,
    active_glint: D2D1_COLOR_F,
    active_rim_top: D2D1_COLOR_F,
    active_rim_bottom: D2D1_COLOR_F,
    active_idx_fg: D2D1_COLOR_F,
    active_dim_idx_fg: D2D1_COLOR_F,
    active_text_fg: D2D1_COLOR_F,
    idle_idx_fg: D2D1_COLOR_F,
    idle_dim_idx_fg: D2D1_COLOR_F,
    idle_text_fg: D2D1_COLOR_F,
    hover_bg: D2D1_COLOR_F,
    hover_rim: D2D1_COLOR_F,
    pager_fg: D2D1_COLOR_F,
    pager_muted_fg: D2D1_COLOR_F,
}

#[inline]
fn gray(v: u8, a: f32) -> D2D1_COLOR_F {
    let f = (v as f32) / 255.0;
    D2D1_COLOR_F { r: f, g: f, b: f, a }
}

#[inline]
unsafe fn sys_color_f(idx: SYS_COLOR_INDEX, a: f32) -> D2D1_COLOR_F {
    let c = GetSysColor(idx);
    let r = (c & 0xFF) as f32 / 255.0;
    let g = ((c >> 8) & 0xFF) as f32 / 255.0;
    let b = ((c >> 16) & 0xFF) as f32 / 255.0;
    D2D1_COLOR_F { r, g, b, a }
}

unsafe fn is_high_contrast_dark() -> bool {
    let bg = sys_color_f(COLOR_WINDOW, 1.0);
    (0.299 * bg.r + 0.587 * bg.g + 0.114 * bg.b) < 0.5
}

unsafe fn gloss_palette(theme: UiTheme, has_acrylic: bool) -> GlossPalette {
    match theme {
        UiTheme::Light => GlossPalette {
            shell_bg: gray(255, if has_acrylic { 0.76 } else { 0.98 }),
            sheen_top: gray(255, 0.28),
            rim_top: gray(255, 0.96),
            rim_mid: gray(255, 0.34),
            rim_bottom: gray(255, 0.48),
            outer_edge: gray(0, 0.11),
            track_bg: gray(0, 0.095),
            track_rim_top: gray(0, 0.12),
            track_rim_mid: gray(0, 0.03),
            track_rim_bottom: gray(255, 0.78),
            sep_fg: gray(0, 0.095),
            active_shadow_contact: gray(0, 0.10),
            active_shadow_ambient: gray(0, 0.06),
            active_bg: gray(255, 0.99),
            active_glint: gray(255, 0.28),
            active_rim_top: gray(0, 0.11),
            active_rim_bottom: gray(0, 0.18),
            // WCAG AA >= 4.5:1 on both active white capsule and 9.5% recessed track
            active_idx_fg: gray(64, 0.96),
            active_dim_idx_fg: gray(110, 0.48),
            active_text_fg: gray(16, 1.0),
            idle_idx_fg: gray(74, 0.96),
            idle_dim_idx_fg: gray(104, 0.48),
            idle_text_fg: gray(44, 0.98),
            hover_bg: gray(0, 0.055),
            hover_rim: gray(0, 0.09),
            pager_fg: gray(60, 0.96),
            pager_muted_fg: gray(96, 0.55),
        },
        UiTheme::Dark => GlossPalette {
            shell_bg: gray(46, if has_acrylic { 0.70 } else { 0.97 }),
            sheen_top: gray(255, 0.11),
            rim_top: gray(255, 0.30),
            rim_mid: gray(255, 0.08),
            rim_bottom: gray(255, 0.14),
            outer_edge: gray(0, 0.50),
            track_bg: gray(0, 0.26),
            track_rim_top: gray(0, 0.38),
            track_rim_mid: gray(0, 0.08),
            track_rim_bottom: gray(255, 0.11),
            sep_fg: gray(255, 0.085),
            active_shadow_contact: gray(0, 0.26),
            active_shadow_ambient: gray(0, 0.16),
            active_bg: gray(104, 0.74),
            active_glint: gray(255, 0.14),
            active_rim_top: gray(255, 0.40),
            active_rim_bottom: gray(255, 0.08),
            // WCAG AA >= 4.5:1 over both elevated capsule and dark track
            active_idx_fg: gray(236, 0.96),
            active_dim_idx_fg: gray(200, 0.46),
            active_text_fg: gray(252, 1.0),
            idle_idx_fg: gray(184, 0.94),
            idle_dim_idx_fg: gray(162, 0.44),
            idle_text_fg: gray(218, 0.96),
            hover_bg: gray(255, 0.09),
            hover_rim: gray(255, 0.15),
            pager_fg: gray(196, 0.94),
            pager_muted_fg: gray(162, 0.50),
        },
        UiTheme::HighContrast => {
            let win_bg = sys_color_f(COLOR_WINDOW, 1.0);
            let win_fg = sys_color_f(COLOR_WINDOWTEXT, 1.0);
            let hi_bg = sys_color_f(COLOR_HIGHLIGHT, 1.0);
            let hi_fg = sys_color_f(COLOR_HIGHLIGHTTEXT, 1.0);
            let frame = sys_color_f(COLOR_WINDOWFRAME, 1.0);
            let gray_fg = sys_color_f(COLOR_GRAYTEXT, 1.0);
            let clear = D2D1_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
            let sep = D2D1_COLOR_F { a: 0.70, ..frame };
            let active_dim = D2D1_COLOR_F { a: 0.72, ..hi_fg };
            GlossPalette {
                shell_bg: win_bg,
                sheen_top: clear,
                rim_top: frame,
                rim_mid: frame,
                rim_bottom: frame,
                outer_edge: frame,
                track_bg: win_bg,
                track_rim_top: clear,
                track_rim_mid: clear,
                track_rim_bottom: clear,
                sep_fg: sep,
                active_shadow_contact: clear,
                active_shadow_ambient: clear,
                active_bg: hi_bg,
                active_glint: clear,
                active_rim_top: hi_fg,
                active_rim_bottom: hi_fg,
                active_idx_fg: hi_fg,
                active_dim_idx_fg: active_dim,
                active_text_fg: hi_fg,
                idle_idx_fg: win_fg,
                idle_dim_idx_fg: gray_fg,
                idle_text_fg: win_fg,
                hover_bg: win_bg,
                hover_rim: hi_bg,
                pager_fg: win_fg,
                pager_muted_fg: gray_fg,
            }
        }
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Tail-safe middle elision: keeps both the prefix AND the newest tail characters visible.
fn elide_middle(chars: &[char], keep_chars: usize) -> String {
    if chars.len() <= keep_chars + 3 {
        return chars.iter().collect();
    }
    let keep = keep_chars.max(2);
    let head = ((keep * 45) / 100).max(1);
    let tail = (keep - head).max(1);
    let mut out = String::with_capacity((head + tail + 3) * 3);
    for &c in &chars[..head] {
        out.push(c);
    }
    out.push_str("...");
    for &c in &chars[chars.len() - tail..] {
        out.push(c);
    }
    out
}

/// Water-filling cap: computes the largest uniform pill width cap `T` such that
/// `sum(min(w, T)) <= budget`. Short pills stay at full natural width; only wide pills shrink.
fn waterfill_cap(widths: &[f32], budget: f32) -> f32 {
    if widths.is_empty() {
        return budget.max(1.0);
    }
    let mut sorted: Vec<f32> = widths.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut remaining = budget;
    let n = sorted.len();
    for (i, &w) in sorted.iter().enumerate() {
        let left = (n - i) as f32;
        let fair = (remaining / left).floor();
        if w <= fair {
            remaining -= w;
        } else {
            return fair.max(1.0);
        }
    }
    (*sorted.last().unwrap_or(&budget)).max(1.0)
}

unsafe fn measure_layout_width(layout: &IDWriteTextLayout) -> f32 {
    let mut m = DWRITE_TEXT_METRICS::default();
    let _ = layout.GetMetrics(&mut m);
    let extra_r = layout
        .GetOverhangMetrics()
        .map(|ov: DWRITE_OVERHANG_METRICS| ov.right.max(0.0))
        .unwrap_or(0.0);
    (m.widthIncludingTrailingWhitespace + extra_r).ceil()
}

struct D2dEngine {
    d2d_factory: ID2D1Factory,
    dwrite_factory: IDWriteFactory,
    fmt_index: IDWriteTextFormat,
    fmt_cand: IDWriteTextFormat,
    fmt_active: IDWriteTextFormat,
    fmt_pager_num: IDWriteTextFormat,
    fmt_pager_arrow: IDWriteTextFormat,
    ref_baseline_offset: f32,
}

impl D2dEngine {
    unsafe fn new() -> Result<Self, String> {
        let d2d_factory: ID2D1Factory =
            D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
                .map_err(|e| format!("D2D1CreateFactory failed: {e}"))?;
        let dwrite_factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)
            .map_err(|e| format!("DWriteCreateFactory failed: {e}"))?;

        let ui_font = wide("Segoe UI Variable Text");
        let locale = wide("zh-CN");

        let make_fmt = |size: f32, weight, align, trim: bool| -> Result<IDWriteTextFormat, String> {
            let fmt = dwrite_factory
                .CreateTextFormat(
                    PCWSTR(ui_font.as_ptr()),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    PCWSTR(locale.as_ptr()),
                )
                .map_err(|e| format!("CreateTextFormat failed: {e}"))?;
            let _ = fmt.SetTextAlignment(align);
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR);
            let _ = fmt.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
            if trim {
                if let Ok(ellipsis) = dwrite_factory.CreateEllipsisTrimmingSign(&fmt) {
                    let tr = DWRITE_TRIMMING {
                        granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                        delimiter: 0,
                        delimiterCount: 0,
                    };
                    let _ = fmt.SetTrimming(&tr, &ellipsis);
                }
            }
            Ok(fmt)
        };

        let fmt_index =
            make_fmt(11.0, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_TEXT_ALIGNMENT_LEADING, false)?;
        let fmt_cand =
            make_fmt(14.5, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING, true)?;
        // Keep active weight NORMAL (400) so CJK (Microsoft YaHei UI) and Latin (Segoe UI Variable)
        // never diverge in weight or shift pill width when cycling selection.
        let fmt_active =
            make_fmt(14.5, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING, true)?;
        let fmt_pager_num =
            make_fmt(11.0, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_TEXT_ALIGNMENT_CENTER, false)?;
        let fmt_pager_arrow =
            make_fmt(13.5, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_TEXT_ALIGNMENT_CENTER, false)?;

        // Measure canonical mixed CJK+Latin baseline height once for exact vertical centering
        let sample: Vec<u16> = "中Ag".encode_utf16().collect();
        let mut ref_baseline_offset = 5.4f32;
        if let Ok(lay) = dwrite_factory.CreateTextLayout(&sample, &fmt_cand, 200.0, 48.0) {
            let mut lm = [DWRITE_LINE_METRICS::default()];
            let mut cnt = 0u32;
            if lay.GetLineMetrics(Some(&mut lm), &mut cnt).is_ok() && cnt > 0 {
                ref_baseline_offset = lm[0].baseline - lm[0].height * 0.5;
            }
        }

        Ok(Self {
            d2d_factory,
            dwrite_factory,
            fmt_index,
            fmt_cand,
            fmt_active,
            fmt_pager_num,
            fmt_pager_arrow,
            ref_baseline_offset,
        })
    }

    unsafe fn make_layout(
        &self,
        fmt: &IDWriteTextFormat,
        text: &str,
        max_w: f32,
        max_h: f32,
    ) -> Result<(IDWriteTextLayout, f32, f32, f32), String> {
        let utf16: Vec<u16> = text.encode_utf16().collect();
        let layout = self
            .dwrite_factory
            .CreateTextLayout(&utf16, fmt, max_w.max(1.0), max_h.max(1.0))
            .map_err(|e| format!("CreateTextLayout: {e}"))?;
        let mut m = DWRITE_TEXT_METRICS::default();
        let _ = layout.GetMetrics(&mut m);
        let extra_r = layout
            .GetOverhangMetrics()
            .map(|ov: DWRITE_OVERHANG_METRICS| ov.right.max(0.0))
            .unwrap_or(0.0);
        let mut lm = [DWRITE_LINE_METRICS::default()];
        let mut cnt = 0u32;
        let (baseline, line_h) = if layout.GetLineMetrics(Some(&mut lm), &mut cnt).is_ok() && cnt > 0
        {
            (lm[0].baseline, lm[0].height)
        } else {
            (m.height * 0.8, m.height)
        };
        let width = (m.widthIncludingTrailingWhitespace + extra_r).ceil();
        Ok((layout, width, baseline, line_h))
    }

    /// Build a candidate text layout guaranteed to fit within `max_txt_w`, using tail-safe
    /// middle elision when text exceeds `max_txt_w` and re-measuring overhangs after suffix bolding.
    unsafe fn make_fitted_candidate_layout(
        &self,
        fmt: &IDWriteTextFormat,
        text: &str,
        max_txt_w: f32,
        pill_h: f32,
        suffix_bold_stem: Option<&str>,
    ) -> Result<(IDWriteTextLayout, f32, f32), String> {
        let max_txt_w = max_txt_w.max(20.0);
        let (layout, mut width, baseline, _) = self.make_layout(fmt, text, 2000.0, pill_h)?;

        // Subtle suffix bolding on English prefix completions (`docume` -> docume**nt**).
        // Re-measure including `GetOverhangMetrics().right` AFTER bolding so right-edge glyphs never clip.
        if let Some(stem) = suffix_bold_stem {
            if text.len() > stem.len()
                && text.is_ascii()
                && text[..stem.len()].eq_ignore_ascii_case(stem)
            {
                let range = DWRITE_TEXT_RANGE {
                    startPosition: stem.len() as u32,
                    length: (text.len() - stem.len()) as u32,
                };
                let _ = layout.SetFontWeight(DWRITE_FONT_WEIGHT_SEMI_BOLD, range);
                width = width.max(measure_layout_width(&layout));
            }
        }

        if width <= max_txt_w {
            let _ = layout.SetMaxWidth((width + 2.0).max(20.0));
            return Ok((layout, width, baseline));
        }

        let chars: Vec<char> = text.chars().collect();
        if chars.len() <= 5 {
            let _ = layout.SetMaxWidth(max_txt_w);
            return Ok((layout, max_txt_w.ceil(), baseline));
        }

        // Binary search for the maximum number of kept head+tail characters that fit `max_txt_w`.
        let mut lo = 2usize;
        let mut hi = chars.len().saturating_sub(4).max(2);
        let mut best: Option<(IDWriteTextLayout, f32, f32)> = None;

        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let elided = elide_middle(&chars, mid);
            let (cand_layout, cand_w, cand_base, _) =
                self.make_layout(fmt, &elided, 2000.0, pill_h)?;
            if cand_w <= max_txt_w {
                best = Some((cand_layout, cand_w, cand_base));
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }

        if let Some((best_layout, best_w, best_base)) = best {
            let _ = best_layout.SetMaxWidth((best_w + 2.0).max(20.0));
            Ok((best_layout, best_w, best_base))
        } else {
            let fallback_str = elide_middle(&chars, 2);
            let (fb_layout, _, fb_base, _) =
                self.make_layout(fmt, &fallback_str, max_txt_w, pill_h)?;
            Ok((fb_layout, max_txt_w.ceil(), fb_base))
        }
    }

    unsafe fn create_dc_target(&self, dpi: u32) -> Result<ID2D1DCRenderTarget, String> {
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_DEFAULT,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: dpi as f32,
            dpiY: dpi as f32,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        let rt = self
            .d2d_factory
            .CreateDCRenderTarget(&props)
            .map_err(|e| format!("CreateDCRenderTarget failed: {e}"))?;
        rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        Ok(rt)
    }
}

struct CachedBrushes {
    theme: UiTheme,
    has_acrylic: bool,
    shell_bg: ID2D1SolidColorBrush,
    outer_edge: ID2D1SolidColorBrush,
    track_bg: ID2D1SolidColorBrush,
    sep_fg: ID2D1SolidColorBrush,
    active_shadow_contact: ID2D1SolidColorBrush,
    active_shadow_ambient: ID2D1SolidColorBrush,
    active_bg: ID2D1SolidColorBrush,
    active_idx_fg: ID2D1SolidColorBrush,
    active_dim_idx_fg: ID2D1SolidColorBrush,
    active_text_fg: ID2D1SolidColorBrush,
    idle_idx_fg: ID2D1SolidColorBrush,
    idle_dim_idx_fg: ID2D1SolidColorBrush,
    idle_text_fg: ID2D1SolidColorBrush,
    hover_bg: ID2D1SolidColorBrush,
    hover_rim: ID2D1SolidColorBrush,
    pager_fg: ID2D1SolidColorBrush,
    pager_muted_fg: ID2D1SolidColorBrush,
    sheen: ID2D1LinearGradientBrush,
    inner_rim: ID2D1LinearGradientBrush,
    track_rim: ID2D1LinearGradientBrush,
    active_glint: ID2D1LinearGradientBrush,
    active_rim: ID2D1LinearGradientBrush,
}

impl CachedBrushes {
    unsafe fn new(
        rt: &ID2D1DCRenderTarget,
        theme: UiTheme,
        has_acrylic: bool,
    ) -> Result<Self, String> {
        let pal = gloss_palette(theme, has_acrylic);
        let solid = |c: &D2D1_COLOR_F| -> Result<ID2D1SolidColorBrush, String> {
            rt.CreateSolidColorBrush(c, None)
                .map_err(|e| format!("CreateSolidColorBrush: {e}"))
        };
        let grad = |stops: &[D2D1_GRADIENT_STOP]| -> Result<ID2D1LinearGradientBrush, String> {
            let sc = rt
                .CreateGradientStopCollection(stops, D2D1_GAMMA_2_2, D2D1_EXTEND_MODE_CLAMP)
                .map_err(|e| format!("CreateGradientStopCollection: {e}"))?;
            let props = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES {
                startPoint: Vector2 { X: 0.0, Y: 0.0 },
                endPoint: Vector2 { X: 0.0, Y: 100.0 },
            };
            rt.CreateLinearGradientBrush(&props, None, &sc)
                .map_err(|e| format!("CreateLinearGradientBrush: {e}"))
        };

        Ok(Self {
            theme,
            has_acrylic,
            shell_bg: solid(&pal.shell_bg)?,
            outer_edge: solid(&pal.outer_edge)?,
            track_bg: solid(&pal.track_bg)?,
            sep_fg: solid(&pal.sep_fg)?,
            active_shadow_contact: solid(&pal.active_shadow_contact)?,
            active_shadow_ambient: solid(&pal.active_shadow_ambient)?,
            active_bg: solid(&pal.active_bg)?,
            active_idx_fg: solid(&pal.active_idx_fg)?,
            active_dim_idx_fg: solid(&pal.active_dim_idx_fg)?,
            active_text_fg: solid(&pal.active_text_fg)?,
            idle_idx_fg: solid(&pal.idle_idx_fg)?,
            idle_dim_idx_fg: solid(&pal.idle_dim_idx_fg)?,
            idle_text_fg: solid(&pal.idle_text_fg)?,
            hover_bg: solid(&pal.hover_bg)?,
            hover_rim: solid(&pal.hover_rim)?,
            pager_fg: solid(&pal.pager_fg)?,
            pager_muted_fg: solid(&pal.pager_muted_fg)?,
            sheen: grad(&[
                D2D1_GRADIENT_STOP { position: 0.0, color: pal.sheen_top },
                D2D1_GRADIENT_STOP { position: 1.0, color: gray(255, 0.0) },
            ])?,
            inner_rim: grad(&[
                D2D1_GRADIENT_STOP { position: 0.0, color: pal.rim_top },
                D2D1_GRADIENT_STOP { position: 0.45, color: pal.rim_mid },
                D2D1_GRADIENT_STOP { position: 1.0, color: pal.rim_bottom },
            ])?,
            track_rim: grad(&[
                D2D1_GRADIENT_STOP { position: 0.0, color: pal.track_rim_top },
                D2D1_GRADIENT_STOP { position: 0.5, color: pal.track_rim_mid },
                D2D1_GRADIENT_STOP { position: 1.0, color: pal.track_rim_bottom },
            ])?,
            active_glint: grad(&[
                D2D1_GRADIENT_STOP { position: 0.0, color: pal.active_glint },
                D2D1_GRADIENT_STOP { position: 0.55, color: gray(255, 0.0) },
            ])?,
            active_rim: grad(&[
                D2D1_GRADIENT_STOP { position: 0.0, color: pal.active_rim_top },
                D2D1_GRADIENT_STOP { position: 1.0, color: pal.active_rim_bottom },
            ])?,
        })
    }
}

struct CachedSurface {
    mem_dc: HDC,
    hbmp: HBITMAP,
    old_bmp: HGDIOBJ,
    w: i32,
    h: i32,
}

impl CachedSurface {
    unsafe fn ensure(slot: &mut Option<Self>, w: i32, h: i32) -> Result<HDC, String> {
        let w = w.max(1);
        let h = h.max(1);
        if let Some(surf) = slot.as_ref() {
            if surf.w == w && surf.h == h {
                return Ok(surf.mem_dc);
            }
        }
        *slot = None;
        let mem_dc = CreateCompatibleDC(None);
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h, // top-down 32bpp BGRA
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut c_void = std::ptr::null_mut();
        let hbmp = CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
            .map_err(|e| format!("CreateDIBSection: {e}"))?;
        let old_bmp = SelectObject(mem_dc, hbmp.into());
        *slot = Some(Self {
            mem_dc,
            hbmp,
            old_bmp,
            w,
            h,
        });
        Ok(mem_dc)
    }
}

impl Drop for CachedSurface {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.mem_dc, self.old_bmp);
            let _ = DeleteObject(self.hbmp.into());
            let _ = DeleteDC(self.mem_dc);
        }
    }
}

struct CachedRenderTarget {
    rt: ID2D1DCRenderTarget,
    dpi: u32,
    brushes: CachedBrushes,
}

struct PillDip {
    cand_index: usize,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
    index_x: f32,
    text_x: f32,
    idx_layout: IDWriteTextLayout,
    idx_baseline: f32,
    txt_layout: IDWriteTextLayout,
    txt_baseline: f32,
    is_selected: bool,
}

struct PagerDip {
    sep_x: f32,
    prev_rect: (f32, f32, f32, f32),
    next_rect: (f32, f32, f32, f32),
    prev_layout: IDWriteTextLayout,
    prev_baseline: f32,
    label_x: f32,
    label_layout: IDWriteTextLayout,
    label_baseline: f32,
    next_layout: IDWriteTextLayout,
    next_baseline: f32,
    has_prev: bool,
    has_next: bool,
}

#[derive(Default)]
struct PopupModel {
    pills: Vec<PillDip>,
    pager: Option<PagerDip>,
    track_rect: (f32, f32, f32, f32),
    width_dip: f32,
    height_dip: f32,
    dpi: u32,
    theme: Option<UiTheme>,
    inline_digits_hint: bool,
}

impl PopupModel {
    fn physical_size(&self) -> (i32, i32) {
        let scale = (self.dpi.max(96) as f32) / 96.0;
        (
            (self.width_dip * scale).ceil() as i32,
            (self.height_dip * scale).ceil() as i32,
        )
    }

    fn hit_test_dip(&self, x_dip: f32, y_dip: f32) -> HoverTarget {
        for (idx, pill) in self.pills.iter().enumerate() {
            if x_dip >= pill.left
                && x_dip <= pill.right
                && y_dip >= pill.top
                && y_dip <= pill.bottom
            {
                return HoverTarget::Pill(idx);
            }
        }
        if let Some(pager) = &self.pager {
            let (pl, pt, pr, pb) = pager.prev_rect;
            if x_dip >= pl && x_dip <= pr && y_dip >= pt && y_dip <= pb {
                return HoverTarget::PrevPage;
            }
            let (nl, nt, nr, nb) = pager.next_rect;
            if x_dip >= nl && x_dip <= nr && y_dip >= nt && y_dip <= nb {
                return HoverTarget::NextPage;
            }
        }
        HoverTarget::None
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_popup_model(
    d2d: &D2dEngine,
    _preedit: &str,
    candidates: &[Candidate],
    selected: usize,
    _decode_us: u64,
    dpi: u32,
    max_width_dip: f32,
    theme: UiTheme,
    inline_digits_hint: bool,
) -> Result<PopupModel, String> {
    // Sleek single-row 46 DIP Liquid Glass pill bar (no top pinyin header row).
    let max_w = max_width_dip.max(160.0);
    let pad_x = 6.0f32;
    let pad_y = 6.0f32;
    let track_top = pad_y;
    let track_pad = 3.0f32;
    let pill_h = 28.0f32;
    let pill_top = track_top + track_pad;
    let pill_bottom = pill_top + pill_h;
    let track_h = pill_h + track_pad * 2.0;
    let total_h = pad_y + track_h + pad_y;

    let track_left = pad_x;
    let pill_pad_x = 12.0f32;
    let idx_gap = 6.0f32;
    let pill_gap = 2.0f32;

    let total = candidates.len();
    let sel_clamped = selected.min(total.saturating_sub(1));
    let page_idx = sel_clamped / PAGE_SIZE;
    let page_start = page_idx * PAGE_SIZE;
    let page_end = (page_start + PAGE_SIZE).min(total);
    let page_slice = &candidates[page_start..page_end];
    let sel_in_page = sel_clamped.saturating_sub(page_start);
    let total_pages = (total + PAGE_SIZE - 1) / PAGE_SIZE;

    // Pre-measure compact pagination control when > 5 candidates exist so it always fits cleanly.
    let pager_sep_gap = 4.0f32;
    let pager_btn_w = 18.0f32;
    let pager_meta = if total_pages > 1 {
        let label_str = format!("{}/{}", page_idx + 1, total_pages);
        let (label_layout, label_raw_w, label_base, _) =
            d2d.make_layout(&d2d.fmt_pager_num, &label_str, 64.0, pill_h)?;
        let label_box_w = (label_raw_w + 4.0).max(20.0).ceil();
        let _ = label_layout.SetMaxWidth(label_box_w);

        let (prev_layout, _, prev_base, _) =
            d2d.make_layout(&d2d.fmt_pager_arrow, "\u{2039}", pager_btn_w, pill_h)?;
        let (next_layout, _, next_base, _) =
            d2d.make_layout(&d2d.fmt_pager_arrow, "\u{203A}", pager_btn_w, pill_h)?;
        let total_pager_w = (pager_sep_gap + pager_btn_w + label_box_w + pager_btn_w).ceil();
        Some((
            label_layout,
            label_base,
            label_box_w,
            prev_layout,
            prev_base,
            next_layout,
            next_base,
            total_pager_w,
        ))
    } else {
        None
    };

    let pager_reserve_w = pager_meta.as_ref().map(|m| m.7).unwrap_or(0.0);
    let avail_pills_w = (max_w - pad_x * 2.0 - track_pad * 2.0 - pager_reserve_w).max(60.0);

    // Detect English prefix completion scenario (`docume` -> `document`, `documents`...) on page 0.
    let prefix_stem: Option<&str> = if page_start == 0 {
        candidates
            .first()
            .filter(|c| {
                c.is_raw_ascii
                    && c.text.len() >= 3
                    && c.text.bytes().all(|b| b.is_ascii_alphabetic())
            })
            .map(|c| c.text.as_str())
    } else {
        None
    };

    struct DraftPill {
        page_slot: usize,
        cand_index: usize,
        is_selected: bool,
        idx_layout: IDWriteTextLayout,
        idx_w: f32,
        idx_base: f32,
        txt_layout: IDWriteTextLayout,
        txt_w: f32,
        txt_base: f32,
        pill_w: f32,
    }

    let n = page_slice.len();
    // Selection-independent per-pill soft text cap so Tab/Up/Down never jitters pill widths.
    let per_pill_max_txt = if n <= 1 {
        (avail_pills_w - pill_pad_x * 2.0 - 16.0 - idx_gap).max(32.0)
    } else {
        (avail_pills_w * 0.56).clamp(110.0, 340.0)
    };

    let mut drafts: Vec<DraftPill> = Vec::with_capacity(n);
    for (i, cand) in page_slice.iter().enumerate() {
        let is_selected = i == sel_in_page;
        let idx_str = format!("{}", i + 1);
        let (idx_layout, idx_w, idx_base, _) =
            d2d.make_layout(&d2d.fmt_index, &idx_str, 32.0, pill_h)?;
        let txt_fmt = if is_selected { &d2d.fmt_active } else { &d2d.fmt_cand };
        let bold_stem = if page_start == 0 && i > 0 { prefix_stem } else { None };
        let (txt_layout, txt_w, txt_base) = d2d.make_fitted_candidate_layout(
            txt_fmt,
            &cand.text,
            per_pill_max_txt,
            pill_h,
            bold_stem,
        )?;
        let pill_w = (pill_pad_x + idx_w + idx_gap + txt_w + pill_pad_x).ceil();
        drafts.push(DraftPill {
            page_slot: i,
            cand_index: page_start + i,
            is_selected,
            idx_layout,
            idx_w,
            idx_base,
            txt_layout,
            txt_w,
            txt_base,
            pill_w,
        });
    }

    // Decide which pills fit and apply selection-independent water-filling when wide candidates
    // exceed `avail_pills_w`, always guaranteeing `sel_in_page` is rendered on screen without
    // crushing 8-12 char sentences into indistinguishable `可...很重要` stubs.
    let min_pill_w = 156.0f32;
    let total_nat_w = drafts.iter().map(|d| d.pill_w).sum::<f32>()
        + pill_gap * (drafts.len().saturating_sub(1) as f32);

    let (win_start, win_end) = if total_nat_w <= avail_pills_w || drafts.len() <= 1 {
        (0usize, drafts.len())
    } else {
        let max_count = (((avail_pills_w + pill_gap) / (min_pill_w + pill_gap)).floor() as usize)
            .clamp(1, drafts.len());
        if max_count >= drafts.len() {
            (0usize, drafts.len())
        } else {
            let half = max_count / 2;
            let mut ws = sel_in_page.saturating_sub(half);
            if ws + max_count > drafts.len() {
                ws = drafts.len() - max_count;
            }
            (ws, ws + max_count)
        }
    };

    let visible_count = win_end.saturating_sub(win_start);
    let visible_nat_w = drafts[win_start..win_end]
        .iter()
        .map(|d| d.pill_w)
        .sum::<f32>()
        + pill_gap * (visible_count.saturating_sub(1) as f32);

    if visible_count > 0 && visible_nat_w > avail_pills_w {
        let pill_budget =
            (avail_pills_w - pill_gap * (visible_count.saturating_sub(1) as f32)).max(44.0);
        let widths: Vec<f32> = drafts[win_start..win_end].iter().map(|d| d.pill_w).collect();
        let cap_w = waterfill_cap(&widths, pill_budget);

        for d in &mut drafts[win_start..win_end] {
            if d.pill_w > cap_w {
                let target_txt_w = (cap_w - pill_pad_x * 2.0 - d.idx_w - idx_gap).max(20.0);
                let txt_fmt = if d.is_selected { &d2d.fmt_active } else { &d2d.fmt_cand };
                let bold_stem = if page_start == 0 && d.page_slot > 0 {
                    prefix_stem
                } else {
                    None
                };
                let (new_layout, new_w, new_base) = d2d.make_fitted_candidate_layout(
                    txt_fmt,
                    &page_slice[d.page_slot].text,
                    target_txt_w,
                    pill_h,
                    bold_stem,
                )?;
                d.txt_layout = new_layout;
                d.txt_w = new_w;
                d.txt_base = new_base;
                d.pill_w = (pill_pad_x + d.idx_w + idx_gap + d.txt_w + pill_pad_x)
                    .ceil()
                    .min(cap_w.floor().max(44.0));
            }
        }
    }

    // Assemble final snapped integer-DIP pills.
    let mut pills = Vec::with_capacity(visible_count);
    let mut x_cur = (track_left + track_pad).round();
    for d in drafts.into_iter().skip(win_start).take(visible_count) {
        let left = x_cur.round();
        let right = (left + d.pill_w).round();
        let index_x = (left + pill_pad_x).round();
        let text_x = (index_x + d.idx_w + idx_gap).round();
        let final_txt_box = (right - pill_pad_x - text_x + 2.0).max(20.0);
        let _ = d.txt_layout.SetMaxWidth(final_txt_box);

        pills.push(PillDip {
            cand_index: d.cand_index,
            left,
            top: pill_top.round(),
            right,
            bottom: pill_bottom.round(),
            index_x,
            text_x,
            idx_layout: d.idx_layout,
            idx_baseline: d.idx_base,
            txt_layout: d.txt_layout,
            txt_baseline: d.txt_base,
            is_selected: d.is_selected,
        });
        x_cur = (right + pill_gap).round();
    }

    let pills_right = pills
        .last()
        .map(|p| p.right)
        .unwrap_or((track_left + track_pad + 96.0).round());

    let (pager, content_right) = if let Some((
        label_layout,
        label_base,
        label_box_w,
        prev_layout,
        prev_base,
        next_layout,
        next_base,
        _,
    )) = pager_meta
    {
        let sep_x = (pills_right + pager_sep_gap * 0.5).round();
        let prev_l = (pills_right + pager_sep_gap).round();
        let prev_r = (prev_l + pager_btn_w).round();
        let label_x = prev_r;
        let next_l = (label_x + label_box_w).round();
        let next_r = (next_l + pager_btn_w).round();
        (
            Some(PagerDip {
                sep_x,
                prev_rect: (prev_l, pill_top.round(), prev_r, pill_bottom.round()),
                next_rect: (next_l, pill_top.round(), next_r, pill_bottom.round()),
                prev_layout,
                prev_baseline: prev_base,
                label_x,
                label_layout,
                label_baseline: label_base,
                next_layout,
                next_baseline: next_base,
                has_prev: page_idx > 0,
                has_next: page_idx + 1 < total_pages,
            }),
            next_r,
        )
    } else {
        (None, pills_right)
    };

    let track_right = (content_right + track_pad).round();
    let width_dip = (track_right + pad_x).round().clamp(96.0, max_w);
    let final_track_right = (width_dip - pad_x).round().max(track_left + 40.0);

    Ok(PopupModel {
        pills,
        pager,
        track_rect: (
            track_left.round(),
            track_top.round(),
            final_track_right,
            (track_top + track_h).round(),
        ),
        width_dip,
        height_dip: total_h.round(),
        dpi,
        theme: Some(theme),
        inline_digits_hint,
    })
}

/// Paint Gloss Liquid Glass popup into a bound Direct2D DC target using pre-cached brushes & layouts.
/// `clip_rounded`: false when Windows 11 `DWMWCP_ROUND` owns the outer clip (zero corner gap),
/// true when DWM rounded corners are unavailable or in offscreen preview rendering.
unsafe fn paint_model_d2d(
    d2d: &D2dEngine,
    rt: &ID2D1DCRenderTarget,
    brushes: &CachedBrushes,
    model: &PopupModel,
    hover: HoverTarget,
    client_w_dip: f32,
    client_h_dip: f32,
    clip_rounded: bool,
) -> std::result::Result<(), windows_core::Error> {
    let w = client_w_dip.max(model.width_dip);
    let h = client_h_dip.max(model.height_dip);
    let is_hc = brushes.theme == UiTheme::HighContrast;

    rt.BeginDraw();
    rt.Clear(Some(&D2D1_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }));

    // 1. Translucent Gloss Liquid Glass shell + calm 2-stop top-down wash
    let shell_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F { left: 0.0, top: 0.0, right: w, bottom: h },
        radiusX: SHELL_CORNER_R,
        radiusY: SHELL_CORNER_R,
    };
    let outer_inset = if is_hc { 0.75 } else { 0.375 };
    let outer_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: outer_inset,
            top: outer_inset,
            right: w - outer_inset,
            bottom: h - outer_inset,
        },
        radiusX: (SHELL_CORNER_R - outer_inset).max(1.0),
        radiusY: (SHELL_CORNER_R - outer_inset).max(1.0),
    };
    brushes.sheen.SetStartPoint(Vector2 { X: w * 0.15, Y: 0.0 });
    brushes.sheen.SetEndPoint(Vector2 { X: w * 0.25, Y: h * 0.65 });

    if clip_rounded {
        rt.FillRoundedRectangle(&shell_rr, &brushes.shell_bg);
        if !is_hc {
            rt.FillRoundedRectangle(&shell_rr, &brushes.sheen);
        }
    } else {
        let full_rc = D2D_RECT_F { left: 0.0, top: 0.0, right: w, bottom: h };
        rt.FillRectangle(&full_rc, &brushes.shell_bg);
        if !is_hc {
            rt.FillRectangle(&full_rc, &brushes.sheen);
        }
    }

    // 2. Recessed segmented track with concentric corner radius
    let (tl, tt, tr, tb) = model.track_rect;
    let track_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F { left: tl, top: tt, right: tr, bottom: tb },
        radiusX: TRACK_CORNER_R,
        radiusY: TRACK_CORNER_R,
    };
    if !is_hc {
        rt.FillRoundedRectangle(&track_rr, &brushes.track_bg);
        brushes.track_rim.SetStartPoint(Vector2 { X: tl, Y: tt });
        brushes.track_rim.SetEndPoint(Vector2 { X: tl, Y: tb });
        rt.DrawRoundedRectangle(&track_rr, &brushes.track_rim, 0.75, None);
    }

    // 3. Candidate pills (selected capsule, hover feedback, or clean idle separation)
    for (idx, pill) in model.pills.iter().enumerate() {
        let is_hovered = hover == HoverTarget::Pill(idx);
        let prev_hovered = idx > 0 && hover == HoverTarget::Pill(idx - 1);

        // Draw subtle vertical hairline between adjacent neutral unselected pills
        if idx > 0
            && !pill.is_selected
            && !model.pills[idx - 1].is_selected
            && !is_hovered
            && !prev_hovered
        {
            let sx = (pill.left - 1.0).round() + 0.5;
            rt.DrawLine(
                Vector2 { X: sx, Y: pill.top + 7.0 },
                Vector2 { X: sx, Y: pill.bottom - 7.0 },
                &brushes.sep_fg,
                1.0,
                None,
            );
        }

        let cap_rr = D2D1_ROUNDED_RECT {
            rect: D2D_RECT_F {
                left: pill.left,
                top: pill.top,
                right: pill.right,
                bottom: pill.bottom,
            },
            radiusX: PILL_CORNER_R,
            radiusY: PILL_CORNER_R,
        };

        if pill.is_selected {
            if !is_hc {
                // 2-pass soft diffused elevation shadow
                let amb_rr = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: pill.left - 0.5,
                        top: pill.top + 1.0,
                        right: pill.right + 0.5,
                        bottom: pill.bottom + 2.0,
                    },
                    radiusX: PILL_CORNER_R + 0.5,
                    radiusY: PILL_CORNER_R + 0.5,
                };
                rt.FillRoundedRectangle(&amb_rr, &brushes.active_shadow_ambient);

                let contact_rr = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: pill.left,
                        top: pill.top + 0.75,
                        right: pill.right,
                        bottom: pill.bottom + 1.0,
                    },
                    radiusX: PILL_CORNER_R,
                    radiusY: PILL_CORNER_R,
                };
                rt.FillRoundedRectangle(&contact_rr, &brushes.active_shadow_contact);
            }

            // Active capsule body
            rt.FillRoundedRectangle(&cap_rr, &brushes.active_bg);

            if !is_hc {
                // Top-left directional specular glint
                brushes.active_glint.SetStartPoint(Vector2 { X: pill.left, Y: pill.top });
                brushes.active_glint.SetEndPoint(Vector2 {
                    X: pill.left + (pill.right - pill.left) * 0.65,
                    Y: pill.bottom,
                });
                rt.FillRoundedRectangle(&cap_rr, &brushes.active_glint);
            }

            // Crisp active capsule rim
            let rim_inset = 0.5;
            let active_rim_rr = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: pill.left + rim_inset,
                    top: pill.top + rim_inset,
                    right: pill.right - rim_inset,
                    bottom: pill.bottom - rim_inset,
                },
                radiusX: (PILL_CORNER_R - rim_inset).max(1.0),
                radiusY: (PILL_CORNER_R - rim_inset).max(1.0),
            };
            brushes.active_rim.SetStartPoint(Vector2 { X: pill.left, Y: pill.top });
            brushes.active_rim.SetEndPoint(Vector2 { X: pill.left, Y: pill.bottom });
            rt.DrawRoundedRectangle(&active_rim_rr, &brushes.active_rim, 1.0, None);
        } else if is_hovered {
            if !is_hc {
                rt.FillRoundedRectangle(&cap_rr, &brushes.hover_bg);
            }
            let hover_rim_rr = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: pill.left + 0.5,
                    top: pill.top + 0.5,
                    right: pill.right - 0.5,
                    bottom: pill.bottom - 0.5,
                },
                radiusX: (PILL_CORNER_R - 0.5).max(1.0),
                radiusY: (PILL_CORNER_R - 0.5).max(1.0),
            };
            rt.DrawRoundedRectangle(
                &hover_rim_rr,
                &brushes.hover_rim,
                if is_hc { 1.5 } else { 1.0 },
                None,
            );
        }

        // Exact pixel-snapped baseline locking across index digits, Latin, and CJK pills
        let pill_baseline_y = (pill.top + pill.bottom) * 0.5 + d2d.ref_baseline_offset;
        let idx_y = (pill_baseline_y - pill.idx_baseline).round();
        let txt_y = (pill_baseline_y - pill.txt_baseline).round();

        let idx_brush = if pill.is_selected {
            if model.inline_digits_hint {
                &brushes.active_dim_idx_fg
            } else {
                &brushes.active_idx_fg
            }
        } else if model.inline_digits_hint {
            &brushes.idle_dim_idx_fg
        } else {
            &brushes.idle_idx_fg
        };

        rt.DrawTextLayout(
            Vector2 { X: pill.index_x, Y: idx_y },
            &pill.idx_layout,
            idx_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
        rt.DrawTextLayout(
            Vector2 { X: pill.text_x, Y: txt_y },
            &pill.txt_layout,
            if pill.is_selected {
                &brushes.active_text_fg
            } else {
                &brushes.idle_text_fg
            },
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }

    // 4. Compact pagination control (`< 1/N >`) when > 5 candidates exist
    if let Some(pager) = &model.pager {
        let (pl, pt, _, pb) = pager.prev_rect;
        let (nl, _, _, _) = pager.next_rect;

        let sx = pager.sep_x + 0.5;
        rt.DrawLine(
            Vector2 { X: sx, Y: pt + 6.0 },
            Vector2 { X: sx, Y: pb - 6.0 },
            &brushes.sep_fg,
            1.0,
            None,
        );

        let draw_pager_hover = |rc: (f32, f32, f32, f32)| {
            let rr = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F { left: rc.0, top: rc.1, right: rc.2, bottom: rc.3 },
                radiusX: PILL_CORNER_R,
                radiusY: PILL_CORNER_R,
            };
            if !is_hc {
                rt.FillRoundedRectangle(&rr, &brushes.hover_bg);
            }
            let rim = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: rc.0 + 0.5,
                    top: rc.1 + 0.5,
                    right: rc.2 - 0.5,
                    bottom: rc.3 - 0.5,
                },
                radiusX: (PILL_CORNER_R - 0.5).max(1.0),
                radiusY: (PILL_CORNER_R - 0.5).max(1.0),
            };
            rt.DrawRoundedRectangle(&rim, &brushes.hover_rim, if is_hc { 1.5 } else { 1.0 }, None);
        };

        if hover == HoverTarget::PrevPage {
            draw_pager_hover(pager.prev_rect);
        } else if hover == HoverTarget::NextPage {
            draw_pager_hover(pager.next_rect);
        }

        let pager_baseline_y = (pt + pb) * 0.5 + d2d.ref_baseline_offset;
        let prev_y = (pager_baseline_y - pager.prev_baseline).round();
        let label_y = (pager_baseline_y - pager.label_baseline).round();
        let next_y = (pager_baseline_y - pager.next_baseline).round();

        rt.DrawTextLayout(
            Vector2 { X: pl, Y: prev_y },
            &pager.prev_layout,
            if pager.has_prev || hover == HoverTarget::PrevPage {
                &brushes.pager_fg
            } else {
                &brushes.pager_muted_fg
            },
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
        rt.DrawTextLayout(
            Vector2 { X: pager.label_x, Y: label_y },
            &pager.label_layout,
            &brushes.pager_fg,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
        rt.DrawTextLayout(
            Vector2 { X: nl, Y: next_y },
            &pager.next_layout,
            if pager.has_next || hover == HoverTarget::NextPage {
                &brushes.pager_fg
            } else {
                &brushes.pager_muted_fg
            },
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }

    // 5. Separated concentric outer hairline + inner luminous specular rim
    rt.DrawRoundedRectangle(
        &outer_rr,
        &brushes.outer_edge,
        if is_hc { 1.5 } else { 0.75 },
        None,
    );

    if !is_hc {
        let inner_inset = 1.25f32;
        let inner_rr = D2D1_ROUNDED_RECT {
            rect: D2D_RECT_F {
                left: inner_inset,
                top: inner_inset,
                right: w - inner_inset,
                bottom: h - inner_inset,
            },
            radiusX: (SHELL_CORNER_R - inner_inset).max(1.0),
            radiusY: (SHELL_CORNER_R - inner_inset).max(1.0),
        };
        brushes.inner_rim.SetStartPoint(Vector2 { X: 0.0, Y: 0.0 });
        brushes.inner_rim.SetEndPoint(Vector2 { X: 0.0, Y: h });
        rt.DrawRoundedRectangle(&inner_rr, &brushes.inner_rim, 1.0, None);
    }

    rt.EndDraw(None, None)
}

/// Render a PopupModel to a 32-bit premultiplied BGRA pixel buffer for preview verification.
unsafe fn render_model_to_bgra(
    d2d: &D2dEngine,
    model: &PopupModel,
    theme: UiTheme,
) -> Result<(i32, i32, Vec<u8>), String> {
    let (w, h) = model.physical_size();
    let w = w.max(1);
    let h = h.max(1);

    let mem_dc = CreateCompatibleDC(None);
    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: w,
            biHeight: -h,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits_ptr: *mut c_void = std::ptr::null_mut();
    let hbmp = CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits_ptr, None, 0)
        .map_err(|e| format!("CreateDIBSection: {e}"))?;
    let old_bmp = SelectObject(mem_dc, hbmp.into());

    let rt = d2d.create_dc_target(model.dpi.max(96))?;
    let brushes = CachedBrushes::new(&rt, theme, theme != UiTheme::HighContrast)?;
    let bind_rc = RECT { left: 0, top: 0, right: w, bottom: h };
    rt.BindDC(mem_dc, &bind_rc)
        .map_err(|e| format!("BindDC: {e}"))?;

    let scale = (model.dpi.max(96) as f32) / 96.0;
    let paint_res = paint_model_d2d(
        d2d,
        &rt,
        &brushes,
        model,
        HoverTarget::None,
        (w as f32) / scale,
        (h as f32) / scale,
        true,
    );
    let byte_len = (w as usize) * (h as usize) * 4;
    let pixels = if paint_res.is_ok() && !bits_ptr.is_null() {
        std::slice::from_raw_parts(bits_ptr as *const u8, byte_len).to_vec()
    } else {
        Vec::new()
    };

    SelectObject(mem_dc, old_bmp);
    let _ = DeleteObject(hbmp.into());
    let _ = DeleteDC(mem_dc);

    paint_res.map_err(|e| format!("EndDraw failed: {e}"))?;
    Ok((w, h, pixels))
}

struct WindowData {
    model: RefCell<PopupModel>,
    d2d: D2dEngine,
    rt_cache: RefCell<Option<CachedRenderTarget>>,
    surface: RefCell<Option<CachedSurface>>,
    cached_theme: RefCell<UiTheme>,
    theme_override: RefCell<Option<UiTheme>>,
    inline_digits_hint: RefCell<bool>,
    has_acrylic: bool,
    has_dwm_rounded: bool,
    visible: RefCell<bool>,
    hover: RefCell<HoverTarget>,
    pressed: RefCell<HoverTarget>,
    tracking_mouse: RefCell<bool>,
    wheel_accum: RefCell<i32>,
    locked_above: RefCell<Option<bool>>,
    locked_y: RefCell<Option<i32>>,
    cursor_arrow: HCURSOR,
    cursor_hand: HCURSOR,
    event_callback: RefCell<Option<Rc<dyn Fn(PopupEvent) + 'static>>>,
}

impl WindowData {
    fn effective_theme(&self) -> UiTheme {
        self.theme_override
            .borrow()
            .unwrap_or(*self.cached_theme.borrow())
    }
}

pub struct CandidatePopup {
    hwnd: HWND,
    data_ptr: *mut WindowData,
}

unsafe fn configure_dwm_once(hwnd: HWND, theme: UiTheme) -> (bool, bool) {
    let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
    let has_dwm_rounded = DwmSetWindowAttribute(
        hwnd,
        DWMWA_WINDOW_CORNER_PREFERENCE,
        (&corner as *const _) as *const c_void,
        std::mem::size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
    )
    .is_ok();

    // Suppress competing native DWM border so our separated outer/inner glass rim owns the edge cleanly
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_BORDER_COLOR,
        (&DWMWA_COLOR_NONE as *const u32) as *const c_void,
        std::mem::size_of::<u32>() as u32,
    );

    let backdrop: DWM_SYSTEMBACKDROP_TYPE = DWMSBT_TRANSIENTWINDOW;
    let has_acrylic = DwmSetWindowAttribute(
        hwnd,
        DWMWA_SYSTEMBACKDROP_TYPE,
        (&backdrop as *const _) as *const c_void,
        std::mem::size_of::<DWM_SYSTEMBACKDROP_TYPE>() as u32,
    )
    .is_ok();

    if has_acrylic {
        let margins = MARGINS {
            cxLeftWidth: -1,
            cxRightWidth: -1,
            cyTopHeight: -1,
            cyBottomHeight: -1,
        };
        let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);
    }

    apply_dwm_theme(hwnd, theme, has_acrylic);

    let _ = SetWindowPos(
        hwnd,
        None,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    );
    (has_acrylic, has_dwm_rounded)
}

unsafe fn apply_dwm_theme(hwnd: HWND, theme: UiTheme, has_acrylic: bool) {
    if has_acrylic {
        let backdrop = if theme == UiTheme::HighContrast {
            DWMSBT_NONE
        } else {
            DWMSBT_TRANSIENTWINDOW
        };
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            (&backdrop as *const _) as *const c_void,
            std::mem::size_of::<DWM_SYSTEMBACKDROP_TYPE>() as u32,
        );
    }
    let dark: i32 = match theme {
        UiTheme::Dark => 1,
        UiTheme::Light => 0,
        UiTheme::HighContrast => {
            if is_high_contrast_dark() {
                1
            } else {
                0
            }
        }
    };
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_USE_IMMERSIVE_DARK_MODE,
        (&dark as *const _) as *const c_void,
        std::mem::size_of::<i32>() as u32,
    );
}

/// Select monitor from caret midpoint so Carets near stacked-monitor seams never jump monitors.
unsafe fn query_monitor_for_caret(
    hwnd: HWND,
    anchor_x: i32,
    caret_top: i32,
    caret_bottom: i32,
) -> (u32, Option<RECT>) {
    let caret_h = caret_bottom - caret_top;
    let caret_mid_y = if caret_h > 0 && caret_h <= 240 {
        caret_top + caret_h / 2
    } else {
        caret_bottom.saturating_sub(1)
    };

    let hmon = MonitorFromPoint(
        POINT {
            x: anchor_x,
            y: caret_mid_y,
        },
        MONITOR_DEFAULTTONEAREST,
    );

    let mut dpi_x = 0u32;
    let mut dpi_y = 0u32;
    let dpi = if GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y).is_ok()
        && dpi_x >= 72
    {
        dpi_x
    } else {
        let d = GetDpiForWindow(hwnd);
        if d >= 72 { d } else { 96 }
    };

    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let work_rect = if GetMonitorInfoW(hmon, &mut mi).as_bool() {
        Some(mi.rcWork)
    } else {
        None
    };

    (dpi, work_rect)
}

/// Compute clamped popup screen coordinates with composition vertical-anchor hysteresis
/// (`locked_above` and `locked_y`) so 2-4px CJK/Latin glyph height deltas never jitter vertically.
fn compute_popup_position(
    wd: &WindowData,
    anchor_x: i32,
    caret_top: i32,
    caret_bottom: i32,
    width: i32,
    height: i32,
    scale: f32,
    work_rect: Option<RECT>,
) -> (i32, i32) {
    let gap = (8.0 * scale).round() as i32;
    let margin = (10.0 * scale).round() as i32;
    let jitter_deadzone = (6.0 * scale).round() as i32;

    let caret_h = caret_bottom - caret_top;
    let top_anchor = if caret_h > 0 && caret_h <= (120.0 * scale) as i32 {
        caret_top
    } else {
        caret_bottom - (22.0 * scale).round() as i32
    };

    let y_below = caret_bottom + gap;
    let y_above = top_anchor - height - gap;

    let above = if let Some(wr) = work_rect {
        let fits_below = y_below + height <= wr.bottom - margin;
        let fits_above = y_above >= wr.top + margin;
        let next_above = match *wd.locked_above.borrow() {
            Some(true) => fits_above || !fits_below,
            Some(false) => !fits_below && fits_above,
            None => {
                if fits_below {
                    false
                } else if fits_above {
                    true
                } else {
                    (wr.bottom - caret_bottom) < (top_anchor - wr.top)
                }
            }
        };
        *wd.locked_above.borrow_mut() = Some(next_above);
        next_above
    } else {
        *wd.locked_above.borrow_mut() = Some(false);
        false
    };

    let mut x = anchor_x;
    let mut y = if above { y_above } else { y_below };

    if let Some(wr) = work_rect {
        if x + width > wr.right - margin {
            x = (wr.right - width - margin).max(wr.left + margin);
        }
        if x < wr.left + margin {
            x = wr.left + margin;
        }
        let min_y = wr.top + margin;
        let max_y = (wr.bottom - height - margin).max(min_y);
        y = y.clamp(min_y, max_y);

        let prev_y = *wd.locked_y.borrow();
        if let Some(py) = prev_y {
            if (y - py).abs() <= jitter_deadzone && py >= min_y && py <= max_y {
                y = py;
            } else {
                *wd.locked_y.borrow_mut() = Some(y);
            }
        } else {
            *wd.locked_y.borrow_mut() = Some(y);
        }
    } else {
        let prev_y = *wd.locked_y.borrow();
        if let Some(py) = prev_y {
            if (y - py).abs() <= jitter_deadzone {
                y = py;
            } else {
                *wd.locked_y.borrow_mut() = Some(y);
            }
        } else {
            *wd.locked_y.borrow_mut() = Some(y);
        }
    }

    (x, y)
}

unsafe fn sync_hover_from_cursor(hwnd: HWND, wd: &WindowData, width: i32, height: i32) {
    let mut pt = POINT::default();
    let new_hover = if GetCursorPos(&mut pt).is_ok()
        && ScreenToClient(hwnd, &mut pt).as_bool()
        && pt.x >= 0
        && pt.y >= 0
        && pt.x < width
        && pt.y < height
    {
        let model = wd.model.borrow();
        let scale = (model.dpi.max(96) as f32) / 96.0;
        model.hit_test_dip((pt.x as f32) / scale, (pt.y as f32) / scale)
    } else {
        HoverTarget::None
    };
    *wd.hover.borrow_mut() = new_hover;
}

impl CandidatePopup {
    pub fn new() -> Option<Self> {
        unsafe {
            let d2d = D2dEngine::new().ok()?;
            let hmod = crate::dll_hmodule();
            let hinst: HINSTANCE = if !hmod.0.is_null() {
                hmod.into()
            } else {
                GetModuleHandleW(PCWSTR::null()).ok()?.into()
            };
            let cursor_arrow = LoadCursorW(None, IDC_ARROW).unwrap_or_default();
            let cursor_hand = LoadCursorW(None, IDC_HAND).unwrap_or(cursor_arrow);

            REGISTER_CLASS.call_once(|| {
                let wc = WNDCLASSEXW {
                    cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                    style: CS_HREDRAW | CS_VREDRAW,
                    lpfnWndProc: Some(popup_wnd_proc),
                    hInstance: hinst,
                    hCursor: cursor_arrow,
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
                46,
                None,
                None,
                Some(hinst),
                None,
            )
            .ok()?;

            let theme = UiTheme::detect_system();
            let (has_acrylic, has_dwm_rounded) = configure_dwm_once(hwnd, theme);

            let data = Box::new(WindowData {
                model: RefCell::new(PopupModel::default()),
                d2d,
                rt_cache: RefCell::new(None),
                surface: RefCell::new(None),
                cached_theme: RefCell::new(theme),
                theme_override: RefCell::new(None),
                inline_digits_hint: RefCell::new(false),
                has_acrylic,
                has_dwm_rounded,
                visible: RefCell::new(false),
                hover: RefCell::new(HoverTarget::None),
                pressed: RefCell::new(HoverTarget::None),
                tracking_mouse: RefCell::new(false),
                wheel_accum: RefCell::new(0),
                locked_above: RefCell::new(None),
                locked_y: RefCell::new(None),
                cursor_arrow,
                cursor_hand,
                event_callback: RefCell::new(None),
            });
            let data_ptr = Box::into_raw(data);
            set_window_userdata(hwnd, data_ptr as isize);

            Some(Self { hwnd, data_ptr })
        }
    }

    pub fn set_event_callback(&self, cb: Option<Box<dyn Fn(PopupEvent) + 'static>>) {
        unsafe {
            if let Some(wd) = self.data_ptr.as_ref() {
                *wd.event_callback.borrow_mut() = cb.map(Rc::from);
            }
        }
    }

    pub fn set_theme_override(&self, theme: Option<UiTheme>) {
        unsafe {
            let Some(wd) = self.data_ptr.as_ref() else {
                return;
            };
            *wd.theme_override.borrow_mut() = theme;
            let eff = wd.effective_theme();
            apply_dwm_theme(self.hwnd, eff, wd.has_acrylic);
            wd.model.borrow_mut().theme = Some(eff);
            *wd.rt_cache.borrow_mut() = None;
            if *wd.visible.borrow() {
                let _ = InvalidateRect(Some(self.hwnd), None, false);
                let _ = UpdateWindow(self.hwnd);
            }
        }
    }

    pub fn set_inline_digits_hint(&self, inline_digits: bool) {
        unsafe {
            let Some(wd) = self.data_ptr.as_ref() else {
                return;
            };
            let changed = {
                let mut slot = wd.inline_digits_hint.borrow_mut();
                let diff = *slot != inline_digits;
                *slot = inline_digits;
                diff
            };
            if changed {
                wd.model.borrow_mut().inline_digits_hint = inline_digits;
                if *wd.visible.borrow() {
                    let _ = InvalidateRect(Some(self.hwnd), None, false);
                    let _ = UpdateWindow(self.hwnd);
                }
            }
        }
    }

    pub fn reposition(&self, anchor_x: i32, caret_top: i32, caret_bottom: i32) {
        unsafe {
            let Some(wd) = self.data_ptr.as_ref() else {
                return;
            };
            if !*wd.visible.borrow() {
                return;
            }

            let (dpi, work_rect) =
                query_monitor_for_caret(self.hwnd, anchor_x, caret_top, caret_bottom);
            let (width, height) = {
                let mut model = wd.model.borrow_mut();
                if model.dpi != dpi {
                    model.dpi = dpi;
                    *wd.rt_cache.borrow_mut() = None;
                }
                model.physical_size()
            };
            let scale = (dpi.max(96) as f32) / 96.0;
            let (x, y) = compute_popup_position(
                wd,
                anchor_x,
                caret_top,
                caret_bottom,
                width,
                height,
                scale,
                work_rect,
            );

            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            sync_hover_from_cursor(self.hwnd, wd, width, height);
            let _ = InvalidateRect(Some(self.hwnd), None, false);
            let _ = UpdateWindow(self.hwnd);
        }
    }

    pub fn update_and_show(
        &self,
        anchor_x: i32,
        caret_top: i32,
        caret_bottom: i32,
        preedit: &str,
        candidates: &[Candidate],
        selected: usize,
        decode_us: u64,
    ) {
        if preedit.is_empty() || candidates.is_empty() {
            self.hide();
            return;
        }

        unsafe {
            let Some(wd) = self.data_ptr.as_ref() else {
                return;
            };

            // Refresh system theme on hidden->shown transition (WM_SETTINGCHANGE handles live switches)
            let was_visible = *wd.visible.borrow();
            if !was_visible {
                let sys_theme = UiTheme::detect_system();
                if *wd.cached_theme.borrow() != sys_theme {
                    *wd.cached_theme.borrow_mut() = sys_theme;
                    *wd.rt_cache.borrow_mut() = None;
                }
                let eff = wd.effective_theme();
                apply_dwm_theme(self.hwnd, eff, wd.has_acrylic);
            }
            let theme = wd.effective_theme();
            let inline_digits = *wd.inline_digits_hint.borrow();

            let (dpi, work_rect) =
                query_monitor_for_caret(self.hwnd, anchor_x, caret_top, caret_bottom);
            let scale = (dpi as f32) / 96.0;
            let max_w_dip = if let Some(wr) = work_rect {
                (((wr.right - wr.left) as f32 / scale) - 24.0).min(880.0)
            } else {
                880.0
            };

            let Ok(model) = build_popup_model(
                &wd.d2d,
                preedit,
                candidates,
                selected,
                decode_us,
                dpi,
                max_w_dip,
                theme,
                inline_digits,
            ) else {
                return;
            };
            let (width, height) = model.physical_size();
            *wd.model.borrow_mut() = model;

            let (x, y) = compute_popup_position(
                wd,
                anchor_x,
                caret_top,
                caret_bottom,
                width,
                height,
                scale,
                work_rect,
            );

            *wd.visible.borrow_mut() = true;
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                x,
                y,
                width,
                height,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
            sync_hover_from_cursor(self.hwnd, wd, width, height);
            // Synchronous InvalidateRect + UpdateWindow eliminates 1-frame stale DWM stretch flash
            let _ = InvalidateRect(Some(self.hwnd), None, false);
            let _ = UpdateWindow(self.hwnd);
        }
    }

    pub fn hide(&self) {
        unsafe {
            if let Some(wd) = self.data_ptr.as_ref() {
                let had_capture = *wd.pressed.borrow() != HoverTarget::None;
                *wd.visible.borrow_mut() = false;
                *wd.hover.borrow_mut() = HoverTarget::None;
                *wd.pressed.borrow_mut() = HoverTarget::None;
                *wd.tracking_mouse.borrow_mut() = false;
                *wd.wheel_accum.borrow_mut() = 0;
                *wd.locked_above.borrow_mut() = None;
                *wd.locked_y.borrow_mut() = None;
                if had_capture {
                    let _ = ReleaseCapture();
                }
            }
            let _ = ShowWindow(self.hwnd, SW_HIDE);
        }
    }

    /// Render a realistic composite BMP of the Direct2D Liquid Glass cards in Light, Dark,
    /// or High Contrast theme with true rounded-rect SDF outer drop shadow.
    pub fn render_preview_bmp(
        path: &Path,
        rows: &[(&str, &[Candidate], usize, u64)],
        dpi: u32,
        theme: UiTheme,
    ) -> Result<(), String> {
        unsafe {
            let dpi = dpi.max(96);
            let scale = (dpi as f32) / 96.0;
            let d2d = D2dEngine::new()?;
            let max_w_dip = 880.0f32;

            let mut cards: Vec<(i32, i32, Vec<u8>)> = Vec::with_capacity(rows.len());
            for &(pre, cands, sel, us) in rows {
                let model =
                    build_popup_model(&d2d, pre, cands, sel, us, dpi, max_w_dip, theme, false)?;
                cards.push(render_model_to_bgra(&d2d, &model, theme)?);
            }

            let pad = (32.0 * scale).round() as i32;
            let gap = (24.0 * scale).round() as i32;
            let canvas_w = cards.iter().map(|c| c.0).max().unwrap_or(400) + pad * 2;
            let canvas_h = cards.iter().map(|c| c.1).sum::<i32>()
                + gap * (cards.len().saturating_sub(1) as i32)
                + pad * 2;

            let mut canvas = vec![0u8; (canvas_w as usize) * (canvas_h as usize) * 3];
            for y in 0..canvas_h {
                let fy = (y as f32) / (canvas_h.max(1) as f32);
                for x in 0..canvas_w {
                    let fx = (x as f32) / (canvas_w.max(1) as f32);
                    let (r, g, b) = match theme {
                        UiTheme::Light => {
                            let r = (244.0 - fx * 8.0 - fy * 8.0) as u8;
                            let g = (240.0 - fx * 5.0 - fy * 7.0) as u8;
                            let b = (235.0 + fx * 4.0 - fy * 6.0) as u8;
                            (r, g, b)
                        }
                        UiTheme::Dark => {
                            let v = (26.0 + fx * 10.0 + fy * 8.0) as u8;
                            (v, v, v)
                        }
                        UiTheme::HighContrast => (0, 0, 0),
                    };
                    let idx = ((y as usize) * (canvas_w as usize) + (x as usize)) * 3;
                    canvas[idx] = b;
                    canvas[idx + 1] = g;
                    canvas[idx + 2] = r;
                }
            }

            let r_px = SHELL_CORNER_R * scale;
            let sh_spread = 16.0 * scale;
            let sh_off_y = 4.0 * scale;
            let sh_alpha = match theme {
                UiTheme::Light => 0.12f32,
                UiTheme::Dark => 0.38f32,
                UiTheme::HighContrast => 0.0f32,
            };
            let sh_pad = (sh_spread.ceil() as i32) + 4;

            let mut y_cur = pad;
            for (cw, ch, bgra) in &cards {
                if sh_alpha > 0.0 {
                    let half_w = (*cw as f32) * 0.5;
                    let half_h = (*ch as f32) * 0.5;
                    let bx = (half_w - r_px).max(0.0);
                    let by = (half_h - r_px).max(0.0);

                    for sy in -sh_pad..=(*ch + sh_pad + (sh_off_y as i32)) {
                        let cy = y_cur + sy;
                        if cy < 0 || cy >= canvas_h {
                            continue;
                        }
                        let py = (sy as f32) - sh_off_y - half_h;
                        let qy = py.abs() - by;
                        for sx in -sh_pad..=(*cw + sh_pad) {
                            let cx = pad + sx;
                            if cx < 0 || cx >= canvas_w {
                                continue;
                            }
                            let px = (sx as f32) - half_w;
                            let qx = px.abs() - bx;
                            let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                            let inside = qx.max(qy).min(0.0);
                            let sdf = outside + inside - r_px;
                            if sdf > 0.0 && sdf < sh_spread {
                                let t = 1.0 - sdf / sh_spread;
                                let a = sh_alpha * t * t * t;
                                let idx =
                                    ((cy as usize) * (canvas_w as usize) + (cx as usize)) * 3;
                                canvas[idx] = ((canvas[idx] as f32) * (1.0 - a)) as u8;
                                canvas[idx + 1] = ((canvas[idx + 1] as f32) * (1.0 - a)) as u8;
                                canvas[idx + 2] = ((canvas[idx + 2] as f32) * (1.0 - a)) as u8;
                            }
                        }
                    }
                }

                // Alpha-blend premultiplied BGRA32 card over canvas
                for py in 0..*ch {
                    let cy = y_cur + py;
                    if cy < 0 || cy >= canvas_h {
                        continue;
                    }
                    for px in 0..*cw {
                        let cx = pad + px;
                        if cx < 0 || cx >= canvas_w {
                            continue;
                        }
                        let s_idx = ((py as usize) * (*cw as usize) + (px as usize)) * 4;
                        let sb = bgra[s_idx] as f32;
                        let sg = bgra[s_idx + 1] as f32;
                        let sr = bgra[s_idx + 2] as f32;
                        let sa = (bgra[s_idx + 3] as f32) / 255.0;
                        let d_idx = ((cy as usize) * (canvas_w as usize) + (cx as usize)) * 3;
                        canvas[d_idx] =
                            (sb + (canvas[d_idx] as f32) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        canvas[d_idx + 1] =
                            (sg + (canvas[d_idx + 1] as f32) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                        canvas[d_idx + 2] =
                            (sr + (canvas[d_idx + 2] as f32) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
                    }
                }
                y_cur += *ch + gap;
            }

            let stride = ((canvas_w * 3 + 3) & !3) as usize;
            let img_bytes = stride * (canvas_h as usize);
            let mut out_pixels = vec![0u8; img_bytes];
            for y in 0..canvas_h {
                let src_row = (canvas_h - 1 - y) as usize * (canvas_w as usize) * 3;
                let dst_row = (y as usize) * stride;
                out_pixels[dst_row..dst_row + (canvas_w as usize) * 3]
                    .copy_from_slice(&canvas[src_row..src_row + (canvas_w as usize) * 3]);
            }

            let file_size = 54u32 + (img_bytes as u32);
            let mut bmp_out = Vec::with_capacity(file_size as usize);
            bmp_out.extend_from_slice(b"BM");
            bmp_out.extend_from_slice(&file_size.to_le_bytes());
            bmp_out.extend_from_slice(&0u32.to_le_bytes());
            bmp_out.extend_from_slice(&54u32.to_le_bytes());
            bmp_out.extend_from_slice(&40u32.to_le_bytes());
            bmp_out.extend_from_slice(&canvas_w.to_le_bytes());
            bmp_out.extend_from_slice(&canvas_h.to_le_bytes());
            bmp_out.extend_from_slice(&1u16.to_le_bytes());
            bmp_out.extend_from_slice(&24u16.to_le_bytes());
            bmp_out.extend_from_slice(&0u32.to_le_bytes());
            bmp_out.extend_from_slice(&(img_bytes as u32).to_le_bytes());
            bmp_out.extend_from_slice(&2835i32.to_le_bytes());
            bmp_out.extend_from_slice(&2835i32.to_le_bytes());
            bmp_out.extend_from_slice(&0u32.to_le_bytes());
            bmp_out.extend_from_slice(&0u32.to_le_bytes());
            bmp_out.extend_from_slice(&out_pixels);

            std::fs::write(path, bmp_out).map_err(|e| format!("write bmp failed: {e}"))?;
            Ok(())
        }
    }
}

impl Drop for CandidatePopup {
    fn drop(&mut self) {
        unsafe {
            set_window_userdata(self.hwnd, 0);
            let _ = DestroyWindow(self.hwnd);
            if !self.data_ptr.is_null() {
                drop(Box::from_raw(self.data_ptr));
                self.data_ptr = std::ptr::null_mut();
            }
        }
    }
}

unsafe fn is_theme_setting_change(lparam: LPARAM) -> bool {
    if lparam.0 == 0 {
        return true;
    }
    let ptr = lparam.0 as *const u16;
    let mut len = 0usize;
    while len < 64 && *ptr.add(len) != 0 {
        len += 1;
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let target = b"ImmersiveColorSet";
    slice.len() == target.len()
        && slice
            .iter()
            .zip(target.iter())
            .all(|(&w, &b)| w < 128 && (w as u8).eq_ignore_ascii_case(&b))
}

unsafe fn refresh_system_theme(hwnd: HWND, wd: &WindowData) {
    let sys_theme = UiTheme::detect_system();
    *wd.cached_theme.borrow_mut() = sys_theme;
    let eff = wd.effective_theme();
    wd.model.borrow_mut().theme = Some(eff);
    apply_dwm_theme(hwnd, eff, wd.has_acrylic);
    *wd.rt_cache.borrow_mut() = None;
    let _ = InvalidateRect(Some(hwnd), None, false);
}

#[inline]
fn lparam_client_xy(lparam: LPARAM) -> (f32, f32) {
    let x = (lparam.0 & 0xFFFF) as i16 as f32;
    let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
    (x, y)
}

unsafe extern "system" fn popup_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_DPICHANGED => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let new_dpi = (wparam.0 & 0xFFFF) as u32;
                if new_dpi >= 72 {
                    wd.model.borrow_mut().dpi = new_dpi;
                }
                *wd.rt_cache.borrow_mut() = None;
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        }
        WM_SETTINGCHANGE => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                if is_theme_setting_change(lparam) {
                    refresh_system_theme(hwnd, wd);
                }
            }
            LRESULT(0)
        }
        WM_THEMECHANGED | WM_SYSCOLORCHANGE => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                refresh_system_theme(hwnd, wd);
            }
            LRESULT(0)
        }
        WM_SETCURSOR => {
            if (lparam.0 & 0xFFFF) as u32 == HTCLIENT {
                let ptr = get_window_userdata(hwnd) as *const WindowData;
                if let Some(wd) = ptr.as_ref() {
                    let mut pt = POINT::default();
                    let hit = if GetCursorPos(&mut pt).is_ok()
                        && ScreenToClient(hwnd, &mut pt).as_bool()
                    {
                        let model = wd.model.borrow();
                        let scale = (model.dpi.max(96) as f32) / 96.0;
                        model.hit_test_dip((pt.x as f32) / scale, (pt.y as f32) / scale)
                    } else {
                        HoverTarget::None
                    };
                    let cur = if hit != HoverTarget::None {
                        wd.cursor_hand
                    } else {
                        wd.cursor_arrow
                    };
                    let _ = SetCursor(Some(cur));
                    return LRESULT(1);
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_MOUSEMOVE => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                if !*wd.tracking_mouse.borrow() {
                    let mut tme = TRACKMOUSEEVENT {
                        cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                        dwFlags: TME_LEAVE,
                        hwndTrack: hwnd,
                        dwHoverTime: 0,
                    };
                    if TrackMouseEvent(&mut tme).is_ok() {
                        *wd.tracking_mouse.borrow_mut() = true;
                    }
                }
                let (x_px, y_px) = lparam_client_xy(lparam);
                let hit = {
                    let model = wd.model.borrow();
                    let scale = (model.dpi.max(96) as f32) / 96.0;
                    model.hit_test_dip(x_px / scale, y_px / scale)
                };
                let changed = {
                    let mut cur = wd.hover.borrow_mut();
                    let diff = *cur != hit;
                    *cur = hit;
                    diff
                };
                if changed {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_MOUSELEAVE => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                *wd.tracking_mouse.borrow_mut() = false;
                let changed = {
                    let mut cur = wd.hover.borrow_mut();
                    let diff = *cur != HoverTarget::None;
                    *cur = HoverTarget::None;
                    diff
                };
                if changed {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let (x_px, y_px) = lparam_client_xy(lparam);
                let hit = {
                    let model = wd.model.borrow();
                    let scale = (model.dpi.max(96) as f32) / 96.0;
                    model.hit_test_dip(x_px / scale, y_px / scale)
                };
                *wd.pressed.borrow_mut() = hit;
                let hover_changed = {
                    let mut cur = wd.hover.borrow_mut();
                    let diff = *cur != hit;
                    *cur = hit;
                    diff
                };
                if hit != HoverTarget::None {
                    let _ = SetCapture(hwnd);
                }
                if hover_changed {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            let mut pending: Option<(Rc<dyn Fn(PopupEvent) + 'static>, PopupEvent)> = None;
            if let Some(wd) = ptr.as_ref() {
                let down = std::mem::replace(&mut *wd.pressed.borrow_mut(), HoverTarget::None);
                if down != HoverTarget::None {
                    let _ = ReleaseCapture();
                }
                let (x_px, y_px) = lparam_client_xy(lparam);
                let (up, event_opt) = {
                    let model = wd.model.borrow();
                    let scale = (model.dpi.max(96) as f32) / 96.0;
                    let up_hit = model.hit_test_dip(x_px / scale, y_px / scale);
                    let ev = if up_hit != HoverTarget::None
                        && (down == up_hit || down == HoverTarget::None)
                    {
                        match up_hit {
                            HoverTarget::Pill(idx) => model
                                .pills
                                .get(idx)
                                .map(|p| PopupEvent::SelectCandidate(p.cand_index)),
                            HoverTarget::PrevPage => Some(PopupEvent::PrevPage),
                            HoverTarget::NextPage => Some(PopupEvent::NextPage),
                            HoverTarget::None => None,
                        }
                    } else {
                        None
                    };
                    (up_hit, ev)
                };
                let hover_changed = {
                    let mut cur = wd.hover.borrow_mut();
                    let diff = *cur != up;
                    *cur = up;
                    diff
                };
                // Clone callback Rc and release ALL RefCell borrows on `wd` before invoking.
                if let Some(ev) = event_opt {
                    if let Some(cb) = wd.event_callback.borrow().clone() {
                        pending = Some((cb, ev));
                    }
                }
                if hover_changed && pending.is_none() {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            if let Some((cb, ev)) = pending {
                cb(ev);
            }
            LRESULT(0)
        }
        WM_CAPTURECHANGED => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                *wd.pressed.borrow_mut() = HoverTarget::None;
            }
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            let ptr = get_window_userdata(hwnd) as *const WindowData;
            let mut pending: Option<(Rc<dyn Fn(PopupEvent) + 'static>, PopupEvent)> = None;
            if let Some(wd) = ptr.as_ref() {
                let delta = ((wparam.0 >> 16) & 0xFFFF) as i16 as i32;
                let ev_opt = if delta != 0 {
                    let mut acc = wd.wheel_accum.borrow_mut();
                    // Reset remainder if scroll direction reverses
                    if (*acc > 0 && delta < 0) || (*acc < 0 && delta > 0) {
                        *acc = 0;
                    }
                    *acc += delta;
                    if *acc >= WHEEL_DELTA {
                        *acc -= WHEEL_DELTA;
                        Some(PopupEvent::PrevPage)
                    } else if *acc <= -WHEEL_DELTA {
                        *acc += WHEEL_DELTA;
                        Some(PopupEvent::NextPage)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Clone callback Rc and drop ALL RefCell borrows before invoking.
                if let Some(ev) = ev_opt {
                    if let Some(cb) = wd.event_callback.borrow().clone() {
                        pending = Some((cb, ev));
                    }
                }
            }
            if let Some((cb, ev)) = pending {
                cb(ev);
            }
            LRESULT(0)
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let dirty = ps.rcPaint;

            let ptr = get_window_userdata(hwnd) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let mut crc = RECT::default();
                let _ = GetClientRect(hwnd, &mut crc);
                let cw = (crc.right - crc.left).max(1);
                let ch = (crc.bottom - crc.top).max(1);

                let model = wd.model.borrow();
                let hover = *wd.hover.borrow();
                let dpi = model.dpi.max(96);
                let scale = (dpi as f32) / 96.0;
                let theme = model.theme.unwrap_or_else(|| wd.effective_theme());
                let use_acrylic = wd.has_acrylic && theme != UiTheme::HighContrast;
                let clip_rounded = !wd.has_dwm_rounded;

                let mut surf_guard = wd.surface.borrow_mut();
                if let Ok(mem_dc) = CachedSurface::ensure(&mut surf_guard, cw, ch) {
                    let mut rt_guard = wd.rt_cache.borrow_mut();
                    let bind_rc = RECT { left: 0, top: 0, right: cw, bottom: ch };

                    // Up to 2 attempts: immediate recovery on `D2DERR_RECREATE_TARGET`.
                    for attempt in 0..2 {
                        let need_new_rt = match rt_guard.as_ref() {
                            Some(c) => {
                                c.dpi != dpi
                                    || c.brushes.theme != theme
                                    || c.brushes.has_acrylic != use_acrylic
                            }
                            None => true,
                        };
                        if need_new_rt {
                            *rt_guard = wd.d2d.create_dc_target(dpi).ok().and_then(|rt| {
                                CachedBrushes::new(&rt, theme, use_acrylic)
                                    .ok()
                                    .map(|brushes| CachedRenderTarget { rt, dpi, brushes })
                            });
                        }

                        let recreate_needed = if let Some(cache) = rt_guard.as_ref() {
                            match cache.rt.BindDC(mem_dc, &bind_rc) {
                                Ok(()) => {
                                    match paint_model_d2d(
                                        &wd.d2d,
                                        &cache.rt,
                                        &cache.brushes,
                                        &model,
                                        hover,
                                        (cw as f32) / scale,
                                        (ch as f32) / scale,
                                        clip_rounded,
                                    ) {
                                        Ok(()) => break,
                                        Err(err) if err.code() == D2DERR_RECREATE_TARGET => true,
                                        Err(_) => break,
                                    }
                                }
                                Err(err) if err.code() == D2DERR_RECREATE_TARGET => true,
                                Err(_) => break,
                            }
                        } else {
                            break;
                        };

                        if recreate_needed {
                            *rt_guard = None;
                            if attempt == 0 {
                                continue;
                            }
                        }
                        break;
                    }

                    let bw = (dirty.right - dirty.left).max(0);
                    let bh = (dirty.bottom - dirty.top).max(0);
                    if bw > 0 && bh > 0 {
                        let _ = BitBlt(
                            hdc,
                            dirty.left,
                            dirty.top,
                            bw,
                            bh,
                            Some(mem_dc),
                            dirty.left,
                            dirty.top,
                            SRCCOPY,
                        );
                    }
                }
            }

            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}
