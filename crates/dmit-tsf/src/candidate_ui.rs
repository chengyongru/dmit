//! Gloss-aligned Windows 11 Native Liquid Glass Candidate Popup (`WS_EX_NOACTIVATE`).
//! Hardened by 3-agent UI/UX Review Swarm:
//!   - Strict achromatic R==G==B Neutral Quartz (Light) & Smoked-Quartz (Dark) tokens (ZERO blue cast)
//!   - Windows 11 DWM `DWMSBT_TRANSIENTWINDOW` + `DWMWCP_ROUND` + suppressed native DWM border (`DWMWA_COLOR_NONE`)
//!     with graceful opaque fallback when Acrylic backdrop is unavailable
//!   - Zero-allocation steady-state `WM_PAINT`: cached `ID2D1DCRenderTarget`, 32bpp BGRA DIB backbuffer,
//!     cached Direct2D brushes/gradients, cached `IDWriteTextLayout`s with exact `GetLineMetrics()` baseline locking
//!   - Mixed-DPI multi-monitor `GetDpiForMonitor` + `WM_DPICHANGED` + `WM_SETTINGCHANGE` + `WM_MOUSEACTIVATE`

use dmit_core::Candidate;
use std::cell::RefCell;
use std::ffi::c_void;
use std::path::Path;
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
    DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS,
    DWRITE_TEXT_RANGE, DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER,
    DWRITE_WORD_WRAPPING_NO_WRAP,
};
use windows::Win32::Graphics::Dwm::{
    DwmExtendFrameIntoClientArea, DwmSetWindowAttribute, DWMSBT_TRANSIENTWINDOW,
    DWMWA_BORDER_COLOR, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DWM_SYSTEMBACKDROP_TYPE,
    DWM_WINDOW_CORNER_PREFERENCE,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, EndPaint,
    GetMonitorInfoW, InvalidateRect, MonitorFromPoint, SelectObject, BITMAPINFO, BITMAPINFOHEADER,
    BI_RGB, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    PAINTSTRUCT, SRCCOPY,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, GetDpiForWindow, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GetClientRect, GetWindowLongPtrW,
    RegisterClassExW, SetWindowLongPtrW, SetWindowPos, ShowWindow, CS_HREDRAW, CS_VREDRAW,
    GWLP_USERDATA, HWND_TOPMOST, MA_NOACTIVATE, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE,
    SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SW_HIDE, WM_DPICHANGED, WM_ERASEBKGND,
    WM_MOUSEACTIVATE, WM_PAINT, WM_SETTINGCHANGE, WNDCLASSEXW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_POPUP,
};
use windows_numerics::Vector2;

static REGISTER_CLASS: Once = Once::new();
const CLASS_NAME_W: &[u16] = &[
    b'D' as u16, b'm' as u16, b'i' as u16, b't' as u16, b'G' as u16, b'l' as u16, b'a' as u16,
    b's' as u16, b's' as u16, b'P' as u16, b'o' as u16, b'p' as u16, b'u' as u16, b'p' as u16, 0,
];

/// Shared corner radius matching Windows 11 `DWMWCP_ROUND` (`8.0 DIP`) across live & preview.
const SHELL_CORNER_R: f32 = 8.0;
const TRACK_CORNER_R: f32 = 10.0;
const PILL_CORNER_R: f32 = 7.5;
const D2DERR_RECREATE_TARGET: HRESULT = HRESULT(0x8899000C_u32 as i32);
const DWMWA_COLOR_NONE: u32 = 0xFFFFFFFE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiTheme {
    Light,
    Dark,
}

impl UiTheme {
    pub fn detect_system() -> Self {
        unsafe {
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

/// Strictly achromatic (`R == G == B`) Gloss Neutral Quartz (Light) & Smoked-Quartz (Dark) palette.
#[derive(Clone, Copy)]
struct GlossPalette {
    shell_bg: D2D1_COLOR_F,
    sheen_top: D2D1_COLOR_F,
    rim_top: D2D1_COLOR_F,
    rim_mid: D2D1_COLOR_F,
    rim_bottom: D2D1_COLOR_F,
    outer_edge: D2D1_COLOR_F,
    preedit_fg: D2D1_COLOR_F,
    badge_fg: D2D1_COLOR_F,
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
    active_text_fg: D2D1_COLOR_F,
    idle_idx_fg: D2D1_COLOR_F,
    idle_text_fg: D2D1_COLOR_F,
}

#[inline]
fn gray(v: u8, a: f32) -> D2D1_COLOR_F {
    let f = (v as f32) / 255.0;
    D2D1_COLOR_F { r: f, g: f, b: f, a }
}

fn gloss_palette(theme: UiTheme, has_acrylic: bool) -> GlossPalette {
    match theme {
        UiTheme::Light => GlossPalette {
            shell_bg: gray(255, if has_acrylic { 0.72 } else { 0.98 }),
            sheen_top: gray(255, 0.28),
            rim_top: gray(255, 0.96),
            rim_mid: gray(255, 0.32),
            rim_bottom: gray(255, 0.46),
            outer_edge: gray(0, 0.09),
            preedit_fg: gray(96, 0.94),
            badge_fg: gray(136, 0.48),
            track_bg: gray(0, 0.062),
            track_rim_top: gray(0, 0.09),
            track_rim_mid: gray(0, 0.02),
            track_rim_bottom: gray(255, 0.72),
            sep_fg: gray(0, 0.075),
            active_shadow_contact: gray(0, 0.065),
            active_shadow_ambient: gray(0, 0.045),
            active_bg: gray(255, 0.96),
            active_glint: gray(255, 0.30),
            active_rim_top: gray(255, 1.0),
            active_rim_bottom: gray(0, 0.08),
            active_idx_fg: gray(84, 0.92),
            active_text_fg: gray(24, 1.0),
            idle_idx_fg: gray(110, 0.92),
            idle_text_fg: gray(60, 0.96),
        },
        UiTheme::Dark => GlossPalette {
            shell_bg: gray(48, if has_acrylic { 0.68 } else { 0.97 }),
            sheen_top: gray(255, 0.11),
            rim_top: gray(255, 0.30),
            rim_mid: gray(255, 0.08),
            rim_bottom: gray(255, 0.14),
            outer_edge: gray(0, 0.48),
            preedit_fg: gray(182, 0.94),
            badge_fg: gray(148, 0.48),
            track_bg: gray(0, 0.24),
            track_rim_top: gray(0, 0.36),
            track_rim_mid: gray(0, 0.08),
            track_rim_bottom: gray(255, 0.11),
            sep_fg: gray(255, 0.075),
            active_shadow_contact: gray(0, 0.24),
            active_shadow_ambient: gray(0, 0.16),
            active_bg: gray(118, 0.68),
            active_glint: gray(255, 0.14),
            active_rim_top: gray(255, 0.38),
            active_rim_bottom: gray(255, 0.07),
            active_idx_fg: gray(218, 0.94),
            active_text_fg: gray(248, 1.0),
            idle_idx_fg: gray(162, 0.90),
            idle_text_fg: gray(202, 0.94),
        },
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Elide ultra-long single ASCII tokens cleanly in the middle while keeping active Chinese tail visible.
fn format_display_candidate(text: &str, is_selected: bool) -> String {
    let char_count = text.chars().count();
    if text.is_ascii() && char_count > 22 {
        let head: String = text.chars().take(10).collect();
        let tail: String = text.chars().skip(char_count - 9).collect();
        format!("{head}...{tail}")
    } else if !is_selected && char_count > 18 {
        let head: String = text.chars().take(7).collect();
        let tail: String = text.chars().skip(char_count - 9).collect();
        format!("{head}...{tail}")
    } else {
        text.to_string()
    }
}

struct D2dEngine {
    d2d_factory: ID2D1Factory,
    dwrite_factory: IDWriteFactory,
    fmt_preedit: IDWriteTextFormat,
    fmt_badge: IDWriteTextFormat,
    fmt_index: IDWriteTextFormat,
    fmt_cand: IDWriteTextFormat,
    fmt_active: IDWriteTextFormat,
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

        let fmt_preedit = make_fmt(11.5, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING, true)?;
        let fmt_badge = make_fmt(10.0, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_TRAILING, false)?;
        let fmt_index = make_fmt(11.0, DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_TEXT_ALIGNMENT_LEADING, false)?;
        let fmt_cand = make_fmt(14.5, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING, true)?;
        // Keep active weight NORMAL (400) so CJK (Microsoft YaHei UI) and Latin (Segoe UI Variable)
        // never diverge into mismatched weights inside mixed phrases like `打磨一下 UI`.
        let fmt_active = make_fmt(14.5, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_TEXT_ALIGNMENT_LEADING, true)?;

        // Measure canonical mixed CJK+Latin baseline height once for exact vertical centering
        let sample: Vec<u16> = "中Ag".encode_utf16().collect();
        let mut ref_baseline_offset = 5.4f32;
        if let Ok(lay) = dwrite_factory.CreateTextLayout(&sample, &fmt_cand, 200.0, 48.0) {
            let mut lm = [DWRITE_LINE_METRICS::default()];
            let mut cnt = 0u32;
            if lay.GetLineMetrics(Some(&mut lm), &mut cnt).is_ok() && cnt > 0 {
                // Distance from visual cap-center down to typographic baseline
                ref_baseline_offset = lm[0].baseline - lm[0].height * 0.5;
            }
        }

        Ok(Self {
            d2d_factory,
            dwrite_factory,
            fmt_preedit,
            fmt_badge,
            fmt_index,
            fmt_cand,
            fmt_active,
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
    preedit_fg: ID2D1SolidColorBrush,
    badge_fg: ID2D1SolidColorBrush,
    track_bg: ID2D1SolidColorBrush,
    sep_fg: ID2D1SolidColorBrush,
    active_shadow_contact: ID2D1SolidColorBrush,
    active_shadow_ambient: ID2D1SolidColorBrush,
    active_bg: ID2D1SolidColorBrush,
    active_idx_fg: ID2D1SolidColorBrush,
    active_text_fg: ID2D1SolidColorBrush,
    idle_idx_fg: ID2D1SolidColorBrush,
    idle_text_fg: ID2D1SolidColorBrush,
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
            preedit_fg: solid(&pal.preedit_fg)?,
            badge_fg: solid(&pal.badge_fg)?,
            track_bg: solid(&pal.track_bg)?,
            sep_fg: solid(&pal.sep_fg)?,
            active_shadow_contact: solid(&pal.active_shadow_contact)?,
            active_shadow_ambient: solid(&pal.active_shadow_ambient)?,
            active_bg: solid(&pal.active_bg)?,
            active_idx_fg: solid(&pal.active_idx_fg)?,
            active_text_fg: solid(&pal.active_text_fg)?,
            idle_idx_fg: solid(&pal.idle_idx_fg)?,
            idle_text_fg: solid(&pal.idle_text_fg)?,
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
    unsafe fn ensure(
        slot: &mut Option<Self>,
        w: i32,
        h: i32,
    ) -> Result<HDC, String> {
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

#[derive(Default)]
struct PopupModel {
    pre_layout: Option<IDWriteTextLayout>,
    pre_line_h: f32,
    badge_layout: Option<IDWriteTextLayout>,
    badge_line_h: f32,
    badge_x: f32,
    pills: Vec<PillDip>,
    track_rect: (f32, f32, f32, f32),
    header_top: f32,
    header_h: f32,
    width_dip: f32,
    height_dip: f32,
    dpi: u32,
    theme: Option<UiTheme>,
}

impl PopupModel {
    fn physical_size(&self) -> (i32, i32) {
        let scale = (self.dpi.max(96) as f32) / 96.0;
        (
            (self.width_dip * scale).ceil() as i32,
            (self.height_dip * scale).ceil() as i32,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_popup_model(
    d2d: &D2dEngine,
    preedit: &str,
    candidates: &[Candidate],
    selected: usize,
    decode_us: u64,
    dpi: u32,
    max_width_dip: f32,
    theme: UiTheme,
    show_latency_badge: bool,
) -> Result<PopupModel, String> {
    let pad_x = 10.0f32;
    let pad_top = 8.0f32;
    let header_h = 18.0f32;
    let track_top = pad_top + header_h + 5.5;
    let track_pad = 3.0f32;
    let pill_h = 28.0f32;
    let track_h = pill_h + track_pad * 2.0;
    let total_h = track_top + track_h + 9.0;

    let badge_str = if show_latency_badge {
        format!("{:.2}ms", (decode_us as f32) / 1000.0)
    } else {
        String::new()
    };
    let (badge_layout, badge_w, badge_line_h) = if !badge_str.is_empty() {
        let (bl, bw, _, blh) = d2d.make_layout(&d2d.fmt_badge, &badge_str, 96.0, header_h)?;
        (Some(bl), bw + 4.0, blh)
    } else {
        (None, 0.0, header_h)
    };

    let preedit_disp = if preedit.chars().count() > 46 {
        let head: String = preedit.chars().take(44).collect();
        format!("{head}...")
    } else {
        preedit.to_string()
    };
    let (_, preedit_raw_w, _, _) = d2d.make_layout(&d2d.fmt_preedit, &preedit_disp, max_width_dip, header_h)?;

    let track_left = pad_x;
    let pill_pad_x = 12.5f32;
    let idx_gap = 5.5f32;
    let pill_gap = 2.0f32;
    let header_inset = pad_x + track_pad + pill_pad_x;
    let header_needed_w = header_inset + preedit_raw_w + if badge_w > 0.0 { 16.0 + badge_w } else { 0.0 } + pad_x;

    // Detect English prefix completion scenario (`docume` -> `document`, `documents`...)
    // so we bold the newly completed suffix (`nt`, `nts`) for instantaneous scanning.
    let prefix_stem: Option<&str> = candidates
        .first()
        .filter(|c| c.is_raw_ascii && c.text.len() >= 3 && c.text.bytes().all(|b| b.is_ascii_alphabetic()))
        .map(|c| c.text.as_str());

    let mut pills = Vec::with_capacity(5);
    let mut x_cur = track_left + track_pad;
    let sel_clamped = selected.min(candidates.len().saturating_sub(1));

    for (i, cand) in candidates.iter().take(5).enumerate() {
        let is_selected = i == sel_clamped;
        let idx_str = format!("{}", i + 1);
        let disp = format_display_candidate(&cand.text, is_selected);

        let (idx_layout, idx_w, idx_base, _) =
            d2d.make_layout(&d2d.fmt_index, &idx_str, 32.0, pill_h)?;

        let avail_for_pill = (max_width_dip - pad_x - track_pad - x_cur).max(60.0);
        let max_txt_w = if i == 0 {
            (avail_for_pill - pill_pad_x * 2.0 - idx_w - idx_gap).max(40.0)
        } else {
            420.0
        };
        let txt_fmt = if is_selected { &d2d.fmt_active } else { &d2d.fmt_cand };
        let (txt_layout, mut txt_w, txt_base, _) =
            d2d.make_layout(txt_fmt, &disp, max_txt_w, pill_h)?;

        // Subtle suffix bolding on English prefix completions (`docume` -> docume**nt**)
        if i > 0 {
            if let Some(stem) = prefix_stem {
                if disp.len() > stem.len()
                    && disp.is_ascii()
                    && disp[..stem.len()].eq_ignore_ascii_case(stem)
                {
                    let range = DWRITE_TEXT_RANGE {
                        startPosition: stem.len() as u32,
                        length: (disp.len() - stem.len()) as u32,
                    };
                    let _ = txt_layout.SetFontWeight(DWRITE_FONT_WEIGHT_SEMI_BOLD, range);
                    let mut m = DWRITE_TEXT_METRICS::default();
                    if txt_layout.GetMetrics(&mut m).is_ok() {
                        txt_w = txt_w.max(m.widthIncludingTrailingWhitespace.ceil());
                    }
                }
            }
        }

        let pill_w = pill_pad_x + idx_w + idx_gap + txt_w + pill_pad_x;
        if i > 0 && x_cur + pill_w + track_pad + pad_x > max_width_dip {
            break;
        }

        let pill_right = (x_cur + pill_w).min(max_width_dip - pad_x - track_pad);
        let index_x = x_cur + pill_pad_x;
        let text_x = index_x + idx_w + idx_gap;
        let final_txt_box = (pill_right - pill_pad_x - text_x + 2.0).max(20.0);
        let _ = txt_layout.SetMaxWidth(final_txt_box);

        pills.push(PillDip {
            left: x_cur,
            top: track_top + track_pad,
            right: pill_right,
            bottom: track_top + track_pad + pill_h,
            index_x,
            text_x,
            idx_layout,
            idx_baseline: idx_base,
            txt_layout,
            txt_baseline: txt_base,
            is_selected,
        });

        x_cur = pill_right + pill_gap;
    }

    let track_right = if let Some(last) = pills.last() {
        last.right + track_pad
    } else {
        track_left + 160.0
    };
    let width_dip = (track_right + pad_x).max(header_needed_w).clamp(190.0, max_width_dip);
    let final_track_right = (width_dip - pad_x).max(track_right);

    let pre_max_w = (width_dip - header_inset - pad_x - if badge_w > 0.0 { badge_w + 10.0 } else { 0.0 }).max(40.0);
    let (pre_layout, _, _, pre_line_h) = d2d.make_layout(&d2d.fmt_preedit, &preedit_disp, pre_max_w, header_h)?;
    let badge_x = width_dip - pad_x - 96.0 - 2.0;

    Ok(PopupModel {
        pre_layout: Some(pre_layout),
        pre_line_h,
        badge_layout,
        badge_line_h,
        badge_x,
        pills,
        track_rect: (track_left, track_top, final_track_right, track_top + track_h),
        header_top: pad_top,
        header_h,
        width_dip,
        height_dip: total_h,
        dpi,
        theme: Some(theme),
    })
}

/// Paint Gloss Liquid Glass popup into a bound Direct2D DC target using pre-cached brushes & layouts.
/// `clip_rounded`: false in live DWM `DWMWCP_ROUND` mode (fills full client rect -> zero corner gap),
/// true in offscreen PNG preview mode.
unsafe fn paint_model_d2d(
    d2d: &D2dEngine,
    rt: &ID2D1DCRenderTarget,
    brushes: &CachedBrushes,
    model: &PopupModel,
    client_w_dip: f32,
    client_h_dip: f32,
    clip_rounded: bool,
) -> Result<(), String> {
    let w = client_w_dip.max(model.width_dip);
    let h = client_h_dip.max(model.height_dip);

    rt.BeginDraw();
    rt.Clear(Some(&D2D1_COLOR_F { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }));

    // 1. Translucent Gloss Liquid Glass shell + calm 2-stop top-down wash (zero horizontal banding!)
    let outer_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: 0.375,
            top: 0.375,
            right: w - 0.375,
            bottom: h - 0.375,
        },
        radiusX: SHELL_CORNER_R,
        radiusY: SHELL_CORNER_R,
    };
    brushes.sheen.SetStartPoint(Vector2 { X: w * 0.15, Y: 0.0 });
    brushes.sheen.SetEndPoint(Vector2 { X: w * 0.25, Y: h * 0.65 });

    if clip_rounded {
        rt.FillRoundedRectangle(&outer_rr, &brushes.shell_bg);
        rt.FillRoundedRectangle(&outer_rr, &brushes.sheen);
    } else {
        let full_rc = D2D_RECT_F { left: 0.0, top: 0.0, right: w, bottom: h };
        rt.FillRectangle(&full_rc, &brushes.shell_bg);
        rt.FillRectangle(&full_rc, &brushes.sheen);
    }

    // 2. Quiet header: aligned directly with Pill 1 text inset (no misleading `|` cursor rule!)
    let header_x = model.track_rect.0 + 3.0 + 12.5;
    if let Some(ref pre_lay) = model.pre_layout {
        let py = model.header_top + (model.header_h - model.pre_line_h) * 0.5;
        rt.DrawTextLayout(
            Vector2 { X: header_x, Y: py },
            pre_lay,
            &brushes.preedit_fg,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }
    if let Some(ref badge_lay) = model.badge_layout {
        let by = model.header_top + (model.header_h - model.badge_line_h) * 0.5;
        rt.DrawTextLayout(
            Vector2 { X: model.badge_x, Y: by },
            badge_lay,
            &brushes.badge_fg,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }

    // 3. Recessed `.nb-segmented-control` track with concentric `TRACK_CORNER_R = 10.0 DIP`
    let (tl, tt, tr, tb) = model.track_rect;
    let track_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F { left: tl, top: tt, right: tr, bottom: tb },
        radiusX: TRACK_CORNER_R,
        radiusY: TRACK_CORNER_R,
    };
    rt.FillRoundedRectangle(&track_rr, &brushes.track_bg);
    brushes.track_rim.SetStartPoint(Vector2 { X: tl, Y: tt });
    brushes.track_rim.SetEndPoint(Vector2 { X: tl, Y: tb });
    rt.DrawRoundedRectangle(&track_rr, &brushes.track_rim, 0.75, None);

    // 4. Candidate pills (active: Gloss `.glass-control` capsule with 2-pass soft shadow + glint;
    //    inactive: clean separation with subtle 1px vertical hairline between unselected pills)
    for (idx, pill) in model.pills.iter().enumerate() {
        // Draw subtle low-alpha vertical divider between adjacent unselected pills
        if idx > 0 && !pill.is_selected && !model.pills[idx - 1].is_selected {
            let sx = pill.left - 1.0;
            rt.DrawLine(
                Vector2 { X: sx, Y: pill.top + 7.0 },
                Vector2 { X: sx, Y: pill.bottom - 7.0 },
                &brushes.sep_fg,
                1.0,
                None,
            );
        }

        if pill.is_selected {
            // 2-pass soft diffused elevation shadow (no hard mechanical crescent)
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

            // Active capsule body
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
            rt.FillRoundedRectangle(&cap_rr, &brushes.active_bg);

            // Top-left directional specular glint
            brushes.active_glint.SetStartPoint(Vector2 { X: pill.left, Y: pill.top });
            brushes.active_glint.SetEndPoint(Vector2 {
                X: pill.left + (pill.right - pill.left) * 0.65,
                Y: pill.bottom,
            });
            rt.FillRoundedRectangle(&cap_rr, &brushes.active_glint);

            // Luminous specular capsule rim
            brushes.active_rim.SetStartPoint(Vector2 { X: pill.left, Y: pill.top });
            brushes.active_rim.SetEndPoint(Vector2 { X: pill.left, Y: pill.bottom });
            rt.DrawRoundedRectangle(&cap_rr, &brushes.active_rim, 1.0, None);
        }

        // Exact mathematical baseline locking across index digits, pure-Latin, and mixed CJK+Latin pills
        let pill_baseline_y = (pill.top + pill.bottom) * 0.5 + d2d.ref_baseline_offset;
        let idx_y = pill_baseline_y - pill.idx_baseline;
        let txt_y = pill_baseline_y - pill.txt_baseline;

        rt.DrawTextLayout(
            Vector2 { X: pill.index_x, Y: idx_y },
            &pill.idx_layout,
            if pill.is_selected {
                &brushes.active_idx_fg
            } else {
                &brushes.idle_idx_fg
            },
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

    // 5. Separated outer hairline (0.375 inset) + inner luminous specular rim (1.25 inset)
    //    so `outer_edge` NEVER overdraws or muddies the luminous top glass rim!
    rt.DrawRoundedRectangle(&outer_rr, &brushes.outer_edge, 0.75, None);

    let inner_rr = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: 1.25,
            top: 1.25,
            right: w - 1.25,
            bottom: h - 1.25,
        },
        radiusX: (SHELL_CORNER_R - 0.875).max(1.0),
        radiusY: (SHELL_CORNER_R - 0.875).max(1.0),
    };
    brushes.inner_rim.SetStartPoint(Vector2 { X: 0.0, Y: 0.0 });
    brushes.inner_rim.SetEndPoint(Vector2 { X: 0.0, Y: h });
    rt.DrawRoundedRectangle(&inner_rr, &brushes.inner_rim, 1.0, None);

    rt.EndDraw(None, None)
        .map_err(|e| format!("EndDraw failed: {e}"))?;
    Ok(())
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
    let brushes = CachedBrushes::new(&rt, theme, true)?;
    let bind_rc = RECT { left: 0, top: 0, right: w, bottom: h };
    rt.BindDC(mem_dc, &bind_rc)
        .map_err(|e| format!("BindDC: {e}"))?;

    let scale = (model.dpi.max(96) as f32) / 96.0;
    let paint_res = paint_model_d2d(
        d2d,
        &rt,
        &brushes,
        model,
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

    paint_res?;
    Ok((w, h, pixels))
}

struct WindowData {
    model: RefCell<PopupModel>,
    d2d: D2dEngine,
    rt_cache: RefCell<Option<CachedRenderTarget>>,
    surface: RefCell<Option<CachedSurface>>,
    cached_theme: RefCell<UiTheme>,
    has_acrylic: bool,
    visible: RefCell<bool>,
}

pub struct CandidatePopup {
    hwnd: HWND,
    data_ptr: *mut WindowData,
}

unsafe fn configure_dwm_once(hwnd: HWND, is_dark: bool) -> bool {
    let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_WINDOW_CORNER_PREFERENCE,
        (&corner as *const _) as *const c_void,
        std::mem::size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
    );

    // Suppress competing native DWM border so our separated outer/inner glass rim owns the edge cleanly
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_BORDER_COLOR,
        (&DWMWA_COLOR_NONE as *const u32) as *const c_void,
        std::mem::size_of::<u32>() as u32,
    );

    let backdrop: DWM_SYSTEMBACKDROP_TYPE = DWMSBT_TRANSIENTWINDOW;
    let backdrop_ok = DwmSetWindowAttribute(
        hwnd,
        DWMWA_SYSTEMBACKDROP_TYPE,
        (&backdrop as *const _) as *const c_void,
        std::mem::size_of::<DWM_SYSTEMBACKDROP_TYPE>() as u32,
    )
    .is_ok();

    if backdrop_ok {
        let margins = MARGINS {
            cxLeftWidth: -1,
            cxRightWidth: -1,
            cyTopHeight: -1,
            cyBottomHeight: -1,
        };
        let _ = DwmExtendFrameIntoClientArea(hwnd, &margins);
    }

    apply_dwm_dark_mode(hwnd, is_dark);

    let _ = SetWindowPos(
        hwnd,
        None,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
    );
    backdrop_ok
}

unsafe fn apply_dwm_dark_mode(hwnd: HWND, is_dark: bool) {
    let dark: i32 = if is_dark { 1 } else { 0 };
    let _ = DwmSetWindowAttribute(
        hwnd,
        DWMWA_USE_IMMERSIVE_DARK_MODE,
        (&dark as *const _) as *const c_void,
        std::mem::size_of::<i32>() as u32,
    );
}

impl CandidatePopup {
    pub fn new() -> Option<Self> {
        unsafe {
            let d2d = D2dEngine::new().ok()?;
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
                74,
                None,
                None,
                Some(hinst),
                None,
            )
            .ok()?;

            let theme = UiTheme::detect_system();
            let has_acrylic = configure_dwm_once(hwnd, theme == UiTheme::Dark);

            let data = Box::new(WindowData {
                model: RefCell::new(PopupModel::default()),
                d2d,
                rt_cache: RefCell::new(None),
                surface: RefCell::new(None),
                cached_theme: RefCell::new(theme),
                has_acrylic,
                visible: RefCell::new(false),
            });
            let data_ptr = Box::into_raw(data);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, data_ptr as isize);

            Some(Self { hwnd, data_ptr })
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

            // Refresh system theme ONLY on hidden->shown transition (or WM_SETTINGCHANGE), not every keystroke
            let was_visible = *wd.visible.borrow();
            let theme = if !was_visible {
                let t = UiTheme::detect_system();
                if *wd.cached_theme.borrow() != t {
                    apply_dwm_dark_mode(self.hwnd, t == UiTheme::Dark);
                    *wd.cached_theme.borrow_mut() = t;
                }
                t
            } else {
                *wd.cached_theme.borrow()
            };

            // Query target monitor FIRST, then target monitor DPI (fixes mixed-DPI dual-monitor scaling)
            let hmon = MonitorFromPoint(
                POINT {
                    x: anchor_x,
                    y: caret_bottom,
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
                let d = GetDpiForWindow(self.hwnd);
                if d >= 72 { d } else { 96 }
            };
            let scale = (dpi as f32) / 96.0;

            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            let has_mon = GetMonitorInfoW(hmon, &mut mi).as_bool();
            let max_w_dip = if has_mon {
                (((mi.rcWork.right - mi.rcWork.left) as f32 / scale) - 24.0).min(780.0)
            } else {
                780.0
            };

            // Quiet production popup: hide flickering latency badge on live TSF popup
            let Ok(model) = build_popup_model(
                &wd.d2d,
                preedit,
                candidates,
                selected,
                decode_us,
                dpi,
                max_w_dip,
                theme,
                false,
            ) else {
                return;
            };
            let (width, height) = model.physical_size();
            *wd.model.borrow_mut() = model;

            let gap = (8.0 * scale).round() as i32;
            let mut x = anchor_x;
            let mut y = caret_bottom + gap;
            if has_mon {
                let wr = mi.rcWork;
                let margin = (10.0 * scale).round() as i32;
                if x + width > wr.right - margin {
                    x = (wr.right - width - margin).max(wr.left + margin);
                }
                if x < wr.left + margin {
                    x = wr.left + margin;
                }
                let caret_h = caret_bottom - caret_top;
                if y + height > wr.bottom - margin {
                    let top_anchor = if caret_h > 0 && caret_h <= (120.0 * scale) as i32 {
                        caret_top
                    } else {
                        caret_bottom - (22.0 * scale).round() as i32
                    };
                    y = top_anchor - height - gap;
                }
                y = y.clamp(wr.top + margin, (wr.bottom - height - margin).max(wr.top + margin));
            }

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
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }

    pub fn hide(&self) {
        unsafe {
            if let Some(wd) = self.data_ptr.as_ref() {
                *wd.visible.borrow_mut() = false;
            }
            let _ = ShowWindow(self.hwnd, SW_HIDE);
        }
    }

    /// Render a realistic composite BMP of the Direct2D Liquid Glass cards in Light or Dark theme
    /// with true rounded-rect SDF outer drop shadow and strict zero-blue-cast backdrops.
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
            let max_w_dip = 780.0f32;

            let mut cards: Vec<(i32, i32, Vec<u8>)> = Vec::with_capacity(rows.len());
            for &(pre, cands, sel, us) in rows {
                let model = build_popup_model(&d2d, pre, cands, sel, us, dpi, max_w_dip, theme, false)?;
                cards.push(render_model_to_bgra(&d2d, &model, theme)?);
            }

            let pad = (32.0 * scale).round() as i32;
            let gap = (24.0 * scale).round() as i32;
            let canvas_w = cards.iter().map(|c| c.0).max().unwrap_or(400) + pad * 2;
            let canvas_h = cards.iter().map(|c| c.1).sum::<i32>()
                + gap * (cards.len().saturating_sub(1) as i32)
                + pad * 2;

            // Strict neutral / warm-cream Gloss backdrops (zero cool-lavender blue bias!)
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
            let sh_alpha = if theme == UiTheme::Light { 0.12f32 } else { 0.38f32 };
            let sh_pad = (sh_spread.ceil() as i32) + 4;

            let mut y_cur = pad;
            for (cw, ch, bgra) in &cards {
                let half_w = (*cw as f32) * 0.5;
                let half_h = (*ch as f32) * 0.5;
                let bx = (half_w - r_px).max(0.0);
                let by = (half_h - r_px).max(0.0);

                // True rounded-rectangle SDF soft drop shadow (zero square corner artifacts!)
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
                            let idx = ((cy as usize) * (canvas_w as usize) + (cx as usize)) * 3;
                            canvas[idx] = ((canvas[idx] as f32) * (1.0 - a)) as u8;
                            canvas[idx + 1] = ((canvas[idx + 1] as f32) * (1.0 - a)) as u8;
                            canvas[idx + 2] = ((canvas[idx + 2] as f32) * (1.0 - a)) as u8;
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
                        canvas[d_idx] = (sb + (canvas[d_idx] as f32) * (1.0 - sa)).clamp(0.0, 255.0) as u8;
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
            SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
            let _ = DestroyWindow(self.hwnd);
            if !self.data_ptr.is_null() {
                drop(Box::from_raw(self.data_ptr));
                self.data_ptr = std::ptr::null_mut();
            }
        }
    }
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
            let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                *wd.rt_cache.borrow_mut() = None;
            }
            LRESULT(0)
        }
        WM_SETTINGCHANGE => {
            let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let t = UiTheme::detect_system();
                if *wd.cached_theme.borrow() != t {
                    apply_dwm_dark_mode(hwnd, t == UiTheme::Dark);
                    *wd.cached_theme.borrow_mut() = t;
                    *wd.rt_cache.borrow_mut() = None;
                }
            }
            LRESULT(0)
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let dirty = ps.rcPaint;

            let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const WindowData;
            if let Some(wd) = ptr.as_ref() {
                let mut crc = RECT::default();
                let _ = GetClientRect(hwnd, &mut crc);
                let cw = (crc.right - crc.left).max(1);
                let ch = (crc.bottom - crc.top).max(1);

                let model = wd.model.borrow();
                let dpi = model.dpi.max(96);
                let scale = (dpi as f32) / 96.0;
                let theme = model.theme.unwrap_or(*wd.cached_theme.borrow());

                let mut surf_guard = wd.surface.borrow_mut();
                if let Ok(mem_dc) = CachedSurface::ensure(&mut surf_guard, cw, ch) {
                    let mut rt_guard = wd.rt_cache.borrow_mut();
                    let need_new_rt = match rt_guard.as_ref() {
                        Some(c) => {
                            c.dpi != dpi
                                || c.brushes.theme != theme
                                || c.brushes.has_acrylic != wd.has_acrylic
                        }
                        None => true,
                    };
                    if need_new_rt {
                        *rt_guard = wd.d2d.create_dc_target(dpi).ok().and_then(|rt| {
                            CachedBrushes::new(&rt, theme, wd.has_acrylic)
                                .ok()
                                .map(|brushes| CachedRenderTarget { rt, dpi, brushes })
                        });
                    }

                    let mut recreate_needed = false;
                    if let Some(cache) = rt_guard.as_ref() {
                        let bind_rc = RECT { left: 0, top: 0, right: cw, bottom: ch };
                        if cache.rt.BindDC(mem_dc, &bind_rc).is_ok() {
                            if let Err(err) = paint_model_d2d(
                                &wd.d2d,
                                &cache.rt,
                                &cache.brushes,
                                &model,
                                (cw as f32) / scale,
                                (ch as f32) / scale,
                                false,
                            ) {
                                if err.contains(&format!("{D2DERR_RECREATE_TARGET:?}")) {
                                    recreate_needed = true;
                                }
                            }
                        }
                    }
                    if recreate_needed {
                        *rt_guard = None;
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
