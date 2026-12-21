//! DMIT Workbench — Native Windows 11 live typing testbed + `--verify-production` gate.

use dmit_core::{DmitEngine, DmitSession, KeyAction, KeyInput};
use dmit_tsf::candidate_ui::CandidatePopup;
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{DwmSetWindowAttribute, DWMWA_USE_IMMERSIVE_DARK_MODE};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, ClientToScreen, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW,
    CreatePen, CreateSolidBrush, DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect,
    InvalidateRect, RoundRect, SelectObject, SetBkMode, SetTextColor, CLEARTYPE_QUALITY,
    CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE,
    DT_WORDBREAK, FF_DONTCARE, FW_NORMAL, FW_SEMIBOLD, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID,
    SRCCOPY, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, VK_BACK, VK_CONTROL, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_OEM_1, VK_RETURN, VK_RIGHT,
    VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, GetWindowLongPtrW, LoadCursorW,
    PostQuitMessage, RegisterClassExW, SetWindowLongPtrW, ShowWindow, TranslateMessage,
    CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, GWLP_USERDATA, IDC_IBEAM, MSG, SW_SHOW, WM_CHAR,
    WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_PAINT, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
};

fn locate_data_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("DMIT_DATA_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("dmit_lexicon.bin").exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for cand in [
                parent.join("data"),
                parent.join("..\\..\\data"),
                parent.join("..\\..\\..\\data"),
            ] {
                if cand.join("dmit_lexicon.bin").exists() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from("data")
}

fn run_production_verification(engine: Arc<DmitEngine>) -> Result<(), String> {
    let mut sess = DmitSession::new(engine.clone());

    println!(
        "[DMIT Verify] Lexicon entries={} bigrams={} | MicroLM={}",
        engine.lexicon.num_entries(),
        engine.lexicon.num_bigrams(),
        engine
            .microlm
            .as_ref()
            .map(|m| format!("V={} D={}", m.vocab_size(), m.dim()))
            .unwrap_or_else(|| "none".into())
    );

    let mut failures = Vec::new();
    let mut latencies_us: Vec<u64> = Vec::new();

    // Helper: decode raw string and check top candidate contains expected substring or equals one of accepted forms
    let mut check_top = |category: &str, raw: &str, accepted: &[&str]| {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        latencies_us.push(sess.last_decode_us());
        let top = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        let ok = accepted.iter().any(|&a| top == a || top.eq_ignore_ascii_case(a));
        if !ok {
            let top3: Vec<&str> = cands.iter().take(3).map(|c| c.text.as_str()).collect();
            failures.push(format!(
                "[{category}] `{raw}` -> got `{top}` (top3={top3:?}), expected one of {accepted:?}"
            ));
        }
    };

    // Tier 1: Everyday Chinese sentences
    for (raw, acc) in [
        ("womenshishikankanzhegeshurufa", &["我们试试看看这个输入法", "我们试试看这个输入法"][..]),
        ("jintianxiawukankandaima", &["今天下午看看代码"][..]),
        ("woxianzai", &["我现在"][..]),
        ("zhegehanshushimidengde", &["这个函数是幂等的"][..]),
        ("neicunxielouhesisuo", &["内存泄漏和死锁"][..]),
        ("buxuyaoshoudongqiehuanzhongyingwen", &["不需要手动切换中英文"][..]),
        ("jiejuezhanlianwenti", &["解决粘连问题"][..]),
        ("dadaoshengchanjibie", &["达到生产级别"][..]),
    ] {
        check_top("Everyday-CN", raw, acc);
    }

    // Tier 2: Zero-Shift Mixed Chinese + Tech English
    for (raw, acc) in [
        ("wozaixierustheshader", &["我在写 Rust 和 shader", "我在写 rust 和 shader"][..]),
        ("zhegepryougebug", &["这个 PR 有个 bug", "这个 pr 有个 bug"][..]),
        ("bangwojiayigekomorebibaimingdan", &["帮我加一个 komorebi 白名单"][..]),
        ("tijiaoyigecommit", &["提交一个 commit"][..]),
        ("wozaikanwgpudeshader", &["我在看 wgpu 的 shader"][..]),
        ("xiufuzhegebug", &["修复这个 bug"][..]),
        ("hebingdaomainfenzhi", &["合并到 main 分支"][..]),
    ] {
        check_top("Mixed-CN-EN", raw, acc);
    }

    // Tier 3: Pure English & CLI commands
    for (raw, acc) in [
        ("git status", &["git status"][..]),
        ("git diff --stat", &["git diff --stat"][..]),
        ("cargo test --release", &["cargo test --release"][..]),
        ("docker compose up -d", &["docker compose up -d"][..]),
        ("ssh hr@192.168.53.179 -p 2222", &["ssh hr@192.168.53.179 -p 2222"][..]),
        ("README.md", &["README.md"][..]),
        ("foo_bar.rs", &["foo_bar.rs"][..]),
        ("clang build", &["clang build"][..]),
        ("text align", &["text align"][..]),
        ("try again", &["try again"][..]),
        ("main branch", &["main branch"][..]),
    ] {
        check_top("CLI-EN", raw, acc);
    }

    // Tier 4: Biomechanical Rollover / Transposition Typos (`粘连问题`)
    for (raw, acc) in [
        ("laing", &["良", "两", "亮", "量"][..]),
        ("lainghaode", &["良好的"][..]),
        ("lainggeren", &["两个人"][..]),
        ("shaungping", &["双屏"][..]),
        ("xaingfa", &["想法"][..]),
        ("chegnxu", &["程序"][..]),
        ("lignwai", &["另外"][..]),
        ("dognxi", &["东西"][..]),
        ("dainnao", &["电脑"][..]),
        ("sehnme", &["什么"][..]),
        ("zehge", &["这个"][..]),
        ("gaungchang", &["广场"][..]),
    ] {
        check_top("Rollover", raw, acc);
    }

    // Tier 5: Smart Punctuation & Passthrough & Ctrl+; Flip ("后悔药")
    sess.on_focus_change();
    assert_eq!(sess.handle_key(KeyInput::Char('3')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('.')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('1')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('4')), KeyAction::PassThrough);

    sess.on_focus_change();
    assert_eq!(sess.handle_key(KeyInput::Char(':')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('/')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('-')), KeyAction::PassThrough);

    // Chinese commit followed by `.` -> `。`
    sess.on_focus_change();
    for ch in "woxianzai".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    let committed = sess.handle_key(KeyInput::Space);
    if committed != KeyAction::Commit("我现在".into()) {
        failures.push(format!("[Session] woxianzai + Space -> {committed:?}"));
    }
    let punct = sess.handle_key(KeyInput::Char('.'));
    if punct != KeyAction::Commit("。".into()) {
        failures.push(format!("[Punct] '.' after Chinese -> {punct:?}"));
    }

    // Ctrl+; bidirectional flip ("后悔药")
    sess.on_focus_change();
    for ch in "woxianzai".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Enter), KeyAction::Commit("woxianzai".into()));
    let flip1 = sess.handle_key(KeyInput::FlipLastCommit);
    match &flip1 {
        KeyAction::ReplaceLastCommit {
            delete_utf16_len,
            replacement,
            ..
        } if *delete_utf16_len == 9 && replacement == "我现在" => {}
        _ => failures.push(format!("[Flip1] expected ReplaceLastCommit -> 我现在, got {flip1:?}")),
    }
    let flip2 = sess.handle_key(KeyInput::FlipLastCommit);
    match &flip2 {
        KeyAction::ReplaceLastCommit {
            delete_utf16_len,
            replacement,
            ..
        } if *delete_utf16_len == 3 && replacement == "woxianzai" => {}
        _ => failures.push(format!("[Flip2] expected ReplaceLastCommit -> woxianzai, got {flip2:?}")),
    }

    // Tier 6: Extreme 200-char unbroken stream + 10,000-op fuzz stress
    sess.on_focus_change();
    let long_stream = "wozaishiyongzhegewumoshishurufalaiyanzhengjiduanchangjingxiadexingnengbiaoxian".repeat(3);
    let t_long = Instant::now();
    let long_cands = sess.decode_now(&long_stream);
    let long_ms = t_long.elapsed().as_secs_f64() * 1000.0;
    if long_cands.is_empty() || long_ms > 15.0 {
        failures.push(format!(
            "[Extreme-200] len={} took {:.2} ms, cands={}",
            long_stream.len(),
            long_ms,
            long_cands.len()
        ));
    }

    // 10,000 deterministic fuzz operations
    let mut seed: u64 = 0xD117_2026_1221;
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789.-_/: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let t_fuzz = Instant::now();
    for _ in 0..10_000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = ((seed >> 33) as usize) % 100;
        let key = match r {
            0..=64 => KeyInput::Char(alphabet[((seed >> 17) as usize) % alphabet.len()] as char),
            65..=72 => KeyInput::Space,
            73..=78 => KeyInput::Backspace,
            79..=83 => KeyInput::Enter,
            84..=88 => KeyInput::Escape,
            89..=93 => KeyInput::Tab,
            94..=96 => KeyInput::FlipLastCommit,
            _ => KeyInput::Down,
        };
        let _ = sess.handle_key(key);
    }
    let fuzz_ms = t_fuzz.elapsed().as_secs_f64() * 1000.0;

    latencies_us.sort_unstable();
    let p50_us = latencies_us[latencies_us.len() / 2];
    let p99_us = latencies_us[(latencies_us.len() * 99) / 100];
    println!(
        "[DMIT Verify] Latency: P50={:.3} ms, P99={:.3} ms | 200-char={:.2} ms | 10k-fuzz={:.1} ms",
        p50_us as f64 / 1000.0,
        p99_us as f64 / 1000.0,
        long_ms,
        fuzz_ms
    );

    if p50_us > 1000 {
        failures.push(format!("[Latency SLA] P50={p50_us}us exceeded 1000us"));
    }
    if p99_us > 4000 {
        failures.push(format!("[Latency SLA] P99={p99_us}us exceeded 4000us"));
    }

    if !failures.is_empty() {
        for f in &failures {
            eprintln!("  FAIL: {f}");
        }
        return Err(format!("{} verification checks failed", failures.len()));
    }
    println!("[DMIT Verify] ALL PRODUCTION CHECKS PASSED!");
    Ok(())
}

struct WorkbenchState {
    session: DmitSession,
    popup: Option<CandidatePopup>,
    document: String,
    status_line: String,
}

fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

fn run_gui(engine: Arc<DmitEngine>) {
    let class_name = wide_null("DmitWorkbenchWindow");
    let title = wide_null("DMIT Workbench — Don't Make Me Input Twice");
    unsafe {
        let hinst: HINSTANCE = GetModuleHandleW(PCWSTR::null()).unwrap().into();
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wb_wnd_proc),
            hInstance: hinst,
            hCursor: LoadCursorW(None, IDC_IBEAM).unwrap_or_default(),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        let _ = RegisterClassExW(&wc);

        let hwnd = CreateWindowExW(
            Default::default(),
            PCWSTR(class_name.as_ptr()),
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            920,
            560,
            None,
            None,
            Some(hinst),
            None,
        )
        .expect("create workbench window");

        let dark: i32 = 1;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&dark as *const _) as *const _,
            std::mem::size_of_val(&dark) as u32,
        );

        let state = Box::new(RefCell::new(WorkbenchState {
            session: DmitSession::new(engine.clone()),
            popup: CandidatePopup::new(),
            document: String::new(),
            status_line: format!(
                "零 Shift 混输试车台就绪 | 词条 {} | 试试敲: wozaixierustheshader / lainghaode / git status / 3.14 / Ctrl+; 后悔药",
                engine.lexicon.num_entries()
            ),
        }));
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(state) as isize);

        let _ = ShowWindow(hwnd, SW_SHOW);

        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

fn apply_action_to_workbench(hwnd: HWND, st: &mut WorkbenchState, action: KeyAction, raw_pass: Option<char>) {
    match action {
        KeyAction::PassThrough => {
            if let Some(ch) = raw_pass {
                if ch == '\x08' {
                    st.document.pop();
                } else if ch == '\r' {
                    st.document.push('\n');
                } else {
                    st.document.push(ch);
                }
            }
            if let Some(p) = &st.popup {
                p.hide();
            }
        }
        KeyAction::UpdateUi => {
            let mut pt = POINT { x: 40, y: 150 };
            unsafe {
                let _ = ClientToScreen(hwnd, &mut pt);
            }
            if let Some(p) = &st.popup {
                p.update_and_show(
                    pt.x,
                    pt.y,
                    st.session.preedit(),
                    st.session.candidates(),
                    st.session.selected_idx(),
                    st.session.last_decode_us(),
                );
            }
            st.status_line = format!(
                "解码耗时 {:.2} ms | Enter 原样上屏 | Space/1-5 上屏 | Tab 切换候选 | Ctrl+; 原地翻转",
                st.session.last_decode_us() as f32 / 1000.0
            );
        }
        KeyAction::Commit(txt) => {
            st.document.push_str(&txt);
            if let Some(p) = &st.popup {
                p.hide();
            }
            st.status_line = format!(
                "已上屏 `{txt}` ({:.2} ms) — 按 Ctrl+; 可原地反转中/英",
                st.session.last_decode_us() as f32 / 1000.0
            );
        }
        KeyAction::Cancel => {
            if let Some(p) = &st.popup {
                p.hide();
            }
        }
        KeyAction::ReplaceLastCommit {
            expected_prev,
            replacement,
            ..
        } => {
            if st.document.ends_with(&expected_prev) {
                let keep = st.document.len() - expected_prev.len();
                st.document.truncate(keep);
                st.document.push_str(&replacement);
                st.status_line = format!("后悔药生效: `{expected_prev}` → `{replacement}`");
            }
        }
    }
    unsafe {
        let _ = InvalidateRect(Some(hwnd), None, false);
    }
}

unsafe extern "system" fn wb_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const RefCell<WorkbenchState>;
    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_KEYDOWN => {
            if let Some(cell) = ptr.as_ref() {
                let vk = wparam.0 as u16;
                let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
                if ctrl && vk == VK_OEM_1.0 {
                    let mut st = cell.borrow_mut();
                    let act = st.session.handle_key(KeyInput::FlipLastCommit);
                    apply_action_to_workbench(hwnd, &mut st, act, None);
                    return LRESULT(0);
                }
                let mapped = match vk {
                    x if x == VK_SPACE.0 => Some((KeyInput::Space, Some(' '))),
                    x if x == VK_RETURN.0 => Some((KeyInput::Enter, Some('\r'))),
                    x if x == VK_BACK.0 => Some((KeyInput::Backspace, Some('\x08'))),
                    x if x == VK_ESCAPE.0 => Some((KeyInput::Escape, None)),
                    x if x == VK_TAB.0 => Some((KeyInput::Tab, None)),
                    x if x == VK_UP.0 => Some((KeyInput::Up, None)),
                    x if x == VK_DOWN.0 => Some((KeyInput::Down, None)),
                    x if x == VK_LEFT.0 => Some((KeyInput::Left, None)),
                    x if x == VK_RIGHT.0 => Some((KeyInput::Right, None)),
                    _ => None,
                };
                if let Some((ki, pass_ch)) = mapped {
                    let mut st = cell.borrow_mut();
                    let act = st.session.handle_key(ki);
                    apply_action_to_workbench(hwnd, &mut st, act, pass_ch);
                    return LRESULT(0);
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_CHAR => {
            if let Some(cell) = ptr.as_ref() {
                if let Some(ch) = char::from_u32(wparam.0 as u32) {
                    if !ch.is_control() && ch != ' ' {
                        let mut st = cell.borrow_mut();
                        let act = st.session.handle_key(KeyInput::Char(ch));
                        apply_action_to_workbench(hwnd, &mut st, act, Some(ch));
                        return LRESULT(0);
                    }
                }
            }
            LRESULT(0)
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let rc = ps.rcPaint;
            let w = (rc.right - rc.left).max(1);
            let h = (rc.bottom - rc.top).max(1);
            let mem = CreateCompatibleDC(Some(hdc));
            let bmp = CreateCompatibleBitmap(hdc, w, h);
            let old_bmp = SelectObject(mem, bmp.into());

            let bg = CreateSolidBrush(rgb(13, 17, 23));
            let full = RECT { left: 0, top: 0, right: w, bottom: h };
            FillRect(mem, &full, bg);
            SetBkMode(mem, TRANSPARENT);

            if let Some(cell) = ptr.as_ref() {
                let st = cell.borrow();
                let face = wide_null("Microsoft YaHei UI");
                let f_title = CreateFontW(-20, 0, 0, 0, FW_SEMIBOLD.0 as i32, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32, PCWSTR(face.as_ptr()));
                let f_body = CreateFontW(-19, 0, 0, 0, FW_NORMAL.0 as i32, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32, PCWSTR(face.as_ptr()));
                let f_small = CreateFontW(-13, 0, 0, 0, FW_NORMAL.0 as i32, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32, PCWSTR(face.as_ptr()));

                let old_f = SelectObject(mem, f_title.into());
                SetTextColor(mem, rgb(235, 242, 250));
                let mut trc = RECT { left: 24, top: 18, right: w - 24, bottom: 52 };
                let mut ttxt: Vec<u16> = "DMIT · Don't Make Me Input Twice".encode_utf16().collect();
                let _ = DrawTextW(mem, &mut ttxt, &mut trc, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                // Editor box
                let box_b = CreateSolidBrush(rgb(20, 26, 36));
                let box_p = CreatePen(PS_SOLID, 1, rgb(45, 60, 82));
                let old_b = SelectObject(mem, box_b.into());
                let old_p = SelectObject(mem, box_p.into());
                let _ = RoundRect(mem, 24, 62, w - 24, h - 54, 10, 10);

                SelectObject(mem, f_body.into());
                SetTextColor(mem, rgb(232, 238, 246));
                let display = if st.session.is_composing() {
                    format!("{}[{}]|", st.document, st.session.preedit())
                } else {
                    format!("{}|", st.document)
                };
                let mut dtxt: Vec<u16> = display.encode_utf16().collect();
                let mut drc = RECT { left: 38, top: 76, right: w - 38, bottom: h - 66 };
                let _ = DrawTextW(mem, &mut dtxt, &mut drc, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);

                SelectObject(mem, f_small.into());
                SetTextColor(mem, rgb(128, 152, 180));
                let mut stxt: Vec<u16> = st.status_line.encode_utf16().collect();
                let mut src = RECT { left: 26, top: h - 38, right: w - 24, bottom: h - 10 };
                let _ = DrawTextW(mem, &mut stxt, &mut src, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                SelectObject(mem, old_p);
                SelectObject(mem, old_b);
                SelectObject(mem, old_f);
                let _ = DeleteObject(box_p.into());
                let _ = DeleteObject(box_b.into());
                let _ = DeleteObject(f_title.into());
                let _ = DeleteObject(f_body.into());
                let _ = DeleteObject(f_small.into());
            }

            let _ = BitBlt(hdc, 0, 0, w, h, Some(mem), 0, 0, SRCCOPY);
            SelectObject(mem, old_bmp);
            let _ = DeleteObject(bg.into());
            let _ = DeleteObject(bmp.into());
            let _ = DeleteDC(mem);
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        WM_DESTROY => {
            if !ptr.is_null() {
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                drop(Box::from_raw(ptr as *mut RefCell<WorkbenchState>));
            }
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn main() {
    let data_dir = locate_data_dir();
    let engine = match DmitEngine::from_data_dir(&data_dir) {
        Ok(e) => Arc::new(e),
        Err(err) => {
            eprintln!("[DMIT] Failed to load data from {}: {err}", data_dir.display());
            std::process::exit(1);
        }
    };

    if std::env::args().any(|a| a == "--verify-production") {
        if let Err(err) = run_production_verification(engine) {
            eprintln!("[DMIT Verify] FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    run_gui(engine);
}
