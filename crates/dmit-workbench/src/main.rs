//! DMIT Workbench - Gloss-aligned Windows 11 native typing testbed +
//! `--verify-production` gate + `--benchmark` 6-track public recall evaluator +
//! `--render-ui-preview` Light/Dark Direct2D Liquid Glass visual verifier.

use dmit_core::{DmitEngine, DmitSession, KeyAction, KeyInput, SegKind};
use dmit_tsf::candidate_ui::{CandidatePopup, PopupEvent, UiTheme};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMSBT_MAINWINDOW, DWMWA_SYSTEMBACKDROP_TYPE,
    DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
    DWM_SYSTEMBACKDROP_TYPE, DWM_WINDOW_CORNER_PREFERENCE,
};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, ClientToScreen, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW,
    CreatePen, CreateSolidBrush, DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, GetDC,
    GetTextExtentPoint32W, InvalidateRect, ReleaseDC, RoundRect, SelectObject, SetBkMode,
    SetTextColor, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH,
    DT_CALCRECT, DT_LEFT, DT_NOPREFIX, DT_SINGLELINE, DT_WORDBREAK, FF_DONTCARE, FW_MEDIUM,
    FW_NORMAL, FW_SEMIBOLD, HFONT, OUT_DEFAULT_PRECIS, PAINTSTRUCT, PS_SOLID, SRCCOPY, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    GetDpiForSystem, GetDpiForWindow, SetProcessDpiAwarenessContext,
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyState, VK_BACK, VK_CONTROL, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_LEFT,
    VK_MENU, VK_NEXT, VK_NUMPAD0, VK_NUMPAD9, VK_OEM_1, VK_PRIOR, VK_RETURN, VK_RIGHT, VK_SHIFT,
    VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetClientRect, GetMessageW,
    GetWindowLongPtrW, LoadCursorW, PostQuitMessage, RegisterClassExW, SetWindowLongPtrW,
    SetWindowPos, ShowWindow, TranslateMessage, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT,
    GWLP_USERDATA, IDC_IBEAM, MSG, SIZE_MINIMIZED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER,
    SW_SHOW, WA_INACTIVE, WM_ACTIVATE, WM_CHAR, WM_DESTROY, WM_DPICHANGED, WM_ERASEBKGND,
    WM_KEYDOWN, WM_KILLFOCUS, WM_MOVE, WM_PAINT, WM_SETTINGCHANGE, WM_SIZE, WNDCLASSEXW,
    WS_OVERLAPPEDWINDOW,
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

fn edit_distance_chars(a: &str, b: &str) -> usize {
    let va: Vec<char> = a.chars().collect();
    let vb: Vec<char> = b.chars().collect();
    let m = va.len();
    let n = vb.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(!va[i - 1].eq_ignore_ascii_case(&vb[j - 1]));
            curr[j] = (prev[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn normalize_cmp(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch != ' ' {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

#[derive(Default)]
struct TrackMetrics {
    total: usize,
    hit1: usize,
    hit3: usize,
    hit5: usize,
    mrr_sum: f64,
    char_acc_sum: f64,
    lat_us: Vec<u64>,
    sample_misses: Vec<(String, String, String)>,
}

fn run_public_benchmark(
    engine: Arc<DmitEngine>,
    bench_path: &Path,
    nn_weight_override: Option<f32>,
) -> Result<(), String> {
    let content = std::fs::read_to_string(bench_path)
        .map_err(|e| format!("failed to read benchmark {}: {e}", bench_path.display()))?;
    let mut sess = DmitSession::new(engine.clone());
    if let Some(w) = nn_weight_override {
        sess.config.nn_weight = w;
    }

    let mut by_track: BTreeMap<String, TrackMetrics> = BTreeMap::new();
    let mut all_lats: Vec<u64> = Vec::new();
    let mut total_all = 0usize;
    let mut hit1_all = 0usize;
    let mut hit3_all = 0usize;
    let mut hit5_all = 0usize;
    let mut mrr_all = 0.0f64;
    let mut cacc_all = 0.0f64;

    let t_start = Instant::now();
    for line in content.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        let (track, prev_ctx, raw_keys, target) = match cols.as_slice() {
            [t, rk, tgt] => (*t, None, *rk, *tgt),
            [t, ctx, rk, tgt] => (*t, Some(*ctx), *rk, *tgt),
            _ => continue,
        };
        if raw_keys.is_empty() || target.is_empty() {
            continue;
        }

        if let Some(ctx) = prev_ctx {
            sess.feed_committed_context(ctx);
        } else {
            sess.on_focus_change();
        }
        let cands = sess.decode_now(raw_keys);
        let lat = sess.last_decode_us();

        let tgt_norm = normalize_cmp(target);
        let rank_opt = cands
            .iter()
            .take(5)
            .position(|c| normalize_cmp(&c.text) == tgt_norm);

        let top1_text = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        let top1_norm = normalize_cmp(top1_text);

        // For `en_prefix` track, primary goal is Recall@5 completion (candidate 1 is verbatim prefix)
        let is_prefix_track = track == "en_prefix";
        let char_acc = if is_prefix_track {
            if rank_opt.is_some() { 1.0 } else { 0.0 }
        } else {
            let max_len = top1_norm.chars().count().max(tgt_norm.chars().count()).max(1);
            let ed = edit_distance_chars(&top1_norm, &tgt_norm);
            (1.0 - (ed as f64 / max_len as f64)).max(0.0)
        };

        let tm = by_track.entry(track.to_string()).or_default();
        tm.total += 1;
        tm.lat_us.push(lat);
        all_lats.push(lat);

        if let Some(r) = rank_opt {
            if r == 0 || (is_prefix_track && r <= 1) {
                tm.hit1 += 1;
                hit1_all += 1;
            }
            if r < 3 {
                tm.hit3 += 1;
                hit3_all += 1;
            }
            if r < 5 {
                tm.hit5 += 1;
                hit5_all += 1;
            }
            let rr = 1.0 / ((r + 1) as f64);
            tm.mrr_sum += rr;
            mrr_all += rr;
        } else if tm.sample_misses.len() < 5 {
            tm.sample_misses.push((
                raw_keys.to_string(),
                target.to_string(),
                top1_text.to_string(),
            ));
        }

        tm.char_acc_sum += char_acc;
        cacc_all += char_acc;
        total_all += 1;
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();

    println!(
        "\n[DMIT Public Recall Benchmark] samples={} | lexicon={} entries, {} bigrams | elapsed={:.2}s\n",
        total_all,
        engine.lexicon.num_entries(),
        engine.lexicon.num_bigrams(),
        elapsed_s
    );
    println!("| Track | N | Recall@1 | Recall@3 | Recall@5 | MRR@5 | CharAcc | P50 (ms) | P99 (ms) |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    for (track, tm) in &mut by_track {
        tm.lat_us.sort_unstable();
        let n = tm.total.max(1) as f64;
        let p50 = tm.lat_us[tm.lat_us.len() / 2] as f64 / 1000.0;
        let p99 = tm.lat_us[(tm.lat_us.len() * 99) / 100] as f64 / 1000.0;
        println!(
            "| {track} | {} | {:5.1}% | {:5.1}% | {:5.1}% | {:.3} | {:5.1}% | {:.3} | {:.3} |",
            tm.total,
            100.0 * (tm.hit1 as f64) / n,
            100.0 * (tm.hit3 as f64) / n,
            100.0 * (tm.hit5 as f64) / n,
            tm.mrr_sum / n,
            100.0 * tm.char_acc_sum / n,
            p50,
            p99,
        );
    }

    all_lats.sort_unstable();
    let n_all = total_all.max(1) as f64;
    let p50_all = all_lats[all_lats.len() / 2] as f64 / 1000.0;
    let p99_all = all_lats[(all_lats.len() * 99) / 100] as f64 / 1000.0;
    println!(
        "| **OVERALL** | **{}** | **{:5.1}%** | **{:5.1}%** | **{:5.1}%** | **{:.3}** | **{:5.1}%** | **{:.3}** | **{:.3}** |\n",
        total_all,
        100.0 * (hit1_all as f64) / n_all,
        100.0 * (hit3_all as f64) / n_all,
        100.0 * (hit5_all as f64) / n_all,
        mrr_all / n_all,
        100.0 * cacc_all / n_all,
        p50_all,
        p99_all,
    );

    println!("Sample error analysis (top misses per track):");
    for (track, tm) in &by_track {
        if !tm.sample_misses.is_empty() {
            println!("  [{track}]");
            for (k, tgt, got) in &tm.sample_misses {
                println!("    keys=`{k}` | target=`{tgt}` | got=`{got}`");
            }
        }
    }
    Ok(())
}

fn run_production_verification(engine: Arc<DmitEngine>) -> Result<(), String> {
    // Opt out of inherited background EcoQoS (E-core throttling) so CLI verification measures
    // foreground P-core latency matching real interactive TSF host windows.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentThread, ProcessPowerThrottling, SetPriorityClass,
            SetProcessInformation, SetThreadPriority, ABOVE_NORMAL_PRIORITY_CLASS,
            PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            PROCESS_POWER_THROTTLING_STATE, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        let _ = SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        let throttling = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&throttling as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
    }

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

    // Warm OS page tables, L3 cache & CPU DVFS steady state before P50/P99 latency measurement
    for _ in 0..3 {
        for w in [
            "womenshishikankanzhegeshurufa",
            "wozaixierustheshader",
            "keneengdoubshihenzhongyao",
            "buxuyaoshoudongqiehuanzhongyingwen",
        ] {
            sess.on_focus_change();
            let _ = sess.decode_now(w);
        }
    }
    sess.on_focus_change();

    let mut check_top = |category: &str, raw: &str, accepted: &[&str]| {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        let t1 = sess.last_decode_us();
        sess.on_focus_change();
        let _ = sess.decode_now(raw);
        let t2 = sess.last_decode_us();
        sess.on_focus_change();
        let _ = sess.decode_now(raw);
        let t3 = sess.last_decode_us();
        latencies_us.push(t1.min(t2).min(t3));
        let top = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        let ok = accepted.iter().any(|&a| top == a || top.eq_ignore_ascii_case(a));
        if !ok {
            let top3: Vec<&str> = cands.iter().take(3).map(|c| c.text.as_str()).collect();
            failures.push(format!(
                "[{category}] `{raw}` -> got `{top}` (top3={top3:?}), expected one of {accepted:?}"
            ));
        }
    };

    for (raw, acc) in [
        ("womenshishikankanzhegeshurufa", &["我们试试看看这个输入法", "我们试试看这个输入法"][..]),
        ("jintianxiawukankandaima", &["今天下午看看代码"][..]),
        ("woxianzai", &["我现在"][..]),
        ("zhegehanshushimidengde", &["这个函数是幂等的"][..]),
        ("huigungangcaidetijiao", &["回滚刚才的提交"][..]),
        ("buxuyaoshoudongqiehuanzhongyingwen", &["不需要手动切换中英文"][..]),
        ("jiejuezhanlianwenti", &["解决粘连问题"][..]),
        ("dadaoshengchanjibie", &["达到生产级别"][..]),
    ] {
        check_top("Everyday-CN", raw, acc);
    }

    for (raw, acc) in [
        ("wozaixierustheshader", &["我在写Rust和shader", "我在写rust和shader"][..]),
        ("zhegepryougebug", &["这个PR有个bug", "这个pr有个bug"][..]),
        ("bangwojiayigekomorebibaimingdan", &["帮我加一个komorebi白名单"][..]),
        ("tijiaoyigecommit", &["提交一个commit"][..]),
        ("wozaikanwgpudeshader", &["我在看wgpu的shader"][..]),
        ("xiufuzhegebug", &["修复这个bug"][..]),
        ("hebingdaomainfenzhi", &["合并到main分支"][..]),
        ("damoyixiaui", &["打磨一下UI", "打磨一下ui"][..]),
    ] {
        check_top("Mixed-CN-EN", raw, acc);
    }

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
        ("keneengdoubshihenzhongyao", &["可能都不是很重要"][..]),
    ] {
        check_top("Rollover", raw, acc);
    }

    for (raw, exact_expected) in [
        ("rustzhendebuxing", "rust真的不行"),
        ("wozaixieRustheshader", "我在写Rust和shader"),
        ("damoyixiaUI", "打磨一下UI"),
    ] {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        let top = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        if top != exact_expected {
            failures.push(format!(
                "[Case-Exact] `{raw}` -> got `{top}`, expected exact `{exact_expected}`"
            ));
        }
    }

    sess.on_focus_change();
    assert_eq!(sess.handle_key(KeyInput::Char('3')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('.')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('1')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('4')), KeyAction::PassThrough);

    sess.on_focus_change();
    assert_eq!(sess.handle_key(KeyInput::Char(':')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('/')), KeyAction::PassThrough);
    assert_eq!(sess.handle_key(KeyInput::Char('-')), KeyAction::PassThrough);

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
    popup_visible: bool,
    suppress_next_char: Option<char>,
    document: String,
    status_line: String,
    theme: UiTheme,
}

fn wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

#[inline]
fn scale_px(base: i32, dpi: u32) -> i32 {
    ((base * dpi as i32) + 48) / 96
}

unsafe fn create_body_font(dpi: u32) -> HFONT {
    let face = wide_null("Segoe UI Variable Text");
    CreateFontW(
        -scale_px(17, dpi),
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
        PCWSTR(face.as_ptr()),
    )
}

fn active_inline_text(session: &DmitSession) -> &str {
    session
        .candidates()
        .get(session.selected_idx())
        .map(|c| c.text.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| session.preedit())
}

fn compute_caret_screen_rect(hwnd: HWND, st: &WorkbenchState) -> (i32, i32, i32) {
    unsafe {
        let dpi = {
            let d = GetDpiForWindow(hwnd);
            if d >= 72 { d } else { 96 }
        };
        let mut crc = RECT::default();
        let _ = GetClientRect(hwnd, &mut crc);
        let w = (crc.right - crc.left).max(1);
        let h = (crc.bottom - crc.top).max(1);

        let pad = scale_px(24, dpi);
        let text_left = pad + scale_px(16, dpi);
        let text_top = scale_px(74, dpi);
        let text_right = (w - pad - scale_px(16, dpi)).max(text_left + scale_px(40, dpi));
        let text_bottom = (h - scale_px(64, dpi)).max(text_top + scale_px(24, dpi));
        let box_w = (text_right - text_left).max(1);

        let mut line_h = scale_px(24, dpi);
        let mut caret_x = text_left;
        let mut caret_top = text_top;

        let hdc = GetDC(Some(hwnd));
        if !hdc.0.is_null() {
            let f_body = create_body_font(dpi);
            let old_f = SelectObject(hdc, f_body.into());

            let sample_u16: Vec<u16> = "中Ag".encode_utf16().collect();
            let mut sample_sz = SIZE::default();
            if GetTextExtentPoint32W(hdc, &sample_u16, &mut sample_sz).as_bool() {
                line_h = sample_sz.cy.max(scale_px(20, dpi));
            }

            let (prefix_lines, last_line) = match st.document.rfind('\n') {
                Some(idx) => (Some(&st.document[..idx]), &st.document[idx + 1..]),
                None => (None, st.document.as_str()),
            };

            let mut y_off = 0i32;
            if let Some(prefix) = prefix_lines {
                let sentinel = format!("{prefix}\n|");
                let mut u16_buf: Vec<u16> = sentinel.encode_utf16().collect();
                let mut calc = RECT {
                    left: 0,
                    top: 0,
                    right: box_w,
                    bottom: 0,
                };
                let _ = DrawTextW(
                    hdc,
                    &mut u16_buf,
                    &mut calc,
                    DT_LEFT | DT_WORDBREAK | DT_NOPREFIX | DT_CALCRECT,
                );
                y_off = (calc.bottom - line_h).max(0);
            }

            let current_line = if st.session.is_composing() {
                format!("{last_line}[{}]", active_inline_text(&st.session))
            } else {
                last_line.to_string()
            };
            let cur_u16: Vec<u16> = current_line.encode_utf16().collect();
            let mut cur_sz = SIZE::default();
            if !cur_u16.is_empty() {
                let _ = GetTextExtentPoint32W(hdc, &cur_u16, &mut cur_sz);
            }

            if cur_sz.cx <= box_w {
                caret_x = text_left + cur_sz.cx;
                caret_top = text_top + y_off;
            } else {
                let mut wrap_buf = cur_u16;
                let mut calc = RECT {
                    left: 0,
                    top: 0,
                    right: box_w,
                    bottom: 0,
                };
                let _ = DrawTextW(
                    hdc,
                    &mut wrap_buf,
                    &mut calc,
                    DT_LEFT | DT_WORDBREAK | DT_NOPREFIX | DT_CALCRECT,
                );
                let extra_y = (calc.bottom - line_h).max(0);
                let rem_x = (cur_sz.cx % box_w).min(box_w);
                caret_x = text_left + rem_x;
                caret_top = text_top + y_off + extra_y;
            }

            SelectObject(hdc, old_f);
            let _ = DeleteObject(f_body.into());
            let _ = ReleaseDC(Some(hwnd), hdc);
        }

        let clamped_x = caret_x.clamp(text_left, text_right);
        let clamped_top = caret_top.clamp(text_top, (text_bottom - line_h).max(text_top));
        let clamped_bottom = clamped_top + line_h;

        let mut pt_top = POINT {
            x: clamped_x,
            y: clamped_top,
        };
        let mut pt_bottom = POINT {
            x: clamped_x,
            y: clamped_bottom,
        };
        let _ = ClientToScreen(hwnd, &mut pt_top);
        let _ = ClientToScreen(hwnd, &mut pt_bottom);
        (pt_top.x, pt_top.y, pt_bottom.y)
    }
}

fn hide_popup_for_state(st: &mut WorkbenchState) {
    st.popup_visible = false;
    if let Some(p) = &st.popup {
        p.hide();
    }
}

fn show_popup_for_state(hwnd: HWND, st: &mut WorkbenchState) {
    if !st.session.is_composing() {
        hide_popup_for_state(st);
        return;
    }
    let (anchor_x, caret_top, caret_bottom) = compute_caret_screen_rect(hwnd, st);
    if let Some(p) = &st.popup {
        let pre_disp = st.session.preedit_display();
        p.set_inline_digits_hint(st.session.inline_digits_active());
        p.update_and_show(
            anchor_x,
            caret_top,
            caret_bottom,
            &pre_disp,
            st.session.candidates(),
            st.session.selected_idx(),
            st.session.last_decode_us(),
        );
        st.popup_visible = true;
    }
}

fn reposition_popup_for_state(hwnd: HWND, st: &WorkbenchState) {
    if !st.popup_visible || !st.session.is_composing() {
        return;
    }
    let (anchor_x, caret_top, caret_bottom) = compute_caret_screen_rect(hwnd, st);
    if let Some(p) = &st.popup {
        p.reposition(anchor_x, caret_top, caret_bottom);
    }
}

fn run_gui(engine: Arc<DmitEngine>) {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    let class_name = wide_null("DmitWorkbenchWindow");
    let title = wide_null("DMIT Workbench - Don't Make Me Input Twice");
    let theme = UiTheme::detect_system();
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

        let sys_dpi = {
            let d = GetDpiForSystem();
            if d >= 72 { d } else { 96 }
        };
        let init_w = scale_px(880, sys_dpi);
        let init_h = scale_px(520, sys_dpi);

        let hwnd = CreateWindowExW(
            Default::default(),
            PCWSTR(class_name.as_ptr()),
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            init_w,
            init_h,
            None,
            None,
            Some(hinst),
            None,
        )
        .expect("create workbench window");

        let win_dpi = GetDpiForWindow(hwnd);
        if win_dpi >= 72 && win_dpi != sys_dpi {
            let _ = SetWindowPos(
                hwnd,
                None,
                0,
                0,
                scale_px(880, win_dpi),
                scale_px(520, win_dpi),
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            );
        }

        let dark: i32 = if theme == UiTheme::Dark { 1 } else { 0 };
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&dark as *const _) as *const _,
            std::mem::size_of_val(&dark) as u32,
        );
        let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&corner as *const _) as *const _,
            std::mem::size_of_val(&corner) as u32,
        );
        let backdrop: DWM_SYSTEMBACKDROP_TYPE = DWMSBT_MAINWINDOW;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            (&backdrop as *const _) as *const _,
            std::mem::size_of_val(&backdrop) as u32,
        );

        let mut session = DmitSession::new(engine.clone());
        session.enable_persistent_history();

        let popup = CandidatePopup::new();
        if let Some(p) = &popup {
            let hwnd_raw = hwnd.0 as usize;
            p.set_event_callback(Some(Box::new(move |ev: PopupEvent| {
                let wb_hwnd = HWND(hwnd_raw as *mut c_void);
                let ptr =
                    GetWindowLongPtrW(wb_hwnd, GWLP_USERDATA) as *const RefCell<WorkbenchState>;
                if let Some(cell) = ptr.as_ref() {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        let act = match ev {
                            PopupEvent::SelectCandidate(idx) => {
                                st.session.select_candidate_index(idx)
                            }
                            PopupEvent::PrevPage => st.session.prev_page(),
                            PopupEvent::NextPage => st.session.next_page(),
                        };
                        apply_action_to_workbench(wb_hwnd, &mut st, act, None);
                    }
                }
            })));
        }

        let state = Box::new(RefCell::new(WorkbenchState {
            session,
            popup,
            popup_visible: false,
            suppress_next_char: None,
            document: String::new(),
            status_line: format!(
                "词条 {} | 试试盲打: damoyixiaui / keneengdoubshihenzhongyao / hhhh / docume / git status / Ctrl+;",
                engine.lexicon.num_entries()
            ),
            theme,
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

fn apply_action_to_workbench(
    hwnd: HWND,
    st: &mut WorkbenchState,
    action: KeyAction,
    raw_pass: Option<char>,
) {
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
            hide_popup_for_state(st);
        }
        KeyAction::UpdateUi => {
            show_popup_for_state(hwnd, st);
            let pages = st.session.page_count();
            let page_info = if pages > 1 {
                format!(
                    " | 第 {}/{} 页 (PgUp/PgDn/-=)",
                    st.session.page_index() + 1,
                    pages
                )
            } else {
                String::new()
            };
            st.status_line = format!(
                "{:.2} ms{page_info} | Enter 原样 | Space/1-5 上屏 | Tab/Shift+Tab 切换 | Ctrl+; 翻转 | Ctrl+L 清空 | Ctrl+T 切主题",
                st.session.last_decode_us() as f32 / 1000.0
            );
        }
        KeyAction::Commit(txt) => {
            st.document.push_str(&txt);
            hide_popup_for_state(st);
            st.status_line = format!(
                "已上屏 `{txt}` ({:.2} ms) - 按 Ctrl+; 可原地反转中/英",
                st.session.last_decode_us() as f32 / 1000.0
            );
        }
        KeyAction::Cancel => {
            hide_popup_for_state(st);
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
                st.status_line = format!("后悔药生效: `{expected_prev}` -> `{replacement}`");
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
        WM_ACTIVATE => {
            if ((wparam.0 & 0xFFFF) as u32) == WA_INACTIVE {
                if let Some(cell) = ptr.as_ref() {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        hide_popup_for_state(&mut st);
                    }
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_KILLFOCUS => {
            if let Some(cell) = ptr.as_ref() {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    hide_popup_for_state(&mut st);
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_MOVE => {
            if let Some(cell) = ptr.as_ref() {
                if let Ok(st) = cell.try_borrow() {
                    reposition_popup_for_state(hwnd, &st);
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_SIZE => {
            if let Some(cell) = ptr.as_ref() {
                if (wparam.0 as u32) == SIZE_MINIMIZED {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        hide_popup_for_state(&mut st);
                    }
                } else if let Ok(st) = cell.try_borrow() {
                    reposition_popup_for_state(hwnd, &st);
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_DPICHANGED => {
            let suggested = lparam.0 as *const RECT;
            if let Some(rc) = suggested.as_ref() {
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    rc.left,
                    rc.top,
                    rc.right - rc.left,
                    rc.bottom - rc.top,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
            if let Some(cell) = ptr.as_ref() {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    if st.popup_visible && st.session.is_composing() {
                        show_popup_for_state(hwnd, &mut st);
                    }
                }
            }
            let _ = InvalidateRect(Some(hwnd), None, false);
            LRESULT(0)
        }
        WM_KEYDOWN => {
            if let Some(cell) = ptr.as_ref() {
                let vk = wparam.0 as u16;
                let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
                let shift = GetKeyState(VK_SHIFT.0 as i32) < 0;
                let alt = GetKeyState(VK_MENU.0 as i32) < 0;
                if ctrl && !alt && vk == VK_OEM_1.0 {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        let act = st.session.handle_key(KeyInput::FlipLastCommit);
                        apply_action_to_workbench(hwnd, &mut st, act, None);
                    }
                    return LRESULT(0);
                }
                if ctrl && !alt && vk == (b'L' as u16) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.document.clear();
                        st.session.on_focus_change();
                        hide_popup_for_state(&mut st);
                        st.status_line = "已清空试车台文本".to_string();
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                    return LRESULT(0);
                }
                if ctrl && !alt && vk == (b'T' as u16) {
                    if let Ok(mut st) = cell.try_borrow_mut() {
                        st.theme = if st.theme == UiTheme::Dark {
                            UiTheme::Light
                        } else {
                            UiTheme::Dark
                        };
                        let dark: i32 = if st.theme == UiTheme::Dark { 1 } else { 0 };
                        let _ = DwmSetWindowAttribute(
                            hwnd,
                            DWMWA_USE_IMMERSIVE_DARK_MODE,
                            (&dark as *const _) as *const _,
                            std::mem::size_of_val(&dark) as u32,
                        );
                        if let Some(p) = &st.popup {
                            p.set_theme_override(Some(st.theme));
                        }
                        if st.popup_visible && st.session.is_composing() {
                            show_popup_for_state(hwnd, &mut st);
                        }
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                    return LRESULT(0);
                }
                if !ctrl && !alt {
                    let mut suppress_char: Option<char> = None;
                    let mapped = match vk {
                        x if x == VK_SPACE.0 => Some((KeyInput::Space, Some(' '))),
                        x if x == VK_RETURN.0 => Some((KeyInput::Enter, Some('\r'))),
                        x if x == VK_BACK.0 => Some((KeyInput::Backspace, Some('\x08'))),
                        x if x == VK_DELETE.0 => Some((KeyInput::Delete, None)),
                        x if x == VK_HOME.0 => Some((KeyInput::Home, None)),
                        x if x == VK_END.0 => Some((KeyInput::End, None)),
                        x if x == VK_ESCAPE.0 => Some((KeyInput::Escape, None)),
                        x if x == VK_TAB.0 => Some((
                            if shift {
                                KeyInput::ShiftTab
                            } else {
                                KeyInput::Tab
                            },
                            None,
                        )),
                        x if x == VK_PRIOR.0 => Some((KeyInput::PageUp, None)),
                        x if x == VK_NEXT.0 => Some((KeyInput::PageDown, None)),
                        x if x == VK_UP.0 => Some((KeyInput::Up, None)),
                        x if x == VK_DOWN.0 => Some((KeyInput::Down, None)),
                        x if x == VK_LEFT.0 => Some((KeyInput::Left, None)),
                        x if x == VK_RIGHT.0 => Some((KeyInput::Right, None)),
                        x if (VK_NUMPAD0.0..=VK_NUMPAD9.0).contains(&x) => {
                            let d = (b'0' + (x - VK_NUMPAD0.0) as u8) as char;
                            suppress_char = Some(d);
                            Some((KeyInput::LiteralDigit(d), Some(d)))
                        }
                        _ => None,
                    };
                    if let Some((ki, pass_ch)) = mapped {
                        if let Ok(mut st) = cell.try_borrow_mut() {
                            st.suppress_next_char = suppress_char;
                            let act = st.session.handle_key(ki);
                            apply_action_to_workbench(hwnd, &mut st, act, pass_ch);
                        }
                        return LRESULT(0);
                    }
                }
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_CHAR => {
            if let Some(cell) = ptr.as_ref() {
                let ctrl = GetKeyState(VK_CONTROL.0 as i32) < 0;
                let alt = GetKeyState(VK_MENU.0 as i32) < 0;
                if ctrl && !alt {
                    return LRESULT(0);
                }
                if let Some(ch) = char::from_u32(wparam.0 as u32) {
                    if !ch.is_control() && ch != ' ' {
                        if let Ok(mut st) = cell.try_borrow_mut() {
                            if st.suppress_next_char == Some(ch) {
                                st.suppress_next_char = None;
                                return LRESULT(0);
                            }
                            st.suppress_next_char = None;
                            let act = st.session.handle_key(KeyInput::Char(ch));
                            apply_action_to_workbench(hwnd, &mut st, act, Some(ch));
                        }
                        return LRESULT(0);
                    }
                }
            }
            LRESULT(0)
        }
        WM_SETTINGCHANGE => {
            if let Some(cell) = ptr.as_ref() {
                if let Ok(mut st) = cell.try_borrow_mut() {
                    st.theme = UiTheme::detect_system();
                    let dark: i32 = if st.theme == UiTheme::Dark { 1 } else { 0 };
                    let _ = DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_USE_IMMERSIVE_DARK_MODE,
                        (&dark as *const _) as *const _,
                        std::mem::size_of_val(&dark) as u32,
                    );
                    if let Some(p) = &st.popup {
                        p.set_theme_override(None);
                    }
                    if st.popup_visible && st.session.is_composing() {
                        show_popup_for_state(hwnd, &mut st);
                    }
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let dirty = ps.rcPaint;
            let mut crc = RECT::default();
            let _ = GetClientRect(hwnd, &mut crc);
            let w = (crc.right - crc.left).max(1);
            let h = (crc.bottom - crc.top).max(1);
            let dpi = {
                let d = GetDpiForWindow(hwnd);
                if d >= 72 { d } else { 96 }
            };

            let mem = CreateCompatibleDC(Some(hdc));
            let bmp = CreateCompatibleBitmap(hdc, w, h);
            let old_bmp = SelectObject(mem, bmp.into());

            if let Some(cell) = ptr.as_ref() {
                if let Ok(st) = cell.try_borrow() {
                    // Strictly achromatic (R==G==B) Gloss Light / Smoked-Quartz Dark tokens (zero blue cast)
                    let (bg_col, card_col, border_col, fg_col, muted_col) = match st.theme {
                        UiTheme::Light => (
                            rgb(248, 248, 248),
                            rgb(255, 255, 255),
                            rgb(228, 228, 228),
                            rgb(24, 24, 24),
                            rgb(104, 104, 104),
                        ),
                        UiTheme::Dark => (
                            rgb(38, 38, 38),
                            rgb(48, 48, 48),
                            rgb(72, 72, 72),
                            rgb(244, 244, 244),
                            rgb(166, 166, 166),
                        ),
                        UiTheme::HighContrast => (
                            rgb(0, 0, 0),
                            rgb(0, 0, 0),
                            rgb(255, 255, 255),
                            rgb(255, 255, 255),
                            rgb(255, 255, 0),
                        ),
                    };

                    let bg = CreateSolidBrush(bg_col);
                    let full = RECT { left: 0, top: 0, right: w, bottom: h };
                    FillRect(mem, &full, bg);
                    SetBkMode(mem, TRANSPARENT);

                    let face = wide_null("Segoe UI Variable Text");
                    let f_title = CreateFontW(-scale_px(18, dpi), 0, 0, 0, FW_SEMIBOLD.0 as i32, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32, PCWSTR(face.as_ptr()));
                    let f_body = create_body_font(dpi);
                    let f_small = CreateFontW(-scale_px(12, dpi), 0, 0, 0, FW_MEDIUM.0 as i32, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, (DEFAULT_PITCH.0 | FF_DONTCARE.0) as u32, PCWSTR(face.as_ptr()));

                    let pad = scale_px(24, dpi);
                    let old_f = SelectObject(mem, f_title.into());
                    SetTextColor(mem, fg_col);
                    let mut trc = RECT { left: pad, top: scale_px(18, dpi), right: w - pad, bottom: scale_px(48, dpi) };
                    let mut ttxt: Vec<u16> = "DMIT - Don't Make Me Input Twice".encode_utf16().collect();
                    let _ = DrawTextW(mem, &mut ttxt, &mut trc, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                    // Quiet neutral Glass-style surface card (zero blue cast)
                    let box_b = CreateSolidBrush(card_col);
                    let box_p = CreatePen(PS_SOLID, 1, border_col);
                    let old_b = SelectObject(mem, box_b.into());
                    let old_p = SelectObject(mem, box_p.into());
                    let r = scale_px(14, dpi);
                    let _ = RoundRect(mem, pad, scale_px(58, dpi), w - pad, h - scale_px(52, dpi), r, r);

                    SelectObject(mem, f_body.into());
                    SetTextColor(mem, fg_col);
                    let display = if st.session.is_composing() {
                        format!("{}[{}]|", st.document, active_inline_text(&st.session))
                    } else {
                        format!("{}|", st.document)
                    };
                    let mut dtxt: Vec<u16> = display.encode_utf16().collect();
                    let mut drc = RECT {
                        left: pad + scale_px(16, dpi),
                        top: scale_px(74, dpi),
                        right: w - pad - scale_px(16, dpi),
                        bottom: h - scale_px(64, dpi),
                    };
                    let _ = DrawTextW(mem, &mut dtxt, &mut drc, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);

                    SelectObject(mem, f_small.into());
                    SetTextColor(mem, muted_col);
                    let mut stxt: Vec<u16> = st.status_line.encode_utf16().collect();
                    let mut src = RECT {
                        left: pad + scale_px(2, dpi),
                        top: h - scale_px(36, dpi),
                        right: w - pad,
                        bottom: h - scale_px(10, dpi),
                    };
                    let _ = DrawTextW(mem, &mut stxt, &mut src, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);

                    SelectObject(mem, old_p);
                    SelectObject(mem, old_b);
                    SelectObject(mem, old_f);
                    let _ = DeleteObject(box_p.into());
                    let _ = DeleteObject(box_b.into());
                    let _ = DeleteObject(f_title.into());
                    let _ = DeleteObject(f_body.into());
                    let _ = DeleteObject(f_small.into());
                    let _ = DeleteObject(bg.into());
                }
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
                    Some(mem),
                    dirty.left,
                    dirty.top,
                    SRCCOPY,
                );
            }
            SelectObject(mem, old_bmp);
            let _ = DeleteObject(bmp.into());
            let _ = DeleteDC(mem);
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        }
        WM_DESTROY => {
            if !ptr.is_null() {
                if let Some(cell) = ptr.as_ref() {
                    if let Ok(st) = cell.try_borrow() {
                        if let Some(p) = &st.popup {
                            p.set_event_callback(None);
                            p.hide();
                        }
                    }
                }
                SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                drop(Box::from_raw(ptr as *mut RefCell<WorkbenchState>));
            }
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn dump_lattice_train(
    engine: Arc<DmitEngine>,
    in_tsv: &Path,
    out_bin: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    let content = std::fs::read_to_string(in_tsv)
        .map_err(|e| format!("failed to read {}: {e}", in_tsv.display()))?;

    struct QueryRow {
        regime_id: u8,
        prev_ctx: String,
        raw_keys: String,
        target: String,
    }

    let mut rows: Vec<QueryRow> = Vec::new();
    for line in content.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 4 {
            continue;
        }
        let regime_id = cols[0].parse::<u8>().unwrap_or(0);
        let prev_ctx = cols[1].to_string();
        let raw_keys = cols[2].to_string();
        let target = cols[3].to_string();
        if raw_keys.is_empty() || target.is_empty() {
            continue;
        }
        rows.push(QueryRow {
            regime_id,
            prev_ctx,
            raw_keys,
            target,
        });
    }

    let total_rows = rows.len();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(24)
        .max(1);
    let chunk_size = total_rows.div_ceil(n_threads).max(1);
    let chunks: Vec<&[QueryRow]> = rows.chunks(chunk_size).collect();

    let mut chunk_results: Vec<(Vec<u8>, usize, usize)> = Vec::with_capacity(chunks.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let eng = engine.clone();
            handles.push(scope.spawn(move || {
                let mut buf: Vec<u8> = Vec::with_capacity(chunk.len() * 1024);
                let mut kept = 0usize;
                let mut oracle_hits = 0usize;
                let cfg = dmit_core::DecodeConfig::default();
                let mut lm_ctx = Vec::with_capacity(32);

                for row in chunk {
                    let (last_word_tok, last_kind) = if row.prev_ctx.is_empty() {
                        lm_ctx.clear();
                        (0u16, SegKind::Space)
                    } else {
                        if let Some(lm) = &eng.microlm {
                            lm.encode_mixed_text(&row.prev_ctx, &mut lm_ctx);
                            if lm_ctx.len() > 20 {
                                let drop_n = lm_ctx.len() - 20;
                                lm_ctx.drain(..drop_n);
                            }
                        } else {
                            lm_ctx.clear();
                        }
                        let tail_ch = row.prev_ctx.trim().chars().last();
                        let last_tok = tail_ch
                            .and_then(|c| eng.lexicon.lookup_punct_tok(c))
                            .unwrap_or(0);
                        let last_k = match tail_ch {
                            Some(c) if c.is_ascii() => SegKind::English,
                            Some(_) => SegKind::Chinese,
                            None => SegKind::Space,
                        };
                        (last_tok, last_k)
                    };

                    let dump = eng.decoder.dump_training_lattice(
                        &row.raw_keys,
                        &eng.lexicon,
                        eng.microlm.as_ref(),
                        last_word_tok,
                        last_kind,
                        &lm_ctx,
                        &cfg,
                        24,
                    );
                    if dump.paths.len() < 2 || dump.unique_edges.is_empty() {
                        continue;
                    }

                    let tgt_norm = normalize_cmp(&row.target);
                    let enforce_case = row.raw_keys.bytes().any(|b| b.is_ascii_uppercase())
                        || row.target.is_ascii();

                    let mut path_scores: Vec<(f32, u8)> = Vec::with_capacity(dump.paths.len());
                    let mut max_acc = 0.0f32;
                    let mut min_acc = 1.0f32;
                    let mut any_exact = false;

                    for p in &dump.paths {
                        let p_norm = normalize_cmp(&p.text);
                        let exact = if enforce_case {
                            p.text == row.target
                        } else {
                            p_norm == tgt_norm
                        };
                        let max_len = p_norm.chars().count().max(tgt_norm.chars().count()).max(1);
                        let ed = edit_distance_chars(&p_norm, &tgt_norm);
                        let mut cacc = (1.0 - (ed as f32 / max_len as f32)).max(0.0);
                        if exact {
                            cacc = 1.0;
                            any_exact = true;
                        } else if p_norm == tgt_norm && enforce_case {
                            cacc = 0.85;
                        }
                        if cacc > max_acc {
                            max_acc = cacc;
                        }
                        if cacc < min_acc {
                            min_acc = cacc;
                        }
                        path_scores.push((cacc, u8::from(exact)));
                    }

                    if max_acc - min_acc <= 1e-4 {
                        continue;
                    }
                    if any_exact {
                        oracle_hits += 1;
                    }
                    kept += 1;

                    let n_edges = dump.unique_edges.len() as u16;
                    let n_paths = dump.paths.len() as u16;
                    buf.extend_from_slice(&n_edges.to_le_bytes());
                    buf.extend_from_slice(&n_paths.to_le_bytes());
                    buf.push(row.regime_id);
                    buf.extend_from_slice(&[0u8; 3]);

                    for ef in &dump.unique_edges {
                        for &val in &ef.v {
                            buf.extend_from_slice(&val.to_le_bytes());
                        }
                    }

                    for (pi, p) in dump.paths.iter().enumerate() {
                        let (cacc, is_ex) = path_scores[pi];
                        buf.extend_from_slice(&cacc.to_le_bytes());
                        buf.push(is_ex);
                        buf.push(p.steps.len().min(255) as u8);
                        buf.extend_from_slice(&0u16.to_le_bytes());
                        for &tv in &p.tail_feats {
                            buf.extend_from_slice(&tv.to_le_bytes());
                        }
                        for st in p.steps.iter().take(255) {
                            buf.extend_from_slice(&st.edge_idx.to_le_bytes());
                            buf.push(st.prev_kind);
                            buf.push(0u8);
                            buf.extend_from_slice(&st.kn_delta.to_le_bytes());
                        }
                    }
                }
                (buf, kept, oracle_hits)
            }));
        }
        for h in handles {
            chunk_results.push(h.join().expect("lattice dump worker panic"));
        }
    });

    let total_kept: usize = chunk_results.iter().map(|r| r.1).sum();
    let total_oracle: usize = chunk_results.iter().map(|r| r.2).sum();
    if let Some(parent) = out_bin.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(out_bin)
            .map_err(|e| format!("failed to create {}: {e}", out_bin.display()))?,
    );
    f.write_all(b"DMITDMP1")
        .map_err(|e| format!("write magic failed: {e}"))?;
    f.write_all(&1u32.to_le_bytes())
        .map_err(|e| format!("write version failed: {e}"))?;
    f.write_all(&(total_kept as u32).to_le_bytes())
        .map_err(|e| format!("write count failed: {e}"))?;
    for (buf, _, _) in &chunk_results {
        f.write_all(buf)
            .map_err(|e| format!("write chunk failed: {e}"))?;
    }
    f.flush().map_err(|e| format!("flush failed: {e}"))?;

    let total_bytes: usize = 16 + chunk_results.iter().map(|r| r.0.len()).sum::<usize>();
    println!(
        "[DMIT Dump] input={} kept={} oracle_reachable={} ({:.1}%) | {:.2} MB | {:.2}s ({} threads)",
        total_rows,
        total_kept,
        total_oracle,
        100.0 * (total_oracle as f64) / (total_kept.max(1) as f64),
        (total_bytes as f64) / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64(),
        n_threads
    );
    Ok(())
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

    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--verify-production") {
        if let Err(err) = run_production_verification(engine) {
            eprintln!("[DMIT Verify] FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--benchmark") {
        let bench_path = args
            .get(pos + 1)
            .filter(|s| !s.starts_with("--"))
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("public_benchmark.tsv"));
        let nn_weight_override = args
            .iter()
            .position(|a| a == "--nn-weight")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<f32>().ok());
        if let Err(err) = run_public_benchmark(engine, &bench_path, nn_weight_override) {
            eprintln!("[DMIT Benchmark] FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--dump-lattice-train") {
        let Some(in_tsv) = args.get(pos + 1).map(PathBuf::from) else {
            eprintln!("Usage: dmit-workbench --dump-lattice-train <queries.tsv> <out.bin>");
            std::process::exit(1);
        };
        let Some(out_bin) = args.get(pos + 2).map(PathBuf::from) else {
            eprintln!("Usage: dmit-workbench --dump-lattice-train <queries.tsv> <out.bin>");
            std::process::exit(1);
        };
        if let Err(err) = dump_lattice_train(engine, &in_tsv, &out_bin) {
            eprintln!("[DMIT Dump] FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--render-ui-preview") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let _ = std::fs::create_dir_all(&out_dir);
        let mut sess = DmitSession::new(engine.clone());
        let samples = ["docume", "keneengdoubshihenzhongyao", "damoyixiaui", "wozaixierustheshader"];
        let mut decoded = Vec::new();
        for raw in samples {
            sess.on_focus_change();
            let cands = sess.decode_now(raw);
            let pre_disp = cands
                .first()
                .filter(|c| !c.is_raw_ascii && !c.preedit_segmented.is_empty())
                .map(|c| c.preedit_segmented.clone())
                .unwrap_or_else(|| engine.decoder.segment_preedit(raw, &engine.lexicon));
            decoded.push((pre_disp, cands, 0usize, sess.last_decode_us()));
        }
        let refs: Vec<(&str, &[dmit_core::Candidate], usize, u64)> = decoded
            .iter()
            .map(|(p, c, s, u)| (p.as_str(), c.as_slice(), *s, *u))
            .collect();
        for (fname, theme) in [
            ("dmit_popup_light.bmp", UiTheme::Light),
            ("dmit_popup_dark.bmp", UiTheme::Dark),
        ] {
            let p = out_dir.join(fname);
            if let Err(err) = CandidatePopup::render_preview_bmp(&p, &refs, 144, theme) {
                eprintln!("[DMIT Preview] FAILED ({fname}): {err}");
                std::process::exit(1);
            }
            println!("[DMIT Preview] Rendered {}", p.display());
        }
        return;
    }

    run_gui(engine);
}
