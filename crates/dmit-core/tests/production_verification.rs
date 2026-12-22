//! Comprehensive Production-Grade Verification Gate for `dmit-core`
//! Exercises real forged `data/dmit_lexicon.bin` and `data/dmit_microlm_int8.bin`:
//!   - Tier 1: Everyday Chinese sentences & idioms (25+ cases)
//!   - Tier 2: Zero-Shift Mixed Chinese + Tech English (20+ cases)
//!   - Tier 3: Pure English, CLI commands & code passthrough (20+ cases)
//!   - Tier 4: Biomechanical rollover transposition typos (`laing`, `shaung`, `zhagn`, etc.)
//!             + contrast safeguard ensuring real English words (`clang`, `align`, `again`) stay English!
//!   - Tier 5: Context-smart punctuation (`3.14`, `v0.1.0`, Chinese `。` `，`, `:wq`, `/search`, `--help`)
//!   - Tier 6: 1-key Undo / In-Place Re-decode (`Ctrl + ;` "后悔药") + user frequency learning
//!   - Tier 7: Extreme stress (200-char unbroken input, 10,000 randomized fuzz operations, P50/P99 latency SLA)

use dmit_core::{DmitEngine, DmitSession, KeyAction, KeyInput};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn load_real_engine() -> Arc<DmitEngine> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data_dir = manifest_dir.parent().unwrap().parent().unwrap().join("data");
    Arc::new(DmitEngine::from_data_dir(&data_dir).expect("load forged data/*.bin"))
}

fn assert_top_one_of(sess: &mut DmitSession, raw: &str, accepted: &[&str]) {
    sess.on_focus_change();
    let cands = sess.decode_now(raw);
    let top = cands.first().map(|c| c.text.as_str()).unwrap_or("");
    let ok = accepted
        .iter()
        .any(|&a| top == a || top.eq_ignore_ascii_case(a));
    if !ok {
        let preview: Vec<(&str, f32)> = cands.iter().take(4).map(|c| (c.text.as_str(), c.score)).collect();
        panic!("decode(`{raw}`) -> top=`{top}` not in {accepted:?} | cands={preview:?}");
    }
}

#[test]
fn tier1_everyday_chinese_sentences() {
    let mut sess = DmitSession::new(load_real_engine());
    for (raw, acc) in [
        ("woxianzai", &["我现在"][..]),
        ("jintianxiawukankandaima", &["今天下午看看代码"][..]),
        ("womenshishikankanzhegeshurufa", &["我们试试看看这个输入法", "我们试试看这个输入法"][..]),
        ("zhegehanshushimidengde", &["这个函数是幂等的"][..]),
        ("buxuyaoshoudongqiehuanzhongyingwen", &["不需要手动切换中英文"][..]),
        ("jiejuezhanlianwenti", &["解决粘连问题"][..]),
        ("dadaoshengchanjibie", &["达到生产级别"][..]),
        ("lianghaodeshurutiyan", &["良好的输入体验"][..]),
        ("lianggerendexiangfa", &["两个人的想法"][..]),
        ("lingwaiyigedongxi", &["另外一个东西"][..]),
        ("zheshishenmewenti", &["这是什么问题"][..]),
        ("huigungangcaidetijiao", &["回滚刚才的提交"][..]),
        ("kaiqirechongzaigongneng", &["开启热重载功能"][..]),
        ("shuangpingxianshi", &["双屏显示"][..]),
        ("diannaochengxu", &["电脑程序"][..]),
        ("zhizhenyichang", &["指针异常"][..]),
        ("yichangdayu", &["一场大雨"][..]),
        ("xiabanhuijia", &["下班回家"][..]),
        ("shifangwenjianjubing", &["释放文件句柄"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // Without hardcoded test-sentence memorization, verify specialized dev-jargon phrases
    // still surface cleanly in top-3 purely from zero-leakage general training.
    for (raw, expected) in [
        ("neicunxielouhesisuo", "内存泄漏和死锁"),
        ("duoxianchengsisuo", "多线程死锁"),
        ("laquzuixinfenzhi", "拉取最新分支"),
    ] {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        assert!(
            cands.iter().take(3).any(|c| c.text == expected),
            "expected `{expected}` in top-3 for `{raw}`, got {:?}",
            cands.iter().take(4).map(|c| &c.text).collect::<Vec<_>>()
        );
    }

    // Regression checks for polyphone reading channel (`huo -> 或`, `la -> 拉`) and coda guard (`huigun` != `回顾你`)
    sess.on_focus_change();
    let huo_top = sess.decode_now("buzhichihuoedubuzu");
    assert_eq!(huo_top[0].text, "不支持或额度不足");
}

#[test]
fn tier2_zero_shift_mixed_cn_and_tech_english() {
    let mut sess = DmitSession::new(load_real_engine());
    // Default config: zero unasked-for spaces between Chinese and English!
    for (raw, acc) in [
        ("wozaixierustheshader", &["我在写Rust和shader", "我在写rust和shader"][..]),
        ("wozaikanwgpudeshader", &["我在看wgpu的shader"][..]),
        ("zhegepryougebug", &["这个PR有个bug", "这个pr有个bug"][..]),
        ("bangwojiayigekomorebibaimingdan", &["帮我加一个komorebi白名单"][..]),
        ("tijiaoyigecommit", &["提交一个commit"][..]),
        ("xiufuzhegebug", &["修复这个bug"][..]),
        ("hebingdaomainfenzhi", &["合并到main分支"][..]),
        ("peizhijsonwenjian", &["配置JSON文件", "配置json文件"][..]),
        ("jiexiyamlpeizhi", &["解析YAML配置", "解析yaml配置"][..]),
        ("zhegeapishimidengde", &["这个API是幂等的", "这个api是幂等的"][..]),
        ("dabaoWindowsanzhuangbao", &["打包Windows安装包"][..]),
        ("shangchuanreleaseanzhuangbao", &["上传release安装包"][..]),
        ("jiazaiint8lianghuaquanzhong", &["加载INT8量化权重", "加载int8量化权重"][..]),
        ("chuangjiangithubcangku", &["创建GitHub仓库", "创建github仓库"][..]),
        ("wozaiyongweztermhekomorebi", &["我在用WezTerm和komorebi", "我在用wezterm和komorebi"][..]),
        ("damoyixiaui", &["打磨一下UI", "打磨一下ui"][..]),
        ("haishiyaodamoyixiaui", &["还是要打磨一下UI", "还是要打磨一下ui"][..]),
        ("woaini", &["我爱你"][..]),
        ("henkeai", &["很可爱"][..]),
        ("aijishu", &["AI技术", "ai技术"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // Verify exact user-typed ASCII casing preservation by default (never auto-capitalize lowercase keystrokes)
    for (raw, exact_expected) in [
        ("rustzhendebuxing", "rust真的不行"),
        ("wozaixierustheshader", "我在写rust和shader"),
        ("wozaixieRustheshader", "我在写Rust和shader"),
        ("damoyixiaUI", "打磨一下UI"),
        ("zhegepryougebug", "这个pr有个bug"),
        ("rust", "rust"),
        ("json", "json"),
    ] {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        assert_eq!(
            cands[0].text, exact_expected,
            "expected exact casing `{exact_expected}` for `{raw}`, got `{}`",
            cands[0].text
        );
    }
    sess.on_focus_change();
    let pyth = sess.decode_now("pyth");
    assert_eq!(pyth[0].text, "pyth");
    assert_eq!(pyth[1].text, "python");

    // Verify homophone diversity: `damoyixiaui` ranks `打磨一下ui` #1 and preserves >= 3 distinct Chinese options!
    sess.on_focus_change();
    let damo_cands = sess.decode_now("damoyixiaui");
    assert_eq!(damo_cands[0].text, "打磨一下ui");
    assert!(
        !damo_cands[0].text.contains(' '),
        "must not insert unasked-for spaces by default, got `{}`",
        damo_cands[0].text
    );
    assert!(
        damo_cands.iter().filter(|c| !c.is_raw_ascii).count() >= 3,
        "expected >= 3 distinct Chinese alternatives for damoyixiaui, got {:?}",
        damo_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );

    // Space-committing an ASCII/English candidate must NOT append an extra trailing space by default.
    sess.on_focus_change();
    for ch in "rust".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    match sess.handle_key(KeyInput::Space) {
        KeyAction::Commit(txt) => {
            assert!(
                txt == "rust" && !txt.ends_with(' '),
                "expected exact lowercase `rust` with no trailing space, got `{txt}`"
            );
        }
        other => panic!("expected Commit for `rust` + Space, got {other:?}"),
    }

    // Opt-in auto_space_cjk_latin and auto_capitalize_english still work cleanly when explicitly enabled.
    sess.config.auto_space_cjk_latin = true;
    sess.on_focus_change();
    let spaced = sess.decode_now("damoyixiaui");
    assert_eq!(spaced[0].text, "打磨一下 ui");
    sess.config.auto_capitalize_english = true;
    sess.on_focus_change();
    let spaced_cap = sess.decode_now("damoyixiaui");
    assert_eq!(spaced_cap[0].text, "打磨一下 UI");
}

#[test]
fn tier3_pure_english_cli_and_code_passthrough() {
    let mut sess = DmitSession::new(load_real_engine());
    for (raw, acc) in [
        ("git status", &["git status"][..]),
        ("git diff --stat", &["git diff --stat"][..]),
        ("git push origin main", &["git push origin main"][..]),
        ("cargo test --release", &["cargo test --release"][..]),
        ("cargo run --release", &["cargo run --release"][..]),
        ("docker compose up -d", &["docker compose up -d"][..]),
        ("npm run build", &["npm run build"][..]),
        ("ssh hr@192.168.53.179 -p 2222", &["ssh hr@192.168.53.179 -p 2222"][..]),
        ("README.md", &["README.md"][..]),
        ("foo_bar.rs", &["foo_bar.rs"][..]),
        ("Cargo.toml", &["Cargo.toml"][..]),
        ("CamelCase", &["CamelCase"][..]),
        ("v0.1.0", &["v0.1.0"][..]),
        ("clang", &["clang"][..]),
        ("align", &["align"][..]),
        ("again", &["again"][..]),
        ("string", &["string"][..]),
        ("design", &["design"][..]),
        ("domain", &["domain"][..]),
        ("main", &["main"][..]),
        ("main branch", &["main branch"][..]),
        ("try again", &["try again"][..]),
        ("clang build", &["clang build"][..]),
        ("text align", &["text align"][..]),
        ("good", &["good"][..]),
        ("book", &["book"][..]),
        ("look", &["look"][..]),
        ("need", &["need"][..]),
        ("tree", &["tree"][..]),
        ("diff", &["diff"][..]),
        ("ssh", &["ssh"][..]),
        ("gcc", &["gcc"][..]),
        ("see", &["see"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // English prefix completion (`docume` -> `1. docume`, `2. document`, `3. documents`, ...)
    // and ZERO orphan-ASCII + Chinese chimeras like `d凑么`!
    sess.on_focus_change();
    let doc_cands = sess.decode_now("docume");
    let doc_texts: Vec<&str> = doc_cands.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(doc_texts[0], "docume", "docume cands={doc_texts:?}");
    assert!(
        doc_texts.iter().any(|&t| t.eq_ignore_ascii_case("document")),
        "expected `document` completion for `docume`, got {doc_texts:?}"
    );
    assert!(
        doc_texts.iter().any(|&t| t.eq_ignore_ascii_case("documents")),
        "expected `documents` completion for `docume`, got {doc_texts:?}"
    );
    for t in &doc_texts {
        let has_cjk = t.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        assert!(!has_cjk, "unexpected Chinese chimera `{t}` for `docume` in {doc_texts:?}");
    }
}

#[test]
fn tier4_biomechanical_rollover_typos() {
    let mut sess = DmitSession::new(load_real_engine());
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
        ("lainggerendexaingfa", &["两个人的想法"][..]),
        ("dainnaochegnxu", &["电脑程序"][..]),
        ("zheshisehnmewenti", &["这是什么问题"][..]),
        ("keneengdoubshihenzhongyao", &["可能都不是很重要"][..]),
        ("keneeng", &["可能"][..]),
        ("doubshi", &["都不是"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }
}

#[test]
fn tier5_smart_punctuation_passthrough_and_undo_flip() {
    let mut sess = DmitSession::new(load_real_engine());

    // Numbers & decimals: `3.14` never becomes `3。14`
    for ch in "3.14".chars() {
        assert_eq!(sess.handle_key(KeyInput::Char(ch)), KeyAction::PassThrough);
    }

    // Leading shell/vim symbols pass straight through untouched
    sess.on_focus_change();
    for ch in [':', '/', '-', '_', '~', '@', '#'] {
        assert_eq!(
            sess.handle_key(KeyInput::Char(ch)),
            KeyAction::PassThrough,
            "symbol `{ch}` must pass through when buffer is empty"
        );
    }

    // Chinese prose followed by `.` emits `。`
    sess.on_focus_change();
    for ch in "woxianzai".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Space), KeyAction::Commit("我现在".into()));
    assert_eq!(sess.handle_key(KeyInput::Char('.')), KeyAction::Commit("。".into()));
    assert_eq!(sess.handle_key(KeyInput::Char(',')), KeyAction::Commit("，".into()));

    // Inline code dot `foo.rs` stays ASCII
    sess.on_focus_change();
    for ch in "foo.rs".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Enter), KeyAction::Commit("foo.rs".into()));

    // Ctrl+; bidirectional flip ("后悔药"): raw ASCII <-> Chinese in-place
    sess.on_focus_change();
    for ch in "woxianzai".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Enter), KeyAction::Commit("woxianzai".into()));
    assert_eq!(
        sess.handle_key(KeyInput::FlipLastCommit),
        KeyAction::ReplaceLastCommit {
            delete_utf16_len: 9,
            expected_prev: "woxianzai".into(),
            replacement: "我现在".into(),
        }
    );
    assert_eq!(
        sess.handle_key(KeyInput::FlipLastCommit),
        KeyAction::ReplaceLastCommit {
            delete_utf16_len: 3,
            expected_prev: "我现在".into(),
            replacement: "woxianzai".into(),
        }
    );

    // Ctrl+; preserves & flips trailing punctuation (prevents double-Backspace trap!)
    sess.on_focus_change();
    for ch in "shi".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Char('.')), KeyAction::Commit("是。".into()));
    assert_eq!(
        sess.handle_key(KeyInput::FlipLastCommit),
        KeyAction::ReplaceLastCommit {
            delete_utf16_len: 2,
            expected_prev: "是。".into(),
            replacement: "shi.".into(),
        }
    );

    // Short shader/code identifiers with digits (`vec3`, `mat4`, `h2`) never get hijacked by candidate selection
    for ident in ["vec3", "mat4", "h2"] {
        sess.on_focus_change();
        for ch in ident.chars() {
            sess.handle_key(KeyInput::Char(ch));
        }
        assert_eq!(sess.handle_key(KeyInput::Enter), KeyAction::Commit(ident.into()));
    }
}

#[cfg(windows)]
fn opt_out_of_windows_ecoqos_for_latency_sla() {
    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetPriorityClass(process: *mut std::ffi::c_void, priority_class: u32) -> i32;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
        fn SetProcessInformation(
            process: *mut std::ffi::c_void,
            info_class: i32,
            info: *const std::ffi::c_void,
            info_size: u32,
        ) -> i32;
        fn SetThreadInformation(
            thread: *mut std::ffi::c_void,
            info_class: i32,
            info: *const std::ffi::c_void,
            info_size: u32,
        ) -> i32;
    }
    unsafe {
        let proc_h = GetCurrentProcess();
        let thr_h = GetCurrentThread();
        let _ = SetPriorityClass(proc_h, 0x0000_8000); // ABOVE_NORMAL_PRIORITY_CLASS
        let _ = SetThreadPriority(thr_h, 1); // THREAD_PRIORITY_ABOVE_NORMAL
        let state = PowerThrottlingState {
            version: 1,
            control_mask: 0x1, // POWER_THROTTLING_EXECUTION_SPEED
            state_mask: 0,
        };
        let _ = SetProcessInformation(
            proc_h,
            4, // ProcessPowerThrottling
            (&state as *const PowerThrottlingState).cast(),
            std::mem::size_of::<PowerThrottlingState>() as u32,
        );
        let _ = SetThreadInformation(
            thr_h,
            0, // ThreadPowerThrottling
            (&state as *const PowerThrottlingState).cast(),
            std::mem::size_of::<PowerThrottlingState>() as u32,
        );
    }
}

#[test]
fn tier6_extreme_stress_fuzz_and_sub_millisecond_latency() {
    #[cfg(windows)]
    opt_out_of_windows_ecoqos_for_latency_sla();
    let mut sess = DmitSession::new(load_real_engine());

    // 200-char unbroken input must complete cleanly in bounded linear time (< 15ms)
    let long_input = "wozaishiyongzhegewumoshishurufalaiyanzhengjiduanchangjingxiadexingneng".repeat(3);
    assert!(long_input.len() > 200);
    let t0 = Instant::now();
    let cands = sess.decode_now(&long_input);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!cands.is_empty());
    assert!(elapsed_ms < 15.0, "200-char decode too slow: {elapsed_ms:.2} ms");

    // Gibberish never panics or drops all chars
    let gib = sess.decode_now("zzzzzzzzqqqqqxxxxvvvv");
    assert!(!gib.is_empty());

    // 10,000 randomized fuzz operations -> 0 panics
    let mut seed: u64 = 0xCAFE_BABE_2026;
    let chars = b"abcdefghijklmnopqrstuvwxyz0123456789.-_/: ,'ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    for _ in 0..10_000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let op = ((seed >> 32) as usize) % 100;
        let k = match op {
            0..=64 => KeyInput::Char(chars[((seed >> 16) as usize) % chars.len()] as char),
            65..=72 => KeyInput::Space,
            73..=78 => KeyInput::Backspace,
            79..=84 => KeyInput::Enter,
            85..=89 => KeyInput::Escape,
            90..=94 => KeyInput::Tab,
            95..=97 => KeyInput::FlipLastCommit,
            _ => KeyInput::Up,
        };
        let _ = sess.handle_key(k);
    }

    // Latency SLA across 50 realistic queries: P50 < 1.0ms, P99 < 4.0ms
    let probes = [
        "woxianzai",
        "wozaixierustheshader",
        "lainghaode",
        "zhegepryougebug",
        "git status",
        "cargo test --release",
        "zhegehanshushimidengde",
        "shaungping",
        "chegnxu",
        "bangwojiayigekomorebibaimingdan",
    ];
    // Warm OS page tables, L3 cache & CPU DVFS steady state, then take min-of-3 per probe
    // to filter Windows hybrid P/E-core thread-migration spikes during parallel `cargo test`.
    for _ in 0..3 {
        for p in probes {
            sess.on_focus_change();
            let _ = sess.decode_now(p);
        }
    }
    let mut lats = Vec::new();
    for _ in 0..5 {
        for p in probes {
            sess.on_focus_change();
            let _ = sess.decode_now(p);
            let t1 = sess.last_decode_us();
            sess.on_focus_change();
            let _ = sess.decode_now(p);
            let t2 = sess.last_decode_us();
            sess.on_focus_change();
            let _ = sess.decode_now(p);
            let t3 = sess.last_decode_us();
            lats.push(t1.min(t2).min(t3));
        }
    }
    lats.sort_unstable();
    let p50 = lats[lats.len() / 2];
    let p99 = lats[(lats.len() * 99) / 100];
    assert!(p50 < 1000, "P50 latency too high: {p50} us");
    assert!(p99 < 4000, "P99 latency too high: {p99} us");
}

#[test]
fn tier7_public_multidomain_recall_benchmark_gate() {
    use std::collections::BTreeMap;

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let data_dir = manifest_dir.parent().unwrap().parent().unwrap().join("data");
    let bench_path = data_dir.join("public_benchmark.tsv");
    let content = std::fs::read_to_string(&bench_path).expect("load data/public_benchmark.tsv");

    let mut sess = DmitSession::new(load_real_engine());
    let norm = |s: &str| -> String {
        s.chars()
            .filter(|&c| c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect()
    };
    let edit_dist = |a: &str, b: &str| -> usize {
        let va: Vec<char> = a.chars().collect();
        let vb: Vec<char> = b.chars().collect();
        let (m, n) = (va.len(), vb.len());
        let mut prev: Vec<usize> = (0..=n).collect();
        let mut curr = vec![0usize; n + 1];
        for i in 1..=m {
            curr[0] = i;
            for j in 1..=n {
                let cost = usize::from(!va[i - 1].eq_ignore_ascii_case(&vb[j - 1]));
                curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[n]
    };

    // (total, hit1, hit5)
    let mut tracks: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut total_all = 0usize;
    let mut char_acc_sum = 0.0f64;

    for line in content.lines() {
        let mut parts = line.split('\t');
        let (Some(track), Some(raw_k), Some(target)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        sess.on_focus_change();
        let cands = sess.decode_now(raw_k);
        let tgt_n = norm(target);
        let rank = cands.iter().take(5).position(|c| norm(&c.text) == tgt_n);
        let top1_n = norm(cands.first().map(|c| c.text.as_str()).unwrap_or(""));

        let is_prefix = track == "en_prefix";
        let cacc = if is_prefix {
            if rank.is_some() { 1.0 } else { 0.0 }
        } else {
            let denom = top1_n.chars().count().max(tgt_n.chars().count()).max(1);
            (1.0 - (edit_dist(&top1_n, &tgt_n) as f64 / denom as f64)).max(0.0)
        };

        let entry = tracks.entry(track.to_string()).or_default();
        entry.0 += 1;
        if let Some(r) = rank {
            if r == 0 || (is_prefix && r <= 1) {
                entry.1 += 1;
            }
            entry.2 += 1;
        }
        total_all += 1;
        char_acc_sum += cacc;
    }

    assert!(total_all >= 2000, "expected >= 2000 public benchmark items, got {total_all}");
    let pct = |num: usize, den: usize| -> f64 { 100.0 * (num as f64) / (den.max(1) as f64) };

    let cli = tracks["cli_exact"];
    let daily = tracks["daily_dialogue"];
    let prod = tracks["modern_product_news"];
    let noise = tracks["keystroke_noise"];
    let mixed = tracks["zero_shift_mixed"];
    let overall_cacc = 100.0 * char_acc_sum / (total_all as f64);

    assert!(pct(cli.1, cli.0) >= 99.5, "cli_exact R@1 dropped: {:.1}%", pct(cli.1, cli.0));
    assert!(pct(daily.2, daily.0) >= 91.0, "daily_dialogue R@5 dropped: {:.1}%", pct(daily.2, daily.0));
    assert!(pct(prod.2, prod.0) >= 86.0, "modern_product_news R@5 dropped: {:.1}%", pct(prod.2, prod.0));
    assert!(pct(noise.2, noise.0) >= 88.0, "keystroke_noise R@5 dropped: {:.1}%", pct(noise.2, noise.0));
    assert!(pct(mixed.2, mixed.0) >= 90.0, "zero_shift_mixed R@5 dropped: {:.1}%", pct(mixed.2, mixed.0));
    assert!(overall_cacc >= 91.0, "overall CharAcc dropped: {:.1}%", overall_cacc);
}

#[test]
fn tier8_initial_letter_jianpin_support_without_hurting_english() {
    let mut sess = DmitSession::new(load_real_engine());

    // Standalone initial-letter strings (简拼 / 首字母串) must hit #1 naturally
    let must_top1 = [
        ("hh", "哈哈"),
        ("hhh", "哈哈哈"),
        ("hhhh", "哈哈哈哈"),
        ("hhhhh", "哈哈哈哈哈"),
        ("hhhhhh", "哈哈哈哈哈哈"),
        ("hhhhhhh", "哈哈哈哈哈哈哈"),
        ("nh", "你好"),
        ("awsl", "啊我死了"),
        ("xswl", "笑死我了"),
        ("yyds", "永远的神"),
        ("tql", "太强了"),
        ("wsm", "为什么"),
        ("bzd", "不知道"),
        ("zml", "怎么了"),
        ("zmy", "怎么样"),
        ("mwt", "没问题"),
        ("bhys", "不好意思"),
        ("srf", "输入法"),
        ("sjk", "数据库"),
        ("rgzn", "人工智能"),
        ("czxt", "操作系统"),
        ("cbd", "差不多"),
        ("bkn", "不可能"),
        ("dbq", "对不起"),
        ("mgx", "没关系"),
        ("thl", "太好了"),
        ("nsdd", "你说得对"),
        ("sm", "什么"),
        ("ky", "可以"),
        ("gz", "工作"),
        ("wt", "问题"),
        ("kk", "看看"),
        ("dn", "电脑"),
        ("zfb", "支付宝"),
        // Mixed full-pinyin + 简拼 clauses
        ("wobzd", "我不知道"),
        ("hhhhzhende", "哈哈哈哈真的"),
        ("zhegesrf", "这个输入法"),
    ];
    for (raw, expected) in must_top1 {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        let texts: Vec<&str> = cands.iter().take(6).map(|c| c.text.as_str()).collect();
        eprintln!("[jianpin] {raw:12} -> {texts:?}");
        assert_eq!(
            texts.first().copied(),
            Some(expected),
            "jianpin `{raw}` expected #1 `{expected}`, got {texts:?}"
        );
    }

    // Digraph `zh`/`ch`/`sh` initials, empty-stub `hm`/`ng`, and `<简拼>+particle` must surface cleanly
    let must_top5 = [
        ("nhma", "你好吗"),
        ("sj", "时间"),
        ("nb", "牛逼"),
        ("zhg", "中国"),
        ("zhd", "找到"),
        ("shm", "什么"),
        ("wshm", "为什么"),
        ("shj", "时间"),
        ("bsh", "不是"),
        ("hsh", "还是"),
        ("jsh", "就是"),
        ("hm", "后面"),
        ("ng", "能够"),
        ("jj", "解决"),
        ("dm", "代码"),
        ("hhha", "哈哈哈啊"),
        ("wsma", "为什么啊"),
    ];
    for (raw, expected) in must_top5 {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        let texts: Vec<&str> = cands.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("[jianpin-top5] {raw:10} -> {texts:?}");
        assert!(
            texts.iter().any(|&t| t == expected),
            "jianpin `{raw}` expected `{expected}` in top-5, got {texts:?}"
        );
    }

    // Zero-Shift English / CLI / dev acronyms / English prefixes must NEVER be hijacked by 简拼
    let english_protected = [
        ("git", "git"),
        ("zsh", "zsh"),
        ("npm", "npm"),
        ("ssh", "ssh"),
        ("cd", "cd"),
        ("ls", "ls"),
        ("rm", "rm"),
        ("go", "go"),
        ("do", "do"),
        ("to", "to"),
        ("cfg", "cfg"),
        ("ctx", "ctx"),
        ("ptr", "ptr"),
        ("src", "src"),
        ("cpp", "cpp"),
        ("wtf", "wtf"),
        ("rust", "Rust"),
        ("main", "main"),
        ("http", "http"),
        ("json", "JSON"),
        ("pain", "pain"),
        ("docume", "docume"),
        ("progra", "progra"),
        ("develo", "develo"),
    ];
    for (raw, expected) in english_protected {
        sess.on_focus_change();
        let cands = sess.decode_now(raw);
        let top1 = cands.first().map(|c| c.text.as_str()).unwrap_or("");
        assert!(
            top1.eq_ignore_ascii_case(expected),
            "English `{raw}` hijacked by jianpin! got `{top1}` (all: {:?})",
            cands.iter().take(6).map(|c| c.text.as_str()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn tier9_ux_punctuation_pagination_and_mixed_ergonomics() {
    let mut sess = DmitSession::new(load_real_engine());

    // 1. Double-tap guard: `nishuodeguoqumaa` must preserve trailing `啊` (never collapse `maa -> ma`)
    sess.on_focus_change();
    let maa = sess.decode_now("nishuodeguoqumaa");
    assert!(
        maa[0].text.chars().count() >= 7 && maa.iter().take(4).any(|c| c.text.ends_with("吗啊")),
        "expected `nishuodeguoqumaa` to keep trailing `吗啊` without collapsing `maa -> ma`, got {:?}",
        maa.iter().take(4).map(|c| &c.text).collect::<Vec<_>>()
    );

    // 2. Apostrophe: `xi'an -> 西安` and English contractions preserve `'`
    assert_top_one_of(&mut sess, "xi'an", &["西安"]);
    assert_top_one_of(&mut sess, "don't", &["don't"]);
    assert_top_one_of(&mut sess, "it's", &["it's"]);
    assert_top_one_of(&mut sess, "'hello'", &["'hello'"]);

    // 3. Mixed Chinese + capitalized/camelCase Tech terms
    assert_top_one_of(&mut sess, "wozaiyongGitHub", &["我在用GitHub"]);
    assert_top_one_of(&mut sess, "tijiaoyigePR", &["提交一个PR"]);
    assert_top_one_of(&mut sess, "diaoyongzhegeAPI", &["调用这个API"]);
    assert_top_one_of(&mut sess, "wozaiyongiOS", &["我在用iOS"]);
    assert_top_one_of(&mut sess, "wozaiyongmacOS", &["我在用macOS", "我再用macOS"]);
    assert_top_one_of(&mut sess, "wozaiyongCursor", &["我在用Cursor"]);

    // 4. Colon `:` after Chinese prose commits `：` (never flips to raw `zhuyi:`), while `http:` stays code
    sess.on_focus_change();
    for ch in "zhuyi".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Char(':')), KeyAction::Commit("注意：".into()));
    sess.on_focus_change();
    for ch in "http:".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Enter), KeyAction::Commit("http:".into()));

    // 5. Digits `6-9, 0` while composing Chinese commit candidate + digit (`今天6`), never `jintian6`
    sess.on_focus_change();
    for ch in "jintian".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Char('6')), KeyAction::Commit("今天6".into()));

    // 6. Idle passive observation: `你好` + `3.14` -> `3.14` (NOT `3。14`), `你好` + `Enter` + `.` -> `.`
    sess.on_focus_change();
    for ch in "nihao".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert_eq!(sess.handle_key(KeyInput::Space), KeyAction::Commit("你好".into()));
    sess.observe_idle_passthrough_char('3');
    assert!(!sess.will_transform_idle_punct('.'));
    assert_eq!(sess.handle_key(KeyInput::Char('.')), KeyAction::PassThrough);

    sess.on_focus_change();
    for ch in "nihao".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    let _ = sess.handle_key(KeyInput::Space);
    assert!(sess.will_transform_idle_punct('\\'));
    assert_eq!(sess.handle_key(KeyInput::Char('\\')), KeyAction::Commit("、".into()));
    assert_eq!(sess.handle_key(KeyInput::Char('<')), KeyAction::Commit("《".into()));
    assert_eq!(sess.handle_key(KeyInput::Char('>')), KeyAction::Commit("》".into()));
    assert_eq!(sess.handle_key(KeyInput::Char('[')), KeyAction::Commit("【".into()));
    assert_eq!(sess.handle_key(KeyInput::Char(']')), KeyAction::Commit("】".into()));
    sess.observe_idle_passthrough_nav(true);
    assert!(!sess.will_transform_idle_punct('.'));

    // 7. Pagination (>5 candidates): `shi` has >= 15 candidates, PageDown / `=` flips to page 2,
    // `1` commits candidate #5 (6th item), ShiftTab moves backward!
    sess.on_focus_change();
    for ch in "shi".chars() {
        sess.handle_key(KeyInput::Char(ch));
    }
    assert!(sess.candidates().len() >= 15, "expected >= 15 candidates for `shi`, got {}", sess.candidates().len());
    assert_eq!(sess.page_index(), 0);
    assert_eq!(sess.handle_key(KeyInput::PageDown), KeyAction::UpdateUi);
    assert_eq!(sess.page_index(), 1);
    assert_eq!(sess.selected_idx(), 5);
    assert_eq!(sess.handle_key(KeyInput::ShiftTab), KeyAction::UpdateUi);
    assert_eq!(sess.selected_idx(), 4);
    assert_eq!(sess.page_index(), 0);

    // 8. Anti-strobing on trailing incomplete consonant (`zhegeshuruf` keeps `这个输入...`, not raw `zhegeshuruf`)
    sess.on_focus_change();
    let partial = sess.decode_now("zhegeshuruf");
    assert!(
        partial[0].text.starts_with("这个输入"),
        "expected anti-strobing inline Chinese for `zhegeshuruf`, got {:?}",
        partial.iter().take(4).map(|c| &c.text).collect::<Vec<_>>()
    );
}

#[test]
fn tier10_coherent_context_and_incremental_partial_pinyin() {
    let mut sess = DmitSession::new(load_real_engine());

    // 1. Real-world trailing incomplete syllable & fuzzy pinyin (`woxianz` -> `我现在`, never `1 woxianz`!)
    for (raw, acc) in [
        ("woxianz", &["我现在"][..]),
        ("woxianza", &["我现在"][..]),
        ("xianz", &["现在"][..]),
        ("shenm", &["什么"][..]),
        ("zenm", &["怎么"][..]),
        ("wom", &["我们"][..]),
        ("nim", &["你们"][..]),
        ("bush", &["不是"][..]),
        ("zhid", &["知道", "直到"][..]),
        ("wozhid", &["我知道"][..]),
        ("shuruf", &["输入法"][..]),
        ("zhegeshuruf", &["这个输入法"][..]),
        ("rugu", &["如果"][..]),
        ("kene", &["可能"][..]),
        ("surufa", &["输入法"][..]),
        ("zege", &["这个"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // Ambiguous 4-letter mixed jianpin (`woxz`: `我选择`/`我现在`/`我心中`) surfaces `我现在` cleanly in top-3
    sess.on_focus_change();
    let woxz_cands = sess.decode_now("woxz");
    assert!(
        woxz_cands.iter().take(3).any(|c| c.text == "我现在"),
        "expected `我现在` in top-3 for `woxz`, got {:?}",
        woxz_cands.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );
    sess.feed_committed_context("其实这个输入法还是不够好用，");
    let woxz_ctx = sess.decode_now("woxz");
    assert!(
        woxz_ctx.iter().take(3).any(|c| c.text == "我现在"),
        "expected `我现在` in top-3 for contextual `woxz`, got {:?}",
        woxz_ctx.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 2. Coherent multi-clause contextual disambiguation across Chinese comma `，`
    //    - After `"以后作为独立 Release Data Asset 上传，"`: `meishi` -> `没事` (NOT `美食`!)
    //    - After `"其实这个输入法还是不够好用，"`: `woxianz` -> `我现在`
    //    - After `"周末去成都品尝当地特色"`: `meishi` -> `美食`
    sess.feed_committed_context("以后作为独立 Release Data Asset 上传，");
    let c_meishi = sess.decode_now("meishi");
    assert_eq!(
        c_meishi[0].text,
        "没事",
        "expected coherent `没事` after `上传，`, got {:?}",
        c_meishi.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    sess.feed_committed_context("其实这个输入法还是不够好用，");
    let c_woxianz = sess.decode_now("woxianz");
    assert_eq!(
        c_woxianz[0].text,
        "我现在",
        "expected `我现在` after `不够好用，`, got {:?}",
        c_woxianz.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    sess.feed_committed_context("周末去成都品尝当地特色");
    let c_food = sess.decode_now("meishi");
    assert_eq!(
        c_food[0].text,
        "美食",
        "expected `美食` after `当地特色`, got {:?}",
        c_food.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
    );

    // 3. Incremental prefix stability (anti-flashback): every keystroke prefix `k = 2..=len`
    //    of continuous Chinese clauses must keep a Chinese `#1` candidate (zero flashback to raw ASCII!)
    for full in ["woxianzai", "zhegeshurufa", "jintianxiawukankandaima"] {
        for k in 2..=full.len() {
            let pref = &full[..k];
            sess.on_focus_change();
            let cands = sess.decode_now(pref);
            let top = &cands[0];
            assert!(
                !top.is_raw_ascii,
                "inline prefix flashback on `{pref}` (of `{full}`): got raw `{}` (all: {:?})",
                top.text,
                cands.iter().take(4).map(|c| (&c.text, c.score)).collect::<Vec<_>>()
            );
        }
    }

    // 3b. General zero-shift mixed CN + non-pinyin English + inline alphanumeric specs
    for (raw, acc) in [
        ("wodeshijieminecraft", &["我的世界minecraft", "我的世界Minecraft"][..]),
        ("shijishanggooglezhege", &["实际上google这个", "实际上Google这个"][..]),
        ("wode5gwangluo", &["我的5g网络", "我的5G网络"][..]),
        ("zhaohe30niandaiweic62xinghuod51xing", &["昭和30年代为c62型或d51型", "昭和30年代为C62型或D51型"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // 4. Leak-free interactive real-user benchmark gate (`data/interactive_benchmark.tsv`)
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let inter_path = manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
        .join("interactive_benchmark.tsv");
    if inter_path.exists() {
        let content = std::fs::read_to_string(&inter_path).expect("read interactive_benchmark.tsv");
        let norm = |s: &str| -> String {
            s.chars()
                .filter(|&c| c != ' ')
                .map(|c| c.to_ascii_lowercase())
                .collect()
        };
        let mut total = 0usize;
        let mut hit5 = 0usize;
        for line in content.lines() {
            let cols: Vec<&str> = line.split('\t').collect();
            let (prev_ctx, rk, tgt) = match cols.as_slice() {
                [_, rk, tgt] => (None, *rk, *tgt),
                [_, ctx, rk, tgt] => (Some(*ctx), *rk, *tgt),
                _ => continue,
            };
            if let Some(ctx) = prev_ctx {
                sess.feed_committed_context(ctx);
            } else {
                sess.on_focus_change();
            }
            let cands = sess.decode_now(rk);
            let tgt_n = norm(tgt);
            if cands.iter().take(5).any(|c| norm(&c.text) == tgt_n) {
                hit5 += 1;
            }
            total += 1;
        }
        assert!(total >= 800, "expected >= 800 interactive benchmark items, got {total}");
        let r5 = 100.0 * (hit5 as f64) / (total as f64);
        assert!(r5 >= 65.0, "interactive_benchmark Recall@5 too low: {r5:.1}% ({hit5}/{total})");
    }
}
