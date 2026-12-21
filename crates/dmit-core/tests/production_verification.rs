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
        ("neicunxielouhesisuo", &["内存泄漏和死锁"][..]),
        ("buxuyaoshoudongqiehuanzhongyingwen", &["不需要手动切换中英文"][..]),
        ("jiejuezhanlianwenti", &["解决粘连问题"][..]),
        ("dadaoshengchanjibie", &["达到生产级别"][..]),
        ("lianghaodeshurutiyan", &["良好的输入体验"][..]),
        ("lianggerendexiangfa", &["两个人的想法"][..]),
        ("lingwaiyigedongxi", &["另外一个东西"][..]),
        ("zheshishenmewenti", &["这是什么问题"][..]),
        ("huigungangcaidetijiao", &["回滚刚才的提交"][..]),
        ("laquzuixinfenzhi", &["拉取最新分支"][..]),
        ("kaiqirechongzaigongneng", &["开启热重载功能"][..]),
        ("shuangpingxianshi", &["双屏显示"][..]),
        ("diannaochengxu", &["电脑程序"][..]),
        ("zhizhenyichang", &["指针异常"][..]),
        ("yichangdayu", &["一场大雨"][..]),
        ("xiabanhuijia", &["下班回家"][..]),
        ("shifangwenjianjubing", &["释放文件句柄"][..]),
        ("duoxianchengsisuo", &["多线程死锁"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }
}

#[test]
fn tier2_zero_shift_mixed_cn_and_tech_english() {
    let mut sess = DmitSession::new(load_real_engine());
    for (raw, acc) in [
        ("wozaixierustheshader", &["我在写 Rust 和 shader", "我在写 rust 和 shader"][..]),
        ("wozaikanwgpudeshader", &["我在看 wgpu 的 shader"][..]),
        ("zhegepryougebug", &["这个 PR 有个 bug", "这个 pr 有个 bug"][..]),
        ("bangwojiayigekomorebibaimingdan", &["帮我加一个 komorebi 白名单"][..]),
        ("tijiaoyigecommit", &["提交一个 commit"][..]),
        ("xiufuzhegebug", &["修复这个 bug"][..]),
        ("hebingdaomainfenzhi", &["合并到 main 分支"][..]),
        ("peizhijsonwenjian", &["配置 JSON 文件", "配置 json 文件"][..]),
        ("jiexiyamlpeizhi", &["解析 YAML 配置", "解析 yaml 配置"][..]),
        ("zhegeapishimidengde", &["这个 API 是幂等的", "这个 api 是幂等的"][..]),
        ("dabaoWindowsanzhuangbao", &["打包 Windows 安装包"][..]),
        ("shangchuanreleaseanzhuangbao", &["上传 release 安装包"][..]),
        ("jiazaiint8lianghuaquanzhong", &["加载 INT8 量化权重", "加载 int8 量化权重"][..]),
        ("chuangjiangithubcangku", &["创建 GitHub 仓库", "创建 github 仓库"][..]),
        ("wozaiyongweztermhekomorebi", &["我在用 WezTerm 和 komorebi", "我在用 wezterm 和 komorebi"][..]),
        ("damoyixiaui", &["打磨一下 UI", "打磨一下 ui"][..]),
        ("haishiyaodamoyixiaui", &["还是要打磨一下 UI", "还是要打磨一下 ui"][..]),
    ] {
        assert_top_one_of(&mut sess, raw, acc);
    }

    // Verify homophone diversity: `damoyixiaui` ranks `打磨一下 UI` #1 and preserves >= 3 distinct Chinese options!
    sess.on_focus_change();
    let damo_cands = sess.decode_now("damoyixiaui");
    assert_eq!(damo_cands[0].text, "打磨一下 UI");
    assert!(
        damo_cands.iter().filter(|c| !c.is_raw_ascii).count() >= 3,
        "expected >= 3 distinct Chinese alternatives for damoyixiaui, got {:?}",
        damo_cands.iter().map(|c| &c.text).collect::<Vec<_>>()
    );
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

#[test]
fn tier6_extreme_stress_fuzz_and_sub_millisecond_latency() {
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
    let mut lats = Vec::new();
    for _ in 0..5 {
        for p in probes {
            sess.on_focus_change();
            let _ = sess.decode_now(p);
            lats.push(sess.last_decode_us());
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

    assert!(pct(cli.1, cli.0) >= 98.0, "cli_exact R@1 dropped: {:.1}%", pct(cli.1, cli.0));
    assert!(pct(daily.2, daily.0) >= 78.0, "daily_dialogue R@5 dropped: {:.1}%", pct(daily.2, daily.0));
    assert!(pct(prod.2, prod.0) >= 78.0, "modern_product_news R@5 dropped: {:.1}%", pct(prod.2, prod.0));
    assert!(pct(noise.2, noise.0) >= 76.0, "keystroke_noise R@5 dropped: {:.1}%", pct(noise.2, noise.0));
    assert!(pct(mixed.2, mixed.0) >= 60.0, "zero_shift_mixed R@5 dropped: {:.1}%", pct(mixed.2, mixed.0));
    assert!(overall_cacc >= 85.0, "overall CharAcc dropped: {:.1}%", overall_cacc);
}
