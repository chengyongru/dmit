//! Repository-wide typography lint: forbids U+00B7 (middle dot) and U+2014 (em-dash)
//! in UI code, docs, comments, scripts, installer files, and all non-binary repo files.

use std::fs;
use std::path::{Path, PathBuf};

const FORBIDDEN_CHARS: &[(char, &str)] = &[
    ('\u{00B7}', "U+00B7 middle dot"),
    ('\u{2014}', "U+2014 em-dash"),
];

// Keep upstream verbatim license text exempt from typography lint.
const SKIP_REL_PATHS: &[&str] = &["LICENSE"];

fn find_forbidden_in_text(text: &str) -> Vec<(usize, usize, &'static str)> {
    let mut hits = Vec::new();
    for (line_idx, line) in text.lines().enumerate() {
        for (col_idx, ch) in line.chars().enumerate() {
            for &(bad, desc) in FORBIDDEN_CHARS {
                if ch == bad {
                    hits.push((line_idx + 1, col_idx + 1, desc));
                }
            }
        }
    }
    hits
}

fn collect_repo_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if matches!(name, ".git" | "target" | "dist" | "__pycache__" | ".venv") {
                continue;
            }
            collect_repo_files(&path, out);
        } else {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "bin" | "exe" | "dll" | "pdb" | "png" | "bmp" | "ico" | "zip"
                ) {
                    continue;
                }
            }
            out.push(path);
        }
    }
}

#[test]
fn detector_catches_forbidden_middle_dot_and_emdash() {
    let sample = format!("ok\nfoo {} bar\nbaz {} qux\n", '\u{00B7}', '\u{2014}');
    let hits = find_forbidden_in_text(&sample);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, 2);
    assert_eq!(hits[1].0, 3);
}

#[test]
fn repo_forbids_middle_dot_and_emdash_everywhere() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    let mut files = Vec::new();
    collect_repo_files(repo_root, &mut files);
    assert!(!files.is_empty(), "expected repo files under {}", repo_root.display());

    let mut violations = Vec::new();
    for path in files {
        let rel = path.strip_prefix(repo_root).unwrap_or(&path);
        if SKIP_REL_PATHS.iter().any(|p| rel == Path::new(p)) {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        for (line, col, desc) in find_forbidden_in_text(&content) {
            violations.push(format!("{}:{}:{}: forbidden {}", rel.display(), line, col, desc));
        }
    }

    assert!(
        violations.is_empty(),
        "Lint failed: forbidden characters found in repository:\n{}",
        violations.join("\n")
    );
}
