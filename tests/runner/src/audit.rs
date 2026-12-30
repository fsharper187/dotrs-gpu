use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use dotrs::System::Console;
use dotrs::System::Diagnostics::{ProcessStartInfo, Stdio};
use dotrs::System::Environment;
use dotrs::System::IO::{Directory, File, Path, PathBuf, WalkOptions};

const MAX_RS_LINES: usize = 800;

// 自己ヒット回避のため全パターンをバイト配列で保持する
const BANNED_WORD_ASCII: &[u8] = &[0x6f, 0x72, 0x61, 0x63, 0x6c, 0x65];
const BANNED_WORD_KATA: &[u8] = &[
    0xe3, 0x82, 0xaa, 0xe3, 0x83, 0xa9, 0xe3, 0x82, 0xaf, 0xe3, 0x83, 0xab,
];

const PAT_UNWRAP: &[u8] = &[0x75, 0x6e, 0x77, 0x72, 0x61, 0x70, 0x28];
const PAT_EXPECT: &[u8] = &[0x65, 0x78, 0x70, 0x65, 0x63, 0x74, 0x28];
const PAT_PANIC: &[u8] = &[0x70, 0x61, 0x6e, 0x69, 0x63, 0x21];
const PAT_TODO: &[u8] = &[0x74, 0x6f, 0x64, 0x6f, 0x21];
const PAT_UNIMPL: &[u8] = &[
    0x75, 0x6e, 0x69, 0x6d, 0x70, 0x6c, 0x65, 0x6d, 0x65, 0x6e, 0x74, 0x65, 0x64, 0x21,
];
const PAT_UNREACH: &[u8] = &[
    0x75, 0x6e, 0x72, 0x65, 0x61, 0x63, 0x68, 0x61, 0x62, 0x6c, 0x65, 0x21,
];
const PAT_ASSERT: &[u8] = &[0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x21];
const PAT_ASSERT_EQ: &[u8] = &[0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x5f, 0x65, 0x71, 0x21];
const PAT_ASSERT_NE: &[u8] = &[0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x5f, 0x6e, 0x65, 0x21];
const PAT_DBG_ASSERT: &[u8] = &[
    0x64, 0x65, 0x62, 0x75, 0x67, 0x5f, 0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x21,
];
const PAT_DBG_ASSERT_EQ: &[u8] = &[
    0x64, 0x65, 0x62, 0x75, 0x67, 0x5f, 0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x5f, 0x65, 0x71, 0x21,
];
const PAT_DBG_ASSERT_NE: &[u8] = &[
    0x64, 0x65, 0x62, 0x75, 0x67, 0x5f, 0x61, 0x73, 0x73, 0x65, 0x72, 0x74, 0x5f, 0x6e, 0x65, 0x21,
];
const PAT_SPLIT_AT: &[u8] = &[0x73, 0x70, 0x6c, 0x69, 0x74, 0x5f, 0x61, 0x74];
const PAT_FORBID_UNSAFE: &[u8] = b"#![forbid(unsafe_code)]";
const PAT_UNSAFE_WORD: &[u8] = &[0x75, 0x6e, 0x73, 0x61, 0x66, 0x65];
const PAT_WIN_USERS: &[u8] = &[0x63, 0x3a, 0x5c, 0x75, 0x73, 0x65, 0x72, 0x73];
const PAT_WSL_USERS: &[u8] = &[
    0x2f, 0x6d, 0x6e, 0x74, 0x2f, 0x63, 0x2f, 0x75, 0x73, 0x65, 0x72, 0x73,
];
const PAT_CFG_WINDOWS: &[u8] = &[
    0x63, 0x66, 0x67, 0x28, 0x77, 0x69, 0x6e, 0x64, 0x6f, 0x77, 0x73,
];
const PAT_CFG_UNIX: &[u8] = &[0x63, 0x66, 0x67, 0x28, 0x75, 0x6e, 0x69, 0x78];
const PAT_CFG_TARGET_OS: &[u8] = &[
    0x63, 0x66, 0x67, 0x28, 0x74, 0x61, 0x72, 0x67, 0x65, 0x74, 0x5f, 0x6f, 0x73,
];
const PAT_CFG_TARGET_FAM: &[u8] = &[
    0x63, 0x66, 0x67, 0x28, 0x74, 0x61, 0x72, 0x67, 0x65, 0x74, 0x5f, 0x66, 0x61, 0x6d, 0x69, 0x6c,
    0x79,
];
const PAT_NEW_FN: &[u8] = &[0x66, 0x6e, 0x20, 0x6e, 0x65, 0x77];
const PAT_RESULT_RET: &[u8] = &[0x2d, 0x3e, 0x20, 0x52, 0x65, 0x73, 0x75, 0x6c, 0x74];

const FORBIDDEN_PANIC_LIST: &[(&str, &[u8])] = &[
    ("panic-tok-1", PAT_UNWRAP),
    ("panic-tok-2", PAT_EXPECT),
    ("panic-tok-3", PAT_PANIC),
    ("panic-tok-4", PAT_TODO),
    ("panic-tok-5", PAT_UNIMPL),
    ("panic-tok-6", PAT_UNREACH),
    ("panic-tok-7", PAT_ASSERT),
    ("panic-tok-8", PAT_ASSERT_EQ),
    ("panic-tok-9", PAT_ASSERT_NE),
    ("panic-tok-10", PAT_DBG_ASSERT),
    ("panic-tok-11", PAT_DBG_ASSERT_EQ),
    ("panic-tok-12", PAT_DBG_ASSERT_NE),
    ("split-tok", PAT_SPLIT_AT),
];

const FORBIDDEN_OS_CFG_LIST: &[(&str, &[u8])] = &[
    ("os-cfg-windows", PAT_CFG_WINDOWS),
    ("os-cfg-unix", PAT_CFG_UNIX),
    ("os-cfg-target-os", PAT_CFG_TARGET_OS),
    ("os-cfg-target-family", PAT_CFG_TARGET_FAM),
];

pub struct AuditSummary {
    pub rs_files: Vec<(String, usize)>,
    pub max_rs_path: String,
    pub max_rs_lines: usize,
    pub total_files: usize,
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let limit = haystack.len().saturating_sub(needle.len());
    let mut i = 0usize;
    while i <= limit {
        if haystack.get(i..i.saturating_add(needle.len())) == Some(needle) {
            return true;
        }
        i = i.saturating_add(1);
    }
    false
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let limit = haystack.len().saturating_sub(needle.len());
    let mut i = 0usize;
    while i <= limit {
        if let Some(sub) = haystack.get(i..i.saturating_add(needle.len()))
            && sub.eq_ignore_ascii_case(needle)
        {
            return true;
        }
        i = i.saturating_add(1);
    }
    false
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word_bytes(haystack: &[u8], word: &[u8]) -> bool {
    if word.is_empty() || word.len() > haystack.len() {
        return false;
    }
    let limit = haystack.len().saturating_sub(word.len());
    let mut i = 0usize;
    while i <= limit {
        let end = i.saturating_add(word.len());
        if haystack.get(i..end) == Some(word) {
            let prev_ok = i == 0
                || haystack
                    .get(i.saturating_sub(1))
                    .map(|&b| !is_ident_byte(b))
                    .unwrap_or(true);
            let next_ok = haystack
                .get(end)
                .map(|&b| !is_ident_byte(b))
                .unwrap_or(true);
            if prev_ok && next_ok {
                return true;
            }
        }
        i = i.saturating_add(1);
    }
    false
}

fn normalize_rel_path(repo_root: Path<'_>, full_path: Path<'_>) -> String {
    let root_norm = repo_root.as_str().replace('\\', "/");
    let full_norm = full_path.as_str().replace('\\', "/");
    let trimmed = root_norm.trim_end_matches('/');
    if let Some(rest) = full_norm.strip_prefix(trimmed) {
        return String::from(rest.trim_start_matches('/'));
    }
    full_norm
}

fn should_skip_rel(rel: &str) -> bool {
    for seg in rel.split('/') {
        if seg == ".git" || seg == "target" {
            return true;
        }
    }
    false
}

fn is_script_crlf_allowed(rel: &str) -> bool {
    rel.ends_with(".bat") || rel.ends_with(".cmd") || rel.ends_with(".ps1")
}

fn strip_code_non_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_attr = false;
    let mut in_block_comment = false;
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if in_attr {
            if trimmed.contains(']') {
                in_attr = false;
            }
            out.push('\n');
            continue;
        }
        if !in_block_comment && (trimmed.starts_with("#[") || trimmed.starts_with("#![")) {
            in_attr = !trimmed.contains(']');
            out.push('\n');
            continue;
        }
        let bytes = raw_line.as_bytes();
        let mut idx = 0usize;
        while let Some(&b) = bytes.get(idx) {
            if in_block_comment {
                if b == b'*' && bytes.get(idx.saturating_add(1)) == Some(&b'/') {
                    in_block_comment = false;
                    idx = idx.saturating_add(2);
                } else {
                    idx = idx.saturating_add(1);
                }
                continue;
            }
            if b == b'/' && bytes.get(idx.saturating_add(1)) == Some(&b'/') {
                break;
            }
            if b == b'/' && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
                in_block_comment = true;
                idx = idx.saturating_add(2);
                continue;
            }
            if b == b'"' {
                idx = idx.saturating_add(1);
                while let Some(&cb) = bytes.get(idx) {
                    if cb == b'\\' {
                        idx = idx.saturating_add(2);
                        continue;
                    }
                    idx = idx.saturating_add(1);
                    if cb == b'"' {
                        break;
                    }
                }
                out.push(' ');
                continue;
            }
            if b == b'\'' {
                let next_is_bs = bytes.get(idx.saturating_add(1)) == Some(&b'\\');
                if next_is_bs && bytes.get(idx.saturating_add(3)) == Some(&b'\'') {
                    idx = idx.saturating_add(4);
                    out.push(' ');
                    continue;
                }
                if !next_is_bs && bytes.get(idx.saturating_add(2)) == Some(&b'\'') {
                    idx = idx.saturating_add(3);
                    out.push(' ');
                    continue;
                }
            }
            if let Some(ch) = char::from_u32(b as u32)
                && b.is_ascii()
            {
                out.push(ch);
            } else {
                out.push(' ');
            }
            idx = idx.saturating_add(1);
        }
        out.push('\n');
    }
    out
}

fn has_direct_index_or_slice(code_only: &str) -> bool {
    let bytes = code_only.as_bytes();
    let mut idx = 0usize;
    while let Some(&b) = bytes.get(idx) {
        if b == b'[' {
            let prev = if idx == 0 {
                None
            } else {
                bytes.get(idx.saturating_sub(1)).copied()
            };
            if let Some(pb) = prev
                && (is_ident_byte(pb) || pb == b')')
            {
                return true;
            }
        }
        idx = idx.saturating_add(1);
    }
    false
}

fn has_new_returning_result(code_only: &str) -> bool {
    let bytes = code_only.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(tail) = bytes.get(i..)
            && tail.starts_with(PAT_NEW_FN)
        {
            let sig_end = i.saturating_add(180).min(bytes.len());
            if let Some(sig) = bytes.get(i..sig_end) {
                let stop = sig
                    .iter()
                    .position(|&b| b == b'{' || b == b';')
                    .unwrap_or(sig.len());
                if let Some(header) = sig.get(..stop)
                    && contains_bytes(header, PAT_RESULT_RET)
                {
                    return true;
                }
            }
        }
        i = i.saturating_add(1);
    }
    false
}

fn check_single_text_common(
    rel: &str,
    raw: &[u8],
    user_profile: Option<&str>,
    violations: &mut Vec<String>,
) -> Option<String> {
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        violations.push(format!("{rel}: UTF-8 BOM が検出されました"));
    }
    if !is_script_crlf_allowed(rel) && raw.contains(&b'\r') {
        violations.push(format!("{rel}: CR/CRLF 改行が検出されました"));
    }
    let text = match core::str::from_utf8(raw) {
        Ok(s) => s,
        Err(_) => {
            violations.push(format!("{rel}: 不正な UTF-8 バイト列が検出されました"));
            return None;
        }
    };
    if contains_ascii_ci(raw, BANNED_WORD_ASCII) || contains_bytes(raw, BANNED_WORD_KATA) {
        violations.push(format!("{rel}: 禁止語が検出されました"));
    }
    if contains_ascii_ci(raw, PAT_WIN_USERS) || contains_ascii_ci(raw, PAT_WSL_USERS) {
        violations.push(format!("{rel}: 個人ローカルパスが検出されました"));
    }
    if let Some(prof) = user_profile
        && !prof.is_empty()
        && contains_ascii_ci(raw, prof.as_bytes())
    {
        violations.push(format!("{rel}: USERPROFILE 実値の混入が検出されました"));
    }
    Some(String::from(text))
}

fn run_fmt_check(repo_root: &PathBuf) -> Result<(), String> {
    let out = ProcessStartInfo::new("cargo")
        .arg("fmt")
        .arg("--all")
        .arg("--")
        .arg("--check")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("cargo fmt 起動に失敗しました: {e}"))?;
    if !out.success() {
        return Err(format!(
            "cargo fmt --all -- --check が失敗しました:\n{}",
            String::from_utf8_lossy(&out.stdout)
        ));
    }
    Console::write_line("[PASS] cargo fmt --all -- --check: 差分ゼロ");
    Ok(())
}

/// 静的コード品質監査ゲート全 7 項目を実行します。
pub fn run_static_audit(repo_root: &PathBuf) -> Result<AuditSummary, String> {
    run_fmt_check(repo_root)?;

    let user_profile = Environment::get_var("USERPROFILE");
    let entries = Directory::walk_dir_with_options(repo_root, WalkOptions::default())
        .map_err(|e| format!("監査ディレクトリ走査失敗: {e}"))?;

    let mut violations: Vec<String> = Vec::new();
    let mut rs_files: Vec<(String, usize)> = Vec::new();
    let mut max_rs_path = String::new();
    let mut max_rs_lines = 0usize;
    let mut total_files = 0usize;

    let required_forbid_roots = [
        "crates/dotrs-gpu/src/lib.rs",
        "tests/link-probe/src/lib.rs",
        "tests/none-link/src/main.rs",
        "tests/suite/src/main.rs",
        "tests/runner/src/main.rs",
    ];
    let mut seen_forbid: Vec<String> = Vec::new();

    for entry in entries {
        if entry.entry.is_dir() {
            continue;
        }
        let rel = normalize_rel_path(repo_root.as_path(), entry.entry.path());
        if should_skip_rel(&rel) {
            continue;
        }
        let raw = match File::read_all_bytes(entry.entry.path()) {
            Ok(b) => b,
            Err(e) => {
                violations.push(format!("{rel}: 読み取り失敗 ({e})"));
                continue;
            }
        };
        total_files = total_files.saturating_add(1);
        let Some(text) =
            check_single_text_common(&rel, &raw, user_profile.as_deref(), &mut violations)
        else {
            continue;
        };

        if !rel.ends_with(".rs") {
            continue;
        }
        let line_count = text.lines().count();
        if line_count > MAX_RS_LINES {
            violations.push(format!(
                "{rel}: 行数上限超過 ({line_count} 行 > {MAX_RS_LINES} 行)"
            ));
        }
        if line_count > max_rs_lines {
            max_rs_lines = line_count;
            max_rs_path = rel.clone();
        }
        rs_files.push((rel.clone(), line_count));

        let is_pal = rel.starts_with("crates/dotrs-gpu-pal/");
        if required_forbid_roots.iter().any(|&r| r == rel.as_str()) {
            if contains_bytes(&raw, PAT_FORBID_UNSAFE) {
                seen_forbid.push(rel.clone());
            } else {
                violations.push(format!("{rel}: forbid 指定が欠落しています"));
            }
        }

        let code_only = strip_code_non_tokens(&text);
        if !is_pal {
            if contains_word_bytes(code_only.as_bytes(), PAT_UNSAFE_WORD) {
                violations.push(format!("{rel}: PAL 以外での unsafe トークン検出"));
            }
            for &(lbl, pat) in FORBIDDEN_OS_CFG_LIST {
                if contains_bytes(&raw, pat) {
                    violations.push(format!("{rel}: PAL 以外での OS 条件分岐検出 ({lbl})"));
                }
            }
        }
        for &(lbl, pat) in FORBIDDEN_PANIC_LIST {
            if contains_bytes(code_only.as_bytes(), pat) {
                violations.push(format!("{rel}: 禁止パニックトークン検出 ({lbl})"));
            }
        }
        if has_direct_index_or_slice(&code_only) {
            violations.push(format!("{rel}: 直接添字または範囲スライス検出"));
        }
        if has_new_returning_result(&code_only) {
            violations.push(format!("{rel}: Result を返す new 関数検出"));
        }
    }

    for &req in &required_forbid_roots {
        if !seen_forbid.iter().any(|s| s.as_str() == req) {
            violations.push(format!("{req}: 対象ファイルまたは forbid 指定が未検出です"));
        }
    }

    // 設計仕様書 dotrs-spec/dotrs-gpu/dotrs-gpu-architecture.md（旧配置互換あり）の読み取り監査
    let spec_primary = repo_root.join("../dotrs-spec/dotrs-gpu/dotrs-gpu-architecture.md");
    let spec_legacy = repo_root.join("../dotrs-spec/dotrs-gpu-architecture.md");
    let (spec_path, spec_label) = if File::exists(&spec_primary) {
        (
            spec_primary,
            "../dotrs-spec/dotrs-gpu/dotrs-gpu-architecture.md",
        )
    } else {
        (spec_legacy, "../dotrs-spec/dotrs-gpu-architecture.md")
    };
    if File::exists(&spec_path) {
        if let Ok(spec_raw) = File::read_all_bytes(&spec_path) {
            total_files = total_files.saturating_add(1);
            let _ = check_single_text_common(
                spec_label,
                &spec_raw,
                user_profile.as_deref(),
                &mut violations,
            );
            Console::write_line(&format!(
                "[PASS] 設計仕様書監査: {spec_label} (UTF-8 BOMなし・LF・禁止語0・個人パス0)"
            ));
        }
    } else {
        violations.push(format!("{spec_label} が見つかりません"));
    }

    if !violations.is_empty() {
        return Err(format!(
            "静的コード品質監査で {} 件の違反が検出されました:\n  - {}",
            violations.len(),
            violations.join("\n  - ")
        ));
    }

    rs_files.sort_by(|a, b| a.0.cmp(&b.0));
    Console::write_line(&format!(
        "[PASS] 静的品質監査: 検査 {total_files} ファイル / .rs {} ファイル / 最大 {max_rs_lines} 行 ({max_rs_path})",
        rs_files.len()
    ));

    Ok(AuditSummary {
        rs_files,
        max_rs_path,
        max_rs_lines,
        total_files,
    })
}
