use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use dotrs::System::Console;
use dotrs::System::Diagnostics::{ProcessOutput, ProcessStartInfo, Stdio, Stopwatch};
use dotrs::System::Environment;
use dotrs::System::IO::PathBuf;

use crate::setup::{resolve_llvm_tool, wsl_run_sh};

const WIN_LIB_LIMIT_MS: i64 = 5_000;
const WSL_LIB_LIMIT_MS: i64 = 10_000;

const FORBIDDEN_LIBS: [&str; 14] = [
    "ws2_32",
    "secur32",
    "crypt32",
    "ncrypt",
    "libssl",
    "libcrypto",
    "vulkan-1",
    "libvulkan",
    "bcrypt",
    "user32",
    "gdi32",
    "libx11",
    "libxcb",
    "libwayland",
];

pub struct HostPhaseMetrics {
    pub phase: String,
    pub label: String,
    pub lib_ms: i64,
    pub lib_limit_ms: i64,
    pub suite_ms: i64,
    pub pass_count: usize,
    pub imported_libs: Vec<String>,
    pub adapter_line: String,
}

pub struct BareMetalMetrics {
    pub lib_ms: i64,
    pub bin_ms: i64,
    pub extra_count: usize,
    pub inspected_insns: usize,
}

fn windows_path_to_wsl(win_path: &str) -> String {
    let clean = win_path.strip_prefix("\\\\?\\").unwrap_or(win_path);
    let mut chars = clean.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next())
        && drive.is_ascii_alphabetic()
    {
        let rest = chars
            .as_str()
            .trim_start_matches(['\\', '/'])
            .replace('\\', "/");
        let lower = drive.to_ascii_lowercase();
        if rest.is_empty() {
            return format!("/mnt/{lower}");
        }
        return format!("/mnt/{lower}/{rest}");
    }
    clean.replace('\\', "/")
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn contains_ascii_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let limit = h.len().saturating_sub(n.len());
    let mut i = 0usize;
    while i <= limit {
        if let Some(sub) = h.get(i..i.saturating_add(n.len()))
            && sub.eq_ignore_ascii_case(n)
        {
            return true;
        }
        i = i.saturating_add(1);
    }
    false
}

pub(crate) fn parse_coff_imports(output: &str) -> Vec<String> {
    let mut libs = Vec::new();
    let mut in_block = false;
    for raw in output.lines() {
        let line = raw.trim();
        if line == "Import {" || line == "DelayImport {" {
            in_block = true;
            continue;
        }
        if in_block && line == "}" {
            in_block = false;
            continue;
        }
        if in_block && let Some(rest) = line.strip_prefix("Name:") {
            let name = rest.trim();
            if !name.is_empty() && !libs.iter().any(|x| x == name) {
                libs.push(String::from(name));
            }
        }
    }
    libs
}

fn parse_readelf_needed(output: &str) -> Vec<String> {
    let mut libs = Vec::new();
    for raw in output.lines() {
        if !raw.contains("(NEEDED)") {
            continue;
        }
        let (Some(open), Some(close)) = (raw.rfind('['), raw.rfind(']')) else {
            continue;
        };
        let start = open.saturating_add(1);
        if start < close
            && let Some(name) = raw.get(start..close)
        {
            let trimmed = name.trim();
            if !trimmed.is_empty() && !libs.iter().any(|x| x == trimmed) {
                libs.push(String::from(trimmed));
            }
        }
    }
    libs
}

fn check_imports(label: &str, libs: &[String], is_windows: bool) -> Result<(), String> {
    Console::write_line(&format!(
        "[{label}] link-probe インポート ({} 件): {}",
        libs.len(),
        libs.join(", ")
    ));
    for lib in libs {
        for banned in FORBIDDEN_LIBS {
            if contains_ascii_ci(lib, banned) {
                return Err(format!(
                    "[{label}] 禁止ライブラリリンク検出: {lib} (match={banned})"
                ));
            }
        }
    }
    if is_windows {
        for lib in libs {
            if !lib.eq_ignore_ascii_case("kernel32.dll") {
                return Err(format!(
                    "[{label}] 許可外 Windows DLL インポート検出: {lib}（KERNEL32.dll のみ許容）"
                ));
            }
        }
    } else {
        for lib in libs {
            let ok =
                lib == "libc.so.6" || lib.starts_with("ld-linux") || lib.starts_with("libc.musl-");
            if !ok {
                return Err(format!(
                    "[{label}] 許可外 Linux NEEDED ライブラリ検出: {lib}"
                ));
            }
        }
    }
    Console::write_line(&format!("[{label}] [PASS] 非リンク監査 PASS"));
    Ok(())
}

fn verify_suite_output(label: &str, out: &ProcessOutput) -> Result<(usize, String), String> {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    Console::write(&stdout);
    if !out.success() {
        return Err(format!(
            "[{label}] テストスイートが異常終了しました (code={})\nstderr: {}",
            out.exit_code(),
            stderr.trim()
        ));
    }
    if stdout.lines().any(|l| l.starts_with("FAIL:")) {
        return Err(format!("[{label}] テストに FAIL 項目が含まれています"));
    }
    let pass_count = stdout.lines().filter(|l| l.starts_with("PASS:")).count();
    if pass_count == 0 {
        return Err(format!("[{label}] PASS 出力が 0 件です"));
    }
    let adapter_line = stdout
        .lines()
        .find(|l| l.starts_with("ADAPTER:"))
        .map(String::from)
        .unwrap_or_else(|| String::from("ADAPTER: unknown"));
    Ok((pass_count, adapter_line))
}

pub(crate) fn format_ms(ms: i64) -> String {
    let safe = if ms < 0 { 0 } else { ms };
    format!("{}.{:03}", safe / 1000, safe % 1000)
}

/// Phase A: Windows MSVC (`x86_64-pc-windows-msvc`)
pub fn run_phase_a_windows(repo_root: &PathBuf) -> Result<HostPhaseMetrics, String> {
    Console::write_line(
        "\n=== [Phase A] Windows MSVC ビルド・実機 GPU テスト・PE 非リンク監査 ===",
    );
    // 初回上流キャッシュをウォームアップ後、dotrs-gpu 資産のみ clean して計測する。
    let _ = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--lib")
        .arg("-p")
        .arg("dotrs")
        .arg("-p")
        .arg("dotrs-gpu-pal")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("-p")
        .arg("dotrs-gpu-link-probe")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output();
    let _ = ProcessStartInfo::new("cargo")
        .arg("clean")
        .arg("-p")
        .arg("dotrs-gpu-pal")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("-p")
        .arg("dotrs-gpu-link-probe")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output();

    let sw1 = Stopwatch::start_new();
    let p1 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--lib")
        .arg("-p")
        .arg("dotrs-gpu-pal")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("-p")
        .arg("dotrs-gpu-link-probe")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase A] lib ビルド起動失敗: {e}"))?;
    let lib_ms = sw1.elapsed_millis();
    if !p1.success() {
        return Err(format!(
            "[Phase A] lib ビルド失敗:\n{}",
            String::from_utf8_lossy(&p1.stderr)
        ));
    }
    Console::write_line(&format!(
        "[Phase A] lib + link-probe ビルド: {}s (上限 5.000s)",
        format_ms(lib_ms)
    ));
    if lib_ms > WIN_LIB_LIMIT_MS {
        return Err(format!(
            "[Phase A] lib ビルド時間超過: {}s > 5.000s",
            format_ms(lib_ms)
        ));
    }

    let sw2 = Stopwatch::start_new();
    let p2 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--bin")
        .arg("dotrs-gpu-test-suite")
        .arg("-p")
        .arg("dotrs-gpu-test-suite")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase A] suite ビルド起動失敗: {e}"))?;
    let suite_ms = sw2.elapsed_millis();
    if !p2.success() {
        return Err(format!(
            "[Phase A] suite ビルド失敗:\n{}",
            String::from_utf8_lossy(&p2.stderr)
        ));
    }
    Console::write_line(&format!("[Phase A] suite ビルド: {}s", format_ms(suite_ms)));

    let target_base = match Environment::get_var("CARGO_TARGET_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => repo_root.join("target"),
    };
    let suite_bin = target_base.join("debug").join("dotrs-gpu-test-suite.exe");
    let run_out = ProcessStartInfo::new(suite_bin.as_str())
        .working_dir(repo_root)
        .env("DISABLE_VK_LAYER_XSPLIT", "1")
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase A] suite 実行失敗: {e}"))?;
    let (pass_count, adapter_line) = verify_suite_output("Phase A", &run_out)?;

    let readobj = resolve_llvm_tool("llvm-readobj.exe")?;
    let dll = target_base.join("debug").join("dotrs_gpu_link_probe.dll");
    let imp_out = ProcessStartInfo::new(readobj.as_str())
        .arg("--coff-imports")
        .arg(dll.as_str())
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase A] llvm-readobj 失敗: {e}"))?;
    if !imp_out.success() {
        return Err(format!(
            "[Phase A] llvm-readobj エラー: {}",
            String::from_utf8_lossy(&imp_out.stderr)
        ));
    }
    let imported_libs = parse_coff_imports(&String::from_utf8_lossy(&imp_out.stdout));
    check_imports("Phase A", &imported_libs, true)?;

    Ok(HostPhaseMetrics {
        phase: String::from("Phase A"),
        label: String::from("Windows MSVC"),
        lib_ms,
        lib_limit_ms: WIN_LIB_LIMIT_MS,
        suite_ms,
        pass_count,
        imported_libs,
        adapter_line,
    })
}

/// Phase B / Phase C: WSL2 Debian (glibc) / Alpine (musl) ヘッドレス Mesa Lavapipe
pub fn run_phase_wsl(
    phase: &str,
    distro: &str,
    label: &str,
    target_dir: &str,
    repo_root: &PathBuf,
    icd_path: &str,
) -> Result<HostPhaseMetrics, String> {
    Console::write_line(&format!(
        "\n=== [{phase}] {label} ({distro}) ビルド・Lavapipe 実行・ELF 非リンク監査 ==="
    ));
    let ws = windows_path_to_wsl(repo_root.as_str());
    let q_ws = shell_quote(&ws);
    let q_tgt = shell_quote(target_dir);
    let q_icd = shell_quote(icd_path);

    let warmup = format!(
        "export PATH=\"$HOME/.cargo/bin:/usr/local/bin:$PATH\" && cd {q_ws} && CARGO_TARGET_DIR={q_tgt} cargo build --lib -p dotrs-gpu-pal -p dotrs-gpu -p dotrs-gpu-link-probe"
    );
    let _ = wsl_run_sh(distro, &warmup)?;
    let clean = format!(
        "export PATH=\"$HOME/.cargo/bin:/usr/local/bin:$PATH\" && cd {q_ws} && CARGO_TARGET_DIR={q_tgt} cargo clean -p dotrs-gpu-pal -p dotrs-gpu -p dotrs-gpu-link-probe"
    );
    let _ = wsl_run_sh(distro, &clean)?;

    let sw1 = Stopwatch::start_new();
    let p1 = wsl_run_sh(distro, &warmup)?;
    let lib_ms = sw1.elapsed_millis();
    if !p1.success() {
        return Err(format!(
            "[{phase}] lib ビルド失敗:\n{}",
            String::from_utf8_lossy(&p1.stderr)
        ));
    }
    Console::write_line(&format!(
        "[{phase}] lib + link-probe ビルド: {}s (上限 10.000s)",
        format_ms(lib_ms)
    ));
    if lib_ms > WSL_LIB_LIMIT_MS {
        return Err(format!(
            "[{phase}] lib ビルド時間超過: {}s > 10.000s",
            format_ms(lib_ms)
        ));
    }

    let build_suite = format!(
        "export PATH=\"$HOME/.cargo/bin:/usr/local/bin:$PATH\" && cd {q_ws} && CARGO_TARGET_DIR={q_tgt} cargo build --bin dotrs-gpu-test-suite -p dotrs-gpu-test-suite"
    );
    let sw2 = Stopwatch::start_new();
    let p2 = wsl_run_sh(distro, &build_suite)?;
    let suite_ms = sw2.elapsed_millis();
    if !p2.success() {
        return Err(format!(
            "[{phase}] suite ビルド失敗:\n{}",
            String::from_utf8_lossy(&p2.stderr)
        ));
    }
    Console::write_line(&format!("[{phase}] suite ビルド: {}s", format_ms(suite_ms)));

    let suite_bin = format!(
        "{}/debug/dotrs-gpu-test-suite",
        target_dir.trim_end_matches('/')
    );
    let run_script = format!(
        "VK_DRIVER_FILES={q_icd} VK_ICD_FILENAMES={q_icd} exec {}",
        shell_quote(&suite_bin)
    );
    let run_out = wsl_run_sh(distro, &run_script)?;
    let (pass_count, adapter_line) = verify_suite_output(phase, &run_out)?;

    let so_path = format!(
        "{}/debug/libdotrs_gpu_link_probe.so",
        target_dir.trim_end_matches('/')
    );
    let audit_out = wsl_run_sh(
        distro,
        &format!("LC_ALL=C readelf -d {}", shell_quote(&so_path)),
    )?;
    if !audit_out.success() {
        return Err(format!(
            "[{phase}] readelf 失敗: {}",
            String::from_utf8_lossy(&audit_out.stderr)
        ));
    }
    let imported_libs = parse_readelf_needed(&String::from_utf8_lossy(&audit_out.stdout));
    check_imports(phase, &imported_libs, false)?;

    Ok(HostPhaseMetrics {
        phase: String::from(phase),
        label: String::from(label),
        lib_ms,
        lib_limit_ms: WSL_LIB_LIMIT_MS,
        suite_ms,
        pass_count,
        imported_libs,
        adapter_line,
    })
}

/// Linux ホスト単体実行フォールバック
pub fn run_phase_linux_native(repo_root: &PathBuf) -> Result<HostPhaseMetrics, String> {
    let sw1 = Stopwatch::start_new();
    let p1 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--lib")
        .arg("-p")
        .arg("dotrs-gpu-pal")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("-p")
        .arg("dotrs-gpu-link-probe")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .output()
        .map_err(|e| format!("lib ビルド起動失敗: {e}"))?;
    let lib_ms = sw1.elapsed_millis();
    if !p1.success() {
        return Err(format!(
            "lib ビルド失敗:\n{}",
            String::from_utf8_lossy(&p1.stderr)
        ));
    }
    let sw2 = Stopwatch::start_new();
    let p2 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--bin")
        .arg("dotrs-gpu-test-suite")
        .arg("-p")
        .arg("dotrs-gpu-test-suite")
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .output()
        .map_err(|e| format!("suite ビルド起動失敗: {e}"))?;
    let suite_ms = sw2.elapsed_millis();
    if !p2.success() {
        return Err(format!(
            "suite ビルド失敗:\n{}",
            String::from_utf8_lossy(&p2.stderr)
        ));
    }
    let suite_bin = repo_root
        .join("target")
        .join("debug")
        .join("dotrs-gpu-test-suite");
    let run_out = ProcessStartInfo::new(suite_bin.as_str())
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .output()
        .map_err(|e| format!("suite 実行失敗: {e}"))?;
    let (pass_count, adapter_line) = verify_suite_output("Linux", &run_out)?;
    let so = repo_root
        .join("target")
        .join("debug")
        .join("libdotrs_gpu_link_probe.so");
    let audit_out = ProcessStartInfo::new("readelf")
        .arg("-d")
        .arg(so.as_str())
        .env("LC_ALL", "C")
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .output()
        .map_err(|e| format!("readelf 失敗: {e}"))?;
    let imported_libs = parse_readelf_needed(&String::from_utf8_lossy(&audit_out.stdout));
    check_imports("Linux", &imported_libs, false)?;
    Ok(HostPhaseMetrics {
        phase: String::from("Linux"),
        label: String::from("Native"),
        lib_ms,
        lib_limit_ms: WSL_LIB_LIMIT_MS,
        suite_ms,
        pass_count,
        imported_libs,
        adapter_line,
    })
}
