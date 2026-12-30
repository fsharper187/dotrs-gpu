use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use dotrs::System::Console;
use dotrs::System::Diagnostics::{ProcessStartInfo, Stdio, Stopwatch};
use dotrs::System::IO::PathBuf;

use crate::phases::{BareMetalMetrics, format_ms, parse_coff_imports};
use crate::setup::resolve_llvm_tool;

const BM_LIB_LIMIT_MS: i64 = 5_000;

/// Phase D: UEFI (`x86_64-unknown-uefi`) ビルド＋`.efi` 外部 DLL import 0 件監査
pub fn run_phase_d_uefi(repo_root: &PathBuf) -> Result<BareMetalMetrics, String> {
    Console::write_line("\n=== [Phase D] UEFI (x86_64-unknown-uefi) ビルド・DLL 非リンク監査 ===");
    let tgt_dir = repo_root.join("target").join("uefi-gpu");
    let _ = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--lib")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("--target")
        .arg("x86_64-unknown-uefi")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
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
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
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
        .arg("dotrs-gpu")
        .arg("--target")
        .arg("x86_64-unknown-uefi")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase D] lib ビルド起動失敗: {e}"))?;
    let lib_ms = sw1.elapsed_millis();
    if !p1.success() {
        return Err(format!(
            "[Phase D] lib ビルド失敗:\n{}",
            String::from_utf8_lossy(&p1.stderr)
        ));
    }
    Console::write_line(&format!(
        "[Phase D] lib ビルド: {}s (上限 5.000s)",
        format_ms(lib_ms)
    ));
    if lib_ms > BM_LIB_LIMIT_MS {
        return Err(format!(
            "[Phase D] lib ビルド時間超過: {}s > 5.000s",
            format_ms(lib_ms)
        ));
    }

    let sw2 = Stopwatch::start_new();
    let p2 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--release")
        .arg("--bin")
        .arg("dotrs-gpu-none-link")
        .arg("-p")
        .arg("dotrs-gpu-none-link")
        .arg("--target")
        .arg("x86_64-unknown-uefi")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase D] .efi ビルド起動失敗: {e}"))?;
    let bin_ms = sw2.elapsed_millis();
    if !p2.success() {
        return Err(format!(
            "[Phase D] .efi ビルド失敗:\n{}",
            String::from_utf8_lossy(&p2.stderr)
        ));
    }
    let efi = tgt_dir
        .join("x86_64-unknown-uefi")
        .join("release")
        .join("dotrs-gpu-none-link.efi");
    let readobj = resolve_llvm_tool("llvm-readobj.exe")?;
    let imp_out = ProcessStartInfo::new(readobj.as_str())
        .arg("--coff-imports")
        .arg(efi.as_str())
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase D] llvm-readobj 失敗: {e}"))?;
    let imports = parse_coff_imports(&String::from_utf8_lossy(&imp_out.stdout));
    if !imports.is_empty() {
        return Err(format!(
            "[Phase D] UEFI .efi に外部 DLL import が存在します: {}",
            imports.join(", ")
        ));
    }
    Console::write_line("[Phase D] [PASS] PE32+ (.efi) 外部 DLL import: 0 件");
    Ok(BareMetalMetrics {
        lib_ms,
        bin_ms,
        extra_count: 0,
        inspected_insns: 0,
    })
}

fn token_is_simd_reg(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("xmm")
        .or_else(|| lower.strip_prefix("ymm"))
        .or_else(|| lower.strip_prefix("zmm"));
    let Some(digits) = rest else {
        return false;
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(digits.parse::<u32>(), Ok(n) if n <= 31)
}

fn line_has_simd(line: &str) -> bool {
    let mut cur = String::new();
    for ch in line.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else {
            if token_is_simd_reg(&cur) {
                return true;
            }
            cur.clear();
        }
    }
    !cur.is_empty() && token_is_simd_reg(&cur)
}

fn is_insn_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    if let Some((addr_part, _)) = trimmed.split_once(':') {
        let addr = addr_part.trim();
        !addr.is_empty() && addr.bytes().all(|b| b.is_ascii_hexdigit())
    } else {
        false
    }
}

/// Phase E: Bare-Metal (`x86_64-unknown-none`) 静的 ELF リンク & `+soft-float` 全命令監査
pub fn run_phase_e_none(repo_root: &PathBuf) -> Result<BareMetalMetrics, String> {
    Console::write_line(
        "\n=== [Phase E] Bare-Metal (x86_64-unknown-none) ビルド・ELF・+soft-float 監査 ===",
    );
    let tgt_dir = repo_root.join("target").join("none-gpu");
    let _ = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--lib")
        .arg("-p")
        .arg("dotrs-gpu")
        .arg("--target")
        .arg("x86_64-unknown-none")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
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
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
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
        .arg("dotrs-gpu")
        .arg("--target")
        .arg("x86_64-unknown-none")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase E] lib ビルド起動失敗: {e}"))?;
    let lib_ms = sw1.elapsed_millis();
    if !p1.success() {
        return Err(format!(
            "[Phase E] lib ビルド失敗:\n{}",
            String::from_utf8_lossy(&p1.stderr)
        ));
    }
    Console::write_line(&format!(
        "[Phase E] lib ビルド: {}s (上限 5.000s)",
        format_ms(lib_ms)
    ));
    if lib_ms > BM_LIB_LIMIT_MS {
        return Err(format!(
            "[Phase E] lib ビルド時間超過: {}s > 5.000s",
            format_ms(lib_ms)
        ));
    }

    let sw2 = Stopwatch::start_new();
    let p2 = ProcessStartInfo::new("cargo")
        .arg("build")
        .arg("--release")
        .arg("--bin")
        .arg("dotrs-gpu-none-link")
        .arg("-p")
        .arg("dotrs-gpu-none-link")
        .arg("--target")
        .arg("x86_64-unknown-none")
        .env("CARGO_TARGET_DIR", tgt_dir.as_str())
        .working_dir(repo_root)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase E] ELF リンク起動失敗: {e}"))?;
    let bin_ms = sw2.elapsed_millis();
    if !p2.success() {
        return Err(format!(
            "[Phase E] ELF リンク失敗:\n{}",
            String::from_utf8_lossy(&p2.stderr)
        ));
    }
    let elf = tgt_dir
        .join("x86_64-unknown-none")
        .join("release")
        .join("dotrs-gpu-none-link");

    let readobj = resolve_llvm_tool("llvm-readobj.exe")?;
    let ro_out = ProcessStartInfo::new(readobj.as_str())
        .arg("--needed-libs")
        .arg("--program-headers")
        .arg("--dynamic-table")
        .arg(elf.as_str())
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase E] llvm-readobj 失敗: {e}"))?;
    let ro_text = String::from_utf8_lossy(&ro_out.stdout);
    let mut in_needed = false;
    let mut needed = Vec::new();
    let mut has_pt_dyn = false;
    for raw in ro_text.lines() {
        let line = raw.trim();
        if line == "NeededLibraries [" {
            in_needed = true;
            continue;
        }
        if in_needed {
            if line == "]" {
                in_needed = false;
            } else if !line.is_empty() {
                needed.push(String::from(line));
            }
            continue;
        }
        if line.contains("(NEEDED)") {
            needed.push(String::from(line));
        }
        if line.contains("PT_DYNAMIC") {
            has_pt_dyn = true;
        }
    }
    if !needed.is_empty() {
        return Err(format!(
            "[Phase E] ELF に NEEDED 依存が存在します: {}",
            needed.join(", ")
        ));
    }
    if has_pt_dyn {
        return Err(String::from("[Phase E] ELF に PT_DYNAMIC が存在します"));
    }
    Console::write_line("[Phase E] [PASS] ELF NEEDED 0 件 / PT_DYNAMIC 不在");

    let objdump = resolve_llvm_tool("llvm-objdump.exe")?;
    let od_out = ProcessStartInfo::new(objdump.as_str())
        .arg("-d")
        .arg("-C")
        .arg(elf.as_str())
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("[Phase E] llvm-objdump 失敗: {e}"))?;
    let od_text = String::from_utf8_lossy(&od_out.stdout);
    let mut insns = 0usize;
    let mut simd_hits = 0usize;
    let mut samples: Vec<String> = Vec::new();
    let mut cur_fn = String::from("<unknown>");
    for raw in od_text.lines() {
        let line = raw.trim();
        if line.ends_with(">:") {
            cur_fn = String::from(line);
            continue;
        }
        if !is_insn_line(line) {
            continue;
        }
        insns = insns.saturating_add(1);
        let ops = line.split('\t').nth(2).unwrap_or(line);
        if line_has_simd(ops) {
            simd_hits = simd_hits.saturating_add(1);
            if samples.len() < 10 {
                samples.push(format!("{cur_fn} => {line}"));
            }
        }
    }
    if insns == 0 {
        return Err(String::from("[Phase E] 逆アセンブル命令数が 0 件でした"));
    }
    if simd_hits > 0 {
        return Err(format!(
            "[Phase E] +soft-float 違反: xmm/ymm/zmm 命令が {simd_hits} 件検出されました:\n{}",
            samples.join("\n")
        ));
    }
    Console::write_line(&format!(
        "[Phase E] [PASS] +soft-float 監査: 全 {insns} 命令走査 / xmm・ymm・zmm 0 件"
    ));

    Ok(BareMetalMetrics {
        lib_ms,
        bin_ms,
        extra_count: simd_hits,
        inspected_insns: insns,
    })
}
