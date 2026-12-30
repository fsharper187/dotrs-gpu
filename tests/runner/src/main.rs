#![no_std]
#![no_main]
#![forbid(unsafe_code)]
#![windows_subsystem = "console"]

extern crate alloc;

mod audit;
mod phases;
mod phases_bm;
mod setup;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use dotrs::System::Console;
use dotrs::System::Environment;
use dotrs::System::IO::{Directory, File, Path, PathBuf};

fn search_repo_root(start: Path<'_>) -> Option<PathBuf> {
    let mut cur: Option<Path<'_>> = Some(start);
    for _ in 0..8 {
        let p = cur?;
        let manifest = p.join("Cargo.toml");
        let gpu_dir = p.join("crates").join("dotrs-gpu");
        if File::exists(&manifest) && Directory::exists(&gpu_dir) {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn resolve_repo_root() -> Result<PathBuf, String> {
    if let Ok(cwd) = Environment::current_dir()
        && let Some(found) = search_repo_root(cwd.as_path())
    {
        return Ok(found);
    }
    if let Ok(exe) = Environment::current_exe()
        && let Some(found) = search_repo_root(exe.as_path())
    {
        return Ok(found);
    }
    Err(String::from(
        "dotrs-gpu リポジトリルートを特定できませんでした",
    ))
}

fn format_secs(ms: i64) -> String {
    let safe = if ms < 0 { 0 } else { ms };
    format!("{}.{:03}", safe / 1000, safe % 1000)
}

fn run_all(repo_root: &PathBuf) -> Result<(), String> {
    let audit_sum = audit::run_static_audit(repo_root)?;

    let mut host_results: Vec<phases::HostPhaseMetrics> = Vec::new();
    let mut phase_d: Option<phases::BareMetalMetrics> = None;
    let mut phase_e: Option<phases::BareMetalMetrics> = None;

    if Environment::is_windows() {
        host_results.push(phases::run_phase_a_windows(repo_root)?);
        let deb_icd = setup::find_wsl_lavapipe_icd(setup::DEBIAN_DISTRO)?;
        host_results.push(phases::run_phase_wsl(
            "Phase B",
            setup::DEBIAN_DISTRO,
            "WSL Debian glibc",
            setup::DEBIAN_TARGET_DIR,
            repo_root,
            &deb_icd,
        )?);
        let alp_icd = setup::find_wsl_lavapipe_icd(setup::ALPINE_DISTRO)?;
        host_results.push(phases::run_phase_wsl(
            "Phase C",
            setup::ALPINE_DISTRO,
            "WSL Alpine musl",
            setup::ALPINE_TARGET_DIR,
            repo_root,
            &alp_icd,
        )?);
        phase_d = Some(phases_bm::run_phase_d_uefi(repo_root)?);
        phase_e = Some(phases_bm::run_phase_e_none(repo_root)?);
    } else {
        host_results.push(phases::run_phase_linux_native(repo_root)?);
    }

    Console::write_line("\n=== 全 5 フェーズ検証・品質監査サマリー ===");
    Console::write_line(&format!(
        "  [PASS] 静的品質監査: {} ファイル検査 / .rs {} ファイル / 最大 {} 行 ({})",
        audit_sum.total_files,
        audit_sum.rs_files.len(),
        audit_sum.max_rs_lines,
        audit_sum.max_rs_path
    ));
    for r in &host_results {
        Console::write_line(&format!(
            "  [PASS] {} {} | lib {}s (上限 {}s) | suite {}s | PASS={} | libs={} | {}",
            r.phase,
            r.label,
            format_secs(r.lib_ms),
            format_secs(r.lib_limit_ms),
            format_secs(r.suite_ms),
            r.pass_count,
            r.imported_libs.len(),
            r.adapter_line
        ));
    }
    if let Some(d) = &phase_d {
        Console::write_line(&format!(
            "  [PASS] Phase D UEFI (x86_64-unknown-uefi) | lib {}s | efi {}s | DLL import {} 件",
            format_secs(d.lib_ms),
            format_secs(d.bin_ms),
            d.extra_count
        ));
    }
    if let Some(e) = &phase_e {
        Console::write_line(&format!(
            "  [PASS] Phase E Bare-Metal (x86_64-unknown-none) | lib {}s | elf {}s | NEEDED 0 / PT_DYNAMIC 不在 | {} 命令走査 / SIMD {} 件",
            format_secs(e.lib_ms),
            format_secs(e.bin_ms),
            e.inspected_insns,
            e.extra_count
        ));
    }
    Console::write_line("\n=== .rs ファイル行数一覧 ===");
    for (path, lines) in &audit_sum.rs_files {
        Console::write_line(&format!("  {lines:>4} 行 : {path}"));
    }
    Ok(())
}

fn runner_main() -> i32 {
    let repo_root = match resolve_repo_root() {
        Ok(p) => p,
        Err(e) => {
            Console::write_error_line(&format!("FAIL: {e}"));
            return 1;
        }
    };
    let args = Environment::args();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let res = match mode {
        "setup-gpu" => setup::run_setup_gpu(),
        "test-uefi" => phases_bm::run_phase_d_uefi(&repo_root).map(|_| ()),
        "test-none" => phases_bm::run_phase_e_none(&repo_root).map(|_| ()),
        "" => run_all(&repo_root),
        other => Err(format!(
            "未知の引数です: {other} (利用可能: setup-gpu / test-uefi / test-none)"
        )),
    };
    match res {
        Ok(()) => 0,
        Err(msg) => {
            Console::write_error_line(&format!("FAIL: {msg}"));
            1
        }
    }
}

dotrs::entry!(runner_main);
