use alloc::format;
use alloc::string::{String, ToString};
use dotrs::System::Console;
use dotrs::System::Diagnostics::{ProcessOutput, ProcessStartInfo, Stdio};
use dotrs::System::Environment;
use dotrs::System::IO::{File, PathBuf};

pub const DEBIAN_DISTRO: &str = "dotrs-debian";
pub const ALPINE_DISTRO: &str = "dotrs-alpine";
pub const DEBIAN_TARGET_DIR: &str = "/tmp/dotrs-gpu-target-glibc";
pub const ALPINE_TARGET_DIR: &str = "/tmp/dotrs-gpu-target-musl";

const REQUIRED_TARGETS: [&str; 3] = [
    "x86_64-pc-windows-msvc",
    "x86_64-unknown-uefi",
    "x86_64-unknown-none",
];

pub fn mask_user_profile(s: &str) -> String {
    if let Some(prof) = Environment::get_var("USERPROFILE")
        && !prof.is_empty()
    {
        if let Some(rest) = s.strip_prefix(&prof) {
            return format!("%USERPROFILE%{rest}");
        }
        let pl = prof.to_ascii_lowercase();
        let sl = s.to_ascii_lowercase();
        if sl.starts_with(&pl)
            && let Some(rest) = s.get(prof.len()..)
        {
            return format!("%USERPROFILE%{rest}");
        }
    }
    String::from(s)
}

pub fn wsl_run_sh(distro: &str, script: &str) -> Result<ProcessOutput, String> {
    ProcessStartInfo::new("wsl.exe")
        .env("WSL_UTF8", "1")
        .arg("-d")
        .arg(distro)
        .arg("--exec")
        .arg("sh")
        .arg("-lc")
        .arg(script)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("wsl.exe ({distro}) 起動失敗: {e}"))
}

fn wsl_run_root_sh(distro: &str, script: &str) -> Result<ProcessOutput, String> {
    ProcessStartInfo::new("wsl.exe")
        .env("WSL_UTF8", "1")
        .arg("-d")
        .arg(distro)
        .arg("-u")
        .arg("root")
        .arg("--exec")
        .arg("sh")
        .arg("-lc")
        .arg(script)
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("wsl.exe ({distro} root) 起動失敗: {e}"))
}

/// WSL 上の Mesa Lavapipe ICD JSON パスを検出します。
pub fn find_wsl_lavapipe_icd(distro: &str) -> Result<String, String> {
    let out = wsl_run_sh(distro, "ls /usr/share/vulkan/icd.d/lvp_icd*.json")?;
    if !out.success() {
        return Err(format!(
            "[{distro}] Lavapipe ICD 検出失敗: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let found = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
        .map(String::from)
        .unwrap_or_default();
    if found.is_empty() {
        return Err(format!(
            "[{distro}] /usr/share/vulkan/icd.d/lvp_icd*.json が見つかりません（`cargo setup-gpu` を実行してください）"
        ));
    }
    Ok(found)
}

/// `rustc --print sysroot` 配下の LLVM ツールパスを解決します。
pub fn resolve_llvm_tool(exe_name: &str) -> Result<PathBuf, String> {
    let out = ProcessStartInfo::new("rustc")
        .arg("--print")
        .arg("sysroot")
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("rustc sysroot 取得失敗: {e}"))?;
    if !out.success() {
        return Err(String::from("rustc --print sysroot が失敗しました"));
    }
    let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let candidate = PathBuf::from(sysroot)
        .join("lib")
        .join("rustlib")
        .join("x86_64-pc-windows-msvc")
        .join("bin")
        .join(exe_name);
    if File::exists(&candidate) {
        return Ok(candidate);
    }
    Err(format!(
        "{exe_name} が見つかりませんでした: {}",
        mask_user_profile(candidate.as_str())
    ))
}

/// Windows ターゲット・LLVM ツール・Vulkan ローダ、および WSL Debian/Alpine の
/// ヘッドレス Lavapipe を冪等に診断・セットアップします。
pub fn run_setup_gpu() -> Result<(), String> {
    Console::write_line("=== [setup-gpu] 3 環境＋クロスターゲット冪等セットアップ診断 ===");

    // 1. Windows Rust ターゲット確認
    let t_out = ProcessStartInfo::new("rustup")
        .arg("target")
        .arg("list")
        .arg("--installed")
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("rustup target list 失敗: {e}"))?;
    if !t_out.success() {
        return Err(String::from(
            "rustup target list --installed が失敗しました",
        ));
    }
    let installed_targets = String::from_utf8_lossy(&t_out.stdout);
    for target in REQUIRED_TARGETS {
        if installed_targets.lines().any(|l| l.trim() == target) {
            Console::write_line(&format!("  [OK (already installed)] target {target}"));
        } else {
            Console::write_line(&format!("  [INSTALL] rustup target add {target}"));
            let add = ProcessStartInfo::new("rustup")
                .arg("target")
                .arg("add")
                .arg(target)
                .stdin(Stdio::Null)
                .stdout(Stdio::Piped)
                .stderr(Stdio::Piped)
                .create_no_window(true)
                .output()
                .map_err(|e| format!("rustup target add {target} 失敗: {e}"))?;
            if !add.success() {
                return Err(format!(
                    "target {target} 追加失敗: {}",
                    String::from_utf8_lossy(&add.stderr)
                ));
            }
        }
    }

    // 2. llvm-tools 確認
    let c_out = ProcessStartInfo::new("rustup")
        .arg("component")
        .arg("list")
        .arg("--installed")
        .stdin(Stdio::Null)
        .stdout(Stdio::Piped)
        .stderr(Stdio::Piped)
        .create_no_window(true)
        .output()
        .map_err(|e| format!("rustup component list 失敗: {e}"))?;
    let installed_comps = String::from_utf8_lossy(&c_out.stdout);
    if installed_comps
        .lines()
        .any(|l| l.trim().starts_with("llvm-tools"))
    {
        Console::write_line("  [OK (already installed)] component llvm-tools");
    } else {
        Console::write_line("  [INSTALL] rustup component add llvm-tools");
        let add = ProcessStartInfo::new("rustup")
            .arg("component")
            .arg("add")
            .arg("llvm-tools")
            .stdin(Stdio::Null)
            .stdout(Stdio::Piped)
            .stderr(Stdio::Piped)
            .create_no_window(true)
            .output()
            .map_err(|e| format!("rustup component add llvm-tools 失敗: {e}"))?;
        if !add.success() {
            return Err(format!(
                "llvm-tools 追加失敗: {}",
                String::from_utf8_lossy(&add.stderr)
            ));
        }
    }

    // 3. Windows vulkan-1.dll 確認
    if File::exists("C:\\Windows\\System32\\vulkan-1.dll") {
        Console::write_line("  [OK] C:\\Windows\\System32\\vulkan-1.dll");
    } else {
        return Err(String::from(
            "C:\\Windows\\System32\\vulkan-1.dll が見つかりません",
        ));
    }

    // 4. WSL Debian ヘッドレス Lavapipe 確認（欠落時のみ apt-get）
    let deb_chk = wsl_run_sh(
        DEBIAN_DISTRO,
        "test -e /usr/lib/x86_64-linux-gnu/libvulkan.so.1 && ls /usr/share/vulkan/icd.d/lvp_icd*.json >/dev/null 2>&1",
    )?;
    if deb_chk.success() {
        let icd = find_wsl_lavapipe_icd(DEBIAN_DISTRO)?;
        Console::write_line(&format!(
            "  [OK (already installed)] {DEBIAN_DISTRO}: libvulkan.so.1 + {icd}"
        ));
    } else {
        Console::write_line(&format!(
            "  [INSTALL] {DEBIAN_DISTRO}: libvulkan1 + mesa-vulkan-drivers"
        ));
        let inst = wsl_run_root_sh(
            DEBIAN_DISTRO,
            "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers",
        )?;
        if !inst.success() {
            return Err(format!(
                "[{DEBIAN_DISTRO}] Lavapipe インストール失敗:\n{}",
                String::from_utf8_lossy(&inst.stderr)
            ));
        }
        let icd = find_wsl_lavapipe_icd(DEBIAN_DISTRO)?;
        Console::write_line(&format!("  [INSTALLED] {DEBIAN_DISTRO}: {icd}"));
    }

    // 5. WSL Alpine ヘッドレス Lavapipe 確認（欠落時のみ apk add）
    let alp_chk = wsl_run_sh(
        ALPINE_DISTRO,
        "test -e /usr/lib/libvulkan.so.1 && ls /usr/share/vulkan/icd.d/lvp_icd*.json >/dev/null 2>&1",
    )?;
    if alp_chk.success() {
        let icd = find_wsl_lavapipe_icd(ALPINE_DISTRO)?;
        Console::write_line(&format!(
            "  [OK (already installed)] {ALPINE_DISTRO}: libvulkan.so.1 + {icd}"
        ));
    } else {
        Console::write_line(&format!(
            "  [INSTALL] {ALPINE_DISTRO}: vulkan-loader + mesa-vulkan-swrast"
        ));
        let inst = wsl_run_root_sh(
            ALPINE_DISTRO,
            "apk add --no-cache vulkan-loader mesa-vulkan-swrast",
        )?;
        if !inst.success() {
            return Err(format!(
                "[{ALPINE_DISTRO}] Lavapipe インストール失敗:\n{}",
                String::from_utf8_lossy(&inst.stderr)
            ));
        }
        let icd = find_wsl_lavapipe_icd(ALPINE_DISTRO)?;
        Console::write_line(&format!("  [INSTALLED] {ALPINE_DISTRO}: {icd}"));
    }

    Console::write_line("=== [setup-gpu] 全 3 環境準備完了 ===");
    Ok(())
}
