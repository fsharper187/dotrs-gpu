use alloc::format;
use alloc::vec::Vec;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};

#[cfg(target_os = "windows")]
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(target_os = "linux")]
const RTLD_NOW: i32 = 2;
#[cfg(target_os = "linux")]
const RTLD_LOCAL: i32 = 0;

#[cfg(target_os = "linux")]
#[link(name = "c")]
unsafe extern "C" {
    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

/// OS 動的共有ライブラリ（DLL / `.so`）の RAII ラッパーです。
pub struct DynamicLibrary {
    handle: *mut c_void,
}

// OS の動的ライブラリハンドルはロード後に複数スレッドからシンボル照会できる。
unsafe impl Send for DynamicLibrary {}
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    /// 既定システムローダまたはカスタムパスから Vulkan ローダを動的ロードします。
    pub fn load_vulkan(custom_path: Option<&str>) -> PalResult<Self> {
        #[cfg(target_os = "windows")]
        {
            match custom_path {
                Some(path) => Self::load_windows(path, 0),
                None => Self::load_windows("vulkan-1.dll", LOAD_LIBRARY_SEARCH_SYSTEM32),
            }
        }
        #[cfg(target_os = "linux")]
        {
            let target = custom_path.unwrap_or("libvulkan.so.1");
            Self::load_linux(target)
        }
    }

    /// Windows System32 から指定システム DLL を動的ロードします（明示テストプローブ等）。
    #[cfg(target_os = "windows")]
    pub fn load_system_win32(dll_name: &str) -> PalResult<Self> {
        Self::load_windows(dll_name, LOAD_LIBRARY_SEARCH_SYSTEM32)
    }

    #[cfg(target_os = "windows")]
    fn load_windows(path: &str, flags: u32) -> PalResult<Self> {
        if path.is_empty() || path.contains('\0') {
            return Err(PalError::new(
                PalErrorKind::LoaderNotFound,
                "Vulkan ローダパスが不正です",
            ));
        }
        let mut wide: Vec<u16> = path.encode_utf16().collect();
        wide.push(0);
        let handle = unsafe { LoadLibraryExW(wide.as_ptr(), core::ptr::null_mut(), flags) };
        if handle.is_null() {
            return Err(PalError::new(
                PalErrorKind::LoaderNotFound,
                format!("Vulkan ローダを読み込めませんでした: {path}"),
            ));
        }
        Ok(Self { handle })
    }

    #[cfg(target_os = "linux")]
    fn load_linux(path: &str) -> PalResult<Self> {
        if path.is_empty() || path.contains('\0') {
            return Err(PalError::new(
                PalErrorKind::LoaderNotFound,
                "Vulkan ローダパスが不正です",
            ));
        }
        let mut c_path: Vec<u8> = Vec::with_capacity(path.len().saturating_add(1));
        c_path.extend_from_slice(path.as_bytes());
        c_path.push(0);
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(PalError::new(
                PalErrorKind::LoaderNotFound,
                format!("Vulkan ローダを読み込めませんでした: {path}"),
            ));
        }
        Ok(Self { handle })
    }

    /// NUL 終端済み ASCII シンボル名から関数アドレスを解決します。
    pub fn symbol_raw(&self, name_with_nul: &[u8]) -> Option<*mut c_void> {
        if name_with_nul.is_empty() || name_with_nul.last() != Some(&0) {
            return None;
        }
        #[cfg(target_os = "windows")]
        let ptr = unsafe { GetProcAddress(self.handle, name_with_nul.as_ptr()) };
        #[cfg(target_os = "linux")]
        let ptr = unsafe { dlsym(self.handle, name_with_nul.as_ptr()) };
        if ptr.is_null() { None } else { Some(ptr) }
    }
}

impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            #[cfg(target_os = "windows")]
            unsafe {
                let _ = FreeLibrary(self.handle);
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = core::ptr::null_mut();
        }
    }
}
