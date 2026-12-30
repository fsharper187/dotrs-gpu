use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types_wsi::PalSurfaceHandle;

#[cfg(target_os = "windows")]
mod inner {
    use alloc::format;
    use alloc::vec::Vec;
    use core::ffi::c_void;
    use core::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::dynlib::DynamicLibrary;

    const WS_POPUP: u32 = 0x8000_0000;
    const CS_VREDRAW: u32 = 0x0001;
    const CS_HREDRAW: u32 = 0x0002;
    const CS_OWNDC: u32 = 0x0020;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;

    static CLASS_SEQ: AtomicU32 = AtomicU32::new(1);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
    }

    type PfnDefWindowProcW = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;
    type PfnRegisterClassExW = unsafe extern "system" fn(*const WndClassExW) -> u16;
    type PfnUnregisterClassW = unsafe extern "system" fn(*const u16, *mut c_void) -> i32;
    type PfnCreateWindowExW = unsafe extern "system" fn(
        u32,
        *const u16,
        *const u16,
        u32,
        i32,
        i32,
        i32,
        i32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> *mut c_void;
    type PfnDestroyWindow = unsafe extern "system" fn(*mut c_void) -> i32;
    type PfnSetWindowPos =
        unsafe extern "system" fn(*mut c_void, *mut c_void, i32, i32, i32, i32, u32) -> i32;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct WndClassExW {
        cbSize: u32,
        style: u32,
        lpfnWndProc: PfnDefWindowProcW,
        cbClsExtra: i32,
        cbWndExtra: i32,
        hInstance: *mut c_void,
        hIcon: *mut c_void,
        hCursor: *mut c_void,
        hbrBackground: *mut c_void,
        lpszMenuName: *const u16,
        lpszClassName: *const u16,
        hIconSm: *mut c_void,
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        let mut out: Vec<u16> = s.encode_utf16().collect();
        out.push(0);
        out
    }

    fn load_user32_fn<T>(lib: &DynamicLibrary, name: &[u8]) -> PalResult<T> {
        let raw = lib.symbol_raw(name).ok_or_else(|| {
            let sym = core::str::from_utf8(name).unwrap_or("?");
            PalError::new(
                PalErrorKind::SymbolMissing,
                format!("user32.dll 関数が解決できませんでした: {sym}"),
            )
        })?;
        // SAFETY: 呼び出し元がシンボル名に対応する正確な関数ポインタ型 T を指定する。
        Ok(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&raw) })
    }

    /// テスト専用の動的ロード非表示 Win32 `HWND` ラッパーです（静的リンク 0 件）。
    pub struct HiddenWin32Window {
        user32: DynamicLibrary,
        destroy_window: PfnDestroyWindow,
        unregister_class_w: PfnUnregisterClassW,
        set_window_pos: PfnSetWindowPos,
        hinstance: *mut c_void,
        hwnd: *mut c_void,
        class_name_w: Vec<u16>,
    }

    // テストプローブ HWND は作成・リサイズ・破棄が直列管理される整数ハンドルである。
    unsafe impl Send for HiddenWin32Window {}
    unsafe impl Sync for HiddenWin32Window {}

    impl HiddenWin32Window {
        pub fn try_create(width: u32, height: u32) -> PalResult<Self> {
            let w = i32::try_from(width.max(1)).unwrap_or(1);
            let h = i32::try_from(height.max(1)).unwrap_or(1);
            let user32 = DynamicLibrary::load_system_win32("user32.dll")?;
            let def_window_proc_w: PfnDefWindowProcW =
                load_user32_fn(&user32, b"DefWindowProcW\0")?;
            let register_class_ex_w: PfnRegisterClassExW =
                load_user32_fn(&user32, b"RegisterClassExW\0")?;
            let unregister_class_w: PfnUnregisterClassW =
                load_user32_fn(&user32, b"UnregisterClassW\0")?;
            let create_window_ex_w: PfnCreateWindowExW =
                load_user32_fn(&user32, b"CreateWindowExW\0")?;
            let destroy_window: PfnDestroyWindow = load_user32_fn(&user32, b"DestroyWindow\0")?;
            let set_window_pos: PfnSetWindowPos = load_user32_fn(&user32, b"SetWindowPos\0")?;

            let hinstance = unsafe { GetModuleHandleW(core::ptr::null()) };
            if hinstance.is_null() {
                return Err(PalError::new(
                    PalErrorKind::BackendFailure,
                    "GetModuleHandleW(null) に失敗しました",
                ));
            }
            let seq = CLASS_SEQ.fetch_add(1, Ordering::Relaxed);
            let class_name_w = to_wide_nul(&format!("DotrsGpuHiddenTestWnd_{seq}"));
            let title_w = to_wide_nul("dotrs-gpu-hidden-probe");

            let wc = WndClassExW {
                cbSize: core::mem::size_of::<WndClassExW>() as u32,
                style: CS_VREDRAW | CS_HREDRAW | CS_OWNDC,
                lpfnWndProc: def_window_proc_w,
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinstance,
                hIcon: core::ptr::null_mut(),
                hCursor: core::ptr::null_mut(),
                hbrBackground: core::ptr::null_mut(),
                lpszMenuName: core::ptr::null(),
                lpszClassName: class_name_w.as_ptr(),
                hIconSm: core::ptr::null_mut(),
            };
            let atom = unsafe { register_class_ex_w(&wc) };
            if atom == 0 {
                return Err(PalError::new(
                    PalErrorKind::BackendFailure,
                    "RegisterClassExW に失敗しました",
                ));
            }

            // WS_VISIBLE を一切付与せず画面・タスクバーに表示しない非表示 HWND をプライマリ領域内に生成する。
            let hwnd = unsafe {
                create_window_ex_w(
                    0,
                    class_name_w.as_ptr(),
                    title_w.as_ptr(),
                    WS_POPUP,
                    100,
                    100,
                    w,
                    h,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    hinstance,
                    core::ptr::null_mut(),
                )
            };
            if hwnd.is_null() {
                unsafe {
                    let _ = unregister_class_w(class_name_w.as_ptr(), hinstance);
                }
                return Err(PalError::new(
                    PalErrorKind::BackendFailure,
                    "CreateWindowExW (非表示) に失敗しました",
                ));
            }

            Ok(Self {
                user32,
                destroy_window,
                unregister_class_w,
                set_window_pos,
                hinstance,
                hwnd,
                class_name_w,
            })
        }

        pub fn surface_handle(&self) -> PalSurfaceHandle {
            PalSurfaceHandle::Win32 {
                hinstance: self.hinstance as usize,
                hwnd: self.hwnd as usize,
            }
        }

        pub fn try_resize(&mut self, width: u32, height: u32) -> PalResult<()> {
            let flags = if width == 0 || height == 0 {
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOSIZE
            } else {
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE
            };
            let w = i32::try_from(width.max(1)).unwrap_or(1);
            let h = i32::try_from(height.max(1)).unwrap_or(1);
            let ok = unsafe {
                (self.set_window_pos)(self.hwnd, core::ptr::null_mut(), 0, 0, w, h, flags)
            };
            if ok == 0 {
                return Err(PalError::new(
                    PalErrorKind::BackendFailure,
                    "非表示テスト HWND の SetWindowPos リサイズに失敗しました",
                ));
            }
            Ok(())
        }
    }

    impl Drop for HiddenWin32Window {
        fn drop(&mut self) {
            if !self.hwnd.is_null() {
                unsafe {
                    let _ = (self.destroy_window)(self.hwnd);
                }
                self.hwnd = core::ptr::null_mut();
            }
            if !self.hinstance.is_null() && !self.class_name_w.is_empty() {
                unsafe {
                    let _ = (self.unregister_class_w)(self.class_name_w.as_ptr(), self.hinstance);
                }
            }
            let _ = &self.user32;
        }
    }
}

/// テスト専用の動的ロード非表示ウィンドウターゲットです（Windows 以外では `Err`）。
pub struct PalHiddenTestWindow {
    #[cfg(target_os = "windows")]
    inner: inner::HiddenWin32Window,
}

impl PalHiddenTestWindow {
    /// 明示呼び出し時のみ `user32.dll` を動的ロードして非表示 `HWND` を作成します。
    pub fn try_create(width: u32, height: u32) -> PalResult<Self> {
        #[cfg(target_os = "windows")]
        {
            Ok(Self {
                inner: inner::HiddenWin32Window::try_create(width, height)?,
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (width, height);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非表示 Win32 テストウィンドウプローブは Windows 専用です",
            ))
        }
    }

    /// サーフェス生成用の整数ハンドルを返します。
    pub fn surface_handle(&self) -> PalSurfaceHandle {
        #[cfg(target_os = "windows")]
        {
            self.inner.surface_handle()
        }
        #[cfg(not(target_os = "windows"))]
        {
            PalSurfaceHandle::Headless
        }
    }

    /// 非表示ウィンドウのクライアントサイズを変更します。
    pub fn try_resize(&mut self, width: u32, height: u32) -> PalResult<()> {
        #[cfg(target_os = "windows")]
        {
            self.inner.try_resize(width, height)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (width, height);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非表示 Win32 テストウィンドウプローブは Windows 専用です",
            ))
        }
    }
}
