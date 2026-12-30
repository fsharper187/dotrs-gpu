use alloc::vec::Vec;

use crate::error::PalResult;
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use crate::error::{PalError, PalErrorKind};
use crate::session::{PalDevice, PalInstance};
use crate::types::PalCommand;
use crate::types_wsi::{
    PalAcquireStatus, PalPresentStatus, PalSurfaceCapabilities, PalSurfaceHandle, PalSwapchainDesc,
};

impl PalInstance {
    /// OS サーフェスを作成し不透明ハンドルを返します。
    pub fn try_create_surface(&self, handle: PalSurfaceHandle) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_surface(handle)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = handle;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "このターゲットでは Vulkan サーフェスは利用できません",
            ))
        }
    }

    /// OS サーフェスを破棄します。
    pub fn destroy_surface(&self, surface: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_surface(surface);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = surface;
    }

    /// 指定アダプタが対象サーフェスへ Present 可能かを返します。
    pub fn can_adapter_present(&self, adapter_index: usize, surface: u64) -> PalResult<bool> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.can_adapter_present(adapter_index, surface)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (adapter_index, surface);
            Ok(false)
        }
    }

    /// 指定サーフェスと互換性のある論理デバイスを作成します。
    pub fn try_create_device_for_surface(
        &self,
        adapter_index: usize,
        surface: Option<u64>,
    ) -> PalResult<PalDevice> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            Ok(PalDevice {
                inner: self
                    .inner
                    .create_device_for_surface(adapter_index, surface)?,
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (adapter_index, surface);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "このターゲットでは Vulkan デバイス作成は利用できません",
            ))
        }
    }
}

impl PalDevice {
    /// サーフェス機能・フォーマット・PresentMode 一覧を取得します。
    pub fn surface_capabilities(&self, surface: u64) -> PalResult<PalSurfaceCapabilities> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.surface_capabilities(surface)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = surface;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Swapchain を作成し `(swapchain, image_handles)` を返します。
    pub fn create_swapchain(&self, desc: &PalSwapchainDesc) -> PalResult<(u64, Vec<u64>)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_swapchain(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Swapchain を破棄します。
    pub fn destroy_swapchain(&self, swapchain: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_swapchain(swapchain);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = swapchain;
    }

    /// Binary Semaphore を作成します。
    pub fn create_binary_semaphore(&self) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_binary_semaphore()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Binary Semaphore を破棄します。
    pub fn destroy_binary_semaphore(&self, sem: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_binary_semaphore(sem);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = sem;
    }

    /// Swapchain から次フレーム画像を取得します。
    pub fn acquire_next_image(
        &self,
        swapchain: u64,
        timeout_ns: u64,
        acquire_sem: u64,
    ) -> PalResult<PalAcquireStatus> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .acquire_next_image(swapchain, timeout_ns, acquire_sem)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (swapchain, timeout_ns, acquire_sem);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 2 階層 Binary＋Timeline セマフォ同期でコマンド提出と Present を一括実行します。
    pub fn submit_and_present(
        &self,
        commands: &[PalCommand],
        acquire_sem: u64,
        present_sem: u64,
        swapchain: u64,
        image_index: u32,
    ) -> PalResult<(u64, PalPresentStatus)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.submit_and_present(
                commands,
                acquire_sem,
                present_sem,
                swapchain,
                image_index,
            )
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (commands, acquire_sem, present_sem, swapchain, image_index);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 中断された Acquired フレームの Signaled Binary Semaphore を安全に消費します。
    pub fn consume_acquire_semaphore(&self, acquire_sem: u64) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.consume_acquire_semaphore(acquire_sem)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = acquire_sem;
            Ok(0)
        }
    }
}
