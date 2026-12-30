use dotrs::System::Threading::Mutex;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types_ext::{PalExternalMemoryHandle, PalExternalMemoryHandleKind};
use crate::types_gfx::{PalGraphicsPipelineDesc, PalImageDesc, PalImageViewDesc, PalSamplerDesc};
use crate::types_wsi::{
    PalAcquireStatus, PalPresentStatus, PalSurfaceCapabilities, PalSwapchainDesc,
};

/// ベアメタル／UEFI 向けの独自 GPU ドライバ VTable です（オブジェクト安全・Rust ABI）。
///
/// 浮動小数点値の値渡しを一切含まず、`x86_64-unknown-none` の `+soft-float` 要件と完全互換です。
pub trait BareMetalGpuDriver: Send + Sync {
    /// アダプタ名称を返します。
    fn adapter_name(&self) -> &str;

    /// 指定サイズ・用途フラグでバッファを確保し、不透明ハンドルを返します。
    fn create_buffer(&self, size: u64, usage: u32) -> PalResult<u64>;

    /// バッファハンドルを解放します。
    fn destroy_buffer(&self, handle: u64) -> PalResult<()>;

    /// バッファ内の指定オフセットへバイト列を書き込みます。
    fn write_buffer(&self, handle: u64, offset: u64, data: &[u8]) -> PalResult<()>;

    /// バッファ内の指定オフセットからバイト列を読み出します。
    fn read_buffer(&self, handle: u64, offset: u64, out: &mut [u8]) -> PalResult<()>;

    /// 検証済み SPIR-V ワード列からシェーダモジュールを登録します。
    fn create_shader(&self, words: &[u32]) -> PalResult<u64>;

    /// シェーダモジュールハンドルを解放します。
    fn destroy_shader(&self, handle: u64) -> PalResult<()>;

    /// Compute ディスパッチを提出し、完了追跡チケットを返します。
    fn submit_compute(
        &self,
        shader: u64,
        buffers: &[u64],
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> PalResult<u64>;

    /// 指定チケットの完了を待機します。
    fn wait_ticket(&self, ticket: u64) -> PalResult<()>;

    /// Graphics / Dynamic Rendering をサポートするかを返します（既定 `false`）。
    fn supports_graphics(&self) -> bool {
        false
    }

    /// 画像リソースを作成し不透明ハンドルを返します。
    fn create_image(&self, _desc: &PalImageDesc) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Image 非対応です",
        ))
    }

    /// 画像リソースを破棄します。
    fn destroy_image(&self, _handle: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Image 非対応です",
        ))
    }

    /// 画像ビューを作成し不透明ハンドルを返します。
    fn create_image_view(&self, _desc: &PalImageViewDesc) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Image 非対応です",
        ))
    }

    /// 画像ビューを破棄します。
    fn destroy_image_view(&self, _handle: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Image 非対応です",
        ))
    }

    /// サンプラーを作成し不透明ハンドルを返します。
    fn create_sampler(&self, _desc: &PalSamplerDesc) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Sampler 非対応です",
        ))
    }

    /// サンプラーを破棄します。
    fn destroy_sampler(&self, _handle: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics/Sampler 非対応です",
        ))
    }

    /// Graphics パイプラインを作成し `(layout, pipeline)` を返します。
    fn create_graphics_pipeline(&self, _desc: &PalGraphicsPipelineDesc) -> PalResult<(u64, u64)> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics Pipeline 非対応です",
        ))
    }

    /// Graphics パイプラインを破棄します。
    fn destroy_graphics_pipeline(&self, _layout: u64, _pipeline: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Graphics Pipeline 非対応です",
        ))
    }

    /// Surface / Swapchain をサポートするかを返します（既定 `false`）。
    fn supports_surface(&self) -> bool {
        false
    }

    /// ベアメタル表示サーフェスを作成し不透明ハンドルを返します。
    fn create_surface(&self, _display_id: u32, _framebuffer_token: u64) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Surface 非対応です",
        ))
    }

    /// ベアメタル表示サーフェスを破棄します。
    fn destroy_surface(&self, _surface: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Surface 非対応です",
        ))
    }

    /// ベアメタル表示サーフェスの機能情報を返します。
    fn surface_capabilities(&self, _surface: u64) -> PalResult<PalSurfaceCapabilities> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Surface Capabilities 非対応です",
        ))
    }

    /// ベアメタル Swapchain を作成し `(swapchain, image_handles)` を返します。
    fn create_swapchain(&self, _desc: &PalSwapchainDesc) -> PalResult<(u64, alloc::vec::Vec<u64>)> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Swapchain 非対応です",
        ))
    }

    /// ベアメタル Swapchain を破棄します。
    fn destroy_swapchain(&self, _swapchain: u64) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Swapchain 非対応です",
        ))
    }

    /// ベアメタル Swapchain の次フレーム画像を取得します。
    fn acquire_next_image(&self, _swapchain: u64, _timeout_ns: u64) -> PalResult<PalAcquireStatus> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Swapchain Acquire 非対応です",
        ))
    }

    /// ベアメタル Swapchain の画像を提示します。
    fn present_image(&self, _swapchain: u64, _image_index: u32) -> PalResult<PalPresentStatus> {
        Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "この BareMetalGpuDriver は Swapchain Present 非対応です",
        ))
    }

    /// 外部共有メモリ（External Memory Interop）をサポートするかを返します（既定 `false`）。
    fn supports_external_memory(&self) -> bool {
        false
    }

    /// 外部共有 Export 可能バッファを作成し不透明ハンドルを返します。
    fn create_exportable_buffer(
        &self,
        _size: u64,
        _usage: u32,
        _kind: PalExternalMemoryHandleKind,
    ) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::ExternalMemoryNotSupported,
            "この BareMetalGpuDriver は外部共有メモリ非対応です",
        ))
    }

    /// 外部共有 Export 可能バッファからハンドルを取得します。
    fn export_buffer_memory(
        &self,
        _buffer: u64,
        _kind: PalExternalMemoryHandleKind,
    ) -> PalResult<PalExternalMemoryHandle> {
        Err(PalError::new(
            PalErrorKind::ExternalMemoryNotSupported,
            "この BareMetalGpuDriver は外部共有メモリ Export 非対応です",
        ))
    }

    /// 外部共有メモリハンドルからバッファをインポートします。
    fn import_external_buffer(
        &self,
        _size: u64,
        _usage: u32,
        _handle: PalExternalMemoryHandle,
    ) -> PalResult<u64> {
        Err(PalError::new(
            PalErrorKind::ExternalMemoryNotSupported,
            "この BareMetalGpuDriver は外部共有メモリ Import 非対応です",
        ))
    }

    /// 未消費の外部共有エクスポートハンドルを解放します。
    fn release_exported_external_handle(&self, _handle: PalExternalMemoryHandle) -> PalResult<()> {
        Err(PalError::new(
            PalErrorKind::ExternalMemoryNotSupported,
            "この BareMetalGpuDriver は外部共有メモリ解放非対応です",
        ))
    }
}

static REGISTERED_DRIVER: Mutex<Option<&'static dyn BareMetalGpuDriver>> = Mutex::new(None);

/// ベアメタル／独自 OS 向け GPU ドライバを登録します。
pub fn try_register_gpu_driver(driver: &'static dyn BareMetalGpuDriver) -> PalResult<()> {
    let mut slot = REGISTERED_DRIVER.lock();
    *slot = Some(driver);
    Ok(())
}

/// 登録済みのベアメタル GPU ドライバ参照を取得します。
pub fn registered_gpu_driver() -> Option<&'static dyn BareMetalGpuDriver> {
    let slot = REGISTERED_DRIVER.lock();
    *slot
}

/// 未登録時に標準の未対応プラットフォームエラーを生成する補助関数です。
pub fn driver_not_registered_error() -> PalError {
    PalError::new(
        PalErrorKind::UnsupportedPlatform,
        "BareMetalGpuDriver が登録されていません",
    )
}
