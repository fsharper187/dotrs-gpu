use dotrs::System::Threading::Mutex;

use crate::error::{PalError, PalErrorKind, PalResult};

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
