use alloc::string::String;
use core::fmt;

use dotrs_gpu_pal::{PalError, PalErrorKind};

/// GPU 抽象層のエラー分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuErrorKind {
    LoaderNotFound,
    UnsupportedApiVersion,
    NoSuitableAdapter,
    UnsupportedPlatform,
    FeatureNotSupported,
    SurfaceNotSupported,
    SurfaceLost,
    InvalidSurfaceHandle,
    SwapchainOwnedResource,
    SwapchainFrameAlreadyAcquired,
    InvalidSwapchainFrame,
    InvalidTextureLayout,
    BindlessSlotOutOfBounds,
    BindlessCapacityExceeded,
    InvalidPipelineCache,
    InvalidExternalHandle,
    ExternalMemoryNotSupported,
    InvalidHandle,
    StaleHandle,
    OutOfBounds,
    InvalidSpirv,
    InvalidDescriptor,
    InvalidCommandState,
    OutOfMemory,
    DeviceLost,
    BackendError,
}

/// GPU 抽象層のエラー型です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuError {
    kind: GpuErrorKind,
    message: String,
}

/// GPU 抽象層の共通戻り値型です。
pub type GpuResult<T> = Result<T, GpuError>;

impl GpuError {
    /// エラー分類とメッセージから `GpuError` を生成します。
    pub fn new(kind: GpuErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// エラー分類を返します。
    pub const fn kind(&self) -> GpuErrorKind {
        self.kind
    }

    /// 日本語エラーメッセージを返します。
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<PalError> for GpuError {
    fn from(err: PalError) -> Self {
        let kind = match err.kind() {
            PalErrorKind::LoaderNotFound | PalErrorKind::SymbolMissing => {
                GpuErrorKind::LoaderNotFound
            }
            PalErrorKind::UnsupportedApiVersion => GpuErrorKind::UnsupportedApiVersion,
            PalErrorKind::NoSuitableAdapter => GpuErrorKind::NoSuitableAdapter,
            PalErrorKind::OutOfMemory => GpuErrorKind::OutOfMemory,
            PalErrorKind::DeviceLost => GpuErrorKind::DeviceLost,
            PalErrorKind::OutOfBounds => GpuErrorKind::OutOfBounds,
            PalErrorKind::InvalidInput => GpuErrorKind::InvalidDescriptor,
            PalErrorKind::FeatureNotSupported => GpuErrorKind::FeatureNotSupported,
            PalErrorKind::SurfaceNotSupported => GpuErrorKind::SurfaceNotSupported,
            PalErrorKind::SurfaceLost => GpuErrorKind::SurfaceLost,
            PalErrorKind::ExternalMemoryNotSupported => GpuErrorKind::ExternalMemoryNotSupported,
            PalErrorKind::InvalidExternalHandle => GpuErrorKind::InvalidExternalHandle,
            PalErrorKind::UnsupportedPlatform => GpuErrorKind::UnsupportedPlatform,
            PalErrorKind::BackendFailure => GpuErrorKind::BackendError,
        };
        Self::new(kind, alloc::format!("{err}"))
    }
}
