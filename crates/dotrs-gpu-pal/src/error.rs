use alloc::string::String;
use core::fmt;

/// PAL 層のエラー分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalErrorKind {
    LoaderNotFound,
    SymbolMissing,
    UnsupportedApiVersion,
    NoSuitableAdapter,
    OutOfMemory,
    DeviceLost,
    OutOfBounds,
    InvalidInput,
    FeatureNotSupported,
    SurfaceNotSupported,
    SurfaceLost,
    ExternalMemoryNotSupported,
    InvalidExternalHandle,
    BackendFailure,
    UnsupportedPlatform,
}

/// PAL 層のエラー型です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PalError {
    kind: PalErrorKind,
    code: i32,
    message: String,
}

/// PAL 層の共通戻り値型です。
pub type PalResult<T> = Result<T, PalError>;

impl PalError {
    /// エラー分類とメッセージから `PalError` を生成します。
    pub fn new(kind: PalErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            code: 0,
            message: message.into(),
        }
    }

    /// 数値コード付きで `PalError` を生成します。
    pub fn with_code(kind: PalErrorKind, code: i32, message: impl Into<String>) -> Self {
        Self {
            kind,
            code,
            message: message.into(),
        }
    }

    /// エラー分類を返します。
    pub const fn kind(&self) -> PalErrorKind {
        self.kind
    }

    /// バックエンド固有の数値エラーコードを返します。
    pub const fn code(&self) -> i32 {
        self.code
    }

    /// 日本語エラーメッセージを返します。
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for PalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.code != 0 {
            write!(f, "{} (code={})", self.message, self.code)
        } else {
            f.write_str(&self.message)
        }
    }
}
