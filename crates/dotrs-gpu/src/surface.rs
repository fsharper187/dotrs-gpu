use alloc::vec::Vec;

use dotrs_gpu_pal::{
    PalCompositeAlphaFlags, PalFormat, PalHiddenTestWindow, PalPresentMode, PalSurfaceCapabilities,
    PalSurfaceHandle,
};

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{SurfaceId, SwapchainId, TextureId, TextureViewId};
use crate::render_types::TextureFormat;
use crate::texture::TextureUsage;

/// OS 非依存の整数ベースウィンドウサーフェスハンドル記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceHandle {
    Win32 {
        hinstance: usize,
        hwnd: usize,
    },
    Xcb {
        connection: usize,
        window: u32,
    },
    Wayland {
        display: usize,
        surface: usize,
    },
    Headless,
    BareMetal {
        display_id: u32,
        framebuffer_token: u64,
    },
}

impl SurfaceHandle {
    /// FFI 突入前にゼロ値ハンドルを検査し `InvalidSurfaceHandle` で遮断します。
    pub fn validate(&self) -> GpuResult<()> {
        match *self {
            Self::Win32 { hinstance, hwnd } if hinstance == 0 || hwnd == 0 => Err(GpuError::new(
                GpuErrorKind::InvalidSurfaceHandle,
                "Win32 SurfaceHandle の hinstance または hwnd が 0 です",
            )),
            Self::Xcb { connection, window } if connection == 0 || window == 0 => {
                Err(GpuError::new(
                    GpuErrorKind::InvalidSurfaceHandle,
                    "XCB SurfaceHandle の connection または window が 0 です",
                ))
            }
            Self::Wayland { display, surface } if display == 0 || surface == 0 => {
                Err(GpuError::new(
                    GpuErrorKind::InvalidSurfaceHandle,
                    "Wayland SurfaceHandle の display または surface が 0 です",
                ))
            }
            _ => Ok(()),
        }
    }

    pub(crate) const fn to_pal(self) -> PalSurfaceHandle {
        match self {
            Self::Win32 { hinstance, hwnd } => PalSurfaceHandle::Win32 { hinstance, hwnd },
            Self::Xcb { connection, window } => PalSurfaceHandle::Xcb { connection, window },
            Self::Wayland { display, surface } => PalSurfaceHandle::Wayland { display, surface },
            Self::Headless => PalSurfaceHandle::Headless,
            Self::BareMetal {
                display_id,
                framebuffer_token,
            } => PalSurfaceHandle::BareMetal {
                display_id,
                framebuffer_token,
            },
        }
    }

    pub(crate) const fn from_pal(p: PalSurfaceHandle) -> Self {
        match p {
            PalSurfaceHandle::Win32 { hinstance, hwnd } => Self::Win32 { hinstance, hwnd },
            PalSurfaceHandle::Xcb { connection, window } => Self::Xcb { connection, window },
            PalSurfaceHandle::Wayland { display, surface } => Self::Wayland { display, surface },
            PalSurfaceHandle::Headless => Self::Headless,
            PalSurfaceHandle::BareMetal {
                display_id,
                framebuffer_token,
            } => Self::BareMetal {
                display_id,
                framebuffer_token,
            },
        }
    }
}

/// サーフェス生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceDescriptor {
    pub handle: SurfaceHandle,
}

impl SurfaceDescriptor {
    /// 指定ハンドルからサーフェス記述子を生成します。
    pub const fn new(handle: SurfaceHandle) -> Self {
        Self { handle }
    }
}

/// Swapchain 提示モードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresentMode {
    Immediate,
    Mailbox,
    Fifo,
    FifoRelaxed,
}

impl PresentMode {
    pub(crate) const fn to_pal(self) -> PalPresentMode {
        match self {
            Self::Immediate => PalPresentMode::Immediate,
            Self::Mailbox => PalPresentMode::Mailbox,
            Self::Fifo => PalPresentMode::Fifo,
            Self::FifoRelaxed => PalPresentMode::FifoRelaxed,
        }
    }

    pub(crate) const fn from_pal(p: PalPresentMode) -> Self {
        match p {
            PalPresentMode::Immediate => Self::Immediate,
            PalPresentMode::Mailbox => Self::Mailbox,
            PalPresentMode::Fifo => Self::Fifo,
            PalPresentMode::FifoRelaxed => Self::FifoRelaxed,
        }
    }
}

/// Swapchain 合成アルファモードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompositeAlpha {
    Opaque,
    PreMultiplied,
    PostMultiplied,
    Inherit,
}

impl CompositeAlpha {
    pub(crate) const fn bit(self) -> u32 {
        match self {
            Self::Opaque => PalCompositeAlphaFlags::OPAQUE,
            Self::PreMultiplied => PalCompositeAlphaFlags::PRE_MULTIPLIED,
            Self::PostMultiplied => PalCompositeAlphaFlags::POST_MULTIPLIED,
            Self::Inherit => PalCompositeAlphaFlags::INHERIT,
        }
    }
}

/// サーフェス対応合成アルファビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct CompositeAlphaFlags(pub u32);

impl CompositeAlphaFlags {
    pub const OPAQUE: Self = Self(PalCompositeAlphaFlags::OPAQUE);
    pub const PRE_MULTIPLIED: Self = Self(PalCompositeAlphaFlags::PRE_MULTIPLIED);
    pub const POST_MULTIPLIED: Self = Self(PalCompositeAlphaFlags::POST_MULTIPLIED);
    pub const INHERIT: Self = Self(PalCompositeAlphaFlags::INHERIT);

    /// 指定モードが含まれているかを返します。
    pub const fn contains(self, mode: CompositeAlpha) -> bool {
        (self.0 & mode.bit()) == mode.bit()
    }
}

/// Swapchain フォーマット選択方針です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceFormatPreference {
    SrgbPreferred,
    LinearPreferred,
    Exact(TextureFormat),
}

/// サーフェス機能・対応フォーマット・制約情報です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceCapabilities {
    pub formats: Vec<TextureFormat>,
    pub present_modes: Vec<PresentMode>,
    pub min_image_count: u32,
    pub max_image_count: Option<u32>,
    pub current_extent: Option<(u32, u32)>,
    pub min_extent: (u32, u32),
    pub max_extent: (u32, u32),
    pub supported_usage: TextureUsage,
    pub supported_composite_alpha: CompositeAlphaFlags,
}

impl SurfaceCapabilities {
    pub(crate) fn from_pal(p: &PalSurfaceCapabilities) -> Self {
        let mut formats = Vec::new();
        for sf in &p.formats {
            if let Some(tf) = pal_format_to_texture(sf.format)
                && !formats.contains(&tf)
            {
                formats.push(tf);
            }
        }
        let present_modes = p
            .present_modes
            .iter()
            .copied()
            .map(PresentMode::from_pal)
            .collect();
        let max_image_count = if p.max_image_count == 0 {
            None
        } else {
            Some(p.max_image_count)
        };
        let cw = p.current_extent.first().copied().unwrap_or(0);
        let ch = p.current_extent.get(1).copied().unwrap_or(0);
        let current_extent = if cw == u32::MAX || ch == u32::MAX {
            None
        } else {
            Some((cw, ch))
        };
        let min_extent = (
            p.min_extent.first().copied().unwrap_or(1),
            p.min_extent.get(1).copied().unwrap_or(1),
        );
        let max_extent = (
            p.max_extent.first().copied().unwrap_or(16_384),
            p.max_extent.get(1).copied().unwrap_or(16_384),
        );
        let mut usage = TextureUsage(0);
        if p.supported_usage
            .contains(dotrs_gpu_pal::PalImageUsage::TRANSFER_SRC)
        {
            usage = usage.union(TextureUsage::COPY_SRC);
        }
        if p.supported_usage
            .contains(dotrs_gpu_pal::PalImageUsage::TRANSFER_DST)
        {
            usage = usage.union(TextureUsage::COPY_DST);
        }
        if p.supported_usage
            .contains(dotrs_gpu_pal::PalImageUsage::SAMPLED)
        {
            usage = usage.union(TextureUsage::TEXTURE_BINDING);
        }
        if p.supported_usage
            .contains(dotrs_gpu_pal::PalImageUsage::STORAGE)
        {
            usage = usage.union(TextureUsage::STORAGE_BINDING);
        }
        if p.supported_usage
            .contains(dotrs_gpu_pal::PalImageUsage::COLOR_ATTACHMENT)
        {
            usage = usage.union(TextureUsage::RENDER_ATTACHMENT);
        }
        Self {
            formats,
            present_modes,
            min_image_count: p.min_image_count,
            max_image_count,
            current_extent,
            min_extent,
            max_extent,
            supported_usage: usage,
            supported_composite_alpha: CompositeAlphaFlags(p.supported_composite_alpha.0),
        }
    }
}

pub(crate) fn pal_format_to_texture(fmt: PalFormat) -> Option<TextureFormat> {
    match fmt {
        PalFormat::R8Unorm => Some(TextureFormat::R8Unorm),
        PalFormat::Rg8Unorm => Some(TextureFormat::Rg8Unorm),
        PalFormat::Rgba8Unorm => Some(TextureFormat::Rgba8Unorm),
        PalFormat::Rgba8UnormSrgb => Some(TextureFormat::Rgba8UnormSrgb),
        PalFormat::Bgra8Unorm => Some(TextureFormat::Bgra8Unorm),
        PalFormat::Bgra8UnormSrgb => Some(TextureFormat::Bgra8UnormSrgb),
        PalFormat::R16Unorm => Some(TextureFormat::R16Unorm),
        PalFormat::Rg16Unorm => Some(TextureFormat::Rg16Unorm),
        PalFormat::Rgba16Unorm => Some(TextureFormat::Rgba16Unorm),
        PalFormat::R16Float => Some(TextureFormat::R16Float),
        PalFormat::Rg16Float => Some(TextureFormat::Rg16Float),
        PalFormat::Rgba16Float => Some(TextureFormat::Rgba16Float),
        PalFormat::R11G11B10Float => Some(TextureFormat::R11G11B10Float),
        PalFormat::R32Uint => Some(TextureFormat::R32Uint),
        PalFormat::Rg32Uint => Some(TextureFormat::Rg32Uint),
        PalFormat::Rgba32Uint => Some(TextureFormat::Rgba32Uint),
        PalFormat::R32Sint => Some(TextureFormat::R32Sint),
        PalFormat::R32Float => Some(TextureFormat::R32Float),
        PalFormat::Rg32Float => Some(TextureFormat::Rg32Float),
        PalFormat::Rgba32Float => Some(TextureFormat::Rgba32Float),
        _ => None,
    }
}

/// Swapchain 作成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainDescriptor {
    pub surface: SurfaceId,
    pub width: u32,
    pub height: u32,
    pub format_preference: SurfaceFormatPreference,
    pub present_mode: PresentMode,
    pub desired_image_count: u32,
    pub frames_in_flight: u32,
    pub extra_usage: TextureUsage,
    pub composite_alpha: CompositeAlpha,
}

impl SwapchainDescriptor {
    /// 既定構成（`LinearPreferred`, `Fifo`, 画像 3 枚, `frames_in_flight = 2`, `Opaque`）の記述子を生成します。
    pub const fn new(surface: SurfaceId, width: u32, height: u32) -> Self {
        Self {
            surface,
            width,
            height,
            format_preference: SurfaceFormatPreference::LinearPreferred,
            present_mode: PresentMode::Fifo,
            desired_image_count: 3,
            frames_in_flight: 2,
            extra_usage: TextureUsage(0),
            composite_alpha: CompositeAlpha::Opaque,
        }
    }

    pub const fn with_format_preference(mut self, pref: SurfaceFormatPreference) -> Self {
        self.format_preference = pref;
        self
    }

    pub const fn with_present_mode(mut self, mode: PresentMode) -> Self {
        self.present_mode = mode;
        self
    }

    pub const fn with_desired_image_count(mut self, count: u32) -> Self {
        self.desired_image_count = count;
        self
    }

    pub const fn with_frames_in_flight(mut self, frames: u32) -> Self {
        self.frames_in_flight = frames;
        self
    }

    pub const fn with_extra_usage(mut self, usage: TextureUsage) -> Self {
        self.extra_usage = usage;
        self
    }

    pub const fn with_composite_alpha(mut self, alpha: CompositeAlpha) -> Self {
        self.composite_alpha = alpha;
        self
    }
}

/// 取得済み Swapchain フレーム情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainFrame {
    pub swapchain: SwapchainId,
    pub texture: TextureId,
    pub view: TextureViewId,
    pub image_index: u32,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub suboptimal: bool,
    pub(crate) epoch: u64,
    pub(crate) frame_slot: u32,
}

/// `try_acquire_next_frame` の戻り値状態です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireOutcome {
    Acquired(SwapchainFrame),
    Timeout,
    OutOfDate,
    Minimized,
}

/// `try_submit_and_present` の提示結果状態です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    Suboptimal,
    OutOfDate,
}

/// `try_reconfigure_swapchain` の再構成結果状態です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconfigureOutcome {
    Ready {
        width: u32,
        height: u32,
        format: TextureFormat,
    },
    Minimized,
}

/// `MockBackend` 用の次回 Acquire / Present 異常状態注入種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MockSwapchainStatus {
    AcquireOutOfDate,
    AcquireSuboptimal,
    PresentOutOfDate,
    PresentSuboptimal,
}

/// テスト専用の動的ロード非表示オフスクリーンウィンドウターゲットです。
pub struct HiddenTestSurfaceTarget {
    inner: PalHiddenTestWindow,
}

impl HiddenTestSurfaceTarget {
    /// Windows では `user32.dll` を実行時動的ロードして非表示 `HWND` を生成します。
    /// 非 Windows 環境では `Err(UnsupportedPlatform)` を返します。
    pub fn try_create(width: u32, height: u32) -> GpuResult<Self> {
        Ok(Self {
            inner: PalHiddenTestWindow::try_create(width, height)?,
        })
    }

    /// `Instance::try_create_surface` へ渡せる整数サーフェスハンドルを返します。
    pub fn surface_handle(&self) -> SurfaceHandle {
        SurfaceHandle::from_pal(self.inner.surface_handle())
    }

    /// 非表示ウィンドウのクライアントサイズを変更します。
    pub fn try_resize(&mut self, width: u32, height: u32) -> GpuResult<()> {
        Ok(self.inner.try_resize(width, height)?)
    }
}
