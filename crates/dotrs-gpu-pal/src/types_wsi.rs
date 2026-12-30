use alloc::vec::Vec;

use crate::types_gfx::{PalFormat, PalImageUsage};

/// OS 非依存のサーフェスハンドル記述子です（浮動小数点ゼロ、`+soft-float` 互換）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalSurfaceHandle {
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

/// Swapchain 提示モードです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PalPresentMode {
    Immediate,
    Mailbox,
    Fifo,
    FifoRelaxed,
}

/// Swapchain 合成アルファビットフラグです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PalCompositeAlphaFlags(pub u32);

impl PalCompositeAlphaFlags {
    pub const OPAQUE: u32 = 0x01;
    pub const PRE_MULTIPLIED: u32 = 0x02;
    pub const POST_MULTIPLIED: u32 = 0x04;
    pub const INHERIT: u32 = 0x08;

    /// 指定フラグが含まれているかを返します。
    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) == flag
    }
}

/// サーフェスが対応する `(format, color_space)` ペアです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalSurfaceFormat {
    pub format: PalFormat,
    pub color_space: i32,
}

/// サーフェス機能・制約クエリ結果です。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PalSurfaceCapabilities {
    pub formats: Vec<PalSurfaceFormat>,
    pub present_modes: Vec<PalPresentMode>,
    pub min_image_count: u32,
    pub max_image_count: u32,
    pub current_extent: [u32; 2],
    pub min_extent: [u32; 2],
    pub max_extent: [u32; 2],
    pub current_transform: u32,
    pub supported_transforms: u32,
    pub supported_usage: PalImageUsage,
    pub supported_composite_alpha: PalCompositeAlphaFlags,
}

/// Swapchain 生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalSwapchainDesc {
    pub surface: u64,
    pub min_image_count: u32,
    pub format: PalFormat,
    pub color_space: i32,
    pub width: u32,
    pub height: u32,
    pub usage: PalImageUsage,
    pub pre_transform: u32,
    pub composite_alpha: u32,
    pub present_mode: PalPresentMode,
    pub old_swapchain: u64,
}

/// `acquire_next_image` の結果分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PalAcquireStatus {
    Acquired { image_index: u32, suboptimal: bool },
    Timeout,
    OutOfDate,
}

/// `present_image` の結果分類です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PalPresentStatus {
    Presented,
    Suboptimal,
    OutOfDate,
}
