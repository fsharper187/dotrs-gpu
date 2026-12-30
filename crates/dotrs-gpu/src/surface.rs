use crate::render_types::TextureFormat;

/// OS 非依存のウィンドウサーフェス整数ハンドル記述子です（v0.3 Swapchain 接続用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceHandle {
    Win32 { hinstance: usize, hwnd: usize },
    Xcb { connection: usize, window: u32 },
    Wayland { display: usize, surface: usize },
    Headless { width: u32, height: u32 },
}

/// スワップチェーン作成記述子です（v0.3 接続用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainDescriptor {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub image_count: u32,
    pub vsync: bool,
}
