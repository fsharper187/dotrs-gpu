#![no_std]

extern crate alloc;

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod dynlib;
mod session_ext;
mod session_gfx;
mod session_wsi;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_cmd;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_cmd_gfx;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_defs;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_defs_cmd;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_device;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_ext;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_ext_mem;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_fns;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_fns_dev;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_fns_gfx;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_graphics;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_query;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_resources;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_session;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_types_ext;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_types_graphics;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_types_wsi;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_wsi;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_wsi_swapchain;

pub use baremetal::{BareMetalGpuDriver, registered_gpu_driver, try_register_gpu_driver};
pub use error::{PalError, PalErrorKind, PalResult};
pub use session::{
    PalDevice, PalInstance, PalMappedMemory, PalMemoryChunk, is_vulkan_platform_supported,
};
pub use types::{
    PalAccessFlags, PalAdapterInfo, PalAdapterKind, PalBindingDesc, PalBufferBarrier,
    PalBufferBindEntry, PalBufferDesc, PalBufferUsage, PalCapabilities, PalCommand,
    PalDescriptorType, PalMemoryBarrier, PalMemoryType, PalPipelineStage, PalQueueFamilyInfo,
    PalQueueRole, PalShaderStage, PalTimestampStage,
};
pub use types_ext::{
    PalBindingFlags, PalBindlessCapabilities, PalExternalMemoryCapabilities,
    PalExternalMemoryHandle, PalExternalMemoryHandleKind,
};
pub use types_gfx::{
    PalAddressMode, PalBlendComponent, PalBlendFactor, PalBlendOp, PalBlendState,
    PalBufferImageCopy, PalColorTargetState, PalCompareOp, PalCullMode, PalDepthStencilState,
    PalDescriptorBindEntry, PalFilter, PalFormat, PalFormatFeatures, PalFrontFace,
    PalGraphicsPipelineDesc, PalImageAspect, PalImageBarrier, PalImageCopy, PalImageDesc,
    PalImageDimension, PalImageLayout, PalImageUsage, PalImageViewDesc, PalImageViewDimension,
    PalIndexType, PalLoadOp, PalPrimitiveTopology, PalRect2D, PalRenderColorAttachment,
    PalRenderDepthStencilAttachment, PalRenderPassDesc, PalSamplerDesc, PalStencilFaceState,
    PalStencilOp, PalStoreOp, PalVertexAttribute, PalVertexBufferLayout, PalVertexFormat,
    PalVertexStepMode, PalViewport,
};

pub use types_wsi::{
    PalAcquireStatus, PalCompositeAlphaFlags, PalPresentMode, PalPresentStatus,
    PalSurfaceCapabilities, PalSurfaceFormat, PalSurfaceHandle, PalSwapchainDesc,
};
pub use win32_probe::PalHiddenTestWindow;

pub mod baremetal;
pub mod error;
pub mod session;
pub mod types;
pub mod types_ext;
pub mod types_gfx;
pub mod types_wsi;
pub mod win32_probe;

/// リンク監査用 cdylib プローブが `alloc` と PAL の参照グラフを保持するためのアンカー関数です。
#[cfg(feature = "cdylib-probe")]
#[unsafe(no_mangle)]
pub extern "C" fn dotrs_gpu_cdylib_probe_anchor(cap: usize) -> usize {
    let buf: alloc::vec::Vec<u8> = alloc::vec::Vec::with_capacity(cap);
    buf.capacity()
}

/// Windows cdylib リンク監査時に既定 CRT の `dll_dllmain.obj`（`VCRUNTIME140.dll` 等）が
/// 引き込まれないよう最小の DLL エントリポイントを提供します。
#[cfg(all(target_os = "windows", feature = "cdylib-probe"))]
#[unsafe(no_mangle)]
pub extern "system" fn _DllMainCRTStartup(
    _instance: *mut core::ffi::c_void,
    _reason: u32,
    _reserved: *mut core::ffi::c_void,
) -> i32 {
    1
}
