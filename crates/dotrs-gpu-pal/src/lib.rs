#![no_std]

extern crate alloc;

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod dynlib;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_cmd;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_defs;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_defs_cmd;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_device;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_fns;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_fns_dev;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_resources;
#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vk_session;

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

pub mod baremetal;
pub mod error;
pub mod session;
pub mod types;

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
