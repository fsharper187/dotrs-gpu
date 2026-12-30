#![allow(non_snake_case, dead_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::PalQueueFamilyInfo;
use crate::types_gfx::PalFormat;
use crate::types_wsi::{PalPresentMode, PalSurfaceHandle};
use crate::vk_defs::*;
use crate::vk_fns::{EntryFns, InstanceFns, PfnVkGetDeviceProcAddr, PfnVkGetInstanceProcAddr};
use crate::vk_session::{VkInstanceHandle, vk_check};
use crate::vk_types_graphics::*;
use crate::vk_types_wsi::*;

pub(crate) fn c_ext_eq(name: &[u8; 256], target: &[u8]) -> bool {
    let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
    name.get(..end) == Some(target)
}

pub(crate) fn vk_format_to_pal(fmt: VkFormat) -> Option<PalFormat> {
    match fmt {
        VK_FORMAT_R8_UNORM => Some(PalFormat::R8Unorm),
        VK_FORMAT_R8G8_UNORM => Some(PalFormat::Rg8Unorm),
        VK_FORMAT_R8G8B8A8_UNORM => Some(PalFormat::Rgba8Unorm),
        VK_FORMAT_R8G8B8A8_SRGB => Some(PalFormat::Rgba8UnormSrgb),
        VK_FORMAT_B8G8R8A8_UNORM => Some(PalFormat::Bgra8Unorm),
        VK_FORMAT_B8G8R8A8_SRGB => Some(PalFormat::Bgra8UnormSrgb),
        VK_FORMAT_R16_UNORM => Some(PalFormat::R16Unorm),
        VK_FORMAT_R16G16_UNORM => Some(PalFormat::Rg16Unorm),
        VK_FORMAT_R16G16B16A16_UNORM => Some(PalFormat::Rgba16Unorm),
        VK_FORMAT_R16_SFLOAT => Some(PalFormat::R16Float),
        VK_FORMAT_R16G16_SFLOAT => Some(PalFormat::Rg16Float),
        VK_FORMAT_R16G16B16A16_SFLOAT => Some(PalFormat::Rgba16Float),
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => Some(PalFormat::R11G11B10Float),
        VK_FORMAT_R32_UINT => Some(PalFormat::R32Uint),
        VK_FORMAT_R32G32_UINT => Some(PalFormat::Rg32Uint),
        VK_FORMAT_R32G32B32A32_UINT => Some(PalFormat::Rgba32Uint),
        VK_FORMAT_R32_SINT => Some(PalFormat::R32Sint),
        VK_FORMAT_R32_SFLOAT => Some(PalFormat::R32Float),
        VK_FORMAT_R32G32_SFLOAT => Some(PalFormat::Rg32Float),
        VK_FORMAT_R32G32B32A32_SFLOAT => Some(PalFormat::Rgba32Float),
        _ => None,
    }
}

pub(crate) fn present_mode_to_vk(mode: PalPresentMode) -> i32 {
    match mode {
        PalPresentMode::Immediate => VK_PRESENT_MODE_IMMEDIATE_KHR,
        PalPresentMode::Mailbox => VK_PRESENT_MODE_MAILBOX_KHR,
        PalPresentMode::Fifo => VK_PRESENT_MODE_FIFO_KHR,
        PalPresentMode::FifoRelaxed => VK_PRESENT_MODE_FIFO_RELAXED_KHR,
    }
}

pub(crate) fn vk_present_mode_to_pal(mode: i32) -> Option<PalPresentMode> {
    match mode {
        VK_PRESENT_MODE_IMMEDIATE_KHR => Some(PalPresentMode::Immediate),
        VK_PRESENT_MODE_MAILBOX_KHR => Some(PalPresentMode::Mailbox),
        VK_PRESENT_MODE_FIFO_KHR => Some(PalPresentMode::Fifo),
        VK_PRESENT_MODE_FIFO_RELAXED_KHR => Some(PalPresentMode::FifoRelaxed),
        _ => None,
    }
}

/// 実行環境で実際に公開確認された WSI インスタンス拡張集合です。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EnabledWsiExts {
    pub(crate) surface: bool,
    pub(crate) win32: bool,
    pub(crate) xcb: bool,
    pub(crate) wayland: bool,
    pub(crate) headless: bool,
}

impl EnabledWsiExts {
    pub(crate) fn push_c_names(&self, out: &mut Vec<*const u8>) {
        if !self.surface {
            return;
        }
        out.push(b"VK_KHR_surface\0".as_ptr());
        if self.win32 {
            out.push(b"VK_KHR_win32_surface\0".as_ptr());
        }
        if self.xcb {
            out.push(b"VK_KHR_xcb_surface\0".as_ptr());
        }
        if self.wayland {
            out.push(b"VK_KHR_wayland_surface\0".as_ptr());
        }
        if self.headless {
            out.push(b"VK_EXT_headless_surface\0".as_ptr());
        }
    }
}

/// `vkEnumerateInstanceExtensionProperties` を走査して利用可能な WSI 拡張のみ選出します。
pub(crate) fn query_enabled_wsi_extensions(entry: &EntryFns) -> EnabledWsiExts {
    let Some(enum_fn) = entry.enumerate_instance_extension_properties else {
        return EnabledWsiExts::default();
    };
    let mut count: u32 = 0;
    let rc = unsafe { enum_fn(core::ptr::null(), &mut count, core::ptr::null_mut()) };
    if rc != VK_SUCCESS || count == 0 {
        return EnabledWsiExts::default();
    }
    let mut props: Vec<VkExtensionProperties> = vec![
        VkExtensionProperties {
            extensionName: [0u8; 256],
            specVersion: 0,
        };
        count as usize
    ];
    let rc = unsafe { enum_fn(core::ptr::null(), &mut count, props.as_mut_ptr()) };
    if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
        return EnabledWsiExts::default();
    }
    props.truncate(count as usize);

    let mut exts = EnabledWsiExts::default();
    for p in &props {
        if c_ext_eq(&p.extensionName, b"VK_KHR_surface") {
            exts.surface = true;
        } else if cfg!(target_os = "windows") && c_ext_eq(&p.extensionName, b"VK_KHR_win32_surface")
        {
            exts.win32 = true;
        } else if cfg!(target_os = "linux") && c_ext_eq(&p.extensionName, b"VK_KHR_xcb_surface") {
            exts.xcb = true;
        } else if cfg!(target_os = "linux") && c_ext_eq(&p.extensionName, b"VK_KHR_wayland_surface")
        {
            exts.wayland = true;
        } else if c_ext_eq(&p.extensionName, b"VK_EXT_headless_surface") {
            exts.headless = true;
        }
    }
    if !exts.surface {
        return EnabledWsiExts::default();
    }
    exts
}

macro_rules! load_opt_inst_fn {
    ($gipa:expr, $inst:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gipa)($inst, $name.as_ptr()) };
        raw.map(|f| unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) })
    }};
}

/// Optional なインスタンス WSI 関数テーブルです。
#[derive(Default)]
pub struct InstanceWsiFns {
    pub destroy_surface_khr:
        Option<unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void)>,
    pub get_physical_device_surface_support_khr: Option<
        unsafe extern "system" fn(VkPhysicalDevice, u32, VkSurfaceKHR, *mut VkBool32) -> VkResult,
    >,
    pub get_physical_device_surface_capabilities_khr: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            VkSurfaceKHR,
            *mut VkSurfaceCapabilitiesKHR,
        ) -> VkResult,
    >,
    pub get_physical_device_surface_formats_khr: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            VkSurfaceKHR,
            *mut u32,
            *mut VkSurfaceFormatKHR,
        ) -> VkResult,
    >,
    pub get_physical_device_surface_present_modes_khr: Option<
        unsafe extern "system" fn(VkPhysicalDevice, VkSurfaceKHR, *mut u32, *mut i32) -> VkResult,
    >,
    pub create_win32_surface_khr: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkWin32SurfaceCreateInfoKHR,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
    pub create_xcb_surface_khr: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkXcbSurfaceCreateInfoKHR,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
    pub create_wayland_surface_khr: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkWaylandSurfaceCreateInfoKHR,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
    pub create_headless_surface_ext: Option<
        unsafe extern "system" fn(
            VkInstance,
            *const VkHeadlessSurfaceCreateInfoEXT,
            *const c_void,
            *mut VkSurfaceKHR,
        ) -> VkResult,
    >,
}

impl InstanceWsiFns {
    pub(crate) fn load(
        gipa: PfnVkGetInstanceProcAddr,
        inst: VkInstance,
        enabled: &EnabledWsiExts,
    ) -> Self {
        if !enabled.surface {
            return Self::default();
        }
        Self {
            destroy_surface_khr: load_opt_inst_fn!(
                gipa,
                inst,
                b"vkDestroySurfaceKHR\0",
                unsafe extern "system" fn(VkInstance, VkSurfaceKHR, *const c_void)
            ),
            get_physical_device_surface_support_khr: load_opt_inst_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceSurfaceSupportKHR\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    u32,
                    VkSurfaceKHR,
                    *mut VkBool32,
                ) -> VkResult
            ),
            get_physical_device_surface_capabilities_khr: load_opt_inst_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    VkSurfaceKHR,
                    *mut VkSurfaceCapabilitiesKHR,
                ) -> VkResult
            ),
            get_physical_device_surface_formats_khr: load_opt_inst_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceSurfaceFormatsKHR\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    VkSurfaceKHR,
                    *mut u32,
                    *mut VkSurfaceFormatKHR,
                ) -> VkResult
            ),
            get_physical_device_surface_present_modes_khr: load_opt_inst_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceSurfacePresentModesKHR\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    VkSurfaceKHR,
                    *mut u32,
                    *mut i32,
                ) -> VkResult
            ),
            create_win32_surface_khr: if enabled.win32 {
                load_opt_inst_fn!(
                    gipa,
                    inst,
                    b"vkCreateWin32SurfaceKHR\0",
                    unsafe extern "system" fn(
                        VkInstance,
                        *const VkWin32SurfaceCreateInfoKHR,
                        *const c_void,
                        *mut VkSurfaceKHR,
                    ) -> VkResult
                )
            } else {
                None
            },
            create_xcb_surface_khr: if enabled.xcb {
                load_opt_inst_fn!(
                    gipa,
                    inst,
                    b"vkCreateXcbSurfaceKHR\0",
                    unsafe extern "system" fn(
                        VkInstance,
                        *const VkXcbSurfaceCreateInfoKHR,
                        *const c_void,
                        *mut VkSurfaceKHR,
                    ) -> VkResult
                )
            } else {
                None
            },
            create_wayland_surface_khr: if enabled.wayland {
                load_opt_inst_fn!(
                    gipa,
                    inst,
                    b"vkCreateWaylandSurfaceKHR\0",
                    unsafe extern "system" fn(
                        VkInstance,
                        *const VkWaylandSurfaceCreateInfoKHR,
                        *const c_void,
                        *mut VkSurfaceKHR,
                    ) -> VkResult
                )
            } else {
                None
            },
            create_headless_surface_ext: if enabled.headless {
                load_opt_inst_fn!(
                    gipa,
                    inst,
                    b"vkCreateHeadlessSurfaceEXT\0",
                    unsafe extern "system" fn(
                        VkInstance,
                        *const VkHeadlessSurfaceCreateInfoEXT,
                        *const c_void,
                        *mut VkSurfaceKHR,
                    ) -> VkResult
                )
            } else {
                None
            },
        }
    }
}

macro_rules! load_swp_fn {
    ($gdpa:expr, $dev:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $name.as_ptr()) };
        match raw {
            Some(f) => unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) },
            None => {
                let sym = core::str::from_utf8($name).unwrap_or("?");
                return Err(PalError::new(
                    PalErrorKind::SymbolMissing,
                    format!("Vulkan Swapchain 関数が解決できませんでした: {sym}"),
                ));
            }
        }
    }};
}

/// Optional な `VK_KHR_swapchain` デバイス関数テーブルです。
pub struct DeviceSwapchainFns {
    pub create_swapchain_khr: unsafe extern "system" fn(
        VkDevice,
        *const VkSwapchainCreateInfoKHR,
        *const c_void,
        *mut VkSwapchainKHR,
    ) -> VkResult,
    pub destroy_swapchain_khr: unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void),
    pub get_swapchain_images_khr:
        unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *mut u32, *mut VkImage) -> VkResult,
    pub acquire_next_image_khr: unsafe extern "system" fn(
        VkDevice,
        VkSwapchainKHR,
        u64,
        VkSemaphore,
        u64,
        *mut u32,
    ) -> VkResult,
    pub queue_present_khr: unsafe extern "system" fn(VkQueue, *const VkPresentInfoKHR) -> VkResult,
}

impl DeviceSwapchainFns {
    pub(crate) fn load(gdpa: PfnVkGetDeviceProcAddr, dev: VkDevice) -> PalResult<Self> {
        Ok(Self {
            create_swapchain_khr: load_swp_fn!(
                gdpa,
                dev,
                b"vkCreateSwapchainKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkSwapchainCreateInfoKHR,
                    *const c_void,
                    *mut VkSwapchainKHR,
                ) -> VkResult
            ),
            destroy_swapchain_khr: load_swp_fn!(
                gdpa,
                dev,
                b"vkDestroySwapchainKHR\0",
                unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const c_void)
            ),
            get_swapchain_images_khr: load_swp_fn!(
                gdpa,
                dev,
                b"vkGetSwapchainImagesKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkSwapchainKHR,
                    *mut u32,
                    *mut VkImage,
                ) -> VkResult
            ),
            acquire_next_image_khr: load_swp_fn!(
                gdpa,
                dev,
                b"vkAcquireNextImageKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkSwapchainKHR,
                    u64,
                    VkSemaphore,
                    u64,
                    *mut u32,
                ) -> VkResult
            ),
            queue_present_khr: load_swp_fn!(
                gdpa,
                dev,
                b"vkQueuePresentKHR\0",
                unsafe extern "system" fn(VkQueue, *const VkPresentInfoKHR) -> VkResult
            ),
        })
    }
}

/// 物理デバイスが `VK_KHR_swapchain` 拡張を公開しているかを検査します。
pub(crate) fn device_supports_swapchain(fns: &InstanceFns, pd: VkPhysicalDevice) -> bool {
    let mut count: u32 = 0;
    let rc = unsafe {
        (fns.enumerate_device_extension_properties)(
            pd,
            core::ptr::null(),
            &mut count,
            core::ptr::null_mut(),
        )
    };
    if rc != VK_SUCCESS || count == 0 {
        return false;
    }
    let mut props: Vec<VkExtensionProperties> = vec![
        VkExtensionProperties {
            extensionName: [0u8; 256],
            specVersion: 0,
        };
        count as usize
    ];
    let rc = unsafe {
        (fns.enumerate_device_extension_properties)(
            pd,
            core::ptr::null(),
            &mut count,
            props.as_mut_ptr(),
        )
    };
    if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
        return false;
    }
    props.truncate(count as usize);
    props
        .iter()
        .any(|p| c_ext_eq(&p.extensionName, b"VK_KHR_swapchain"))
}

impl VkInstanceHandle {
    pub fn create_surface(&self, handle: PalSurfaceHandle) -> PalResult<u64> {
        let wsi = &self.inner.wsi_fns;
        let inst = self.inner.instance;
        match handle {
            PalSurfaceHandle::Win32 { hinstance, hwnd } => {
                #[cfg(not(target_os = "windows"))]
                {
                    let _ = (hinstance, hwnd);
                    Err(PalError::new(
                        PalErrorKind::UnsupportedPlatform,
                        "Win32 サーフェスはこのプラットフォームでは非対応です",
                    ))
                }
                #[cfg(target_os = "windows")]
                {
                    let f = wsi.create_win32_surface_khr.ok_or_else(|| {
                        PalError::new(
                            PalErrorKind::SurfaceNotSupported,
                            "VK_KHR_win32_surface 拡張が利用できません",
                        )
                    })?;
                    let ci = VkWin32SurfaceCreateInfoKHR {
                        sType: VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                        pNext: core::ptr::null(),
                        flags: 0,
                        hinstance: hinstance as *mut c_void,
                        hwnd: hwnd as *mut c_void,
                    };
                    let mut surf: VkSurfaceKHR = 0;
                    let rc = unsafe { f(inst, &ci, core::ptr::null(), &mut surf) };
                    vk_check(rc, "vkCreateWin32SurfaceKHR に失敗しました")?;
                    Ok(surf)
                }
            }
            PalSurfaceHandle::Xcb { connection, window } => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (connection, window);
                    Err(PalError::new(
                        PalErrorKind::UnsupportedPlatform,
                        "XCB サーフェスはこのプラットフォームでは非対応です",
                    ))
                }
                #[cfg(target_os = "linux")]
                {
                    let f = wsi.create_xcb_surface_khr.ok_or_else(|| {
                        PalError::new(
                            PalErrorKind::SurfaceNotSupported,
                            "VK_KHR_xcb_surface 拡張が利用できません",
                        )
                    })?;
                    let ci = VkXcbSurfaceCreateInfoKHR {
                        sType: VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR,
                        pNext: core::ptr::null(),
                        flags: 0,
                        connection: connection as *mut c_void,
                        window,
                    };
                    let mut surf: VkSurfaceKHR = 0;
                    let rc = unsafe { f(inst, &ci, core::ptr::null(), &mut surf) };
                    vk_check(rc, "vkCreateXcbSurfaceKHR に失敗しました")?;
                    Ok(surf)
                }
            }
            PalSurfaceHandle::Wayland { display, surface } => {
                #[cfg(not(target_os = "linux"))]
                {
                    let _ = (display, surface);
                    Err(PalError::new(
                        PalErrorKind::UnsupportedPlatform,
                        "Wayland サーフェスはこのプラットフォームでは非対応です",
                    ))
                }
                #[cfg(target_os = "linux")]
                {
                    let f = wsi.create_wayland_surface_khr.ok_or_else(|| {
                        PalError::new(
                            PalErrorKind::SurfaceNotSupported,
                            "VK_KHR_wayland_surface 拡張が利用できません",
                        )
                    })?;
                    let ci = VkWaylandSurfaceCreateInfoKHR {
                        sType: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                        pNext: core::ptr::null(),
                        flags: 0,
                        display: display as *mut c_void,
                        surface: surface as *mut c_void,
                    };
                    let mut surf: VkSurfaceKHR = 0;
                    let rc = unsafe { f(inst, &ci, core::ptr::null(), &mut surf) };
                    vk_check(rc, "vkCreateWaylandSurfaceKHR に失敗しました")?;
                    Ok(surf)
                }
            }
            PalSurfaceHandle::Headless => {
                let f = wsi.create_headless_surface_ext.ok_or_else(|| {
                    PalError::new(
                        PalErrorKind::SurfaceNotSupported,
                        "VK_EXT_headless_surface 拡張が利用できません",
                    )
                })?;
                let ci = VkHeadlessSurfaceCreateInfoEXT {
                    sType: VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
                    pNext: core::ptr::null(),
                    flags: 0,
                };
                let mut surf: VkSurfaceKHR = 0;
                let rc = unsafe { f(inst, &ci, core::ptr::null(), &mut surf) };
                vk_check(rc, "vkCreateHeadlessSurfaceEXT に失敗しました")?;
                Ok(surf)
            }
            PalSurfaceHandle::BareMetal { .. } => Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "BareMetal サーフェスは Vulkan バックエンドでは非対応です",
            )),
        }
    }

    pub fn destroy_surface(&self, surface: u64) {
        if surface != 0
            && let Some(f) = self.inner.wsi_fns.destroy_surface_khr
        {
            unsafe { f(self.inner.instance, surface, core::ptr::null()) };
        }
    }

    pub fn can_adapter_present(&self, adapter_index: usize, surface: u64) -> PalResult<bool> {
        let Some(&pd) = self.inner.physical_devices.get(adapter_index) else {
            return Ok(false);
        };
        let Some(adapter) = self.inner.adapters.get(adapter_index) else {
            return Ok(false);
        };
        if !adapter.capabilities.swapchain_supported {
            return Ok(false);
        }
        let Some(support_fn) = self.inner.wsi_fns.get_physical_device_surface_support_khr else {
            return Ok(false);
        };
        for q in &adapter.queue_families {
            if (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) != 0
                && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
            {
                let mut sup: VkBool32 = VK_FALSE;
                let rc = unsafe { support_fn(pd, q.index, surface, &mut sup) };
                if rc == VK_SUCCESS && sup == VK_TRUE {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(crate) fn queue_supports_surface(
        &self,
        pd: VkPhysicalDevice,
        queue_family: u32,
        surface: u64,
    ) -> bool {
        let Some(support_fn) = self.inner.wsi_fns.get_physical_device_surface_support_khr else {
            return false;
        };
        let mut sup: VkBool32 = VK_FALSE;
        let rc = unsafe { support_fn(pd, queue_family, surface, &mut sup) };
        rc == VK_SUCCESS && sup == VK_TRUE
    }
}
