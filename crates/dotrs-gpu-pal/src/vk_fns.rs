#![allow(non_snake_case, dead_code)]

use alloc::format;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::vk_defs::*;
use crate::vk_fns_gfx::GraphicsCore13Fns;
use crate::vk_types_ext::{
    VkExternalBufferProperties, VkImageFormatProperties2, VkPhysicalDeviceExternalBufferInfo,
    VkPhysicalDeviceImageFormatInfo2,
};
use crate::vk_types_graphics::VkFormatProperties;
use crate::vk_types_wsi::VkExtensionProperties;

pub type PfnVoidFunction = Option<unsafe extern "system" fn()>;
pub type PfnVkGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const u8) -> PfnVoidFunction;
pub type PfnVkGetDeviceProcAddr = unsafe extern "system" fn(VkDevice, *const u8) -> PfnVoidFunction;

macro_rules! load_entry_fn {
    ($gipa:expr, $inst:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gipa)($inst, $name.as_ptr()) };
        match raw {
            Some(f) => unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) },
            None => {
                let sym = match core::str::from_utf8($name) {
                    Ok(s) => s,
                    Err(_) => "?",
                };
                return Err(PalError::new(
                    PalErrorKind::SymbolMissing,
                    format!("Vulkan 関数が解決できませんでした: {sym}"),
                ));
            }
        }
    }};
}

/// 第 1 段階: インスタンス生成前エントリ関数テーブルです。
pub struct EntryFns {
    pub get_instance_proc_addr: PfnVkGetInstanceProcAddr,
    pub enumerate_instance_version: Option<unsafe extern "system" fn(*mut u32) -> VkResult>,
    pub enumerate_instance_extension_properties: Option<
        unsafe extern "system" fn(*const u8, *mut u32, *mut VkExtensionProperties) -> VkResult,
    >,
    pub create_instance: unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult,
}

impl EntryFns {
    /// `vkGetInstanceProcAddr` ポインタからエントリ関数群を解決します。
    pub unsafe fn load(gipa_raw: *mut c_void) -> PalResult<Self> {
        if gipa_raw.is_null() {
            return Err(PalError::new(
                PalErrorKind::SymbolMissing,
                "vkGetInstanceProcAddr が見つかりません",
            ));
        }
        let get_instance_proc_addr: PfnVkGetInstanceProcAddr =
            unsafe { core::mem::transmute(gipa_raw) };
        let enumerate_instance_version = unsafe {
            get_instance_proc_addr(
                core::ptr::null_mut(),
                b"vkEnumerateInstanceVersion\0".as_ptr(),
            )
            .map(|f| {
                core::mem::transmute::<
                    unsafe extern "system" fn(),
                    unsafe extern "system" fn(*mut u32) -> VkResult,
                >(f)
            })
        };
        let enumerate_instance_extension_properties = unsafe {
            get_instance_proc_addr(
                core::ptr::null_mut(),
                b"vkEnumerateInstanceExtensionProperties\0".as_ptr(),
            )
            .map(|f| {
                core::mem::transmute::<
                    unsafe extern "system" fn(),
                    unsafe extern "system" fn(
                        *const u8,
                        *mut u32,
                        *mut VkExtensionProperties,
                    ) -> VkResult,
                >(f)
            })
        };
        let create_instance = load_entry_fn!(
            get_instance_proc_addr,
            core::ptr::null_mut(),
            b"vkCreateInstance\0",
            unsafe extern "system" fn(
                *const VkInstanceCreateInfo,
                *const c_void,
                *mut VkInstance,
            ) -> VkResult
        );
        Ok(Self {
            get_instance_proc_addr,
            enumerate_instance_version,
            enumerate_instance_extension_properties,
            create_instance,
        })
    }
}

/// 第 2 段階: インスタンス関数テーブルです。
pub struct InstanceFns {
    pub destroy_instance: unsafe extern "system" fn(VkInstance, *const c_void),
    pub enumerate_physical_devices:
        unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    pub enumerate_device_extension_properties: unsafe extern "system" fn(
        VkPhysicalDevice,
        *const u8,
        *mut u32,
        *mut VkExtensionProperties,
    ) -> VkResult,
    pub get_physical_device_properties2:
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2),
    pub get_physical_device_features2:
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2),
    pub get_physical_device_queue_family_properties2:
        unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties2),
    pub get_physical_device_memory_properties2:
        unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties2),
    pub get_physical_device_format_properties:
        unsafe extern "system" fn(VkPhysicalDevice, i32, *mut VkFormatProperties),
    pub get_physical_device_external_buffer_properties: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            *const VkPhysicalDeviceExternalBufferInfo,
            *mut VkExternalBufferProperties,
        ),
    >,
    pub get_physical_device_image_format_properties2: Option<
        unsafe extern "system" fn(
            VkPhysicalDevice,
            *const VkPhysicalDeviceImageFormatInfo2,
            *mut VkImageFormatProperties2,
        ) -> VkResult,
    >,
    pub create_device: unsafe extern "system" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    pub get_device_proc_addr: PfnVkGetDeviceProcAddr,
}

impl InstanceFns {
    /// 生成済み `VkInstance` からインスタンス関数群を解決します。
    pub fn load(gipa: PfnVkGetInstanceProcAddr, inst: VkInstance) -> PalResult<Self> {
        Ok(Self {
            destroy_instance: load_entry_fn!(
                gipa,
                inst,
                b"vkDestroyInstance\0",
                unsafe extern "system" fn(VkInstance, *const c_void)
            ),
            enumerate_physical_devices: load_entry_fn!(
                gipa,
                inst,
                b"vkEnumeratePhysicalDevices\0",
                unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult
            ),
            enumerate_device_extension_properties: load_entry_fn!(
                gipa,
                inst,
                b"vkEnumerateDeviceExtensionProperties\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    *const u8,
                    *mut u32,
                    *mut VkExtensionProperties,
                ) -> VkResult
            ),
            get_physical_device_properties2: load_entry_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceProperties2\0",
                unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2)
            ),
            get_physical_device_features2: load_entry_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceFeatures2\0",
                unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2)
            ),
            get_physical_device_queue_family_properties2: load_entry_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceQueueFamilyProperties2\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    *mut u32,
                    *mut VkQueueFamilyProperties2,
                )
            ),
            get_physical_device_memory_properties2: load_entry_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceMemoryProperties2\0",
                unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties2)
            ),
            get_physical_device_format_properties: load_entry_fn!(
                gipa,
                inst,
                b"vkGetPhysicalDeviceFormatProperties\0",
                unsafe extern "system" fn(VkPhysicalDevice, i32, *mut VkFormatProperties)
            ),
            get_physical_device_external_buffer_properties: unsafe {
                gipa(
                    inst,
                    b"vkGetPhysicalDeviceExternalBufferProperties\0".as_ptr(),
                )
                .map(|f| {
                    core::mem::transmute::<
                        unsafe extern "system" fn(),
                        unsafe extern "system" fn(
                            VkPhysicalDevice,
                            *const VkPhysicalDeviceExternalBufferInfo,
                            *mut VkExternalBufferProperties,
                        ),
                    >(f)
                })
            },
            get_physical_device_image_format_properties2: unsafe {
                gipa(
                    inst,
                    b"vkGetPhysicalDeviceImageFormatProperties2\0".as_ptr(),
                )
                .map(|f| {
                    core::mem::transmute::<
                        unsafe extern "system" fn(),
                        unsafe extern "system" fn(
                            VkPhysicalDevice,
                            *const VkPhysicalDeviceImageFormatInfo2,
                            *mut VkImageFormatProperties2,
                        ) -> VkResult,
                    >(f)
                })
            },
            create_device: load_entry_fn!(
                gipa,
                inst,
                b"vkCreateDevice\0",
                unsafe extern "system" fn(
                    VkPhysicalDevice,
                    *const VkDeviceCreateInfo,
                    *const c_void,
                    *mut VkDevice,
                ) -> VkResult
            ),
            get_device_proc_addr: load_entry_fn!(
                gipa,
                inst,
                b"vkGetDeviceProcAddr\0",
                PfnVkGetDeviceProcAddr
            ),
        })
    }
}

/// 第 3 段階: Vulkan 1.3 コアデバイス関数テーブルです。
pub struct DeviceCore13Fns {
    pub destroy_device: unsafe extern "system" fn(VkDevice, *const c_void),
    pub device_wait_idle: unsafe extern "system" fn(VkDevice) -> VkResult,
    pub get_device_queue: unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue),
    pub get_device_queue2:
        unsafe extern "system" fn(VkDevice, *const VkDeviceQueueInfo2, *mut VkQueue),
    pub queue_submit2:
        unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo2, u64) -> VkResult,
    pub queue_wait_idle: unsafe extern "system" fn(VkQueue) -> VkResult,
    pub create_semaphore: unsafe extern "system" fn(
        VkDevice,
        *const VkSemaphoreCreateInfo,
        *const c_void,
        *mut VkSemaphore,
    ) -> VkResult,
    pub destroy_semaphore: unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void),
    pub wait_semaphores:
        unsafe extern "system" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult,
    pub get_semaphore_counter_value:
        unsafe extern "system" fn(VkDevice, VkSemaphore, *mut u64) -> VkResult,
    pub signal_semaphore:
        unsafe extern "system" fn(VkDevice, *const VkSemaphoreSignalInfo) -> VkResult,
    pub allocate_memory: unsafe extern "system" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    pub free_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void),
    pub map_memory: unsafe extern "system" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    pub unmap_memory: unsafe extern "system" fn(VkDevice, VkDeviceMemory),
    pub flush_mapped_memory_ranges:
        unsafe extern "system" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult,
    pub invalidate_mapped_memory_ranges:
        unsafe extern "system" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult,
    pub create_buffer: unsafe extern "system" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    pub destroy_buffer: unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void),
    pub get_buffer_memory_requirements2: unsafe extern "system" fn(
        VkDevice,
        *const VkBufferMemoryRequirementsInfo2,
        *mut VkMemoryRequirements2,
    ),
    pub bind_buffer_memory2:
        unsafe extern "system" fn(VkDevice, u32, *const VkBindBufferMemoryInfo) -> VkResult,
    pub get_buffer_device_address:
        unsafe extern "system" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress,
    pub create_shader_module: unsafe extern "system" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    pub destroy_shader_module: unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void),
    pub create_descriptor_set_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    pub destroy_descriptor_set_layout:
        unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    pub create_descriptor_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    pub destroy_descriptor_pool:
        unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void),
    pub allocate_descriptor_sets: unsafe extern "system" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    pub free_descriptor_sets: unsafe extern "system" fn(
        VkDevice,
        VkDescriptorPool,
        u32,
        *const VkDescriptorSet,
    ) -> VkResult,
    pub update_descriptor_sets:
        unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    pub create_pipeline_layout: unsafe extern "system" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    pub destroy_pipeline_layout:
        unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void),
    pub create_pipeline_cache: unsafe extern "system" fn(
        VkDevice,
        *const crate::vk_types_ext::VkPipelineCacheCreateInfo,
        *const c_void,
        *mut VkPipelineCache,
    ) -> VkResult,
    pub destroy_pipeline_cache: unsafe extern "system" fn(VkDevice, VkPipelineCache, *const c_void),
    pub get_pipeline_cache_data:
        unsafe extern "system" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult,
    pub merge_pipeline_caches: unsafe extern "system" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkPipelineCache,
    ) -> VkResult,
    pub create_compute_pipelines: unsafe extern "system" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub destroy_pipeline: unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void),
    pub create_command_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    pub destroy_command_pool: unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void),
    pub reset_command_pool: unsafe extern "system" fn(VkDevice, VkCommandPool, VkFlags) -> VkResult,
    pub allocate_command_buffers: unsafe extern "system" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    pub begin_command_buffer:
        unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    pub end_command_buffer: unsafe extern "system" fn(VkCommandBuffer) -> VkResult,
    pub cmd_pipeline_barrier2: unsafe extern "system" fn(VkCommandBuffer, *const VkDependencyInfo),
    pub cmd_bind_pipeline: unsafe extern "system" fn(VkCommandBuffer, i32, VkPipeline),
    pub cmd_bind_descriptor_sets: unsafe extern "system" fn(
        VkCommandBuffer,
        i32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    pub cmd_push_constants: unsafe extern "system" fn(
        VkCommandBuffer,
        VkPipelineLayout,
        VkFlags,
        u32,
        u32,
        *const c_void,
    ),
    pub cmd_dispatch: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32),
    pub cmd_dispatch_indirect: unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize),
    pub cmd_copy_buffer2: unsafe extern "system" fn(VkCommandBuffer, *const VkCopyBufferInfo2),
    pub cmd_fill_buffer:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32),
    pub create_query_pool: unsafe extern "system" fn(
        VkDevice,
        *const VkQueryPoolCreateInfo,
        *const c_void,
        *mut VkQueryPool,
    ) -> VkResult,
    pub destroy_query_pool: unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void),
    pub cmd_reset_query_pool: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32),
    pub cmd_write_timestamp2:
        unsafe extern "system" fn(VkCommandBuffer, VkFlags64, VkQueryPool, u32),
    pub get_query_pool_results: unsafe extern "system" fn(
        VkDevice,
        VkQueryPool,
        u32,
        u32,
        usize,
        *mut c_void,
        VkDeviceSize,
        VkFlags,
    ) -> VkResult,
    pub gfx: GraphicsCore13Fns,
}

/// 第 4 段階: v0.2/v0.3 以降の拡張関数スロット（Swapchain / RayQuery / MeshShader）です。
#[derive(Default)]
pub struct DeviceExtFns {
    pub destroy_swapchain_khr: Option<unsafe extern "system" fn(VkDevice, u64, *const c_void)>,
    pub cmd_draw_mesh_tasks_ext: Option<unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)>,
    pub cmd_trace_rays_khr: Option<unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)>,
}
