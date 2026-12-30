#![allow(non_snake_case, dead_code)]

use alloc::format;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::vk_defs::*;
use crate::vk_fns::{DeviceCore13Fns, DeviceExtFns, PfnVkGetDeviceProcAddr};
use crate::vk_fns_gfx::GraphicsCore13Fns;

macro_rules! load_dev_fn {
    ($gdpa:expr, $dev:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $name.as_ptr()) };
        match raw {
            Some(f) => unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) },
            None => {
                let sym = match core::str::from_utf8($name) {
                    Ok(s) => s,
                    Err(_) => "?",
                };
                return Err(PalError::new(
                    PalErrorKind::SymbolMissing,
                    format!("Vulkan デバイス関数が解決できませんでした: {sym}"),
                ));
            }
        }
    }};
}

macro_rules! load_opt_dev_fn {
    ($gdpa:expr, $dev:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $name.as_ptr()) };
        raw.map(|f| unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) })
    }};
}

impl DeviceCore13Fns {
    /// 生成済み `VkDevice` から Vulkan 1.3 コア関数群を解決します。
    pub fn load(gdpa: PfnVkGetDeviceProcAddr, dev: VkDevice) -> PalResult<Self> {
        Ok(Self {
            destroy_device: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyDevice\0",
                unsafe extern "system" fn(VkDevice, *const c_void)
            ),
            device_wait_idle: load_dev_fn!(
                gdpa,
                dev,
                b"vkDeviceWaitIdle\0",
                unsafe extern "system" fn(VkDevice) -> VkResult
            ),
            get_device_queue: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetDeviceQueue\0",
                unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue)
            ),
            get_device_queue2: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetDeviceQueue2\0",
                unsafe extern "system" fn(VkDevice, *const VkDeviceQueueInfo2, *mut VkQueue)
            ),
            queue_submit2: load_dev_fn!(
                gdpa,
                dev,
                b"vkQueueSubmit2\0",
                unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo2, u64) -> VkResult
            ),
            queue_wait_idle: load_dev_fn!(
                gdpa,
                dev,
                b"vkQueueWaitIdle\0",
                unsafe extern "system" fn(VkQueue) -> VkResult
            ),
            create_semaphore: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateSemaphore\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkSemaphoreCreateInfo,
                    *const c_void,
                    *mut VkSemaphore,
                ) -> VkResult
            ),
            destroy_semaphore: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroySemaphore\0",
                unsafe extern "system" fn(VkDevice, VkSemaphore, *const c_void)
            ),
            wait_semaphores: load_dev_fn!(
                gdpa,
                dev,
                b"vkWaitSemaphores\0",
                unsafe extern "system" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult
            ),
            get_semaphore_counter_value: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetSemaphoreCounterValue\0",
                unsafe extern "system" fn(VkDevice, VkSemaphore, *mut u64) -> VkResult
            ),
            signal_semaphore: load_dev_fn!(
                gdpa,
                dev,
                b"vkSignalSemaphore\0",
                unsafe extern "system" fn(VkDevice, *const VkSemaphoreSignalInfo) -> VkResult
            ),
            allocate_memory: load_dev_fn!(
                gdpa,
                dev,
                b"vkAllocateMemory\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkMemoryAllocateInfo,
                    *const c_void,
                    *mut VkDeviceMemory,
                ) -> VkResult
            ),
            free_memory: load_dev_fn!(
                gdpa,
                dev,
                b"vkFreeMemory\0",
                unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void)
            ),
            map_memory: load_dev_fn!(
                gdpa,
                dev,
                b"vkMapMemory\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkDeviceMemory,
                    VkDeviceSize,
                    VkDeviceSize,
                    VkFlags,
                    *mut *mut c_void,
                ) -> VkResult
            ),
            unmap_memory: load_dev_fn!(
                gdpa,
                dev,
                b"vkUnmapMemory\0",
                unsafe extern "system" fn(VkDevice, VkDeviceMemory)
            ),
            flush_mapped_memory_ranges: load_dev_fn!(
                gdpa,
                dev,
                b"vkFlushMappedMemoryRanges\0",
                unsafe extern "system" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult
            ),
            invalidate_mapped_memory_ranges: load_dev_fn!(
                gdpa,
                dev,
                b"vkInvalidateMappedMemoryRanges\0",
                unsafe extern "system" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult
            ),
            create_buffer: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateBuffer\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkBufferCreateInfo,
                    *const c_void,
                    *mut VkBuffer,
                ) -> VkResult
            ),
            destroy_buffer: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyBuffer\0",
                unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void)
            ),
            get_buffer_memory_requirements2: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetBufferMemoryRequirements2\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkBufferMemoryRequirementsInfo2,
                    *mut VkMemoryRequirements2,
                )
            ),
            bind_buffer_memory2: load_dev_fn!(
                gdpa,
                dev,
                b"vkBindBufferMemory2\0",
                unsafe extern "system" fn(VkDevice, u32, *const VkBindBufferMemoryInfo) -> VkResult
            ),
            get_buffer_device_address: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetBufferDeviceAddress\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkBufferDeviceAddressInfo,
                ) -> VkDeviceAddress
            ),
            create_shader_module: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateShaderModule\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkShaderModuleCreateInfo,
                    *const c_void,
                    *mut VkShaderModule,
                ) -> VkResult
            ),
            destroy_shader_module: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyShaderModule\0",
                unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void)
            ),
            create_descriptor_set_layout: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateDescriptorSetLayout\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkDescriptorSetLayoutCreateInfo,
                    *const c_void,
                    *mut VkDescriptorSetLayout,
                ) -> VkResult
            ),
            destroy_descriptor_set_layout: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyDescriptorSetLayout\0",
                unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void)
            ),
            create_descriptor_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateDescriptorPool\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkDescriptorPoolCreateInfo,
                    *const c_void,
                    *mut VkDescriptorPool,
                ) -> VkResult
            ),
            destroy_descriptor_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyDescriptorPool\0",
                unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void)
            ),
            allocate_descriptor_sets: load_dev_fn!(
                gdpa,
                dev,
                b"vkAllocateDescriptorSets\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkDescriptorSetAllocateInfo,
                    *mut VkDescriptorSet,
                ) -> VkResult
            ),
            free_descriptor_sets: load_dev_fn!(
                gdpa,
                dev,
                b"vkFreeDescriptorSets\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkDescriptorPool,
                    u32,
                    *const VkDescriptorSet,
                ) -> VkResult
            ),
            update_descriptor_sets: load_dev_fn!(
                gdpa,
                dev,
                b"vkUpdateDescriptorSets\0",
                unsafe extern "system" fn(
                    VkDevice,
                    u32,
                    *const VkWriteDescriptorSet,
                    u32,
                    *const c_void,
                )
            ),
            create_pipeline_layout: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreatePipelineLayout\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkPipelineLayoutCreateInfo,
                    *const c_void,
                    *mut VkPipelineLayout,
                ) -> VkResult
            ),
            destroy_pipeline_layout: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyPipelineLayout\0",
                unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void)
            ),
            create_pipeline_cache: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreatePipelineCache\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const crate::vk_types_ext::VkPipelineCacheCreateInfo,
                    *const c_void,
                    *mut VkPipelineCache,
                ) -> VkResult
            ),
            destroy_pipeline_cache: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyPipelineCache\0",
                unsafe extern "system" fn(VkDevice, VkPipelineCache, *const c_void)
            ),
            get_pipeline_cache_data: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetPipelineCacheData\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkPipelineCache,
                    *mut usize,
                    *mut c_void,
                ) -> VkResult
            ),
            merge_pipeline_caches: load_dev_fn!(
                gdpa,
                dev,
                b"vkMergePipelineCaches\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkPipelineCache,
                    u32,
                    *const VkPipelineCache,
                ) -> VkResult
            ),
            create_compute_pipelines: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateComputePipelines\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkPipelineCache,
                    u32,
                    *const VkComputePipelineCreateInfo,
                    *const c_void,
                    *mut VkPipeline,
                ) -> VkResult
            ),
            destroy_pipeline: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyPipeline\0",
                unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void)
            ),
            create_command_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateCommandPool\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkCommandPoolCreateInfo,
                    *const c_void,
                    *mut VkCommandPool,
                ) -> VkResult
            ),
            destroy_command_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyCommandPool\0",
                unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void)
            ),
            reset_command_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkResetCommandPool\0",
                unsafe extern "system" fn(VkDevice, VkCommandPool, VkFlags) -> VkResult
            ),
            allocate_command_buffers: load_dev_fn!(
                gdpa,
                dev,
                b"vkAllocateCommandBuffers\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkCommandBufferAllocateInfo,
                    *mut VkCommandBuffer,
                ) -> VkResult
            ),
            begin_command_buffer: load_dev_fn!(
                gdpa,
                dev,
                b"vkBeginCommandBuffer\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    *const VkCommandBufferBeginInfo,
                ) -> VkResult
            ),
            end_command_buffer: load_dev_fn!(
                gdpa,
                dev,
                b"vkEndCommandBuffer\0",
                unsafe extern "system" fn(VkCommandBuffer) -> VkResult
            ),
            cmd_pipeline_barrier2: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdPipelineBarrier2\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkDependencyInfo)
            ),
            cmd_bind_pipeline: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdBindPipeline\0",
                unsafe extern "system" fn(VkCommandBuffer, i32, VkPipeline)
            ),
            cmd_bind_descriptor_sets: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdBindDescriptorSets\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    i32,
                    VkPipelineLayout,
                    u32,
                    u32,
                    *const VkDescriptorSet,
                    u32,
                    *const u32,
                )
            ),
            cmd_push_constants: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdPushConstants\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    VkPipelineLayout,
                    VkFlags,
                    u32,
                    u32,
                    *const c_void,
                )
            ),
            cmd_dispatch: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdDispatch\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)
            ),
            cmd_dispatch_indirect: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdDispatchIndirect\0",
                unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize)
            ),
            cmd_copy_buffer2: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdCopyBuffer2\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkCopyBufferInfo2)
            ),
            cmd_fill_buffer: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdFillBuffer\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    VkBuffer,
                    VkDeviceSize,
                    VkDeviceSize,
                    u32,
                )
            ),
            create_query_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkCreateQueryPool\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkQueryPoolCreateInfo,
                    *const c_void,
                    *mut VkQueryPool,
                ) -> VkResult
            ),
            destroy_query_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkDestroyQueryPool\0",
                unsafe extern "system" fn(VkDevice, VkQueryPool, *const c_void)
            ),
            cmd_reset_query_pool: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdResetQueryPool\0",
                unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32)
            ),
            cmd_write_timestamp2: load_dev_fn!(
                gdpa,
                dev,
                b"vkCmdWriteTimestamp2\0",
                unsafe extern "system" fn(VkCommandBuffer, VkFlags64, VkQueryPool, u32)
            ),
            get_query_pool_results: load_dev_fn!(
                gdpa,
                dev,
                b"vkGetQueryPoolResults\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkQueryPool,
                    u32,
                    u32,
                    usize,
                    *mut c_void,
                    VkDeviceSize,
                    VkFlags,
                ) -> VkResult
            ),
            gfx: GraphicsCore13Fns::load(gdpa, dev)?,
        })
    }
}

impl DeviceExtFns {
    /// 利用可能な Optional 拡張関数スロットを非必須で解決します。
    pub fn load_optional(gdpa: PfnVkGetDeviceProcAddr, dev: VkDevice) -> Self {
        Self {
            destroy_swapchain_khr: load_opt_dev_fn!(
                gdpa,
                dev,
                b"vkDestroySwapchainKHR\0",
                unsafe extern "system" fn(VkDevice, u64, *const c_void)
            ),
            cmd_draw_mesh_tasks_ext: load_opt_dev_fn!(
                gdpa,
                dev,
                b"vkCmdDrawMeshTasksEXT\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)
            ),
            cmd_trace_rays_khr: load_opt_dev_fn!(
                gdpa,
                dev,
                b"vkCmdTraceRaysKHR\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32)
            ),
        }
    }
}
