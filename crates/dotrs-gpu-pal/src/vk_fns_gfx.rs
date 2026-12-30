#![allow(non_snake_case, dead_code)]

use alloc::format;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::vk_defs::*;
use crate::vk_fns::PfnVkGetDeviceProcAddr;
use crate::vk_types_graphics::*;

macro_rules! load_gfx_fn {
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
                    format!("Vulkan Graphics 関数が解決できませんでした: {sym}"),
                ));
            }
        }
    }};
}

macro_rules! load_gfx_fn_fallback {
    ($gdpa:expr, $dev:expr, $primary:literal, $fallback:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $primary.as_ptr()) }
            .or_else(|| unsafe { ($gdpa)($dev, $fallback.as_ptr()) });
        match raw {
            Some(f) => unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) },
            None => {
                let sym = match core::str::from_utf8($primary) {
                    Ok(s) => s,
                    Err(_) => "?",
                };
                return Err(PalError::new(
                    PalErrorKind::SymbolMissing,
                    format!("Vulkan Graphics 関数が解決できませんでした: {sym}"),
                ));
            }
        }
    }};
}

macro_rules! load_gfx_opt_fallback {
    ($gdpa:expr, $dev:expr, $primary:literal, $fallback:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $primary.as_ptr()) }
            .or_else(|| unsafe { ($gdpa)($dev, $fallback.as_ptr()) });
        raw.map(|f| unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) })
    }};
}

/// Vulkan 1.3 コアの Graphics / Image / Sampler / Dynamic Rendering 関数テーブルです。
pub struct GraphicsCore13Fns {
    pub create_image: unsafe extern "system" fn(
        VkDevice,
        *const VkImageCreateInfo,
        *const c_void,
        *mut VkImage,
    ) -> VkResult,
    pub destroy_image: unsafe extern "system" fn(VkDevice, VkImage, *const c_void),
    pub get_image_memory_requirements:
        unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements),
    pub bind_image_memory:
        unsafe extern "system" fn(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult,
    pub create_image_view: unsafe extern "system" fn(
        VkDevice,
        *const VkImageViewCreateInfo,
        *const c_void,
        *mut VkImageView,
    ) -> VkResult,
    pub destroy_image_view: unsafe extern "system" fn(VkDevice, VkImageView, *const c_void),
    pub create_sampler: unsafe extern "system" fn(
        VkDevice,
        *const VkSamplerCreateInfo,
        *const c_void,
        *mut VkSampler,
    ) -> VkResult,
    pub destroy_sampler: unsafe extern "system" fn(VkDevice, VkSampler, *const c_void),
    pub create_graphics_pipelines: unsafe extern "system" fn(
        VkDevice,
        VkPipelineCache,
        u32,
        *const VkGraphicsPipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    pub cmd_set_viewport: unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkViewport),
    pub cmd_set_scissor: unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkRect2D),
    pub cmd_set_blend_constants: unsafe extern "system" fn(VkCommandBuffer, *const [u32; 4]),
    pub cmd_set_stencil_reference: unsafe extern "system" fn(VkCommandBuffer, VkFlags, u32),
    pub cmd_begin_rendering: unsafe extern "system" fn(VkCommandBuffer, *const VkRenderingInfo),
    pub cmd_end_rendering: unsafe extern "system" fn(VkCommandBuffer),
    pub cmd_bind_vertex_buffers:
        unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkBuffer, *const VkDeviceSize),
    pub cmd_bind_index_buffer:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, i32),
    pub cmd_draw: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32),
    pub cmd_draw_indexed: unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, i32, u32),
    pub cmd_draw_indirect:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32),
    pub cmd_draw_indexed_indirect:
        unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32),
    pub cmd_draw_indirect_count: Option<
        unsafe extern "system" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        ),
    >,
    pub cmd_draw_indexed_indirect_count: Option<
        unsafe extern "system" fn(
            VkCommandBuffer,
            VkBuffer,
            VkDeviceSize,
            VkBuffer,
            VkDeviceSize,
            u32,
            u32,
        ),
    >,
    pub cmd_copy_buffer_to_image2:
        unsafe extern "system" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2),
    pub cmd_copy_image_to_buffer2:
        unsafe extern "system" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2),
    pub cmd_copy_image2: unsafe extern "system" fn(VkCommandBuffer, *const VkCopyImageInfo2),
}

impl GraphicsCore13Fns {
    /// 生成済み `VkDevice` から Vulkan 1.3 Graphics コア関数群を解決します。
    pub fn load(gdpa: PfnVkGetDeviceProcAddr, dev: VkDevice) -> PalResult<Self> {
        Ok(Self {
            create_image: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCreateImage\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkImageCreateInfo,
                    *const c_void,
                    *mut VkImage,
                ) -> VkResult
            ),
            destroy_image: load_gfx_fn!(
                gdpa,
                dev,
                b"vkDestroyImage\0",
                unsafe extern "system" fn(VkDevice, VkImage, *const c_void)
            ),
            get_image_memory_requirements: load_gfx_fn!(
                gdpa,
                dev,
                b"vkGetImageMemoryRequirements\0",
                unsafe extern "system" fn(VkDevice, VkImage, *mut VkMemoryRequirements)
            ),
            bind_image_memory: load_gfx_fn!(
                gdpa,
                dev,
                b"vkBindImageMemory\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkImage,
                    VkDeviceMemory,
                    VkDeviceSize,
                ) -> VkResult
            ),
            create_image_view: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCreateImageView\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkImageViewCreateInfo,
                    *const c_void,
                    *mut VkImageView,
                ) -> VkResult
            ),
            destroy_image_view: load_gfx_fn!(
                gdpa,
                dev,
                b"vkDestroyImageView\0",
                unsafe extern "system" fn(VkDevice, VkImageView, *const c_void)
            ),
            create_sampler: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCreateSampler\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkSamplerCreateInfo,
                    *const c_void,
                    *mut VkSampler,
                ) -> VkResult
            ),
            destroy_sampler: load_gfx_fn!(
                gdpa,
                dev,
                b"vkDestroySampler\0",
                unsafe extern "system" fn(VkDevice, VkSampler, *const c_void)
            ),
            create_graphics_pipelines: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCreateGraphicsPipelines\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkPipelineCache,
                    u32,
                    *const VkGraphicsPipelineCreateInfo,
                    *const c_void,
                    *mut VkPipeline,
                ) -> VkResult
            ),
            cmd_set_viewport: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdSetViewport\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkViewport)
            ),
            cmd_set_scissor: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdSetScissor\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, *const VkRect2D)
            ),
            cmd_set_blend_constants: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdSetBlendConstants\0",
                unsafe extern "system" fn(VkCommandBuffer, *const [u32; 4])
            ),
            cmd_set_stencil_reference: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdSetStencilReference\0",
                unsafe extern "system" fn(VkCommandBuffer, VkFlags, u32)
            ),
            cmd_begin_rendering: load_gfx_fn_fallback!(
                gdpa,
                dev,
                b"vkCmdBeginRendering\0",
                b"vkCmdBeginRenderingKHR\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkRenderingInfo)
            ),
            cmd_end_rendering: load_gfx_fn_fallback!(
                gdpa,
                dev,
                b"vkCmdEndRendering\0",
                b"vkCmdEndRenderingKHR\0",
                unsafe extern "system" fn(VkCommandBuffer)
            ),
            cmd_bind_vertex_buffers: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdBindVertexBuffers\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    u32,
                    u32,
                    *const VkBuffer,
                    *const VkDeviceSize,
                )
            ),
            cmd_bind_index_buffer: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdBindIndexBuffer\0",
                unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, i32)
            ),
            cmd_draw: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdDraw\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, u32)
            ),
            cmd_draw_indexed: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdDrawIndexed\0",
                unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32, i32, u32)
            ),
            cmd_draw_indirect: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdDrawIndirect\0",
                unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32)
            ),
            cmd_draw_indexed_indirect: load_gfx_fn!(
                gdpa,
                dev,
                b"vkCmdDrawIndexedIndirect\0",
                unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, u32, u32)
            ),
            cmd_draw_indirect_count: load_gfx_opt_fallback!(
                gdpa,
                dev,
                b"vkCmdDrawIndirectCount\0",
                b"vkCmdDrawIndirectCountKHR\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    VkBuffer,
                    VkDeviceSize,
                    VkBuffer,
                    VkDeviceSize,
                    u32,
                    u32,
                )
            ),
            cmd_draw_indexed_indirect_count: load_gfx_opt_fallback!(
                gdpa,
                dev,
                b"vkCmdDrawIndexedIndirectCount\0",
                b"vkCmdDrawIndexedIndirectCountKHR\0",
                unsafe extern "system" fn(
                    VkCommandBuffer,
                    VkBuffer,
                    VkDeviceSize,
                    VkBuffer,
                    VkDeviceSize,
                    u32,
                    u32,
                )
            ),
            cmd_copy_buffer_to_image2: load_gfx_fn_fallback!(
                gdpa,
                dev,
                b"vkCmdCopyBufferToImage2\0",
                b"vkCmdCopyBufferToImage2KHR\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkCopyBufferToImageInfo2)
            ),
            cmd_copy_image_to_buffer2: load_gfx_fn_fallback!(
                gdpa,
                dev,
                b"vkCmdCopyImageToBuffer2\0",
                b"vkCmdCopyImageToBuffer2KHR\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkCopyImageToBufferInfo2)
            ),
            cmd_copy_image2: load_gfx_fn_fallback!(
                gdpa,
                dev,
                b"vkCmdCopyImage2\0",
                b"vkCmdCopyImage2KHR\0",
                unsafe extern "system" fn(VkCommandBuffer, *const VkCopyImageInfo2)
            ),
        })
    }
}
