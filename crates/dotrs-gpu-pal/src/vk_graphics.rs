use alloc::vec::Vec;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{PalDescriptorType, PalShaderStage};
use crate::types_gfx::*;
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_session::vk_check;
use crate::vk_types_graphics::*;

pub(crate) fn format_to_vk(fmt: PalFormat) -> VkFormat {
    match fmt {
        PalFormat::R8Unorm => VK_FORMAT_R8_UNORM,
        PalFormat::Rg8Unorm => VK_FORMAT_R8G8_UNORM,
        PalFormat::Rgba8Unorm => VK_FORMAT_R8G8B8A8_UNORM,
        PalFormat::Rgba8UnormSrgb => VK_FORMAT_R8G8B8A8_SRGB,
        PalFormat::Bgra8Unorm => VK_FORMAT_B8G8R8A8_UNORM,
        PalFormat::Bgra8UnormSrgb => VK_FORMAT_B8G8R8A8_SRGB,
        PalFormat::R16Unorm => VK_FORMAT_R16_UNORM,
        PalFormat::Rg16Unorm => VK_FORMAT_R16G16_UNORM,
        PalFormat::Rgba16Unorm => VK_FORMAT_R16G16B16A16_UNORM,
        PalFormat::R16Float => VK_FORMAT_R16_SFLOAT,
        PalFormat::Rg16Float => VK_FORMAT_R16G16_SFLOAT,
        PalFormat::Rgba16Float => VK_FORMAT_R16G16B16A16_SFLOAT,
        PalFormat::R11G11B10Float => VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        PalFormat::R32Uint => VK_FORMAT_R32_UINT,
        PalFormat::Rg32Uint => VK_FORMAT_R32G32_UINT,
        PalFormat::Rgba32Uint => VK_FORMAT_R32G32B32A32_UINT,
        PalFormat::R32Sint => VK_FORMAT_R32_SINT,
        PalFormat::R32Float => VK_FORMAT_R32_SFLOAT,
        PalFormat::Rg32Float => VK_FORMAT_R32G32_SFLOAT,
        PalFormat::Rgba32Float => VK_FORMAT_R32G32B32A32_SFLOAT,
        PalFormat::Depth16Unorm => VK_FORMAT_D16_UNORM,
        PalFormat::Depth32Float => VK_FORMAT_D32_SFLOAT,
        PalFormat::Depth24PlusStencil8 => VK_FORMAT_D24_UNORM_S8_UINT,
        PalFormat::Depth32FloatStencil8 => VK_FORMAT_D32_SFLOAT_S8_UINT,
        PalFormat::Bc1RgbaUnorm => VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        PalFormat::Bc1RgbaUnormSrgb => VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
        PalFormat::Bc2RgbaUnorm => VK_FORMAT_BC2_UNORM_BLOCK,
        PalFormat::Bc3RgbaUnorm => VK_FORMAT_BC3_UNORM_BLOCK,
        PalFormat::Bc4RUnorm => VK_FORMAT_BC4_UNORM_BLOCK,
        PalFormat::Bc5RgUnorm => VK_FORMAT_BC5_UNORM_BLOCK,
        PalFormat::Bc6hRgbUfloat => VK_FORMAT_BC6H_UFLOAT_BLOCK,
        PalFormat::Bc7RgbaUnorm => VK_FORMAT_BC7_UNORM_BLOCK,
        PalFormat::Bc7RgbaUnormSrgb => VK_FORMAT_BC7_SRGB_BLOCK,
    }
}

pub(crate) fn layout_to_vk(layout: PalImageLayout) -> i32 {
    match layout {
        PalImageLayout::Undefined => VK_IMAGE_LAYOUT_UNDEFINED,
        PalImageLayout::General => VK_IMAGE_LAYOUT_GENERAL,
        PalImageLayout::ColorAttachment => VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        PalImageLayout::DepthStencilAttachment => VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        PalImageLayout::DepthStencilReadOnly => VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        PalImageLayout::ShaderReadOnly => VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        PalImageLayout::TransferSrc => VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        PalImageLayout::TransferDst => VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        PalImageLayout::PresentSrc => VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    }
}

pub(crate) fn format_has_stencil(fmt: PalFormat) -> bool {
    matches!(
        fmt,
        PalFormat::Depth24PlusStencil8 | PalFormat::Depth32FloatStencil8
    )
}

fn filter_to_vk(f: PalFilter) -> i32 {
    match f {
        PalFilter::Nearest => 0,
        PalFilter::Linear => 1,
    }
}

fn address_to_vk(a: PalAddressMode) -> i32 {
    match a {
        PalAddressMode::Repeat => 0,
        PalAddressMode::MirrorRepeat => 1,
        PalAddressMode::ClampToEdge => 2,
    }
}

fn compare_to_vk(c: PalCompareOp) -> i32 {
    match c {
        PalCompareOp::Never => 0,
        PalCompareOp::Less => 1,
        PalCompareOp::Equal => 2,
        PalCompareOp::LessEqual => 3,
        PalCompareOp::Greater => 4,
        PalCompareOp::NotEqual => 5,
        PalCompareOp::GreaterEqual => 6,
        PalCompareOp::Always => 7,
    }
}

fn blend_factor_to_vk(f: PalBlendFactor) -> i32 {
    match f {
        PalBlendFactor::Zero => 0,
        PalBlendFactor::One => 1,
        PalBlendFactor::Src => 2,
        PalBlendFactor::OneMinusSrc => 3,
        PalBlendFactor::Dst => 4,
        PalBlendFactor::OneMinusDst => 5,
        PalBlendFactor::SrcAlpha => 6,
        PalBlendFactor::OneMinusSrcAlpha => 7,
        PalBlendFactor::DstAlpha => 8,
        PalBlendFactor::OneMinusDstAlpha => 9,
        PalBlendFactor::Constant => 10,
        PalBlendFactor::OneMinusConstant => 11,
        PalBlendFactor::SrcAlphaSaturate => 14,
        PalBlendFactor::Src1 => 15,
        PalBlendFactor::OneMinusSrc1 => 16,
        PalBlendFactor::Src1Alpha => 17,
        PalBlendFactor::OneMinusSrc1Alpha => 18,
    }
}

fn blend_op_to_vk(op: PalBlendOp) -> i32 {
    match op {
        PalBlendOp::Add => 0,
        PalBlendOp::Subtract => 1,
        PalBlendOp::ReverseSubtract => 2,
        PalBlendOp::Min => 3,
        PalBlendOp::Max => 4,
    }
}

fn stencil_op_to_vk(op: PalStencilOp) -> i32 {
    match op {
        PalStencilOp::Keep => 0,
        PalStencilOp::Zero => 1,
        PalStencilOp::Replace => 2,
        PalStencilOp::IncrementClamp => 3,
        PalStencilOp::DecrementClamp => 4,
        PalStencilOp::Invert => 5,
        PalStencilOp::IncrementWrap => 6,
        PalStencilOp::DecrementWrap => 7,
    }
}

fn vertex_format_to_vk(fmt: PalVertexFormat) -> VkFormat {
    match fmt {
        PalVertexFormat::Float32 => VK_FORMAT_R32_SFLOAT,
        PalVertexFormat::Float32x2 => VK_FORMAT_R32G32_SFLOAT,
        PalVertexFormat::Float32x3 => VK_FORMAT_R32G32B32_SFLOAT,
        PalVertexFormat::Float32x4 => VK_FORMAT_R32G32B32A32_SFLOAT,
        PalVertexFormat::Uint32 => VK_FORMAT_R32_UINT,
        PalVertexFormat::Uint32x2 => VK_FORMAT_R32G32_UINT,
        PalVertexFormat::Uint32x3 => 104,
        PalVertexFormat::Uint32x4 => VK_FORMAT_R32G32B32A32_UINT,
        PalVertexFormat::Sint32 => VK_FORMAT_R32_SINT,
        PalVertexFormat::Sint32x2 => 102,
        PalVertexFormat::Sint32x3 => 105,
        PalVertexFormat::Sint32x4 => 108,
        PalVertexFormat::Unorm8x4 => VK_FORMAT_R8G8B8A8_UNORM,
    }
}

pub(crate) fn descriptor_type_to_vk(kind: PalDescriptorType) -> i32 {
    match kind {
        PalDescriptorType::Sampler => 0,
        PalDescriptorType::CombinedImageSampler => 1,
        PalDescriptorType::SampledImage => 2,
        PalDescriptorType::StorageImage => 3,
        PalDescriptorType::UniformBuffer => 6,
        PalDescriptorType::StorageBuffer => 7,
    }
}

impl VkDeviceHandle {
    pub fn format_features(&self, fmt: PalFormat) -> PalFormatFeatures {
        let mut props = VkFormatProperties::default();
        unsafe {
            (self._instance.fns.get_physical_device_format_properties)(
                self.physical_device,
                format_to_vk(fmt),
                &mut props,
            );
        }
        let f = props.optimalTilingFeatures;
        PalFormatFeatures {
            sampled_image: (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
            storage_image: (f & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0,
            color_attachment: (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0,
            color_attachment_blend: (f & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0,
            depth_stencil_attachment: (f & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0,
            linear_filter: (f & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0,
        }
    }

    pub fn create_image(&self, desc: &PalImageDesc) -> PalResult<(u64, u64, u64, u32)> {
        let (img_type, flags, depth, layers) = match desc.dimension {
            PalImageDimension::D2 => (VK_IMAGE_TYPE_2D, 0, 1, 1),
            PalImageDimension::D2Array => (VK_IMAGE_TYPE_2D, 0, 1, desc.array_layers.max(1)),
            PalImageDimension::Cube => (
                VK_IMAGE_TYPE_2D,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                1,
                desc.array_layers.max(6),
            ),
            PalImageDimension::D3 => (VK_IMAGE_TYPE_3D, 0, desc.depth.max(1), 1),
        };
        let concurrent = desc.concurrent_sharing && self.unique_queue_families.len() > 1;
        let info = VkImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags,
            imageType: img_type,
            format: format_to_vk(desc.format),
            extent: VkExtent3D {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth,
            },
            mipLevels: desc.mip_levels.max(1),
            arrayLayers: layers,
            samples: 1,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage: desc.usage.0,
            sharingMode: if concurrent { 1 } else { 0 },
            queueFamilyIndexCount: if concurrent {
                self.unique_queue_families.len() as u32
            } else {
                0
            },
            pQueueFamilyIndices: if concurrent {
                self.unique_queue_families.as_ptr()
            } else {
                core::ptr::null()
            },
            initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
        };
        let mut image: VkImage = 0;
        let rc = unsafe {
            (self.fns.gfx.create_image)(self.device, &info, core::ptr::null(), &mut image)
        };
        vk_check(rc, "vkCreateImage に失敗しました")?;
        let mut req = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memoryTypeBits: 0,
        };
        unsafe { (self.fns.gfx.get_image_memory_requirements)(self.device, image, &mut req) };
        Ok((image, req.size, req.alignment.max(1), req.memoryTypeBits))
    }

    pub fn bind_image_memory(&self, image: u64, memory: u64, offset: u64) -> PalResult<()> {
        let rc = unsafe { (self.fns.gfx.bind_image_memory)(self.device, image, memory, offset) };
        vk_check(rc, "vkBindImageMemory に失敗しました")
    }

    pub fn destroy_image(&self, image: u64) {
        if image != 0 {
            unsafe { (self.fns.gfx.destroy_image)(self.device, image, core::ptr::null()) };
        }
    }

    pub fn create_image_view(&self, desc: &PalImageViewDesc) -> PalResult<u64> {
        let view_type = match desc.dimension {
            PalImageViewDimension::D2 => 1,
            PalImageViewDimension::D3 => 2,
            PalImageViewDimension::Cube => 3,
            PalImageViewDimension::D2Array => 5,
            PalImageViewDimension::CubeArray => 6,
        };
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            image: desc.image,
            viewType: view_type,
            format: format_to_vk(desc.format),
            components: VkComponentMapping {
                r: 0,
                g: 0,
                b: 0,
                a: 0,
            },
            subresourceRange: VkImageSubresourceRange {
                aspectMask: desc.aspect.0,
                baseMipLevel: desc.base_mip_level,
                levelCount: desc.mip_level_count,
                baseArrayLayer: desc.base_array_layer,
                layerCount: desc.array_layer_count,
            },
        };
        let mut view: VkImageView = 0;
        let rc = unsafe {
            (self.fns.gfx.create_image_view)(self.device, &info, core::ptr::null(), &mut view)
        };
        vk_check(rc, "vkCreateImageView に失敗しました")?;
        Ok(view)
    }

    pub fn destroy_image_view(&self, view: u64) {
        if view != 0 {
            unsafe { (self.fns.gfx.destroy_image_view)(self.device, view, core::ptr::null()) };
        }
    }

    pub fn create_sampler(&self, desc: &PalSamplerDesc) -> PalResult<u64> {
        let aniso_enable = self.capabilities.sampler_anisotropy && desc.max_anisotropy > 1;
        let max_aniso = if aniso_enable {
            (desc.max_anisotropy as f32).min(self.capabilities.max_sampler_anisotropy.max(1.0))
        } else {
            1.0
        };
        let (cmp_enable, cmp_op) = match desc.compare {
            Some(op) => (VK_TRUE, compare_to_vk(op)),
            None => (VK_FALSE, 0),
        };
        let info = VkSamplerCreateInfo {
            sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            magFilter: filter_to_vk(desc.mag_filter),
            minFilter: filter_to_vk(desc.min_filter),
            mipmapMode: filter_to_vk(desc.mipmap_filter),
            addressModeU: address_to_vk(desc.address_mode_u),
            addressModeV: address_to_vk(desc.address_mode_v),
            addressModeW: address_to_vk(desc.address_mode_w),
            mipLodBias: 0.0,
            anisotropyEnable: if aniso_enable { VK_TRUE } else { VK_FALSE },
            maxAnisotropy: max_aniso,
            compareEnable: cmp_enable,
            compareOp: cmp_op,
            minLod: f32::from_bits(desc.lod_min_bits),
            maxLod: f32::from_bits(desc.lod_max_bits),
            borderColor: 0,
            unnormalizedCoordinates: VK_FALSE,
        };
        let mut sampler: VkSampler = 0;
        let rc = unsafe {
            (self.fns.gfx.create_sampler)(self.device, &info, core::ptr::null(), &mut sampler)
        };
        vk_check(rc, "vkCreateSampler に失敗しました")?;
        Ok(sampler)
    }

    pub fn destroy_sampler(&self, sampler: u64) {
        if sampler != 0 {
            unsafe { (self.fns.gfx.destroy_sampler)(self.device, sampler, core::ptr::null()) };
        }
    }

    pub fn create_graphics_pipeline(
        &self,
        desc: &PalGraphicsPipelineDesc,
    ) -> PalResult<(u64, u64)> {
        let pc_range = VkPushConstantRange {
            stageFlags: PalShaderStage::VERTEX | PalShaderStage::FRAGMENT,
            offset: 0,
            size: desc.push_constant_size,
        };
        let layout_info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            setLayoutCount: desc.set_layouts.len() as u32,
            pSetLayouts: desc.set_layouts.as_ptr(),
            pushConstantRangeCount: if desc.push_constant_size > 0 { 1 } else { 0 },
            pPushConstantRanges: if desc.push_constant_size > 0 {
                &pc_range
            } else {
                core::ptr::null()
            },
        };
        let mut pipe_layout: VkPipelineLayout = 0;
        let rc = unsafe {
            (self.fns.create_pipeline_layout)(
                self.device,
                &layout_info,
                core::ptr::null(),
                &mut pipe_layout,
            )
        };
        vk_check(rc, "vkCreatePipelineLayout (Graphics) に失敗しました")?;

        let mut vs_entry: Vec<u8> = desc.vertex_entry.as_bytes().to_vec();
        vs_entry.push(0);
        let mut fs_entry: Vec<u8> = desc.fragment_entry.as_bytes().to_vec();
        fs_entry.push(0);
        let mut stages: Vec<VkPipelineShaderStageCreateInfo> = Vec::with_capacity(2);
        stages.push(VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            stage: PalShaderStage::VERTEX,
            module: desc.vertex_module,
            pName: vs_entry.as_ptr(),
            pSpecializationInfo: core::ptr::null(),
        });
        if let Some(fs_mod) = desc.fragment_module {
            stages.push(VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                stage: PalShaderStage::FRAGMENT,
                module: fs_mod,
                pName: fs_entry.as_ptr(),
                pSpecializationInfo: core::ptr::null(),
            });
        }

        let mut bindings: Vec<VkVertexInputBindingDescription> = Vec::new();
        let mut attrs: Vec<VkVertexInputAttributeDescription> = Vec::new();
        for vb in &desc.vertex_buffers {
            bindings.push(VkVertexInputBindingDescription {
                binding: vb.binding,
                stride: vb.array_stride,
                inputRate: match vb.step_mode {
                    PalVertexStepMode::Vertex => 0,
                    PalVertexStepMode::Instance => 1,
                },
            });
            for a in &vb.attributes {
                attrs.push(VkVertexInputAttributeDescription {
                    location: a.shader_location,
                    binding: vb.binding,
                    format: vertex_format_to_vk(a.format),
                    offset: a.offset,
                });
            }
        }
        let vertex_input = VkPipelineVertexInputStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            vertexBindingDescriptionCount: bindings.len() as u32,
            pVertexBindingDescriptions: if bindings.is_empty() {
                core::ptr::null()
            } else {
                bindings.as_ptr()
            },
            vertexAttributeDescriptionCount: attrs.len() as u32,
            pVertexAttributeDescriptions: if attrs.is_empty() {
                core::ptr::null()
            } else {
                attrs.as_ptr()
            },
        };
        let input_asm = VkPipelineInputAssemblyStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            topology: match desc.topology {
                PalPrimitiveTopology::PointList => 0,
                PalPrimitiveTopology::LineList => 1,
                PalPrimitiveTopology::TriangleList => 3,
                PalPrimitiveTopology::TriangleStrip => 4,
            },
            primitiveRestartEnable: VK_FALSE,
        };
        let viewport_state = VkPipelineViewportStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            viewportCount: 1,
            pViewports: core::ptr::null(),
            scissorCount: 1,
            pScissors: core::ptr::null(),
        };
        let raster = VkPipelineRasterizationStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            depthClampEnable: VK_FALSE,
            rasterizerDiscardEnable: VK_FALSE,
            polygonMode: 0,
            cullMode: match desc.cull_mode {
                PalCullMode::None => 0,
                PalCullMode::Front => 1,
                PalCullMode::Back => 2,
            },
            frontFace: match desc.front_face {
                PalFrontFace::Ccw => 0,
                PalFrontFace::Cw => 1,
            },
            depthBiasEnable: VK_FALSE,
            depthBiasConstantFactor: 0.0,
            depthBiasClamp: 0.0,
            depthBiasSlopeFactor: 0.0,
            lineWidth: 1.0,
        };
        let multisample = VkPipelineMultisampleStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            rasterizationSamples: 1,
            sampleShadingEnable: VK_FALSE,
            minSampleShading: 0.0,
            pSampleMask: core::ptr::null(),
            alphaToCoverageEnable: VK_FALSE,
            alphaToOneEnable: VK_FALSE,
        };
        let make_stencil = |s: PalStencilFaceState, rmask: u32, wmask: u32| VkStencilOpState {
            failOp: stencil_op_to_vk(s.fail_op),
            passOp: stencil_op_to_vk(s.pass_op),
            depthFailOp: stencil_op_to_vk(s.depth_fail_op),
            compareOp: compare_to_vk(s.compare),
            compareMask: rmask,
            writeMask: wmask,
            reference: 0,
        };
        let (ds_state, depth_fmt, stencil_fmt) = match desc.depth_stencil {
            Some(ds) => (
                VkPipelineDepthStencilStateCreateInfo {
                    sType: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                    pNext: core::ptr::null(),
                    flags: 0,
                    depthTestEnable: VK_TRUE,
                    depthWriteEnable: if ds.depth_write_enabled {
                        VK_TRUE
                    } else {
                        VK_FALSE
                    },
                    depthCompareOp: compare_to_vk(ds.depth_compare),
                    depthBoundsTestEnable: VK_FALSE,
                    stencilTestEnable: if ds.stencil_write_mask != 0
                        && format_has_stencil(ds.format)
                    {
                        VK_TRUE
                    } else {
                        VK_FALSE
                    },
                    front: make_stencil(
                        ds.stencil_front,
                        ds.stencil_read_mask,
                        ds.stencil_write_mask,
                    ),
                    back: make_stencil(
                        ds.stencil_back,
                        ds.stencil_read_mask,
                        ds.stencil_write_mask,
                    ),
                    minDepthBounds: 0.0,
                    maxDepthBounds: 1.0,
                },
                format_to_vk(ds.format),
                if format_has_stencil(ds.format) {
                    format_to_vk(ds.format)
                } else {
                    VK_FORMAT_UNDEFINED
                },
            ),
            None => {
                let dummy = VkStencilOpState {
                    failOp: 0,
                    passOp: 0,
                    depthFailOp: 0,
                    compareOp: 7,
                    compareMask: 0,
                    writeMask: 0,
                    reference: 0,
                };
                (
                    VkPipelineDepthStencilStateCreateInfo {
                        sType: VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                        pNext: core::ptr::null(),
                        flags: 0,
                        depthTestEnable: VK_FALSE,
                        depthWriteEnable: VK_FALSE,
                        depthCompareOp: 7,
                        depthBoundsTestEnable: VK_FALSE,
                        stencilTestEnable: VK_FALSE,
                        front: dummy,
                        back: dummy,
                        minDepthBounds: 0.0,
                        maxDepthBounds: 1.0,
                    },
                    VK_FORMAT_UNDEFINED,
                    VK_FORMAT_UNDEFINED,
                )
            }
        };

        let mut color_fmts: Vec<VkFormat> = Vec::with_capacity(desc.color_targets.len());
        let mut blend_atts: Vec<VkPipelineColorBlendAttachmentState> =
            Vec::with_capacity(desc.color_targets.len());
        for ct in &desc.color_targets {
            color_fmts.push(format_to_vk(ct.format));
            let att = match ct.blend {
                Some(b) => VkPipelineColorBlendAttachmentState {
                    blendEnable: VK_TRUE,
                    srcColorBlendFactor: blend_factor_to_vk(b.color.src_factor),
                    dstColorBlendFactor: blend_factor_to_vk(b.color.dst_factor),
                    colorBlendOp: blend_op_to_vk(b.color.operation),
                    srcAlphaBlendFactor: blend_factor_to_vk(b.alpha.src_factor),
                    dstAlphaBlendFactor: blend_factor_to_vk(b.alpha.dst_factor),
                    alphaBlendOp: blend_op_to_vk(b.alpha.operation),
                    colorWriteMask: ct.write_mask,
                },
                None => VkPipelineColorBlendAttachmentState {
                    blendEnable: VK_FALSE,
                    srcColorBlendFactor: 1,
                    dstColorBlendFactor: 0,
                    colorBlendOp: 0,
                    srcAlphaBlendFactor: 1,
                    dstAlphaBlendFactor: 0,
                    alphaBlendOp: 0,
                    colorWriteMask: ct.write_mask,
                },
            };
            blend_atts.push(att);
        }
        let color_blend = VkPipelineColorBlendStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            logicOpEnable: VK_FALSE,
            logicOp: 0,
            attachmentCount: blend_atts.len() as u32,
            pAttachments: if blend_atts.is_empty() {
                core::ptr::null()
            } else {
                blend_atts.as_ptr()
            },
            blendConstants: [0.0, 0.0, 0.0, 0.0],
        };
        let dyn_states = [
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_BLEND_CONSTANTS,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        ];
        let dynamic = VkPipelineDynamicStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            dynamicStateCount: dyn_states.len() as u32,
            pDynamicStates: dyn_states.as_ptr(),
        };
        let rendering_info = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            pNext: core::ptr::null(),
            viewMask: 0,
            colorAttachmentCount: color_fmts.len() as u32,
            pColorAttachmentFormats: if color_fmts.is_empty() {
                core::ptr::null()
            } else {
                color_fmts.as_ptr()
            },
            depthAttachmentFormat: depth_fmt,
            stencilAttachmentFormat: stencil_fmt,
        };
        let gp_info = VkGraphicsPipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            pNext: (&rendering_info as *const VkPipelineRenderingCreateInfo).cast::<c_void>(),
            flags: 0,
            stageCount: stages.len() as u32,
            pStages: stages.as_ptr(),
            pVertexInputState: &vertex_input,
            pInputAssemblyState: &input_asm,
            pTessellationState: core::ptr::null(),
            pViewportState: &viewport_state,
            pRasterizationState: &raster,
            pMultisampleState: &multisample,
            pDepthStencilState: &ds_state,
            pColorBlendState: &color_blend,
            pDynamicState: &dynamic,
            layout: pipe_layout,
            renderPass: 0,
            subpass: 0,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rc = unsafe {
            (self.fns.gfx.create_graphics_pipelines)(
                self.device,
                desc.pipeline_cache,
                1,
                &gp_info,
                core::ptr::null(),
                &mut pipeline,
            )
        };
        if rc != VK_SUCCESS {
            unsafe {
                (self.fns.destroy_pipeline_layout)(self.device, pipe_layout, core::ptr::null());
            }
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkCreateGraphicsPipelines に失敗しました",
            ));
        }
        Ok((pipe_layout, pipeline))
    }
}
