use alloc::vec::Vec;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{
    PalBindingDesc, PalBufferBindEntry, PalBufferDesc, PalDescriptorType, PalShaderStage,
};
use crate::types_gfx::PalDescriptorBindEntry;
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_graphics::{descriptor_type_to_vk, layout_to_vk};
use crate::vk_session::vk_check;
use crate::vk_types_graphics::VkDescriptorImageInfo;

impl VkDeviceHandle {
    pub fn create_buffer(&self, desc: PalBufferDesc) -> PalResult<(u64, u64, u64, u32)> {
        let concurrent = desc.concurrent_sharing && self.unique_queue_families.len() > 1;
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            size: desc.size.max(4),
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
        };
        let mut buf: VkBuffer = 0;
        let rc =
            unsafe { (self.fns.create_buffer)(self.device, &info, core::ptr::null(), &mut buf) };
        vk_check(rc, "vkCreateBuffer に失敗しました")?;
        let req_in = VkBufferMemoryRequirementsInfo2 {
            sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
            pNext: core::ptr::null(),
            buffer: buf,
        };
        let mut req_out = VkMemoryRequirements2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            pNext: core::ptr::null_mut(),
            memoryRequirements: VkMemoryRequirements {
                size: 0,
                alignment: 1,
                memoryTypeBits: 0,
            },
        };
        unsafe { (self.fns.get_buffer_memory_requirements2)(self.device, &req_in, &mut req_out) };
        let r = req_out.memoryRequirements;
        Ok((buf, r.size, r.alignment.max(1), r.memoryTypeBits))
    }

    pub fn bind_buffer_memory(&self, buffer: u64, memory: u64, offset: u64) -> PalResult<()> {
        let bind = VkBindBufferMemoryInfo {
            sType: VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
            pNext: core::ptr::null(),
            buffer,
            memory,
            memoryOffset: offset,
        };
        let rc = unsafe { (self.fns.bind_buffer_memory2)(self.device, 1, &bind) };
        vk_check(rc, "vkBindBufferMemory2 に失敗しました")
    }

    pub fn buffer_device_address(&self, buffer: u64) -> PalResult<u64> {
        if !self.capabilities.buffer_device_address {
            return Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "Buffer Device Address が非対応です",
            ));
        }
        let info = VkBufferDeviceAddressInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            pNext: core::ptr::null(),
            buffer,
        };
        Ok(unsafe { (self.fns.get_buffer_device_address)(self.device, &info) })
    }

    pub fn destroy_buffer(&self, buffer: u64) {
        if buffer != 0 {
            unsafe { (self.fns.destroy_buffer)(self.device, buffer, core::ptr::null()) };
        }
    }

    pub fn create_shader_module(&self, words: &[u32]) -> PalResult<u64> {
        let code_size = words.len().checked_mul(4).ok_or_else(|| {
            PalError::new(PalErrorKind::InvalidInput, "SPIR-V サイズが溢れました")
        })?;
        let info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            codeSize: code_size,
            pCode: words.as_ptr(),
        };
        let mut module: VkShaderModule = 0;
        let rc = unsafe {
            (self.fns.create_shader_module)(self.device, &info, core::ptr::null(), &mut module)
        };
        vk_check(rc, "vkCreateShaderModule に失敗しました")?;
        Ok(module)
    }

    pub fn destroy_shader_module(&self, module: u64) {
        if module != 0 {
            unsafe { (self.fns.destroy_shader_module)(self.device, module, core::ptr::null()) };
        }
    }

    pub fn create_descriptor_set_layout(&self, bindings: &[PalBindingDesc]) -> PalResult<u64> {
        let mut vk_bindings: Vec<VkDescriptorSetLayoutBinding> = Vec::with_capacity(bindings.len());
        let mut vk_flags: Vec<VkFlags> = Vec::with_capacity(bindings.len());
        let mut has_update_after_bind = false;
        for b in bindings {
            if (b.binding_flags & 0x01) != 0 {
                has_update_after_bind = true;
            }
            vk_bindings.push(VkDescriptorSetLayoutBinding {
                binding: b.binding,
                descriptorType: descriptor_type_to_vk(b.descriptor_type),
                descriptorCount: b.count,
                stageFlags: b.stage_flags.0,
                pImmutableSamplers: core::ptr::null(),
            });
            vk_flags.push(b.binding_flags);
        }
        let flags_info = VkDescriptorSetLayoutBindingFlagsCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
            pNext: core::ptr::null(),
            bindingCount: vk_flags.len() as u32,
            pBindingFlags: vk_flags.as_ptr(),
        };
        let use_flags = !vk_flags.is_empty() && vk_flags.iter().any(|&f| f != 0);
        let info = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: if use_flags {
                (&flags_info as *const VkDescriptorSetLayoutBindingFlagsCreateInfo).cast()
            } else {
                core::ptr::null()
            },
            flags: if has_update_after_bind {
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
            } else {
                0
            },
            bindingCount: vk_bindings.len() as u32,
            pBindings: vk_bindings.as_ptr(),
        };
        let mut layout: VkDescriptorSetLayout = 0;
        let rc = unsafe {
            (self.fns.create_descriptor_set_layout)(
                self.device,
                &info,
                core::ptr::null(),
                &mut layout,
            )
        };
        vk_check(rc, "vkCreateDescriptorSetLayout に失敗しました")?;
        Ok(layout)
    }

    pub fn destroy_descriptor_set_layout(&self, layout: u64) {
        if layout != 0 {
            unsafe {
                (self.fns.destroy_descriptor_set_layout)(self.device, layout, core::ptr::null());
            }
        }
    }

    pub fn create_descriptor_pool_and_set(
        &self,
        layout: u64,
        entries: &[PalBufferBindEntry],
    ) -> PalResult<(u64, u64)> {
        let mut storage_cnt = 0u32;
        let mut uniform_cnt = 0u32;
        for e in entries {
            match e.descriptor_type {
                PalDescriptorType::UniformBuffer => uniform_cnt = uniform_cnt.saturating_add(1),
                _ => storage_cnt = storage_cnt.saturating_add(1),
            }
        }
        let mut sizes: Vec<VkDescriptorPoolSize> = Vec::new();
        if storage_cnt > 0 {
            sizes.push(VkDescriptorPoolSize {
                kind: 7,
                descriptorCount: storage_cnt,
            });
        }
        if uniform_cnt > 0 {
            sizes.push(VkDescriptorPoolSize {
                kind: 6,
                descriptorCount: uniform_cnt,
            });
        }
        if sizes.is_empty() {
            sizes.push(VkDescriptorPoolSize {
                kind: 7,
                descriptorCount: 1,
            });
        }
        let pool_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        let mut pool: VkDescriptorPool = 0;
        let rc = unsafe {
            (self.fns.create_descriptor_pool)(self.device, &pool_info, core::ptr::null(), &mut pool)
        };
        vk_check(rc, "vkCreateDescriptorPool に失敗しました")?;

        let alloc_info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            descriptorPool: pool,
            descriptorSetCount: 1,
            pSetLayouts: &layout,
        };
        let mut set: VkDescriptorSet = 0;
        let rc = unsafe { (self.fns.allocate_descriptor_sets)(self.device, &alloc_info, &mut set) };
        if rc != VK_SUCCESS {
            unsafe { (self.fns.destroy_descriptor_pool)(self.device, pool, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkAllocateDescriptorSets に失敗しました",
            ));
        }

        let buf_infos: Vec<VkDescriptorBufferInfo> = entries
            .iter()
            .map(|e| VkDescriptorBufferInfo {
                buffer: e.buffer,
                offset: e.offset,
                range: e.range,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = entries
            .iter()
            .zip(buf_infos.iter())
            .map(|(e, bi)| VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: core::ptr::null(),
                dstSet: set,
                dstBinding: e.binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: descriptor_type_to_vk(e.descriptor_type),
                pImageInfo: core::ptr::null(),
                pBufferInfo: bi,
                pTexelBufferView: core::ptr::null(),
            })
            .collect();
        if !writes.is_empty() {
            unsafe {
                (self.fns.update_descriptor_sets)(
                    self.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    core::ptr::null(),
                );
            }
        }
        Ok((pool, set))
    }

    pub fn destroy_descriptor_pool(&self, pool: u64) {
        if pool != 0 {
            unsafe { (self.fns.destroy_descriptor_pool)(self.device, pool, core::ptr::null()) };
        }
    }

    pub fn create_compute_pipeline(
        &self,
        set_layouts: &[u64],
        push_constant_size: u32,
        shader_module: u64,
        entry_point: &str,
    ) -> PalResult<(u64, u64)> {
        self.create_compute_pipeline_cached(
            set_layouts,
            push_constant_size,
            shader_module,
            entry_point,
            0,
        )
    }

    pub fn create_compute_pipeline_cached(
        &self,
        set_layouts: &[u64],
        push_constant_size: u32,
        shader_module: u64,
        entry_point: &str,
        pipeline_cache: u64,
    ) -> PalResult<(u64, u64)> {
        let pc_range = VkPushConstantRange {
            stageFlags: PalShaderStage::COMPUTE,
            offset: 0,
            size: push_constant_size,
        };
        let layout_info = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            setLayoutCount: set_layouts.len() as u32,
            pSetLayouts: set_layouts.as_ptr(),
            pushConstantRangeCount: if push_constant_size > 0 { 1 } else { 0 },
            pPushConstantRanges: if push_constant_size > 0 {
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
        vk_check(rc, "vkCreatePipelineLayout に失敗しました")?;

        let mut entry_c: Vec<u8> = entry_point.as_bytes().to_vec();
        entry_c.push(0);
        let pipe_info = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                stage: PalShaderStage::COMPUTE,
                module: shader_module,
                pName: entry_c.as_ptr(),
                pSpecializationInfo: core::ptr::null(),
            },
            layout: pipe_layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipeline: VkPipeline = 0;
        let rc = unsafe {
            (self.fns.create_compute_pipelines)(
                self.device,
                pipeline_cache,
                1,
                &pipe_info,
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
                "vkCreateComputePipelines に失敗しました",
            ));
        }
        Ok((pipe_layout, pipeline))
    }

    pub fn destroy_compute_pipeline(&self, layout: u64, pipeline: u64) {
        unsafe {
            if pipeline != 0 {
                (self.fns.destroy_pipeline)(self.device, pipeline, core::ptr::null());
            }
            if layout != 0 {
                (self.fns.destroy_pipeline_layout)(self.device, layout, core::ptr::null());
            }
        }
    }

    /// バッファ／画像／サンプラー混在のデスクリプタセットを確保・更新します。
    pub fn create_descriptor_pool_and_set_ex(
        &self,
        layout: u64,
        entries: &[PalDescriptorBindEntry],
    ) -> PalResult<(u64, u64)> {
        let mut counts = [0u32; 6];
        let bump = |arr: &mut [u32; 6], idx: usize| {
            if let Some(c) = arr.get_mut(idx) {
                *c = c.saturating_add(1);
            }
        };
        for e in entries {
            let dt = match e {
                PalDescriptorBindEntry::Buffer {
                    descriptor_type, ..
                }
                | PalDescriptorBindEntry::Image {
                    descriptor_type, ..
                } => *descriptor_type,
                PalDescriptorBindEntry::Sampler { .. } => PalDescriptorType::Sampler,
            };
            match dt {
                PalDescriptorType::Sampler => bump(&mut counts, 0),
                PalDescriptorType::CombinedImageSampler => bump(&mut counts, 1),
                PalDescriptorType::SampledImage => bump(&mut counts, 2),
                PalDescriptorType::StorageImage => bump(&mut counts, 3),
                PalDescriptorType::UniformBuffer => bump(&mut counts, 4),
                PalDescriptorType::StorageBuffer => bump(&mut counts, 5),
            }
        }
        let kinds = [0i32, 1, 2, 3, 6, 7];
        let mut sizes: Vec<VkDescriptorPoolSize> = Vec::new();
        for (&kind, &cnt) in kinds.iter().zip(counts.iter()) {
            if cnt > 0 {
                sizes.push(VkDescriptorPoolSize {
                    kind,
                    descriptorCount: cnt,
                });
            }
        }
        if sizes.is_empty() {
            sizes.push(VkDescriptorPoolSize {
                kind: 7,
                descriptorCount: 1,
            });
        }
        let pool_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        let mut pool: VkDescriptorPool = 0;
        let rc = unsafe {
            (self.fns.create_descriptor_pool)(self.device, &pool_info, core::ptr::null(), &mut pool)
        };
        vk_check(rc, "vkCreateDescriptorPool に失敗しました")?;

        let alloc_info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            descriptorPool: pool,
            descriptorSetCount: 1,
            pSetLayouts: &layout,
        };
        let mut set: VkDescriptorSet = 0;
        let rc = unsafe { (self.fns.allocate_descriptor_sets)(self.device, &alloc_info, &mut set) };
        if rc != VK_SUCCESS {
            unsafe { (self.fns.destroy_descriptor_pool)(self.device, pool, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkAllocateDescriptorSets に失敗しました",
            ));
        }

        let mut buf_infos: Vec<VkDescriptorBufferInfo> = Vec::with_capacity(entries.len());
        let mut img_infos: Vec<VkDescriptorImageInfo> = Vec::with_capacity(entries.len());
        for e in entries {
            buf_infos.push(match *e {
                PalDescriptorBindEntry::Buffer {
                    buffer,
                    offset,
                    range,
                    ..
                } => VkDescriptorBufferInfo {
                    buffer,
                    offset,
                    range,
                },
                _ => VkDescriptorBufferInfo {
                    buffer: 0,
                    offset: 0,
                    range: 0,
                },
            });
            img_infos.push(match *e {
                PalDescriptorBindEntry::Image {
                    image_view,
                    layout,
                    sampler,
                    ..
                } => VkDescriptorImageInfo {
                    sampler,
                    imageView: image_view,
                    imageLayout: layout_to_vk(layout),
                },
                PalDescriptorBindEntry::Sampler { sampler, .. } => VkDescriptorImageInfo {
                    sampler,
                    imageView: 0,
                    imageLayout: 0,
                },
                _ => VkDescriptorImageInfo {
                    sampler: 0,
                    imageView: 0,
                    imageLayout: 0,
                },
            });
        }
        let mut writes: Vec<VkWriteDescriptorSet> = Vec::with_capacity(entries.len());
        for ((e, bi), ii) in entries.iter().zip(buf_infos.iter()).zip(img_infos.iter()) {
            let w = match *e {
                PalDescriptorBindEntry::Buffer {
                    binding,
                    array_element,
                    descriptor_type,
                    ..
                } => VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: core::ptr::null(),
                    dstSet: set,
                    dstBinding: binding,
                    dstArrayElement: array_element,
                    descriptorCount: 1,
                    descriptorType: descriptor_type_to_vk(descriptor_type),
                    pImageInfo: core::ptr::null(),
                    pBufferInfo: bi,
                    pTexelBufferView: core::ptr::null(),
                },
                PalDescriptorBindEntry::Image {
                    binding,
                    array_element,
                    descriptor_type,
                    ..
                } => VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: core::ptr::null(),
                    dstSet: set,
                    dstBinding: binding,
                    dstArrayElement: array_element,
                    descriptorCount: 1,
                    descriptorType: descriptor_type_to_vk(descriptor_type),
                    pImageInfo: (ii as *const VkDescriptorImageInfo).cast(),
                    pBufferInfo: core::ptr::null(),
                    pTexelBufferView: core::ptr::null(),
                },
                PalDescriptorBindEntry::Sampler {
                    binding,
                    array_element,
                    ..
                } => VkWriteDescriptorSet {
                    sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: core::ptr::null(),
                    dstSet: set,
                    dstBinding: binding,
                    dstArrayElement: array_element,
                    descriptorCount: 1,
                    descriptorType: descriptor_type_to_vk(PalDescriptorType::Sampler),
                    pImageInfo: (ii as *const VkDescriptorImageInfo).cast(),
                    pBufferInfo: core::ptr::null(),
                    pTexelBufferView: core::ptr::null(),
                },
            };
            writes.push(w);
        }
        if !writes.is_empty() {
            unsafe {
                (self.fns.update_descriptor_sets)(
                    self.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    core::ptr::null(),
                );
            }
        }
        Ok((pool, set))
    }
}
