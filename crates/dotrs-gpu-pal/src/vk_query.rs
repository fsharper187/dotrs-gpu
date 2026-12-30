use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::zeroed;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{
    PalAdapterInfo, PalAdapterKind, PalCapabilities, PalMemoryType, PalQueueFamilyInfo,
};
use crate::vk_defs::*;
use crate::vk_ext::{build_bindless_caps, query_external_memory_caps};
use crate::vk_fns::InstanceFns;
use crate::vk_session::VkInstanceHandle;
use crate::vk_wsi::device_supports_swapchain;

fn c_bytes_to_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let slice = bytes.get(..end).unwrap_or(&[]);
    String::from_utf8_lossy(slice).into_owned()
}

fn device_type_to_kind(dt: i32) -> PalAdapterKind {
    match dt {
        1 => PalAdapterKind::IntegratedGpu,
        2 => PalAdapterKind::DiscreteGpu,
        3 => PalAdapterKind::VirtualGpu,
        4 => PalAdapterKind::Cpu,
        _ => PalAdapterKind::Other,
    }
}

pub(crate) fn query_adapter_info(
    fns: &InstanceFns,
    idx: usize,
    pd: VkPhysicalDevice,
) -> PalAdapterInfo {
    let mut p12: VkPhysicalDeviceVulkan12Properties = unsafe { zeroed() };
    p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    let mut p11: VkPhysicalDeviceVulkan11Properties = unsafe { zeroed() };
    p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    p11.pNext = (&mut p12 as *mut VkPhysicalDeviceVulkan12Properties).cast();
    let mut p2: VkPhysicalDeviceProperties2 = unsafe { zeroed() };
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = (&mut p11 as *mut VkPhysicalDeviceVulkan11Properties).cast();
    unsafe { (fns.get_physical_device_properties2)(pd, &mut p2) };

    let mut f13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    let mut f12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = (&mut f13 as *mut VkPhysicalDeviceVulkan13Features).cast();
    let mut f11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = (&mut f12 as *mut VkPhysicalDeviceVulkan12Features).cast();
    let mut f2: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = (&mut f11 as *mut VkPhysicalDeviceVulkan11Features).cast();
    unsafe { (fns.get_physical_device_features2)(pd, &mut f2) };

    let mut mem2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
    mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    unsafe { (fns.get_physical_device_memory_properties2)(pd, &mut mem2) };
    let mp = mem2.memoryProperties;
    let mut memory_types = Vec::new();
    let mcount = (mp.memoryTypeCount as usize).min(VK_MAX_MEMORY_TYPES);
    for i in 0..mcount {
        if let Some(mt) = mp.memoryTypes.get(i) {
            let mut flags = 0u32;
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
                flags |= PalMemoryType::DEVICE_LOCAL;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 {
                flags |= PalMemoryType::HOST_VISIBLE;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 {
                flags |= PalMemoryType::HOST_COHERENT;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0 {
                flags |= PalMemoryType::HOST_CACHED;
            }
            let heap_size = mp
                .memoryHeaps
                .get(mt.heapIndex as usize)
                .map(|h| h.size)
                .unwrap_or(0);
            memory_types.push(PalMemoryType {
                index: i as u32,
                property_flags: flags,
                heap_index: mt.heapIndex,
                heap_size,
            });
        }
    }

    let mut qcount: u32 = 0;
    unsafe {
        (fns.get_physical_device_queue_family_properties2)(pd, &mut qcount, core::ptr::null_mut());
    }
    let mut raw_q: Vec<VkQueueFamilyProperties2> = vec![
        VkQueueFamilyProperties2 {
            sType: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            pNext: core::ptr::null_mut(),
            queueFamilyProperties: unsafe { zeroed() },
        };
        qcount as usize
    ];
    if qcount > 0 {
        unsafe {
            (fns.get_physical_device_queue_family_properties2)(pd, &mut qcount, raw_q.as_mut_ptr());
        }
    }
    let mut queue_families = Vec::new();
    let mut best_ts_bits = 0u32;
    for (i, q) in raw_q.iter().enumerate() {
        let qp = q.queueFamilyProperties;
        let mut qflags = 0u32;
        if (qp.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::GRAPHICS;
        }
        if (qp.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::COMPUTE;
        }
        if (qp.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::TRANSFER;
        }
        if (qflags & PalQueueFamilyInfo::COMPUTE) != 0 && qp.timestampValidBits > best_ts_bits {
            best_ts_bits = qp.timestampValidBits;
        }
        queue_families.push(PalQueueFamilyInfo {
            index: i as u32,
            queue_flags: qflags,
            queue_count: qp.queueCount,
            timestamp_valid_bits: qp.timestampValidBits,
        });
    }

    let limits = p2.properties.limits;
    let caps = PalCapabilities {
        shader_int64: f2.features.shaderInt64 == VK_TRUE,
        shader_int16: f2.features.shaderInt16 == VK_TRUE,
        storage_buffer_8bit: f12.storageBuffer8BitAccess == VK_TRUE,
        storage_buffer_16bit: f11.storageBuffer16BitAccess == VK_TRUE,
        max_compute_shared_memory_size: limits.maxComputeSharedMemorySize,
        max_compute_workgroup_invocations: limits.maxComputeWorkGroupInvocations,
        max_compute_workgroup_size: limits.maxComputeWorkGroupSize,
        max_storage_buffer_range: limits.maxStorageBufferRange,
        max_push_constants_size: limits.maxPushConstantsSize,
        subgroup_size: p11.subgroupSize,
        subgroup_supported_operations: p11.subgroupSupportedOperations,
        buffer_device_address: f12.bufferDeviceAddress == VK_TRUE,
        timestamp_compute_and_graphics: limits.timestampComputeAndGraphics == VK_TRUE,
        timestamp_period_nanos: limits.timestampPeriod,
        descriptor_indexing: f12.descriptorIndexing == VK_TRUE,
        bindless_max_sampled_images: p12.maxPerStageDescriptorUpdateAfterBindSampledImages,
        bindless_max_storage_buffers: p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers,
        draw_indirect_count: f12.drawIndirectCount == VK_TRUE,
        dynamic_rendering: f13.dynamicRendering == VK_TRUE,
        synchronization2: f13.synchronization2 == VK_TRUE,
        timeline_semaphore: f12.timelineSemaphore == VK_TRUE,
        dual_source_blend: f2.features.dualSrcBlend == VK_TRUE,
        dual_source_blending: f2.features.dualSrcBlend == VK_TRUE,
        independent_blend: f2.features.independentBlend == VK_TRUE,
        multi_draw_indirect: f2.features.multiDrawIndirect == VK_TRUE,
        sampler_anisotropy: f2.features.samplerAnisotropy == VK_TRUE,
        max_sampler_anisotropy: limits.maxSamplerAnisotropy,
        texture_compression_bc: f2.features.textureCompressionBC == VK_TRUE,
        image_cube_array: f2.features.imageCubeArray == VK_TRUE,
        fragment_stores_and_atomics: f2.features.fragmentStoresAndAtomics == VK_TRUE,
        vertex_pipeline_stores_and_atomics: f2.features.vertexPipelineStoresAndAtomics == VK_TRUE,
        max_color_attachments: limits.maxColorAttachments,
        max_image_dimension_2d: limits.maxImageDimension2D,
        max_image_dimension_3d: limits.maxImageDimension3D,
        max_image_array_layers: limits.maxImageArrayLayers,
        min_storage_buffer_offset_alignment: limits.minStorageBufferOffsetAlignment.max(1),
        min_uniform_buffer_offset_alignment: limits.minUniformBufferOffsetAlignment.max(1),
        optimal_buffer_copy_offset_alignment: limits.optimalBufferCopyOffsetAlignment.max(1),
        optimal_buffer_copy_row_pitch_alignment: limits.optimalBufferCopyRowPitchAlignment.max(1),
        non_coherent_atom_size: limits.nonCoherentAtomSize.max(1),
        timestamp_valid_bits: best_ts_bits,
        swapchain_supported: device_supports_swapchain(fns, pd),
        bindless: build_bindless_caps(&f12, &p12),
        external_memory: query_external_memory_caps(fns, pd),
    };

    PalAdapterInfo {
        index: idx,
        name: c_bytes_to_string(&p2.properties.deviceName),
        vendor_id: p2.properties.vendorID,
        device_id: p2.properties.deviceID,
        api_version: p2.properties.apiVersion,
        driver_version: p2.properties.driverVersion,
        pipeline_cache_uuid: p2.properties.pipelineCacheUUID,
        driver_name: c_bytes_to_string(&p12.driverName),
        driver_info: c_bytes_to_string(&p12.driverInfo),
        kind: device_type_to_kind(p2.properties.deviceType),
        capabilities: caps,
        memory_types,
        queue_families,
    }
}

pub(crate) fn pick_queue_families(
    inst: &VkInstanceHandle,
    pd: VkPhysicalDevice,
    families: &[PalQueueFamilyInfo],
    compatible_surface: Option<u64>,
) -> PalResult<(u32, u32, u32)> {
    let unified = if let Some(surf) = compatible_surface {
        families
            .iter()
            .find(|q| {
                (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) != 0
                    && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
                    && inst.queue_supports_surface(pd, q.index, surf)
            })
            .ok_or_else(|| {
                PalError::new(
                    PalErrorKind::NoSuitableAdapter,
                    "指定サーフェスへ Present 可能な Unified キューファミリが見つかりません",
                )
            })?
            .index
    } else {
        families
            .iter()
            .find(|q| {
                (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) != 0
                    && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
            })
            .or_else(|| {
                families
                    .iter()
                    .find(|q| (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0)
            })
            .ok_or_else(|| {
                PalError::new(
                    PalErrorKind::NoSuitableAdapter,
                    "Compute 対応キューファミリが見つかりません",
                )
            })?
            .index
    };
    let async_compute = families
        .iter()
        .find(|q| {
            (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
                && (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) == 0
        })
        .map(|q| q.index)
        .unwrap_or(unified);
    let transfer = families
        .iter()
        .find(|q| {
            (q.queue_flags & PalQueueFamilyInfo::TRANSFER) != 0
                && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) == 0
                && (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) == 0
        })
        .map(|q| q.index)
        .unwrap_or(unified);
    Ok((unified, async_compute, transfer))
}
