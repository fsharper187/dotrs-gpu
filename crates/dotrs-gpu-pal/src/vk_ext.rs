#![allow(non_snake_case, dead_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{PalCommand, PalDescriptorType, PalQueueRole};
use crate::types_ext::{
    PalBindlessCapabilities, PalExternalMemoryCapabilities, PalExternalMemoryHandleKind,
};
use crate::types_gfx::PalDescriptorBindEntry;
use crate::vk_cmd::record_command_buffer;
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_fns::{InstanceFns, PfnVkGetDeviceProcAddr};
use crate::vk_graphics::{descriptor_type_to_vk, layout_to_vk};
use crate::vk_session::vk_check;
use crate::vk_types_ext::*;
use crate::vk_types_graphics::*;
use crate::vk_types_wsi::VkExtensionProperties;
use crate::vk_wsi::c_ext_eq;

macro_rules! load_opt_ext_fn {
    ($gdpa:expr, $dev:expr, $name:literal, $ty:ty) => {{
        let raw = unsafe { ($gdpa)($dev, $name.as_ptr()) };
        raw.map(|f| unsafe { core::mem::transmute::<unsafe extern "system" fn(), $ty>(f) })
    }};
}

/// Optional な External Memory デバイス関数テーブルです。
#[derive(Default)]
pub struct DeviceExternalMemoryFns {
    #[cfg(target_os = "windows")]
    pub get_memory_win32_handle_khr: Option<
        unsafe extern "system" fn(
            VkDevice,
            *const VkMemoryGetWin32HandleInfoKHR,
            *mut *mut c_void,
        ) -> VkResult,
    >,
    #[cfg(target_os = "windows")]
    pub get_memory_win32_handle_properties_khr: Option<
        unsafe extern "system" fn(
            VkDevice,
            VkFlags,
            *const c_void,
            *mut VkMemoryWin32HandlePropertiesKHR,
        ) -> VkResult,
    >,
    #[cfg(target_os = "linux")]
    pub get_memory_fd_khr: Option<
        unsafe extern "system" fn(VkDevice, *const VkMemoryGetFdInfoKHR, *mut i32) -> VkResult,
    >,
    #[cfg(target_os = "linux")]
    pub get_memory_fd_properties_khr: Option<
        unsafe extern "system" fn(VkDevice, VkFlags, i32, *mut VkMemoryFdPropertiesKHR) -> VkResult,
    >,
}

impl DeviceExternalMemoryFns {
    pub(crate) fn load(gdpa: PfnVkGetDeviceProcAddr, dev: VkDevice) -> Self {
        Self {
            #[cfg(target_os = "windows")]
            get_memory_win32_handle_khr: load_opt_ext_fn!(
                gdpa,
                dev,
                b"vkGetMemoryWin32HandleKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkMemoryGetWin32HandleInfoKHR,
                    *mut *mut c_void,
                ) -> VkResult
            ),
            #[cfg(target_os = "windows")]
            get_memory_win32_handle_properties_khr: load_opt_ext_fn!(
                gdpa,
                dev,
                b"vkGetMemoryWin32HandlePropertiesKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkFlags,
                    *const c_void,
                    *mut VkMemoryWin32HandlePropertiesKHR,
                ) -> VkResult
            ),
            #[cfg(target_os = "linux")]
            get_memory_fd_khr: load_opt_ext_fn!(
                gdpa,
                dev,
                b"vkGetMemoryFdKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    *const VkMemoryGetFdInfoKHR,
                    *mut i32,
                ) -> VkResult
            ),
            #[cfg(target_os = "linux")]
            get_memory_fd_properties_khr: load_opt_ext_fn!(
                gdpa,
                dev,
                b"vkGetMemoryFdPropertiesKHR\0",
                unsafe extern "system" fn(
                    VkDevice,
                    VkFlags,
                    i32,
                    *mut VkMemoryFdPropertiesKHR,
                ) -> VkResult
            ),
        }
    }
}

/// 検出済みデバイス External Memory 拡張フラグです。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EnabledExternalMemoryExts {
    pub(crate) win32: bool,
    pub(crate) fd: bool,
    pub(crate) dma_buf: bool,
}

impl EnabledExternalMemoryExts {
    pub(crate) fn push_c_names(&self, out: &mut Vec<*const u8>) {
        #[cfg(target_os = "windows")]
        if self.win32 {
            out.push(b"VK_KHR_external_memory_win32\0".as_ptr());
        }
        #[cfg(target_os = "linux")]
        {
            if self.fd {
                out.push(b"VK_KHR_external_memory_fd\0".as_ptr());
            }
            if self.dma_buf {
                out.push(b"VK_EXT_external_memory_dma_buf\0".as_ptr());
            }
        }
    }
}

pub(crate) fn query_device_external_memory_exts(
    fns: &InstanceFns,
    pd: VkPhysicalDevice,
) -> EnabledExternalMemoryExts {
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
        return EnabledExternalMemoryExts::default();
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
        return EnabledExternalMemoryExts::default();
    }
    props.truncate(count as usize);

    let mut exts = EnabledExternalMemoryExts::default();
    for p in &props {
        if cfg!(target_os = "windows")
            && c_ext_eq(&p.extensionName, b"VK_KHR_external_memory_win32")
        {
            exts.win32 = true;
        } else if cfg!(target_os = "linux")
            && c_ext_eq(&p.extensionName, b"VK_KHR_external_memory_fd")
        {
            exts.fd = true;
        } else if cfg!(target_os = "linux")
            && c_ext_eq(&p.extensionName, b"VK_EXT_external_memory_dma_buf")
        {
            exts.dma_buf = true;
        }
    }
    exts
}

fn query_buf_ext_mem_ok(fns: &InstanceFns, pd: VkPhysicalDevice, handle_type: VkFlags) -> bool {
    let Some(query_fn) = fns.get_physical_device_external_buffer_properties else {
        return false;
    };
    let info = VkPhysicalDeviceExternalBufferInfo {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        pNext: core::ptr::null(),
        flags: 0,
        usage: 0x0000_0023, // TRANSFER_SRC | TRANSFER_DST | STORAGE_BUFFER
        handleType: handle_type,
    };
    let mut props = VkExternalBufferProperties {
        sType: VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES,
        pNext: core::ptr::null_mut(),
        externalMemoryProperties: VkExternalMemoryProperties::default(),
    };
    unsafe { query_fn(pd, &info, &mut props) };
    let feat = props.externalMemoryProperties.externalMemoryFeatures;
    (feat & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) != 0
        && (feat & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0
}

pub(crate) fn query_external_memory_caps(
    fns: &InstanceFns,
    pd: VkPhysicalDevice,
) -> PalExternalMemoryCapabilities {
    let exts = query_device_external_memory_exts(fns, pd);
    let mut caps = PalExternalMemoryCapabilities::default();
    if exts.win32 {
        caps.opaque_win32 =
            query_buf_ext_mem_ok(fns, pd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT);
        caps.d3d11_texture =
            query_buf_ext_mem_ok(fns, pd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT);
        caps.d3d12_resource =
            query_buf_ext_mem_ok(fns, pd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT);
    }
    if exts.fd {
        caps.opaque_fd =
            query_buf_ext_mem_ok(fns, pd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
    }
    if exts.dma_buf {
        caps.dma_buf =
            query_buf_ext_mem_ok(fns, pd, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
    }
    caps
}

pub(crate) fn build_bindless_caps(
    f12: &VkPhysicalDeviceVulkan12Features,
    p12: &VkPhysicalDeviceVulkan12Properties,
) -> PalBindlessCapabilities {
    PalBindlessCapabilities {
        partially_bound: f12.descriptorBindingPartiallyBound == VK_TRUE,
        sampled_image_update_after_bind: f12.descriptorBindingSampledImageUpdateAfterBind
            == VK_TRUE,
        storage_image_update_after_bind: f12.descriptorBindingStorageImageUpdateAfterBind
            == VK_TRUE,
        storage_buffer_update_after_bind: f12.descriptorBindingStorageBufferUpdateAfterBind
            == VK_TRUE,
        update_unused_while_pending: f12.descriptorBindingUpdateUnusedWhilePending == VK_TRUE,
        variable_descriptor_count: f12.descriptorBindingVariableDescriptorCount == VK_TRUE,
        runtime_descriptor_array: f12.runtimeDescriptorArray == VK_TRUE,
        sampled_image_non_uniform_indexing: f12.shaderSampledImageArrayNonUniformIndexing
            == VK_TRUE,
        storage_image_non_uniform_indexing: f12.shaderStorageImageArrayNonUniformIndexing
            == VK_TRUE,
        storage_buffer_non_uniform_indexing: f12.shaderStorageBufferArrayNonUniformIndexing
            == VK_TRUE,
        max_update_after_bind_descriptors_in_all_pools: p12.maxUpdateAfterBindDescriptorsInAllPools,
        max_sampled_images: p12.maxDescriptorSetUpdateAfterBindSampledImages,
        max_storage_images: p12.maxDescriptorSetUpdateAfterBindStorageImages,
        max_storage_buffers: p12.maxDescriptorSetUpdateAfterBindStorageBuffers,
        max_samplers: p12.maxDescriptorSetUpdateAfterBindSamplers,
    }
}

pub(crate) fn handle_kind_to_vk_bit(kind: PalExternalMemoryHandleKind) -> PalResult<VkFlags> {
    match kind {
        PalExternalMemoryHandleKind::OpaqueWin32 => {
            Ok(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT)
        }
        PalExternalMemoryHandleKind::D3d11Texture => {
            Ok(VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT)
        }
        PalExternalMemoryHandleKind::D3d12Resource => {
            Ok(VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT)
        }
        PalExternalMemoryHandleKind::OpaqueFd => Ok(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT),
        PalExternalMemoryHandleKind::DmaBuf => Ok(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT),
        PalExternalMemoryHandleKind::BareMetalShared => Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "BareMetalShared ハンドルは Vulkan バックエンドでは非対応です",
        )),
    }
}

fn descriptor_type_to_pool_kind(dt: PalDescriptorType) -> i32 {
    match dt {
        PalDescriptorType::Sampler => 0,
        PalDescriptorType::CombinedImageSampler => 1,
        PalDescriptorType::SampledImage => 2,
        PalDescriptorType::StorageImage => 3,
        PalDescriptorType::UniformBuffer => 6,
        PalDescriptorType::StorageBuffer => 7,
    }
}

impl VkDeviceHandle {
    /// PipelineCache を作成します（`initial_data` が `None` なら空キャッシュ）。
    pub fn create_pipeline_cache(&self, initial_data: Option<&[u8]>) -> PalResult<u64> {
        let (size, ptr) = match initial_data {
            Some(bytes) if !bytes.is_empty() => (bytes.len(), bytes.as_ptr().cast::<c_void>()),
            _ => (0, core::ptr::null()),
        };
        let ci = VkPipelineCacheCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            initialDataSize: size,
            pInitialData: ptr,
        };
        let mut cache: VkPipelineCache = 0;
        let rc = unsafe {
            (self.fns.create_pipeline_cache)(self.device, &ci, core::ptr::null(), &mut cache)
        };
        vk_check(rc, "vkCreatePipelineCache に失敗しました")?;
        Ok(cache)
    }

    pub fn destroy_pipeline_cache(&self, cache: u64) {
        if cache != 0 {
            unsafe { (self.fns.destroy_pipeline_cache)(self.device, cache, core::ptr::null()) };
        }
    }

    /// 2 回呼び出しパターン（`VK_INCOMPLETE` リトライ付き）でキャッシュ生ブロブを取得します。
    pub fn get_pipeline_cache_data(&self, cache: u64) -> PalResult<Vec<u8>> {
        for _ in 0..4 {
            let mut size: usize = 0;
            let rc = unsafe {
                (self.fns.get_pipeline_cache_data)(
                    self.device,
                    cache,
                    &mut size,
                    core::ptr::null_mut(),
                )
            };
            vk_check(rc, "vkGetPipelineCacheData (サイズ取得) に失敗しました")?;
            if size == 0 {
                return Ok(Vec::new());
            }
            let mut buf = vec![0u8; size];
            let rc = unsafe {
                (self.fns.get_pipeline_cache_data)(
                    self.device,
                    cache,
                    &mut size,
                    buf.as_mut_ptr().cast(),
                )
            };
            if rc == VK_SUCCESS {
                buf.truncate(size);
                return Ok(buf);
            }
            if rc != VK_INCOMPLETE {
                return Err(PalError::with_code(
                    PalErrorKind::BackendFailure,
                    rc,
                    "vkGetPipelineCacheData に失敗しました",
                ));
            }
        }
        Err(PalError::new(
            PalErrorKind::BackendFailure,
            "vkGetPipelineCacheData が VK_INCOMPLETE を繰り返しました",
        ))
    }

    pub fn merge_pipeline_caches(&self, dst: u64, srcs: &[u64]) -> PalResult<()> {
        if srcs.is_empty() {
            return Ok(());
        }
        let count = u32::try_from(srcs.len()).map_err(|_| {
            PalError::new(
                PalErrorKind::InvalidInput,
                "マージ対象キャッシュ数が上限超過です",
            )
        })?;
        let rc =
            unsafe { (self.fns.merge_pipeline_caches)(self.device, dst, count, srcs.as_ptr()) };
        vk_check(rc, "vkMergePipelineCaches に失敗しました")
    }

    /// Bindless 用デスクリプタプールとセットを確保し `(pool, set)` を返します。
    pub fn create_bindless_pool_and_set(
        &self,
        layout: u64,
        pool_sizes: &[(PalDescriptorType, u32)],
        update_after_bind: bool,
        variable_count: Option<u32>,
    ) -> PalResult<(u64, u64)> {
        let mut sizes = Vec::with_capacity(pool_sizes.len());
        for &(dt, cnt) in pool_sizes {
            if cnt > 0 {
                sizes.push(VkDescriptorPoolSize {
                    kind: descriptor_type_to_pool_kind(dt),
                    descriptorCount: cnt,
                });
            }
        }
        if sizes.is_empty() {
            sizes.push(VkDescriptorPoolSize {
                kind: 2,
                descriptorCount: 1,
            });
        }
        let mut flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if update_after_bind {
            flags |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        }
        let pool_info = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: core::ptr::null(),
            flags,
            maxSets: 1,
            poolSizeCount: sizes.len() as u32,
            pPoolSizes: sizes.as_ptr(),
        };
        let mut pool: VkDescriptorPool = 0;
        let rc = unsafe {
            (self.fns.create_descriptor_pool)(self.device, &pool_info, core::ptr::null(), &mut pool)
        };
        vk_check(rc, "vkCreateDescriptorPool (Bindless) に失敗しました")?;

        let var_count_val = variable_count.unwrap_or(0);
        let var_info = VkDescriptorSetVariableDescriptorCountAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            descriptorSetCount: 1,
            pDescriptorCounts: &var_count_val,
        };
        let alloc_info = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: if variable_count.is_some() {
                (&var_info as *const VkDescriptorSetVariableDescriptorCountAllocateInfo).cast()
            } else {
                core::ptr::null()
            },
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
                "vkAllocateDescriptorSets (Bindless) に失敗しました",
            ));
        }
        Ok((pool, set))
    }

    /// 既存デスクリプタセットの任意配列スロットを部分更新します。
    pub fn update_descriptor_set_entries(
        &self,
        descriptor_set: u64,
        entries: &[PalDescriptorBindEntry],
    ) {
        if entries.is_empty() || descriptor_set == 0 {
            return;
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
                    dstSet: descriptor_set,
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
                    dstSet: descriptor_set,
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
                    dstSet: descriptor_set,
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

    /// 複数 Wait Timeline Ticket を待機するコマンド提出です。
    pub fn submit_commands_with_waits(
        &self,
        role: PalQueueRole,
        commands: &[PalCommand],
        wait_tickets: &[u64],
    ) -> PalResult<u64> {
        let _guard = self.submit_lock.lock();
        let completed = self.completed_ticket()?;
        let ticket = {
            let mut next = self.next_ticket.lock();
            *next = next.saturating_add(1);
            *next
        };
        let (target_q, target_pool, target_ring) = match role {
            PalQueueRole::Unified => (
                self.unified_queue,
                self.unified_cmd_pool,
                &self.unified_cmd_bufs,
            ),
            PalQueueRole::AsyncCompute if !self.compute_queue.is_null() => (
                self.compute_queue,
                self.compute_cmd_pool,
                &self.compute_cmd_bufs,
            ),
            PalQueueRole::DedicatedTransfer if !self.transfer_queue.is_null() => (
                self.transfer_queue,
                self.transfer_cmd_pool,
                &self.transfer_cmd_bufs,
            ),
            _ => (
                self.unified_queue,
                self.unified_cmd_pool,
                &self.unified_cmd_bufs,
            ),
        };
        let target_buf = self.acquire_cmd_buf_pub(target_pool, target_ring, completed)?;
        record_command_buffer(
            &self.fns,
            target_buf,
            commands,
            self.capabilities.multi_draw_indirect,
        )?;
        let waits: Vec<VkSemaphoreSubmitInfo> = wait_tickets
            .iter()
            .copied()
            .filter(|&t| t > 0)
            .map(|t| VkSemaphoreSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                pNext: core::ptr::null(),
                semaphore: self.timeline,
                value: t,
                stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                deviceIndex: 0,
            })
            .collect();
        let cmd_info = VkCommandBufferSubmitInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: core::ptr::null(),
            commandBuffer: target_buf,
            deviceMask: 0,
        };
        let sig_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: core::ptr::null(),
            semaphore: self.timeline,
            value: ticket,
            stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            deviceIndex: 0,
        };
        let submit = VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: core::ptr::null(),
            flags: 0,
            waitSemaphoreInfoCount: waits.len() as u32,
            pWaitSemaphoreInfos: if waits.is_empty() {
                core::ptr::null()
            } else {
                waits.as_ptr()
            },
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &cmd_info,
            signalSemaphoreInfoCount: 1,
            pSignalSemaphoreInfos: &sig_info,
        };
        let rc = unsafe { (self.fns.queue_submit2)(target_q, 1, &submit, 0) };
        vk_check(rc, "vkQueueSubmit2 (マルチキュー) に失敗しました")?;
        Self::record_cmd_buf_ticket_pub(target_ring, target_buf, ticket);
        Ok(ticket)
    }

    pub(crate) fn queue_supports_graphics(&self, role: PalQueueRole) -> bool {
        let flags = self.queue_flags_for(role);
        (flags & crate::types::PalQueueFamilyInfo::GRAPHICS) != 0
    }

    pub(crate) fn queue_supports_compute(&self, role: PalQueueRole) -> bool {
        let flags = self.queue_flags_for(role);
        (flags & crate::types::PalQueueFamilyInfo::COMPUTE) != 0
    }

    fn queue_flags_for(&self, role: PalQueueRole) -> u32 {
        match role {
            PalQueueRole::Unified => self.unified_flags,
            PalQueueRole::AsyncCompute => self.compute_flags,
            PalQueueRole::DedicatedTransfer => self.transfer_flags,
        }
    }
}
