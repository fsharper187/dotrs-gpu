use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use dotrs::System::Threading::Mutex;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{PalCapabilities, PalCommand, PalMemoryType, PalQueueRole};
use crate::vk_cmd::record_and_submit;
use crate::vk_defs::*;
use crate::vk_ext::DeviceExternalMemoryFns;
use crate::vk_fns::{DeviceCore13Fns, DeviceExtFns};
use crate::vk_session::{VkInstanceInner, vk_check};
use crate::vk_wsi::DeviceSwapchainFns;

pub(crate) struct MappedChunk {
    pub(crate) memory: VkDeviceMemory,
    pub(crate) ptr: *mut u8,
    pub(crate) size: u64,
    pub(crate) coherent: bool,
}

// 永続マップ済みメモリは `mapped_chunks` Mutex 保護下でのみ境界検査付きアクセスされる。
unsafe impl Send for MappedChunk {}
unsafe impl Sync for MappedChunk {}

pub struct VkDeviceHandle {
    pub(crate) _instance: Arc<VkInstanceInner>,
    pub(crate) physical_device: VkPhysicalDevice,
    pub(crate) device: VkDevice,
    pub(crate) fns: DeviceCore13Fns,
    pub(crate) _ext_fns: DeviceExtFns,
    pub(crate) ext_mem_fns: DeviceExternalMemoryFns,
    pub(crate) swapchain_fns: Option<DeviceSwapchainFns>,
    pub(crate) capabilities: PalCapabilities,
    pub(crate) memory_types: Vec<PalMemoryType>,
    pub(crate) unified_queue: VkQueue,
    pub(crate) compute_queue: VkQueue,
    pub(crate) transfer_queue: VkQueue,
    pub(crate) unified_family: u32,
    pub(crate) compute_family: u32,
    pub(crate) transfer_family: u32,
    pub(crate) unified_flags: u32,
    pub(crate) compute_flags: u32,
    pub(crate) transfer_flags: u32,
    pub(crate) unique_queue_families: Vec<u32>,
    pub(crate) timeline: VkSemaphore,
    pub(crate) unified_cmd_pool: VkCommandPool,
    pub(crate) unified_cmd_bufs: Mutex<Vec<(u64, VkCommandBuffer)>>,
    pub(crate) compute_cmd_pool: VkCommandPool,
    pub(crate) compute_cmd_bufs: Mutex<Vec<(u64, VkCommandBuffer)>>,
    pub(crate) transfer_cmd_pool: VkCommandPool,
    pub(crate) transfer_cmd_bufs: Mutex<Vec<(u64, VkCommandBuffer)>>,
    pub(crate) submit_lock: Mutex<()>,
    pub(crate) next_ticket: Mutex<u64>,
    pub(crate) mapped_chunks: Mutex<Vec<MappedChunk>>,
    #[cfg(target_os = "windows")]
    pub(crate) exported_open_handles: Mutex<Vec<usize>>,
    #[cfg(target_os = "linux")]
    pub(crate) exported_open_fds: Mutex<Vec<i32>>,
}

unsafe impl Send for VkDeviceHandle {}
unsafe impl Sync for VkDeviceHandle {}

impl VkDeviceHandle {
    pub const fn capabilities(&self) -> &PalCapabilities {
        &self.capabilities
    }

    pub fn memory_types(&self) -> &[PalMemoryType] {
        &self.memory_types
    }

    pub const fn queue_family_index(&self, role: PalQueueRole) -> u32 {
        match role {
            PalQueueRole::Unified => self.unified_family,
            PalQueueRole::AsyncCompute => self.compute_family,
            PalQueueRole::DedicatedTransfer => self.transfer_family,
        }
    }

    pub fn wait_idle(&self) -> PalResult<()> {
        let _guard = self.submit_lock.lock();
        let rc = unsafe { (self.fns.device_wait_idle)(self.device) };
        vk_check(rc, "vkDeviceWaitIdle に失敗しました")
    }

    pub fn completed_ticket(&self) -> PalResult<u64> {
        let mut value: u64 = 0;
        let rc = unsafe {
            (self.fns.get_semaphore_counter_value)(self.device, self.timeline, &mut value)
        };
        vk_check(rc, "vkGetSemaphoreCounterValue に失敗しました")?;
        Ok(value)
    }

    pub fn wait_ticket(&self, ticket: u64, timeout_nanos: u64) -> PalResult<bool> {
        if ticket == 0 {
            return Ok(true);
        }
        let info = VkSemaphoreWaitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            semaphoreCount: 1,
            pSemaphores: &self.timeline,
            pValues: &ticket,
        };
        let rc = unsafe { (self.fns.wait_semaphores)(self.device, &info, timeout_nanos) };
        if rc == VK_TIMEOUT {
            Ok(false)
        } else {
            vk_check(rc, "vkWaitSemaphores に失敗しました")?;
            Ok(true)
        }
    }

    pub fn allocate_memory(
        &self,
        size: u64,
        memory_type_index: u32,
        device_address: bool,
        map_host: bool,
        coherent: bool,
    ) -> PalResult<(u64, bool)> {
        let flags_info = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: core::ptr::null(),
            flags: if device_address {
                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
            } else {
                0
            },
            deviceMask: 0,
        };
        let alloc_info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: if device_address {
                (&flags_info as *const VkMemoryAllocateFlagsInfo).cast()
            } else {
                core::ptr::null()
            },
            allocationSize: size,
            memoryTypeIndex: memory_type_index,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe {
            (self.fns.allocate_memory)(self.device, &alloc_info, core::ptr::null(), &mut memory)
        };
        vk_check(rc, "vkAllocateMemory に失敗しました")?;

        let mut is_mapped = false;
        if map_host {
            is_mapped = self
                .map_existing_memory(memory, size, coherent)
                .inspect_err(|_| {
                    unsafe { (self.fns.free_memory)(self.device, memory, core::ptr::null()) };
                })?;
        }
        Ok((memory, is_mapped))
    }

    pub(crate) fn map_existing_memory(
        &self,
        memory: VkDeviceMemory,
        size: u64,
        coherent: bool,
    ) -> PalResult<bool> {
        let mut raw_ptr: *mut c_void = core::ptr::null_mut();
        let rc = unsafe { (self.fns.map_memory)(self.device, memory, 0, size, 0, &mut raw_ptr) };
        if rc != VK_SUCCESS || raw_ptr.is_null() {
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkMapMemory に失敗しました",
            ));
        }
        let mut list = self.mapped_chunks.lock();
        list.push(MappedChunk {
            memory,
            ptr: raw_ptr.cast::<u8>(),
            size,
            coherent,
        });
        Ok(true)
    }

    pub fn free_memory(&self, memory: u64) {
        if memory == 0 {
            return;
        }
        let mut was_mapped = false;
        {
            let mut list = self.mapped_chunks.lock();
            if let Some(pos) = list.iter().position(|c| c.memory == memory) {
                let _ = list.swap_remove(pos);
                was_mapped = true;
            }
        }
        unsafe {
            if was_mapped {
                (self.fns.unmap_memory)(self.device, memory);
            }
            (self.fns.free_memory)(self.device, memory, core::ptr::null());
        }
    }

    fn flush_or_invalidate(
        &self,
        memory: u64,
        offset: u64,
        size: u64,
        total: u64,
        is_flush: bool,
    ) -> PalResult<()> {
        let atom = self.capabilities.non_coherent_atom_size.max(1);
        let aligned_off = (offset / atom) * atom;
        let end = offset.checked_add(size).ok_or_else(|| {
            PalError::new(
                PalErrorKind::OutOfBounds,
                "メモリ範囲がオーバーフローしました",
            )
        })?;
        let rem = end % atom;
        let aligned_end = if rem == 0 {
            end
        } else {
            end.saturating_add(atom.saturating_sub(rem)).min(total)
        };
        let range = VkMappedMemoryRange {
            sType: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            pNext: core::ptr::null(),
            memory,
            offset: aligned_off,
            size: aligned_end.saturating_sub(aligned_off),
        };
        let rc = if is_flush {
            unsafe { (self.fns.flush_mapped_memory_ranges)(self.device, 1, &range) }
        } else {
            unsafe { (self.fns.invalidate_mapped_memory_ranges)(self.device, 1, &range) }
        };
        vk_check(rc, "マップ済みメモリ同期に失敗しました")
    }

    pub fn try_write_mapped_bytes(&self, memory: u64, offset: u64, src: &[u8]) -> PalResult<()> {
        let len_u64 = src.len() as u64;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            PalError::new(PalErrorKind::OutOfBounds, "書き込みオフセットが溢れました")
        })?;
        let list = self.mapped_chunks.lock();
        let chunk = list.iter().find(|c| c.memory == memory).ok_or_else(|| {
            PalError::new(
                PalErrorKind::InvalidInput,
                "対象メモリはマップされていません",
            )
        })?;
        if chunk.ptr.is_null() || end > chunk.size {
            return Err(PalError::new(
                PalErrorKind::OutOfBounds,
                "マップ済みメモリへの書き込みが境界外です",
            ));
        }
        let off_usize = usize::try_from(offset).map_err(|_| {
            PalError::new(PalErrorKind::OutOfBounds, "オフセット変換に失敗しました")
        })?;
        if !src.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), chunk.ptr.add(off_usize), src.len());
            }
            if !chunk.coherent {
                self.flush_or_invalidate(memory, offset, len_u64, chunk.size, true)?;
            }
        }
        Ok(())
    }

    pub fn try_read_mapped_bytes(&self, memory: u64, offset: u64, dst: &mut [u8]) -> PalResult<()> {
        let len_u64 = dst.len() as u64;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            PalError::new(PalErrorKind::OutOfBounds, "読み取りオフセットが溢れました")
        })?;
        let list = self.mapped_chunks.lock();
        let chunk = list.iter().find(|c| c.memory == memory).ok_or_else(|| {
            PalError::new(
                PalErrorKind::InvalidInput,
                "対象メモリはマップされていません",
            )
        })?;
        if chunk.ptr.is_null() || end > chunk.size {
            return Err(PalError::new(
                PalErrorKind::OutOfBounds,
                "マップ済みメモリからの読み取りが境界外です",
            ));
        }
        let off_usize = usize::try_from(offset).map_err(|_| {
            PalError::new(PalErrorKind::OutOfBounds, "オフセット変換に失敗しました")
        })?;
        if !dst.is_empty() {
            if !chunk.coherent {
                self.flush_or_invalidate(memory, offset, len_u64, chunk.size, false)?;
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    chunk.ptr.add(off_usize),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        }
        Ok(())
    }

    pub fn create_query_pool(&self, count: u32) -> PalResult<u64> {
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_TIMESTAMP,
            queryCount: count,
            pipelineStatistics: 0,
        };
        let mut pool: VkQueryPool = 0;
        let rc = unsafe {
            (self.fns.create_query_pool)(self.device, &info, core::ptr::null(), &mut pool)
        };
        vk_check(rc, "vkCreateQueryPool に失敗しました")?;
        Ok(pool)
    }

    pub fn destroy_query_pool(&self, pool: u64) {
        if pool != 0 {
            unsafe { (self.fns.destroy_query_pool)(self.device, pool, core::ptr::null()) };
        }
    }

    pub fn read_query_results_u64(&self, pool: u64, first: u32, count: u32) -> PalResult<Vec<u64>> {
        let mut out: Vec<u64> = vec![0u64; count as usize];
        let byte_size = out.len().checked_mul(8).ok_or_else(|| {
            PalError::new(
                PalErrorKind::OutOfBounds,
                "クエリバッファサイズが溢れました",
            )
        })?;
        let rc = unsafe {
            (self.fns.get_query_pool_results)(
                self.device,
                pool,
                first,
                count,
                byte_size,
                out.as_mut_ptr().cast(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        vk_check(rc, "vkGetQueryPoolResults に失敗しました")?;
        Ok(out)
    }

    fn acquire_cmd_buf(
        &self,
        pool: VkCommandPool,
        ring: &Mutex<Vec<(u64, VkCommandBuffer)>>,
        completed: u64,
    ) -> PalResult<VkCommandBuffer> {
        let mut list = ring.lock();
        for &(done_ticket, cb) in list.iter() {
            if done_ticket <= completed {
                return Ok(cb);
            }
        }
        let cb_info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            commandPool: pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cb: VkCommandBuffer = core::ptr::null_mut();
        let rc = unsafe { (self.fns.allocate_command_buffers)(self.device, &cb_info, &mut cb) };
        vk_check(rc, "vkAllocateCommandBuffers (ring 拡張) に失敗しました")?;
        list.push((0, cb));
        Ok(cb)
    }

    fn record_cmd_buf_ticket(
        ring: &Mutex<Vec<(u64, VkCommandBuffer)>>,
        cb: VkCommandBuffer,
        ticket: u64,
    ) {
        let mut list = ring.lock();
        for entry in list.iter_mut() {
            if entry.1 == cb {
                entry.0 = ticket;
                return;
            }
        }
    }

    pub(crate) fn acquire_cmd_buf_pub(
        &self,
        pool: VkCommandPool,
        ring: &Mutex<Vec<(u64, VkCommandBuffer)>>,
        completed: u64,
    ) -> PalResult<VkCommandBuffer> {
        self.acquire_cmd_buf(pool, ring, completed)
    }

    pub(crate) fn record_cmd_buf_ticket_pub(
        ring: &Mutex<Vec<(u64, VkCommandBuffer)>>,
        cb: VkCommandBuffer,
        ticket: u64,
    ) {
        Self::record_cmd_buf_ticket(ring, cb, ticket);
    }

    pub(crate) fn acquire_unified_cmd_buf(&self, completed: u64) -> PalResult<VkCommandBuffer> {
        self.acquire_cmd_buf(self.unified_cmd_pool, &self.unified_cmd_bufs, completed)
    }

    pub(crate) fn record_unified_cmd_buf_ticket(&self, cb: VkCommandBuffer, ticket: u64) {
        Self::record_cmd_buf_ticket(&self.unified_cmd_bufs, cb, ticket);
    }

    pub fn submit_commands(&self, role: PalQueueRole, commands: &[PalCommand]) -> PalResult<u64> {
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
        let target_buf = self.acquire_cmd_buf(target_pool, target_ring, completed)?;
        record_and_submit(
            &self.fns,
            target_buf,
            target_q,
            self.timeline,
            ticket,
            commands,
            self.capabilities.multi_draw_indirect,
        )?;
        Self::record_cmd_buf_ticket(target_ring, target_buf, ticket);
        Ok(ticket)
    }
}

impl Drop for VkDeviceHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.fns.device_wait_idle)(self.device);
            let chunks: Vec<MappedChunk> = {
                let mut list = self.mapped_chunks.lock();
                core::mem::take(&mut *list)
            };
            for c in chunks {
                (self.fns.unmap_memory)(self.device, c.memory);
                (self.fns.free_memory)(self.device, c.memory, core::ptr::null());
            }
            if self.transfer_cmd_pool != 0 {
                (self.fns.destroy_command_pool)(
                    self.device,
                    self.transfer_cmd_pool,
                    core::ptr::null(),
                );
                self.transfer_cmd_pool = 0;
            }
            if self.compute_cmd_pool != 0 {
                (self.fns.destroy_command_pool)(
                    self.device,
                    self.compute_cmd_pool,
                    core::ptr::null(),
                );
                self.compute_cmd_pool = 0;
            }
            if self.unified_cmd_pool != 0 {
                (self.fns.destroy_command_pool)(
                    self.device,
                    self.unified_cmd_pool,
                    core::ptr::null(),
                );
                self.unified_cmd_pool = 0;
            }
            if self.timeline != 0 {
                (self.fns.destroy_semaphore)(self.device, self.timeline, core::ptr::null());
                self.timeline = 0;
            }
            if !self.device.is_null() {
                (self.fns.destroy_device)(self.device, core::ptr::null());
                self.device = core::ptr::null_mut();
            }
        }
    }
}
