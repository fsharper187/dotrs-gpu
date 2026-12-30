use core::ffi::c_void;

use crate::error::PalResult;
use crate::types::{PalCommand, PalTimestampStage};
use crate::vk_cmd_gfx::record_graphics_command;
use crate::vk_defs::*;
use crate::vk_fns::DeviceCore13Fns;
use crate::vk_session::vk_check;

fn timestamp_stage_to_vk(stage: PalTimestampStage) -> VkFlags64 {
    match stage {
        PalTimestampStage::TopOfPipe => VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
        PalTimestampStage::ComputeShader => VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        PalTimestampStage::AllTransfer => VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        PalTimestampStage::BottomOfPipe => VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
    }
}

/// 抽象コマンド配列を Vulkan 1.3 コマンドバッファへ記録します（`vkBeginCommandBuffer` が個別リセット）。
pub fn record_command_buffer(
    fns: &DeviceCore13Fns,
    cmd_buf: VkCommandBuffer,
    commands: &[PalCommand],
    multi_draw_indirect: bool,
) -> PalResult<()> {
    let begin_info = VkCommandBufferBeginInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        pNext: core::ptr::null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        pInheritanceInfo: core::ptr::null(),
    };
    let rc = unsafe { (fns.begin_command_buffer)(cmd_buf, &begin_info) };
    vk_check(rc, "vkBeginCommandBuffer に失敗しました")?;

    for cmd in commands {
        if !record_graphics_command(fns, cmd_buf, cmd, multi_draw_indirect) {
            record_one(fns, cmd_buf, cmd);
        }
    }

    let rc = unsafe { (fns.end_command_buffer)(cmd_buf) };
    vk_check(rc, "vkEndCommandBuffer に失敗しました")
}

/// 抽象コマンド配列を Vulkan 1.3 コマンドバッファへ記録し提出します。
pub fn record_and_submit(
    fns: &DeviceCore13Fns,
    cmd_buf: VkCommandBuffer,
    queue: VkQueue,
    timeline: VkSemaphore,
    signal_value: u64,
    commands: &[PalCommand],
    multi_draw_indirect: bool,
) -> PalResult<()> {
    record_command_buffer(fns, cmd_buf, commands, multi_draw_indirect)?;

    let cmd_info = VkCommandBufferSubmitInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        pNext: core::ptr::null(),
        commandBuffer: cmd_buf,
        deviceMask: 0,
    };
    let sig_info = VkSemaphoreSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        pNext: core::ptr::null(),
        semaphore: timeline,
        value: signal_value,
        stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        deviceIndex: 0,
    };
    let submit = VkSubmitInfo2 {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        pNext: core::ptr::null(),
        flags: 0,
        waitSemaphoreInfoCount: 0,
        pWaitSemaphoreInfos: core::ptr::null(),
        commandBufferInfoCount: 1,
        pCommandBufferInfos: &cmd_info,
        signalSemaphoreInfoCount: 1,
        pSignalSemaphoreInfos: &sig_info,
    };
    let rc = unsafe { (fns.queue_submit2)(queue, 1, &submit, 0) };
    vk_check(rc, "vkQueueSubmit2 に失敗しました")
}

fn record_one(fns: &DeviceCore13Fns, cmd_buf: VkCommandBuffer, cmd: &PalCommand) {
    match cmd {
        PalCommand::BindComputePipeline { pipeline } => unsafe {
            (fns.cmd_bind_pipeline)(cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
        },
        PalCommand::BindDescriptorSet {
            layout,
            set_index,
            descriptor_set,
        } => unsafe {
            (fns.cmd_bind_descriptor_sets)(
                cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                *layout,
                *set_index,
                1,
                descriptor_set,
                0,
                core::ptr::null(),
            );
        },
        PalCommand::PushConstants {
            layout,
            stages,
            offset,
            data,
        } => {
            if let Ok(len) = u32::try_from(data.len()) {
                unsafe {
                    (fns.cmd_push_constants)(
                        cmd_buf,
                        *layout,
                        stages.0,
                        *offset,
                        len,
                        data.as_ptr() as *const c_void,
                    );
                }
            }
        }
        PalCommand::Dispatch { x, y, z } => unsafe {
            (fns.cmd_dispatch)(cmd_buf, *x, *y, *z);
        },
        PalCommand::DispatchIndirect { buffer, offset } => unsafe {
            (fns.cmd_dispatch_indirect)(cmd_buf, *buffer, *offset);
        },
        PalCommand::CopyBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        } => {
            let region = VkBufferCopy2 {
                sType: VK_STRUCTURE_TYPE_BUFFER_COPY_2,
                pNext: core::ptr::null(),
                srcOffset: *src_offset,
                dstOffset: *dst_offset,
                size: *size,
            };
            let info = VkCopyBufferInfo2 {
                sType: VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                pNext: core::ptr::null(),
                srcBuffer: *src,
                dstBuffer: *dst,
                regionCount: 1,
                pRegions: &region,
            };
            unsafe {
                (fns.cmd_copy_buffer2)(cmd_buf, &info);
            }
        }
        PalCommand::FillBuffer {
            buffer,
            offset,
            size,
            value,
        } => unsafe {
            (fns.cmd_fill_buffer)(cmd_buf, *buffer, *offset, *size, *value);
        },
        PalCommand::MemoryBarrier(mb) => {
            let barrier = VkMemoryBarrier2 {
                sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                pNext: core::ptr::null(),
                srcStageMask: mb.src_stage.0,
                srcAccessMask: mb.src_access.0,
                dstStageMask: mb.dst_stage.0,
                dstAccessMask: mb.dst_access.0,
            };
            let dep = VkDependencyInfo {
                sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                pNext: core::ptr::null(),
                dependencyFlags: 0,
                memoryBarrierCount: 1,
                pMemoryBarriers: &barrier,
                bufferMemoryBarrierCount: 0,
                pBufferMemoryBarriers: core::ptr::null(),
                imageMemoryBarrierCount: 0,
                pImageMemoryBarriers: core::ptr::null(),
            };
            unsafe {
                (fns.cmd_pipeline_barrier2)(cmd_buf, &dep);
            }
        }
        PalCommand::BufferBarrier(bb) => {
            let barrier = VkBufferMemoryBarrier2 {
                sType: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                pNext: core::ptr::null(),
                srcStageMask: bb.src_stage.0,
                srcAccessMask: bb.src_access.0,
                dstStageMask: bb.dst_stage.0,
                dstAccessMask: bb.dst_access.0,
                srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                buffer: bb.buffer,
                offset: bb.offset,
                size: bb.size,
            };
            let dep = VkDependencyInfo {
                sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                pNext: core::ptr::null(),
                dependencyFlags: 0,
                memoryBarrierCount: 0,
                pMemoryBarriers: core::ptr::null(),
                bufferMemoryBarrierCount: 1,
                pBufferMemoryBarriers: &barrier,
                imageMemoryBarrierCount: 0,
                pImageMemoryBarriers: core::ptr::null(),
            };
            unsafe {
                (fns.cmd_pipeline_barrier2)(cmd_buf, &dep);
            }
        }
        PalCommand::ResetQueryPool {
            pool,
            first_query,
            query_count,
        } => unsafe {
            (fns.cmd_reset_query_pool)(cmd_buf, *pool, *first_query, *query_count);
        },
        PalCommand::WriteTimestamp { pool, stage, query } => unsafe {
            (fns.cmd_write_timestamp2)(cmd_buf, timestamp_stage_to_vk(*stage), *pool, *query);
        },
        _ => {}
    }
}
