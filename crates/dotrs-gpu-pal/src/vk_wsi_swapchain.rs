#![allow(non_snake_case, dead_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::PalCommand;
use crate::types_gfx::PalImageUsage;
use crate::types_wsi::{
    PalAcquireStatus, PalCompositeAlphaFlags, PalPresentStatus, PalSurfaceCapabilities,
    PalSurfaceFormat, PalSwapchainDesc,
};
use crate::vk_cmd::record_command_buffer;
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_session::vk_check;
use crate::vk_types_graphics::*;
use crate::vk_types_wsi::*;
use crate::vk_wsi::{present_mode_to_vk, vk_format_to_pal, vk_present_mode_to_pal};

impl VkDeviceHandle {
    pub fn surface_capabilities(&self, surface: u64) -> PalResult<PalSurfaceCapabilities> {
        let wsi = &self._instance.wsi_fns;
        let (Some(sup_fn), Some(cap_fn), Some(fmt_fn), Some(pm_fn)) = (
            wsi.get_physical_device_surface_support_khr,
            wsi.get_physical_device_surface_capabilities_khr,
            wsi.get_physical_device_surface_formats_khr,
            wsi.get_physical_device_surface_present_modes_khr,
        ) else {
            return Err(PalError::new(
                PalErrorKind::SurfaceNotSupported,
                "WSI Surface クエリ関数が利用できません",
            ));
        };
        let mut supported: VkBool32 = VK_FALSE;
        let rc = unsafe {
            sup_fn(
                self.physical_device,
                self.unified_family,
                surface,
                &mut supported,
            )
        };
        vk_check(rc, "vkGetPhysicalDeviceSurfaceSupportKHR に失敗しました")?;
        if supported != VK_TRUE {
            return Err(PalError::new(
                PalErrorKind::SurfaceNotSupported,
                "このキューファミリは指定サーフェスへの Present に非対応です",
            ));
        }

        let mut caps = VkSurfaceCapabilitiesKHR::default();
        let rc = unsafe { cap_fn(self.physical_device, surface, &mut caps) };
        if rc == VK_ERROR_SURFACE_LOST_KHR {
            return Err(PalError::with_code(
                PalErrorKind::SurfaceLost,
                rc,
                "サーフェスがロストしました",
            ));
        }
        vk_check(
            rc,
            "vkGetPhysicalDeviceSurfaceCapabilitiesKHR に失敗しました",
        )?;

        let mut fmt_count: u32 = 0;
        let rc = unsafe {
            fmt_fn(
                self.physical_device,
                surface,
                &mut fmt_count,
                core::ptr::null_mut(),
            )
        };
        vk_check(
            rc,
            "vkGetPhysicalDeviceSurfaceFormatsKHR (件数) に失敗しました",
        )?;
        let mut raw_fmts = vec![VkSurfaceFormatKHR::default(); fmt_count as usize];
        if fmt_count > 0 {
            let rc = unsafe {
                fmt_fn(
                    self.physical_device,
                    surface,
                    &mut fmt_count,
                    raw_fmts.as_mut_ptr(),
                )
            };
            if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
                vk_check(rc, "vkGetPhysicalDeviceSurfaceFormatsKHR に失敗しました")?;
            }
            raw_fmts.truncate(fmt_count as usize);
        }
        let mut formats = Vec::new();
        for rf in raw_fmts {
            if let Some(pf) = vk_format_to_pal(rf.format) {
                formats.push(PalSurfaceFormat {
                    format: pf,
                    color_space: rf.colorSpace,
                });
            }
        }

        let mut pm_count: u32 = 0;
        let rc = unsafe {
            pm_fn(
                self.physical_device,
                surface,
                &mut pm_count,
                core::ptr::null_mut(),
            )
        };
        vk_check(
            rc,
            "vkGetPhysicalDeviceSurfacePresentModesKHR (件数) に失敗しました",
        )?;
        let mut raw_pms = vec![0i32; pm_count as usize];
        if pm_count > 0 {
            let rc = unsafe {
                pm_fn(
                    self.physical_device,
                    surface,
                    &mut pm_count,
                    raw_pms.as_mut_ptr(),
                )
            };
            if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
                vk_check(
                    rc,
                    "vkGetPhysicalDeviceSurfacePresentModesKHR に失敗しました",
                )?;
            }
            raw_pms.truncate(pm_count as usize);
        }
        let mut present_modes = Vec::new();
        for rpm in raw_pms {
            if let Some(ppm) = vk_present_mode_to_pal(rpm) {
                present_modes.push(ppm);
            }
        }

        let mut usage = 0u32;
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 {
            usage |= PalImageUsage::TRANSFER_SRC;
        }
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0 {
            usage |= PalImageUsage::TRANSFER_DST;
        }
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_SAMPLED_BIT) != 0 {
            usage |= PalImageUsage::SAMPLED;
        }
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT) != 0 {
            usage |= PalImageUsage::STORAGE;
        }
        if (caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 {
            usage |= PalImageUsage::COLOR_ATTACHMENT;
        }
        let current_transform = if caps.currentTransform == 0 {
            VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
        } else {
            caps.currentTransform
        };
        Ok(PalSurfaceCapabilities {
            formats,
            present_modes,
            min_image_count: caps.minImageCount.max(1),
            max_image_count: caps.maxImageCount,
            current_extent: [caps.currentExtent.width, caps.currentExtent.height],
            min_extent: [caps.minImageExtent.width, caps.minImageExtent.height],
            max_extent: [caps.maxImageExtent.width, caps.maxImageExtent.height],
            current_transform,
            supported_transforms: caps.supportedTransforms,
            supported_usage: PalImageUsage(usage),
            supported_composite_alpha: PalCompositeAlphaFlags(caps.supportedCompositeAlpha),
        })
    }

    pub fn create_swapchain(&self, desc: &PalSwapchainDesc) -> PalResult<(u64, Vec<u64>)> {
        let Some(swp) = &self.swapchain_fns else {
            return Err(PalError::new(
                PalErrorKind::SurfaceNotSupported,
                "このデバイスは VK_KHR_swapchain 非対応です",
            ));
        };
        let pre_transform = if desc.pre_transform == 0 {
            VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
        } else {
            desc.pre_transform
        };
        let ci = VkSwapchainCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            pNext: core::ptr::null(),
            flags: 0,
            surface: desc.surface,
            minImageCount: desc.min_image_count,
            imageFormat: crate::vk_graphics::format_to_vk(desc.format),
            imageColorSpace: desc.color_space,
            imageExtent: VkExtent2D {
                width: desc.width,
                height: desc.height,
            },
            imageArrayLayers: 1,
            imageUsage: desc.usage.0,
            imageSharingMode: 0,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: core::ptr::null(),
            preTransform: pre_transform,
            compositeAlpha: desc.composite_alpha,
            presentMode: present_mode_to_vk(desc.present_mode),
            clipped: VK_TRUE,
            oldSwapchain: desc.old_swapchain,
        };
        let mut swapchain: VkSwapchainKHR = 0;
        let rc = unsafe {
            (swp.create_swapchain_khr)(self.device, &ci, core::ptr::null(), &mut swapchain)
        };
        if rc == VK_ERROR_SURFACE_LOST_KHR {
            return Err(PalError::with_code(
                PalErrorKind::SurfaceLost,
                rc,
                "Swapchain 作成中にサーフェスがロストしました",
            ));
        }
        vk_check(rc, "vkCreateSwapchainKHR に失敗しました")?;

        let mut img_count: u32 = 0;
        let rc = unsafe {
            (swp.get_swapchain_images_khr)(
                self.device,
                swapchain,
                &mut img_count,
                core::ptr::null_mut(),
            )
        };
        if rc != VK_SUCCESS || img_count == 0 {
            unsafe { (swp.destroy_swapchain_khr)(self.device, swapchain, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkGetSwapchainImagesKHR (件数) に失敗しました",
            ));
        }
        let mut images = vec![0u64; img_count as usize];
        let rc = unsafe {
            (swp.get_swapchain_images_khr)(
                self.device,
                swapchain,
                &mut img_count,
                images.as_mut_ptr(),
            )
        };
        if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
            unsafe { (swp.destroy_swapchain_khr)(self.device, swapchain, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkGetSwapchainImagesKHR に失敗しました",
            ));
        }
        images.truncate(img_count as usize);
        Ok((swapchain, images))
    }

    pub fn destroy_swapchain(&self, swapchain: u64) {
        if swapchain != 0
            && let Some(swp) = &self.swapchain_fns
        {
            unsafe { (swp.destroy_swapchain_khr)(self.device, swapchain, core::ptr::null()) };
        }
    }

    pub fn create_binary_semaphore(&self) -> PalResult<u64> {
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
        };
        let mut sem: VkSemaphore = 0;
        let rc =
            unsafe { (self.fns.create_semaphore)(self.device, &info, core::ptr::null(), &mut sem) };
        vk_check(rc, "Binary Semaphore の生成に失敗しました")?;
        Ok(sem)
    }

    pub fn destroy_binary_semaphore(&self, sem: u64) {
        if sem != 0 {
            unsafe { (self.fns.destroy_semaphore)(self.device, sem, core::ptr::null()) };
        }
    }

    pub fn acquire_next_image(
        &self,
        swapchain: u64,
        timeout_ns: u64,
        acquire_sem: u64,
    ) -> PalResult<PalAcquireStatus> {
        let Some(swp) = &self.swapchain_fns else {
            return Err(PalError::new(
                PalErrorKind::SurfaceNotSupported,
                "このデバイスは VK_KHR_swapchain 非対応です",
            ));
        };
        let mut img_index: u32 = 0;
        let rc = unsafe {
            (swp.acquire_next_image_khr)(
                self.device,
                swapchain,
                timeout_ns,
                acquire_sem,
                0,
                &mut img_index,
            )
        };
        match rc {
            VK_SUCCESS => Ok(PalAcquireStatus::Acquired {
                image_index: img_index,
                suboptimal: false,
            }),
            VK_SUBOPTIMAL_KHR => Ok(PalAcquireStatus::Acquired {
                image_index: img_index,
                suboptimal: true,
            }),
            VK_TIMEOUT | VK_NOT_READY => Ok(PalAcquireStatus::Timeout),
            VK_ERROR_OUT_OF_DATE_KHR => Ok(PalAcquireStatus::OutOfDate),
            VK_ERROR_SURFACE_LOST_KHR => Err(PalError::with_code(
                PalErrorKind::SurfaceLost,
                rc,
                "vkAcquireNextImageKHR 中にサーフェスがロストしました",
            )),
            other => Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                other,
                "vkAcquireNextImageKHR に失敗しました",
            )),
        }
    }

    pub fn submit_and_present(
        &self,
        commands: &[PalCommand],
        acquire_sem: u64,
        present_sem: u64,
        swapchain: u64,
        image_index: u32,
    ) -> PalResult<(u64, PalPresentStatus)> {
        let Some(swp) = &self.swapchain_fns else {
            return Err(PalError::new(
                PalErrorKind::SurfaceNotSupported,
                "このデバイスは VK_KHR_swapchain 非対応です",
            ));
        };
        let _guard = self.submit_lock.lock();
        let completed = self.completed_ticket()?;
        let ticket = {
            let mut next = self.next_ticket.lock();
            *next = next.saturating_add(1);
            *next
        };
        let cmd_buf = self.acquire_unified_cmd_buf(completed)?;
        record_command_buffer(
            &self.fns,
            cmd_buf,
            commands,
            self.capabilities.multi_draw_indirect,
        )?;
        let wait_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: core::ptr::null(),
            semaphore: acquire_sem,
            value: 0,
            stageMask: VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            deviceIndex: 0,
        };
        let sig_infos = [
            VkSemaphoreSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                pNext: core::ptr::null(),
                semaphore: present_sem,
                value: 0,
                stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                deviceIndex: 0,
            },
            VkSemaphoreSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                pNext: core::ptr::null(),
                semaphore: self.timeline,
                value: ticket,
                stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                deviceIndex: 0,
            },
        ];
        let cmd_info = VkCommandBufferSubmitInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: core::ptr::null(),
            commandBuffer: cmd_buf,
            deviceMask: 0,
        };
        let submit = VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: core::ptr::null(),
            flags: 0,
            waitSemaphoreInfoCount: 1,
            pWaitSemaphoreInfos: &wait_info,
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &cmd_info,
            signalSemaphoreInfoCount: 2,
            pSignalSemaphoreInfos: sig_infos.as_ptr(),
        };
        let rc = unsafe { (self.fns.queue_submit2)(self.unified_queue, 1, &submit, 0) };
        vk_check(rc, "vkQueueSubmit2 (Swapchain Present) に失敗しました")?;
        self.record_unified_cmd_buf_ticket(cmd_buf, ticket);

        let present_info = VkPresentInfoKHR {
            sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            pNext: core::ptr::null(),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &present_sem,
            swapchainCount: 1,
            pSwapchains: &swapchain,
            pImageIndices: &image_index,
            pResults: core::ptr::null_mut(),
        };
        let prc = unsafe { (swp.queue_present_khr)(self.unified_queue, &present_info) };
        let status = match prc {
            VK_SUCCESS => PalPresentStatus::Presented,
            VK_SUBOPTIMAL_KHR => PalPresentStatus::Suboptimal,
            VK_ERROR_OUT_OF_DATE_KHR => PalPresentStatus::OutOfDate,
            VK_ERROR_SURFACE_LOST_KHR => {
                return Err(PalError::with_code(
                    PalErrorKind::SurfaceLost,
                    prc,
                    "vkQueuePresentKHR 中にサーフェスがロストしました",
                ));
            }
            other => {
                return Err(PalError::with_code(
                    PalErrorKind::BackendFailure,
                    other,
                    "vkQueuePresentKHR に失敗しました",
                ));
            }
        };
        Ok((ticket, status))
    }

    pub fn consume_acquire_semaphore(&self, acquire_sem: u64) -> PalResult<u64> {
        let _guard = self.submit_lock.lock();
        let completed = self.completed_ticket()?;
        let ticket = {
            let mut next = self.next_ticket.lock();
            *next = next.saturating_add(1);
            *next
        };
        let cmd_buf = self.acquire_unified_cmd_buf(completed)?;
        record_command_buffer(
            &self.fns,
            cmd_buf,
            &[],
            self.capabilities.multi_draw_indirect,
        )?;
        let wait_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: core::ptr::null(),
            semaphore: acquire_sem,
            value: 0,
            stageMask: VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
                | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            deviceIndex: 0,
        };
        let sig_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: core::ptr::null(),
            semaphore: self.timeline,
            value: ticket,
            stageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            deviceIndex: 0,
        };
        let cmd_info = VkCommandBufferSubmitInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: core::ptr::null(),
            commandBuffer: cmd_buf,
            deviceMask: 0,
        };
        let submit = VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: core::ptr::null(),
            flags: 0,
            waitSemaphoreInfoCount: 1,
            pWaitSemaphoreInfos: &wait_info,
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &cmd_info,
            signalSemaphoreInfoCount: 1,
            pSignalSemaphoreInfos: &sig_info,
        };
        let rc = unsafe { (self.fns.queue_submit2)(self.unified_queue, 1, &submit, 0) };
        vk_check(rc, "中断 Acquire セマフォ消費 Submit に失敗しました")?;
        self.record_unified_cmd_buf_ticket(cmd_buf, ticket);
        Ok(ticket)
    }
}
