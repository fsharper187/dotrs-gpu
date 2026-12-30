#![allow(non_snake_case, dead_code)]

use alloc::format;
use core::ffi::c_void;

use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::PalBufferDesc;
use crate::types_ext::{PalExternalMemoryHandle, PalExternalMemoryHandleKind};
use crate::types_gfx::{PalImageDesc, PalImageDimension};
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_ext::handle_kind_to_vk_bit;
use crate::vk_graphics::format_to_vk;
use crate::vk_session::vk_check;
use crate::vk_types_ext::*;
use crate::vk_types_graphics::*;

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CloseHandle(h_object: *mut c_void) -> i32;
}

#[cfg(target_os = "linux")]
#[link(name = "c")]
unsafe extern "C" {
    fn close(fd: i32) -> i32;
}

fn validate_import_handle(
    handle: PalExternalMemoryHandle,
) -> PalResult<PalExternalMemoryHandleKind> {
    match handle {
        PalExternalMemoryHandle::Win32 { kind, handle } => {
            if handle == 0 {
                return Err(PalError::new(
                    PalErrorKind::InvalidExternalHandle,
                    "Win32 HANDLE が 0 です",
                ));
            }
            #[cfg(not(target_os = "windows"))]
            {
                let _ = kind;
                return Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Win32 外部メモリハンドルは Windows 専用です",
                ));
            }
            #[cfg(target_os = "windows")]
            Ok(kind)
        }
        PalExternalMemoryHandle::Fd { kind, fd } => {
            if fd < 0 {
                return Err(PalError::new(
                    PalErrorKind::InvalidExternalHandle,
                    "Linux FD が負値です",
                ));
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = kind;
                return Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Linux FD 外部メモリハンドルは Linux 専用です",
                ));
            }
            #[cfg(target_os = "linux")]
            Ok(kind)
        }
        PalExternalMemoryHandle::BareMetal { .. } => Err(PalError::new(
            PalErrorKind::UnsupportedPlatform,
            "BareMetal 外部メモリハンドルは Vulkan 非対応です",
        )),
    }
}

impl VkDeviceHandle {
    fn ensure_ext_mem_kind_supported(
        &self,
        kind: PalExternalMemoryHandleKind,
    ) -> PalResult<VkFlags> {
        let bit = handle_kind_to_vk_bit(kind)?;
        let c = self.capabilities.external_memory;
        let ok = match kind {
            PalExternalMemoryHandleKind::OpaqueWin32 => c.opaque_win32,
            PalExternalMemoryHandleKind::D3d11Texture => c.d3d11_texture,
            PalExternalMemoryHandleKind::D3d12Resource => c.d3d12_resource,
            PalExternalMemoryHandleKind::OpaqueFd => c.opaque_fd,
            PalExternalMemoryHandleKind::DmaBuf => c.dma_buf,
            PalExternalMemoryHandleKind::BareMetalShared => false,
        };
        if !ok {
            return Err(PalError::new(
                PalErrorKind::ExternalMemoryNotSupported,
                format!("外部メモリハンドル種別 {kind:?} はこのデバイスで非対応です"),
            ));
        }
        Ok(bit)
    }

    fn create_ext_buffer_raw(
        &self,
        desc: PalBufferDesc,
        handle_bit: VkFlags,
    ) -> PalResult<(VkBuffer, VkMemoryRequirements)> {
        let ext_buf = VkExternalMemoryBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            pNext: core::ptr::null(),
            handleTypes: handle_bit,
        };
        let concurrent = desc.concurrent_sharing && self.unique_queue_families.len() > 1;
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: (&ext_buf as *const VkExternalMemoryBufferCreateInfo).cast(),
            flags: 0,
            size: desc.size.max(4),
            usage: desc.usage.0,
            sharingMode: if concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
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
        vk_check(rc, "vkCreateBuffer (ExternalMemory) に失敗しました")?;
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
        Ok((buf, req_out.memoryRequirements))
    }

    fn create_ext_image_raw(
        &self,
        desc: &PalImageDesc,
        handle_bit: VkFlags,
    ) -> PalResult<(VkImage, VkMemoryRequirements)> {
        let ext_img = VkExternalMemoryImageCreateInfo {
            sType: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            pNext: core::ptr::null(),
            handleTypes: handle_bit,
        };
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
            pNext: (&ext_img as *const VkExternalMemoryImageCreateInfo).cast(),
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
            sharingMode: if concurrent {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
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
        vk_check(rc, "vkCreateImage (ExternalMemory) に失敗しました")?;
        let mut req = VkMemoryRequirements {
            size: 0,
            alignment: 1,
            memoryTypeBits: 0,
        };
        unsafe { (self.fns.gfx.get_image_memory_requirements)(self.device, image, &mut req) };
        Ok((image, req))
    }

    fn release_fd_tracking(&self, handle: PalExternalMemoryHandle) {
        #[cfg(target_os = "linux")]
        if let PalExternalMemoryHandle::Fd { fd, .. } = handle {
            let mut tracked = self.exported_open_fds.lock();
            if let Some(pos) = tracked.iter().position(|&x| x == fd) {
                let _ = tracked.swap_remove(pos);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = handle;
    }

    /// 外部共有 Export 可能バッファを専用メモリ付きで作成し `(buffer, memory, size, mapped)` を返します。
    pub fn create_exportable_buffer(
        &self,
        desc: PalBufferDesc,
        kind: PalExternalMemoryHandleKind,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<(u32, bool, bool)>,
        device_address: bool,
    ) -> PalResult<(u64, u64, u64, bool)> {
        let handle_bit = self.ensure_ext_mem_kind_supported(kind)?;
        let (buf, req) = self.create_ext_buffer_raw(desc, handle_bit)?;
        let (mem_idx, map_host, coherent) = match mem_type_bits_filter(req.memoryTypeBits) {
            Ok(v) => v,
            Err(e) => {
                self.destroy_buffer(buf);
                return Err(e);
            }
        };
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
        let ded_info = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: if device_address {
                (&flags_info as *const VkMemoryAllocateFlagsInfo).cast()
            } else {
                core::ptr::null()
            },
            image: 0,
            buffer: buf,
        };
        let exp_info = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: (&ded_info as *const VkMemoryDedicatedAllocateInfo).cast(),
            handleTypes: handle_bit,
        };
        let alloc_info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&exp_info as *const VkExportMemoryAllocateInfo).cast(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe {
            (self.fns.allocate_memory)(self.device, &alloc_info, core::ptr::null(), &mut memory)
        };
        if rc != VK_SUCCESS {
            self.destroy_buffer(buf);
            return Err(PalError::with_code(
                PalErrorKind::OutOfMemory,
                rc,
                "vkAllocateMemory (Exportable) に失敗しました",
            ));
        }
        if let Err(e) = self.bind_buffer_memory(buf, memory, 0) {
            self.destroy_buffer(buf);
            self.free_memory(memory);
            return Err(e);
        }
        let mapped = if map_host {
            self.map_existing_memory(memory, req.size, coherent)?
        } else {
            false
        };
        Ok((buf, memory, req.size, mapped))
    }

    /// 外部共有 Export 可能イメージを専用メモリ付きで作成し `(image, memory, size)` を返します。
    pub fn create_exportable_image(
        &self,
        desc: &PalImageDesc,
        kind: PalExternalMemoryHandleKind,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<u32>,
    ) -> PalResult<(u64, u64, u64)> {
        let handle_bit = self.ensure_ext_mem_kind_supported(kind)?;
        let (image, req) = self.create_ext_image_raw(desc, handle_bit)?;
        let mem_idx = match mem_type_bits_filter(req.memoryTypeBits) {
            Ok(i) => i,
            Err(e) => {
                self.destroy_image(image);
                return Err(e);
            }
        };
        let ded_info = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            image,
            buffer: 0,
        };
        let exp_info = VkExportMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
            pNext: (&ded_info as *const VkMemoryDedicatedAllocateInfo).cast(),
            handleTypes: handle_bit,
        };
        let alloc_info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: (&exp_info as *const VkExportMemoryAllocateInfo).cast(),
            allocationSize: req.size,
            memoryTypeIndex: mem_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = unsafe {
            (self.fns.allocate_memory)(self.device, &alloc_info, core::ptr::null(), &mut memory)
        };
        if rc != VK_SUCCESS {
            self.destroy_image(image);
            return Err(PalError::with_code(
                PalErrorKind::OutOfMemory,
                rc,
                "vkAllocateMemory (Exportable Image) に失敗しました",
            ));
        }
        if let Err(e) = self.bind_image_memory(image, memory, 0) {
            self.destroy_image(image);
            self.free_memory(memory);
            return Err(e);
        }
        Ok((image, memory, req.size))
    }

    /// 専用確保済み `VkDeviceMemory` から OS 外部メモリハンドルをエクスポートします。
    pub fn export_memory_handle(
        &self,
        memory: u64,
        kind: PalExternalMemoryHandleKind,
    ) -> PalResult<PalExternalMemoryHandle> {
        let handle_bit = self.ensure_ext_mem_kind_supported(kind)?;
        #[cfg(target_os = "windows")]
        {
            let get_fn = self
                .ext_mem_fns
                .get_memory_win32_handle_khr
                .ok_or_else(|| {
                    PalError::new(
                        PalErrorKind::ExternalMemoryNotSupported,
                        "vkGetMemoryWin32HandleKHR が解決されていません",
                    )
                })?;
            let gi = VkMemoryGetWin32HandleInfoKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
                pNext: core::ptr::null(),
                memory,
                handleType: handle_bit,
            };
            let mut h: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { get_fn(self.device, &gi, &mut h) };
            vk_check(rc, "vkGetMemoryWin32HandleKHR に失敗しました")?;
            if h.is_null() {
                return Err(PalError::new(
                    PalErrorKind::InvalidExternalHandle,
                    "vkGetMemoryWin32HandleKHR が NULL HANDLE を返しました",
                ));
            }
            let raw_h = h as usize;
            self.exported_open_handles.lock().push(raw_h);
            Ok(PalExternalMemoryHandle::Win32 {
                kind,
                handle: raw_h,
            })
        }
        #[cfg(target_os = "linux")]
        {
            let get_fn = self.ext_mem_fns.get_memory_fd_khr.ok_or_else(|| {
                PalError::new(
                    PalErrorKind::ExternalMemoryNotSupported,
                    "vkGetMemoryFdKHR が解決されていません",
                )
            })?;
            let gi = VkMemoryGetFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                pNext: core::ptr::null(),
                memory,
                handleType: handle_bit,
            };
            let mut fd: i32 = -1;
            let rc = unsafe { get_fn(self.device, &gi, &mut fd) };
            vk_check(rc, "vkGetMemoryFdKHR に失敗しました")?;
            if fd < 0 {
                return Err(PalError::new(
                    PalErrorKind::InvalidExternalHandle,
                    "vkGetMemoryFdKHR が負の FD を返しました",
                ));
            }
            self.exported_open_fds.lock().push(fd);
            Ok(PalExternalMemoryHandle::Fd { kind, fd })
        }
    }

    fn refine_import_type_bits(
        &self,
        mut type_bits: u32,
        kind: PalExternalMemoryHandleKind,
        handle_bit: VkFlags,
        handle: PalExternalMemoryHandle,
    ) -> u32 {
        #[cfg(target_os = "windows")]
        if let PalExternalMemoryHandle::Win32 { handle: raw_h, .. } = handle
            && !matches!(kind, PalExternalMemoryHandleKind::OpaqueWin32)
            && let Some(prop_fn) = self.ext_mem_fns.get_memory_win32_handle_properties_khr
        {
            let mut hp = VkMemoryWin32HandlePropertiesKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR,
                pNext: core::ptr::null_mut(),
                memoryTypeBits: 0,
            };
            let rc = unsafe { prop_fn(self.device, handle_bit, raw_h as *const c_void, &mut hp) };
            if rc == VK_SUCCESS {
                type_bits &= hp.memoryTypeBits;
            }
        }
        #[cfg(target_os = "linux")]
        if let PalExternalMemoryHandle::Fd { fd, .. } = handle
            && !matches!(kind, PalExternalMemoryHandleKind::OpaqueFd)
            && let Some(prop_fn) = self.ext_mem_fns.get_memory_fd_properties_khr
        {
            let mut hp = VkMemoryFdPropertiesKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
                pNext: core::ptr::null_mut(),
                memoryTypeBits: 0,
            };
            let rc = unsafe { prop_fn(self.device, handle_bit, fd, &mut hp) };
            if rc == VK_SUCCESS {
                type_bits &= hp.memoryTypeBits;
            }
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = (kind, handle_bit, handle);
        type_bits
    }

    /// 外部 OS メモリハンドルをインポートしてバッファを作成・バインドします。
    pub fn import_external_buffer(
        &self,
        desc: PalBufferDesc,
        handle: PalExternalMemoryHandle,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<(u32, bool, bool)>,
        device_address: bool,
    ) -> PalResult<(u64, u64, u64, bool)> {
        let kind = validate_import_handle(handle)?;
        let handle_bit = self.ensure_ext_mem_kind_supported(kind)?;
        let (buf, req) = self.create_ext_buffer_raw(desc, handle_bit)?;
        let type_bits = self.refine_import_type_bits(req.memoryTypeBits, kind, handle_bit, handle);
        let (mem_idx, map_host, coherent) = match mem_type_bits_filter(type_bits) {
            Ok(v) => v,
            Err(e) => {
                self.destroy_buffer(buf);
                return Err(e);
            }
        };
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
        let ded_info = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: if device_address {
                (&flags_info as *const VkMemoryAllocateFlagsInfo).cast()
            } else {
                core::ptr::null()
            },
            image: 0,
            buffer: buf,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = self.alloc_import_memory(
            req.size,
            mem_idx,
            handle_bit,
            handle,
            (&ded_info as *const VkMemoryDedicatedAllocateInfo).cast(),
            &mut memory,
        )?;
        if rc != VK_SUCCESS {
            self.destroy_buffer(buf);
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkAllocateMemory (Import) に失敗しました",
            ));
        }
        self.release_fd_tracking(handle);
        if let Err(e) = self.bind_buffer_memory(buf, memory, 0) {
            self.destroy_buffer(buf);
            self.free_memory(memory);
            return Err(e);
        }
        let mapped = if map_host {
            self.map_existing_memory(memory, req.size, coherent)?
        } else {
            false
        };
        Ok((buf, memory, req.size, mapped))
    }

    /// 外部 OS メモリハンドルをインポートしてイメージを作成・バインドします。
    pub fn import_external_image(
        &self,
        desc: &PalImageDesc,
        handle: PalExternalMemoryHandle,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<u32>,
    ) -> PalResult<(u64, u64, u64)> {
        let kind = validate_import_handle(handle)?;
        let handle_bit = self.ensure_ext_mem_kind_supported(kind)?;
        let (image, req) = self.create_ext_image_raw(desc, handle_bit)?;
        let mem_idx = match mem_type_bits_filter(req.memoryTypeBits) {
            Ok(i) => i,
            Err(e) => {
                self.destroy_image(image);
                return Err(e);
            }
        };
        let ded_info = VkMemoryDedicatedAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            pNext: core::ptr::null(),
            image,
            buffer: 0,
        };
        let mut memory: VkDeviceMemory = 0;
        let rc = self.alloc_import_memory(
            req.size,
            mem_idx,
            handle_bit,
            handle,
            (&ded_info as *const VkMemoryDedicatedAllocateInfo).cast(),
            &mut memory,
        )?;
        if rc != VK_SUCCESS {
            self.destroy_image(image);
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "vkAllocateMemory (Import Image) に失敗しました",
            ));
        }
        self.release_fd_tracking(handle);
        if let Err(e) = self.bind_image_memory(image, memory, 0) {
            self.destroy_image(image);
            self.free_memory(memory);
            return Err(e);
        }
        Ok((image, memory, req.size))
    }

    fn alloc_import_memory(
        &self,
        size: u64,
        mem_idx: u32,
        handle_bit: VkFlags,
        handle: PalExternalMemoryHandle,
        p_next_tail: *const c_void,
        out_memory: &mut VkDeviceMemory,
    ) -> PalResult<VkResult> {
        #[cfg(target_os = "windows")]
        {
            let PalExternalMemoryHandle::Win32 { handle: raw_h, .. } = handle else {
                return Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Windows では Win32 外部ハンドルのみインポートできます",
                ));
            };
            let imp = VkImportMemoryWin32HandleInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
                pNext: p_next_tail,
                handleType: handle_bit,
                handle: raw_h as *mut c_void,
                name: core::ptr::null(),
            };
            let ai = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: (&imp as *const VkImportMemoryWin32HandleInfoKHR).cast(),
                allocationSize: size,
                memoryTypeIndex: mem_idx,
            };
            Ok(unsafe {
                (self.fns.allocate_memory)(self.device, &ai, core::ptr::null(), out_memory)
            })
        }
        #[cfg(target_os = "linux")]
        {
            let PalExternalMemoryHandle::Fd { fd, .. } = handle else {
                return Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Linux では FD 外部ハンドルのみインポートできます",
                ));
            };
            let imp = VkImportMemoryFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                pNext: p_next_tail,
                handleType: handle_bit,
                fd,
            };
            let ai = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: (&imp as *const VkImportMemoryFdInfoKHR).cast(),
                allocationSize: size,
                memoryTypeIndex: mem_idx,
            };
            Ok(unsafe {
                (self.fns.allocate_memory)(self.device, &ai, core::ptr::null(), out_memory)
            })
        }
    }

    /// 未消費の OS エクスポートハンドル（Windows `HANDLE` / Linux 未移転 `fd`）を安全に閉じます。
    pub fn try_close_exported_external_handle(
        &self,
        handle: PalExternalMemoryHandle,
    ) -> PalResult<()> {
        match handle {
            PalExternalMemoryHandle::Win32 { handle: raw_h, .. } => {
                if raw_h == 0 {
                    return Err(PalError::new(
                        PalErrorKind::InvalidExternalHandle,
                        "Win32 HANDLE が 0 です",
                    ));
                }
                #[cfg(target_os = "windows")]
                {
                    let mut tracked = self.exported_open_handles.lock();
                    if let Some(pos) = tracked.iter().position(|&x| x == raw_h) {
                        let _ = tracked.swap_remove(pos);
                        unsafe {
                            let _ = CloseHandle(raw_h as *mut c_void);
                        }
                    }
                    Ok(())
                }
                #[cfg(not(target_os = "windows"))]
                Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Win32 HANDLE は Windows 専用です",
                ))
            }
            PalExternalMemoryHandle::Fd { fd, .. } => {
                if fd < 0 {
                    return Err(PalError::new(
                        PalErrorKind::InvalidExternalHandle,
                        "Linux FD が負値です",
                    ));
                }
                #[cfg(target_os = "linux")]
                {
                    let mut tracked = self.exported_open_fds.lock();
                    if let Some(pos) = tracked.iter().position(|&x| x == fd) {
                        let _ = tracked.swap_remove(pos);
                        unsafe {
                            let _ = close(fd);
                        }
                    }
                    Ok(())
                }
                #[cfg(not(target_os = "linux"))]
                Err(PalError::new(
                    PalErrorKind::UnsupportedPlatform,
                    "Linux FD は Linux 専用です",
                ))
            }
            PalExternalMemoryHandle::BareMetal { .. } => Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "BareMetal ハンドルは Vulkan 非対応です",
            )),
        }
    }
}
