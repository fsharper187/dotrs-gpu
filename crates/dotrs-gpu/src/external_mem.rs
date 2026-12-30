use alloc::vec;

use dotrs_gpu_pal::{PalExternalMemoryHandle, PalExternalMemoryHandleKind};

use crate::device::{BufferRes, Device, DeviceBackend, DeviceState, ImageCore, TextureRes};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{BufferId, SubmissionTicket, TextureId};
use crate::texture::{TextureDescriptor, TextureLayout};
use crate::types::{BufferDescriptor, BufferUsage};

/// 外部メモリ共有ハンドル種別です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalMemoryHandleKind {
    OpaqueWin32,
    D3d11Texture,
    D3d12Resource,
    OpaqueFd,
    DmaBuf,
    BareMetalShared,
}

impl ExternalMemoryHandleKind {
    pub(crate) const fn to_pal(self) -> PalExternalMemoryHandleKind {
        match self {
            Self::OpaqueWin32 => PalExternalMemoryHandleKind::OpaqueWin32,
            Self::D3d11Texture => PalExternalMemoryHandleKind::D3d11Texture,
            Self::D3d12Resource => PalExternalMemoryHandleKind::D3d12Resource,
            Self::OpaqueFd => PalExternalMemoryHandleKind::OpaqueFd,
            Self::DmaBuf => PalExternalMemoryHandleKind::DmaBuf,
            Self::BareMetalShared => PalExternalMemoryHandleKind::BareMetalShared,
        }
    }

    pub(crate) const fn from_pal(p: PalExternalMemoryHandleKind) -> Self {
        match p {
            PalExternalMemoryHandleKind::OpaqueWin32 => Self::OpaqueWin32,
            PalExternalMemoryHandleKind::D3d11Texture => Self::D3d11Texture,
            PalExternalMemoryHandleKind::D3d12Resource => Self::D3d12Resource,
            PalExternalMemoryHandleKind::OpaqueFd => Self::OpaqueFd,
            PalExternalMemoryHandleKind::DmaBuf => Self::DmaBuf,
            PalExternalMemoryHandleKind::BareMetalShared => Self::BareMetalShared,
        }
    }
}

/// OS 非依存の整数ベース外部メモリハンドルです（生ポインタ・OS 型非露出）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExternalMemoryHandle {
    Win32 {
        kind: ExternalMemoryHandleKind,
        handle: usize,
    },
    Fd {
        kind: ExternalMemoryHandleKind,
        fd: i32,
    },
    BareMetal {
        token: u64,
        size: u64,
    },
}

impl ExternalMemoryHandle {
    /// FFI 突入前にゼロ値・負値 FD・バリアント種別不整合を遮断します。
    pub fn validate(&self) -> GpuResult<()> {
        match *self {
            Self::Win32 { kind, handle } => {
                if handle == 0 {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidExternalHandle,
                        "Win32 外部メモリハンドルが 0 です",
                    ));
                }
                if !matches!(
                    kind,
                    ExternalMemoryHandleKind::OpaqueWin32
                        | ExternalMemoryHandleKind::D3d11Texture
                        | ExternalMemoryHandleKind::D3d12Resource
                ) {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidExternalHandle,
                        "Win32 バリアントとハンドル種別が整合しません",
                    ));
                }
                Ok(())
            }
            Self::Fd { kind, fd } => {
                if fd < 0 {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidExternalHandle,
                        "Linux FD 外部メモリハンドルが負値です",
                    ));
                }
                if !matches!(
                    kind,
                    ExternalMemoryHandleKind::OpaqueFd | ExternalMemoryHandleKind::DmaBuf
                ) {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidExternalHandle,
                        "Fd バリアントとハンドル種別が整合しません",
                    ));
                }
                Ok(())
            }
            Self::BareMetal { token, size } => {
                if token == 0 || size == 0 {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidExternalHandle,
                        "BareMetal 外部メモリトークンまたはサイズが 0 です",
                    ));
                }
                Ok(())
            }
        }
    }

    pub(crate) const fn to_pal(self) -> PalExternalMemoryHandle {
        match self {
            Self::Win32 { kind, handle } => PalExternalMemoryHandle::Win32 {
                kind: kind.to_pal(),
                handle,
            },
            Self::Fd { kind, fd } => PalExternalMemoryHandle::Fd {
                kind: kind.to_pal(),
                fd,
            },
            Self::BareMetal { token, size } => PalExternalMemoryHandle::BareMetal { token, size },
        }
    }

    pub(crate) const fn from_pal(p: PalExternalMemoryHandle) -> Self {
        match p {
            PalExternalMemoryHandle::Win32 { kind, handle } => Self::Win32 {
                kind: ExternalMemoryHandleKind::from_pal(kind),
                handle,
            },
            PalExternalMemoryHandle::Fd { kind, fd } => Self::Fd {
                kind: ExternalMemoryHandleKind::from_pal(kind),
                fd,
            },
            PalExternalMemoryHandle::BareMetal { token, size } => Self::BareMetal { token, size },
        }
    }
}

impl Device {
    /// 外部共有エクスポート可能なバッファを専用確保（Dedicated Allocation）経路で作成します。
    pub fn try_create_exportable_buffer(
        &self,
        desc: &BufferDescriptor,
        handle_kind: ExternalMemoryHandleKind,
    ) -> GpuResult<BufferId> {
        if desc.size == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "バッファサイズは 1 バイト以上である必要があります",
            ));
        }
        let needs_bda = desc.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS);
        let mut state = self.state.lock();
        let DeviceState {
            backend,
            allocator,
            buffers,
            ..
        } = &mut *state;
        let res = match backend {
            DeviceBackend::Vulkan(pal) => {
                let pal_desc = dotrs_gpu_pal::PalBufferDesc {
                    size: desc.size,
                    usage: desc.usage.to_pal(),
                    concurrent_sharing: desc.concurrent_queue_sharing,
                };
                let (raw, mem, alloc_size, mapped) = pal.create_exportable_buffer(
                    pal_desc,
                    handle_kind.to_pal(),
                    |bits| {
                        Device::choose_memory_type(pal.memory_types(), bits, desc.location).map_err(
                            |e| {
                                dotrs_gpu_pal::PalError::new(
                                    dotrs_gpu_pal::PalErrorKind::OutOfMemory,
                                    e.message(),
                                )
                            },
                        )
                    },
                    needs_bda,
                )?;
                let sub = allocator.register_dedicated(mem, alloc_size, mapped);
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: Some(sub),
                }
            }
            DeviceBackend::Mock(mock) => {
                let (raw, _bda) = mock.create_exportable_buffer(*desc)?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
            DeviceBackend::BareMetal(drv) => {
                let raw =
                    drv.create_exportable_buffer(desc.size, desc.usage.0, handle_kind.to_pal())?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
        };
        let (index, generation) = buffers.insert(res)?;
        Ok(BufferId::from_parts(index, generation, self.device_id))
    }

    /// 外部共有エクスポート可能なテクスチャを専用確保経路で作成します。
    pub fn try_create_exportable_texture(
        &self,
        desc: &TextureDescriptor,
        handle_kind: ExternalMemoryHandleKind,
    ) -> GpuResult<TextureId> {
        if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "テクスチャ寸法は 1 以上である必要があります",
            ));
        }
        let mut state = self.state.lock();
        let DeviceState {
            backend,
            allocator,
            textures,
            image_cores,
            next_image_uid,
            ..
        } = &mut *state;
        let (raw_image, alloc) = match backend {
            DeviceBackend::Vulkan(pal) => {
                let (raw, mem, alloc_size) =
                    pal.create_exportable_image(&desc.to_pal(), handle_kind.to_pal(), |bits| {
                        Device::choose_memory_type(
                            pal.memory_types(),
                            bits,
                            crate::types::MemoryLocation::GpuOnly,
                        )
                        .map(|(i, _, _)| i)
                        .map_err(|e| {
                            dotrs_gpu_pal::PalError::new(
                                dotrs_gpu_pal::PalErrorKind::OutOfMemory,
                                e.message(),
                            )
                        })
                    })?;
                (
                    raw,
                    Some(allocator.register_dedicated(mem, alloc_size, false)),
                )
            }
            DeviceBackend::Mock(mock) => (mock.create_image(*desc)?, None),
            DeviceBackend::BareMetal(_) => {
                return Err(GpuError::new(
                    GpuErrorKind::ExternalMemoryNotSupported,
                    "この BareMetalGpuDriver は外部共有テクスチャ非対応です",
                ));
            }
        };
        let uid = *next_image_uid;
        *next_image_uid = next_image_uid.saturating_add(1);
        let sub_count = (desc.mip_level_count as usize)
            .checked_mul(desc.array_layer_count as usize)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfMemory, "サブリソース数溢れ"))?;
        image_cores.push(ImageCore {
            uid,
            raw_image,
            alloc,
            active_views: 0,
            texture_retired: false,
            last_ticket: SubmissionTicket(0),
            swapchain_owned: false,
        });
        let (index, generation) = textures.insert(TextureRes {
            uid,
            desc: *desc,
            subresource_layouts: vec![TextureLayout::Undefined; sub_count],
            swapchain_owned: false,
        })?;
        Ok(TextureId::from_parts(index, generation, self.device_id))
    }

    /// エクスポート可能バッファから外部共有メモリハンドルを取得します。
    pub fn try_export_buffer_memory(
        &self,
        buffer_id: BufferId,
        handle_kind: ExternalMemoryHandleKind,
    ) -> GpuResult<ExternalMemoryHandle> {
        let mut state = self.state.lock();
        let buf = state
            .buffers
            .get(buffer_id.index, buffer_id.generation, buffer_id.device_id)?;
        let (raw, alloc, size) = (buf.raw, buf.alloc, buf.size);
        match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                let sub = alloc.ok_or_else(|| {
                    GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "対象バッファに専用メモリがありません",
                    )
                })?;
                if !sub.dedicated {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "サブアロケート共有バッファからはエクスポートできません",
                    ));
                }
                Ok(ExternalMemoryHandle::from_pal(
                    pal.export_memory_handle(sub.memory, handle_kind.to_pal())?,
                ))
            }
            DeviceBackend::Mock(mock) => {
                if handle_kind != ExternalMemoryHandleKind::BareMetalShared {
                    return Err(GpuError::new(
                        GpuErrorKind::ExternalMemoryNotSupported,
                        "MockBackend は BareMetalShared ハンドルのみ対応します",
                    ));
                }
                mock.export_buffer_memory(raw, size)
            }
            DeviceBackend::BareMetal(drv) => Ok(ExternalMemoryHandle::from_pal(
                drv.export_buffer_memory(raw, handle_kind.to_pal())?,
            )),
        }
    }

    /// エクスポート可能テクスチャから外部共有メモリハンドルを取得します。
    pub fn try_export_texture_memory(
        &self,
        texture_id: TextureId,
        handle_kind: ExternalMemoryHandleKind,
    ) -> GpuResult<ExternalMemoryHandle> {
        let state = self.state.lock();
        let tex = state.textures.get(
            texture_id.index,
            texture_id.generation,
            texture_id.device_id,
        )?;
        let alloc = state
            .image_cores
            .iter()
            .find(|c| c.uid == tex.uid)
            .and_then(|c| c.alloc);
        match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                let sub = alloc.ok_or_else(|| {
                    GpuError::new(
                        GpuErrorKind::InvalidDescriptor,
                        "対象テクスチャに専用メモリがありません",
                    )
                })?;
                Ok(ExternalMemoryHandle::from_pal(
                    pal.export_memory_handle(sub.memory, handle_kind.to_pal())?,
                ))
            }
            DeviceBackend::Mock(_) | DeviceBackend::BareMetal(_) => Err(GpuError::new(
                GpuErrorKind::ExternalMemoryNotSupported,
                "このバックエンドはテクスチャ外部メモリエクスポート非対応です",
            )),
        }
    }

    /// 外部共有メモリハンドルをインポートして別 `BufferId` を作成します。
    pub fn try_import_external_buffer(
        &self,
        desc: &BufferDescriptor,
        external_handle: ExternalMemoryHandle,
    ) -> GpuResult<BufferId> {
        external_handle.validate()?;
        if desc.size == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "バッファサイズは 1 バイト以上である必要があります",
            ));
        }
        let needs_bda = desc.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS);
        let mut state = self.state.lock();
        let DeviceState {
            backend,
            allocator,
            buffers,
            ..
        } = &mut *state;
        let res = match backend {
            DeviceBackend::Vulkan(pal) => {
                let pal_desc = dotrs_gpu_pal::PalBufferDesc {
                    size: desc.size,
                    usage: desc.usage.to_pal(),
                    concurrent_sharing: desc.concurrent_queue_sharing,
                };
                let (raw, mem, alloc_size, mapped) = pal.import_external_buffer(
                    pal_desc,
                    external_handle.to_pal(),
                    |bits| {
                        Device::choose_memory_type(pal.memory_types(), bits, desc.location).map_err(
                            |e| {
                                dotrs_gpu_pal::PalError::new(
                                    dotrs_gpu_pal::PalErrorKind::OutOfMemory,
                                    e.message(),
                                )
                            },
                        )
                    },
                    needs_bda,
                )?;
                let sub = allocator.register_dedicated(mem, alloc_size, mapped);
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: Some(sub),
                }
            }
            DeviceBackend::Mock(mock) => {
                let (raw, _bda) = mock.import_external_buffer(*desc, external_handle)?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
            DeviceBackend::BareMetal(drv) => {
                let raw =
                    drv.import_external_buffer(desc.size, desc.usage.0, external_handle.to_pal())?;
                BufferRes {
                    raw,
                    size: desc.size,
                    usage: desc.usage,
                    alloc: None,
                }
            }
        };
        let (index, generation) = buffers.insert(res)?;
        Ok(BufferId::from_parts(index, generation, self.device_id))
    }

    /// 外部共有メモリハンドルをインポートして別 `TextureId` を作成します。
    pub fn try_import_external_texture(
        &self,
        desc: &TextureDescriptor,
        external_handle: ExternalMemoryHandle,
    ) -> GpuResult<TextureId> {
        external_handle.validate()?;
        let mut state = self.state.lock();
        let DeviceState {
            backend,
            allocator,
            textures,
            image_cores,
            next_image_uid,
            ..
        } = &mut *state;
        let (raw_image, alloc) = match backend {
            DeviceBackend::Vulkan(pal) => {
                let (raw, mem, alloc_size) =
                    pal.import_external_image(&desc.to_pal(), external_handle.to_pal(), |bits| {
                        Device::choose_memory_type(
                            pal.memory_types(),
                            bits,
                            crate::types::MemoryLocation::GpuOnly,
                        )
                        .map(|(i, _, _)| i)
                        .map_err(|e| {
                            dotrs_gpu_pal::PalError::new(
                                dotrs_gpu_pal::PalErrorKind::OutOfMemory,
                                e.message(),
                            )
                        })
                    })?;
                (
                    raw,
                    Some(allocator.register_dedicated(mem, alloc_size, false)),
                )
            }
            DeviceBackend::Mock(_) | DeviceBackend::BareMetal(_) => {
                return Err(GpuError::new(
                    GpuErrorKind::ExternalMemoryNotSupported,
                    "このバックエンドはテクスチャ外部メモリインポート非対応です",
                ));
            }
        };
        let uid = *next_image_uid;
        *next_image_uid = next_image_uid.saturating_add(1);
        let sub_count = (desc.mip_level_count as usize)
            .checked_mul(desc.array_layer_count as usize)
            .ok_or_else(|| GpuError::new(GpuErrorKind::OutOfMemory, "サブリソース数溢れ"))?;
        image_cores.push(ImageCore {
            uid,
            raw_image,
            alloc,
            active_views: 0,
            texture_retired: false,
            last_ticket: SubmissionTicket(0),
            swapchain_owned: false,
        });
        let (index, generation) = textures.insert(TextureRes {
            uid,
            desc: *desc,
            subresource_layouts: vec![TextureLayout::Undefined; sub_count],
            swapchain_owned: false,
        })?;
        Ok(TextureId::from_parts(index, generation, self.device_id))
    }

    /// 未消費のエクスポートハンドル（Windows `HANDLE` / Linux 未移転 `fd` 等）を安全解放します。
    pub fn try_release_exported_external_handle(
        &self,
        external_handle: ExternalMemoryHandle,
    ) -> GpuResult<()> {
        external_handle.validate()?;
        let mut state = self.state.lock();
        match &mut state.backend {
            DeviceBackend::Vulkan(pal) => {
                Ok(pal.try_close_exported_external_handle(external_handle.to_pal())?)
            }
            DeviceBackend::Mock(mock) => mock.release_external_handle(external_handle),
            DeviceBackend::BareMetal(drv) => {
                Ok(drv.release_exported_external_handle(external_handle.to_pal())?)
            }
        }
    }
}
