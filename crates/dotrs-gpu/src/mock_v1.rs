use alloc::vec;
use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::external_mem::ExternalMemoryHandle;
use crate::mock::MockState;
use crate::types::{BufferDescriptor, BufferUsage};

pub(crate) struct MockPipelineCache {
    pub(crate) id: u64,
    pub(crate) data: Vec<u8>,
}

impl MockState {
    pub(crate) fn create_pipeline_cache(&mut self, initial: Option<&[u8]>) -> u64 {
        let id = self.alloc_id();
        let data = match initial {
            Some(bytes) if !bytes.is_empty() => bytes.to_vec(),
            _ => b"DOTRS-MOCK-PCACHE-V1".to_vec(),
        };
        self.pipeline_caches.push(MockPipelineCache { id, data });
        id
    }

    pub(crate) fn get_pipeline_cache_data(&self, id: u64) -> GpuResult<Vec<u8>> {
        self.pipeline_caches
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.data.clone())
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidHandle,
                    "Mock PipelineCache が見つかりません",
                )
            })
    }

    pub(crate) fn merge_pipeline_caches(&mut self, dst: u64, srcs: &[u64]) -> GpuResult<()> {
        let mut extra = Vec::new();
        for &sid in srcs {
            if let Some(sc) = self.pipeline_caches.iter().find(|c| c.id == sid) {
                extra.extend_from_slice(&sc.data);
            }
        }
        let dc = self
            .pipeline_caches
            .iter_mut()
            .find(|c| c.id == dst)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidHandle,
                    "Mock PipelineCache (dst) が見つかりません",
                )
            })?;
        if dc.data.len() < 4096 && !extra.is_empty() {
            dc.data.extend_from_slice(&extra);
        }
        Ok(())
    }

    pub(crate) fn destroy_pipeline_cache(&mut self, id: u64) {
        if let Some(pos) = self.pipeline_caches.iter().position(|c| c.id == id) {
            let _ = self.pipeline_caches.swap_remove(pos);
        }
    }

    pub(crate) fn create_exportable_buffer(
        &mut self,
        desc: BufferDescriptor,
    ) -> GpuResult<(u64, u64)> {
        let len = usize::try_from(desc.size).map_err(|_| {
            GpuError::new(
                GpuErrorKind::OutOfMemory,
                "モックバッファサイズが上限超過です",
            )
        })?;
        let token = self.alloc_id();
        let backing = alloc::sync::Arc::new(dotrs::System::Threading::Mutex::new(vec![0u8; len]));
        self.shared_ext_mem.push((token, backing.clone()));
        let id = self.alloc_id();
        let bda = if desc.usage.contains(BufferUsage::SHADER_DEVICE_ADDRESS) {
            0x0000_2000_0000_0000u64.wrapping_add(id.saturating_mul(256))
        } else {
            0
        };
        self.buffers.push((
            id,
            crate::mock::MockBuffer {
                size: desc.size,
                _usage: desc.usage,
                data: backing,
                bda,
                shared_token: Some(token),
            },
        ));
        Ok((id, bda))
    }

    pub(crate) fn export_buffer_memory(
        &self,
        raw_buf: u64,
        size: u64,
    ) -> GpuResult<ExternalMemoryHandle> {
        let (_, buf) = self
            .buffers
            .iter()
            .find(|(k, _)| *k == raw_buf)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidHandle,
                    "モックバッファが見つかりません",
                )
            })?;
        let token = buf.shared_token.ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "対象バッファはエクスポート可能ではありません",
            )
        })?;
        Ok(ExternalMemoryHandle::BareMetal { token, size })
    }

    pub(crate) fn import_external_buffer(
        &mut self,
        desc: BufferDescriptor,
        handle: ExternalMemoryHandle,
    ) -> GpuResult<(u64, u64)> {
        let ExternalMemoryHandle::BareMetal { token, size } = handle else {
            return Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "MockBackend は BareMetal 外部メモリハンドルのみインポート可能です",
            ));
        };
        if size < desc.size {
            return Err(GpuError::new(
                GpuErrorKind::OutOfBounds,
                "外部メモリサイズが要求バッファサイズ未満です",
            ));
        }
        let backing = self
            .shared_ext_mem
            .iter()
            .find(|(t, _)| *t == token)
            .map(|(_, b)| b.clone())
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidExternalHandle,
                    "指定された Mock 外部メモリトークンが存在しません",
                )
            })?;
        let id = self.alloc_id();
        self.buffers.push((
            id,
            crate::mock::MockBuffer {
                size: desc.size,
                _usage: desc.usage,
                data: backing,
                bda: 0,
                shared_token: Some(token),
            },
        ));
        Ok((id, 0))
    }

    pub(crate) fn release_external_handle(
        &mut self,
        handle: ExternalMemoryHandle,
    ) -> GpuResult<()> {
        let ExternalMemoryHandle::BareMetal { token, .. } = handle else {
            return Err(GpuError::new(
                GpuErrorKind::UnsupportedPlatform,
                "MockBackend は BareMetal 外部メモリハンドルのみ対応します",
            ));
        };
        if let Some(pos) = self.shared_ext_mem.iter().position(|(t, _)| *t == token) {
            let _ = self.shared_ext_mem.swap_remove(pos);
        }
        Ok(())
    }
}
