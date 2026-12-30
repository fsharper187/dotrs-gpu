use alloc::vec::Vec;

use crate::error::PalResult;
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use crate::error::{PalError, PalErrorKind};
use crate::session::PalDevice;
use crate::types::{PalBufferDesc, PalCommand, PalDescriptorType, PalQueueRole};
use crate::types_ext::{PalExternalMemoryHandle, PalExternalMemoryHandleKind};
use crate::types_gfx::{PalDescriptorBindEntry, PalImageDesc};

impl PalDevice {
    /// PipelineCache を作成します（`initial_data` が `None` なら空キャッシュ）。
    pub fn create_pipeline_cache(&self, initial_data: Option<&[u8]>) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_pipeline_cache(initial_data)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = initial_data;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// PipelineCache を破棄します。
    pub fn destroy_pipeline_cache(&self, cache: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_pipeline_cache(cache);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = cache;
    }

    /// PipelineCache のドライバ生データを取得します。
    pub fn get_pipeline_cache_data(&self, cache: u64) -> PalResult<Vec<u8>> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.get_pipeline_cache_data(cache)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = cache;
            Ok(Vec::new())
        }
    }

    /// 複数 PipelineCache を `dst` へ統合します。
    pub fn merge_pipeline_caches(&self, dst: u64, srcs: &[u64]) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.merge_pipeline_caches(dst, srcs)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (dst, srcs);
            Ok(())
        }
    }

    /// PipelineCache 指定付き Compute パイプラインを作成します。
    pub fn create_compute_pipeline_cached(
        &self,
        set_layouts: &[u64],
        push_constant_size: u32,
        shader_module: u64,
        entry_point: &str,
        pipeline_cache: u64,
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_compute_pipeline_cached(
                set_layouts,
                push_constant_size,
                shader_module,
                entry_point,
                pipeline_cache,
            )
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (
                set_layouts,
                push_constant_size,
                shader_module,
                entry_point,
                pipeline_cache,
            );
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Bindless 用デスクリプタプール＆セットを確保し `(pool, set)` を返します。
    pub fn create_bindless_pool_and_set(
        &self,
        layout: u64,
        pool_sizes: &[(PalDescriptorType, u32)],
        update_after_bind: bool,
        variable_count: Option<u32>,
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_bindless_pool_and_set(
                layout,
                pool_sizes,
                update_after_bind,
                variable_count,
            )
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (layout, pool_sizes, update_after_bind, variable_count);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 既存デスクリプタセットの配列スロットを部分更新します。
    pub fn update_descriptor_set_entries(
        &self,
        descriptor_set: u64,
        entries: &[PalDescriptorBindEntry],
    ) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner
            .update_descriptor_set_entries(descriptor_set, entries);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = (descriptor_set, entries);
    }

    /// 複数 Wait Timeline Ticket を待機するマルチキューコマンド提出です。
    pub fn submit_commands_with_waits(
        &self,
        role: PalQueueRole,
        commands: &[PalCommand],
        wait_tickets: &[u64],
    ) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .submit_commands_with_waits(role, commands, wait_tickets)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (role, commands, wait_tickets);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 指定キュー役割が Graphics ステージをサポートするかを返します。
    pub fn queue_supports_graphics(&self, role: PalQueueRole) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.queue_supports_graphics(role)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = role;
            true
        }
    }

    /// 指定キュー役割が Compute ステージをサポートするかを返します。
    pub fn queue_supports_compute(&self, role: PalQueueRole) -> bool {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.queue_supports_compute(role)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = role;
            true
        }
    }

    /// 外部共有 Export 可能バッファを専用メモリ付きで作成します。
    pub fn create_exportable_buffer(
        &self,
        desc: PalBufferDesc,
        kind: PalExternalMemoryHandleKind,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<(u32, bool, bool)>,
        device_address: bool,
    ) -> PalResult<(u64, u64, u64, bool)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .create_exportable_buffer(desc, kind, mem_type_bits_filter, device_address)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (desc, kind, mem_type_bits_filter, device_address);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 外部共有 Export 可能イメージを専用メモリ付きで作成します。
    pub fn create_exportable_image(
        &self,
        desc: &PalImageDesc,
        kind: PalExternalMemoryHandleKind,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<u32>,
    ) -> PalResult<(u64, u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .create_exportable_image(desc, kind, mem_type_bits_filter)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (desc, kind, mem_type_bits_filter);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 専用確保メモリから OS 外部メモリハンドルをエクスポートします。
    pub fn export_memory_handle(
        &self,
        memory: u64,
        kind: PalExternalMemoryHandleKind,
    ) -> PalResult<PalExternalMemoryHandle> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.export_memory_handle(memory, kind)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (memory, kind);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 外部 OS メモリハンドルをインポートしてバッファを作成・バインドします。
    pub fn import_external_buffer(
        &self,
        desc: PalBufferDesc,
        handle: PalExternalMemoryHandle,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<(u32, bool, bool)>,
        device_address: bool,
    ) -> PalResult<(u64, u64, u64, bool)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .import_external_buffer(desc, handle, mem_type_bits_filter, device_address)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (desc, handle, mem_type_bits_filter, device_address);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 外部 OS メモリハンドルをインポートしてイメージを作成・バインドします。
    pub fn import_external_image(
        &self,
        desc: &PalImageDesc,
        handle: PalExternalMemoryHandle,
        mem_type_bits_filter: impl Fn(u32) -> PalResult<u32>,
    ) -> PalResult<(u64, u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .import_external_image(desc, handle, mem_type_bits_filter)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (desc, handle, mem_type_bits_filter);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// 未消費の OS エクスポートハンドルを安全にクローズします。
    pub fn try_close_exported_external_handle(
        &self,
        handle: PalExternalMemoryHandle,
    ) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.try_close_exported_external_handle(handle)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = handle;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }
}
