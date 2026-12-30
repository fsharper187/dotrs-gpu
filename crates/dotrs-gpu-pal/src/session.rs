use alloc::vec::Vec;

use crate::error::PalResult;
#[cfg(not(any(target_os = "windows", target_os = "linux")))]
use crate::error::{PalError, PalErrorKind};
use crate::types::*;
use crate::types_gfx::*;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use crate::vk_device::VkDeviceHandle;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use crate::vk_session::VkInstanceHandle;

/// 現在のターゲットが OS 動的ロード型 Vulkan バックエンドに対応しているかを返します。
pub const fn is_vulkan_platform_supported() -> bool {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        true
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        false
    }
}

/// 確保済みデバイスメモリチャンクのメタ情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalMemoryChunk {
    pub handle: u64,
    pub size: u64,
    pub mapped: bool,
}

/// 境界検査付きマップ済みメモリの識別トークンです。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalMappedMemory {
    pub memory: u64,
    pub size: u64,
}

/// OS 非依存の Vulkan インスタンスラッパーです。
#[derive(Clone)]
pub struct PalInstance {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub(crate) inner: VkInstanceHandle,
}

impl PalInstance {
    /// 動的ロードで Vulkan 1.3 インスタンスを作成します。
    pub fn try_create(loader_path: Option<&str>, app_name: &str) -> PalResult<Self> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            Ok(Self {
                inner: VkInstanceHandle::try_create(loader_path, app_name)?,
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (loader_path, app_name);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "このターゲットでは Vulkan 動的ロードは利用できません",
            ))
        }
    }

    /// 検出された物理アダプタ一覧を返します。
    pub fn adapters(&self) -> &[PalAdapterInfo] {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.adapters()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            &[]
        }
    }

    /// 指定アダプタ番号から Vulkan 1.3 論理デバイスを作成します。
    pub fn try_create_device(&self, adapter_index: usize) -> PalResult<PalDevice> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            Ok(PalDevice {
                inner: self.inner.create_device(adapter_index)?,
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = adapter_index;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "このターゲットでは Vulkan デバイス作成は利用できません",
            ))
        }
    }
}

/// OS 非依存の Vulkan 1.3 デバイスラッパーです。
pub struct PalDevice {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    pub(crate) inner: VkDeviceHandle,
}

impl PalDevice {
    /// 実デバイスの機能・上限情報を返します。
    pub fn capabilities(&self) -> PalCapabilities {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            *self.inner.capabilities()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            PalCapabilities::default()
        }
    }

    /// メモリタイプ一覧を返します。
    pub fn memory_types(&self) -> &[PalMemoryType] {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.memory_types()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            &[]
        }
    }

    /// キュー役割ごとのファミリ番号を返します。
    pub fn queue_family_index(&self, role: PalQueueRole) -> u32 {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.queue_family_index(role)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = role;
            0
        }
    }

    /// デバイス上の全キュー完了まで待機します。
    pub fn wait_idle(&self) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.wait_idle()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            Ok(())
        }
    }

    /// 完了済みの Timeline Semaphore 値を取得します。
    pub fn completed_ticket(&self) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.completed_ticket()
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            Ok(0)
        }
    }

    /// 指定チケットの完了を待機します。
    pub fn wait_ticket(&self, ticket: u64, timeout_nanos: u64) -> PalResult<bool> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.wait_ticket(ticket, timeout_nanos)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (ticket, timeout_nanos);
            Ok(true)
        }
    }

    /// デバイスメモリチャンクを確保します（Host-Visible 指定時は永続マップ）。
    pub fn allocate_memory(
        &self,
        size: u64,
        memory_type_index: u32,
        device_address: bool,
        map_host: bool,
        coherent: bool,
    ) -> PalResult<PalMemoryChunk> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let (handle, mapped) = self.inner.allocate_memory(
                size,
                memory_type_index,
                device_address,
                map_host,
                coherent,
            )?;
            Ok(PalMemoryChunk {
                handle,
                size,
                mapped,
            })
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (size, memory_type_index, device_address, map_host, coherent);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// メモリチャンクを解放します。
    pub fn free_memory(&self, memory: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.free_memory(memory);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = memory;
    }

    /// マップ済みメモリへ境界検査付きで書き込みます。
    pub fn try_write_mapped_bytes(&self, memory: u64, offset: u64, src: &[u8]) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.try_write_mapped_bytes(memory, offset, src)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (memory, offset, src);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// マップ済みメモリから境界検査付きで読み取ります。
    pub fn try_read_mapped_bytes(&self, memory: u64, offset: u64, dst: &mut [u8]) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.try_read_mapped_bytes(memory, offset, dst)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (memory, offset, dst);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// バッファを作成し `(buffer, req_size, req_alignment, memory_type_bits)` を返します。
    pub fn create_buffer(&self, desc: PalBufferDesc) -> PalResult<(u64, u64, u64, u32)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_buffer(desc)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = desc;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// バッファへメモリ領域をバインドします。
    pub fn bind_buffer_memory(&self, buffer: u64, memory: u64, offset: u64) -> PalResult<()> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.bind_buffer_memory(buffer, memory, offset)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (buffer, memory, offset);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// バッファの GPU 64-bit デバイスアドレス（BDA）を取得します。
    pub fn buffer_device_address(&self, buffer: u64) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.buffer_device_address(buffer)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = buffer;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// バッファを破棄します。
    pub fn destroy_buffer(&self, buffer: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_buffer(buffer);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = buffer;
    }

    /// シェーダモジュールを作成します。
    pub fn create_shader_module(&self, words: &[u32]) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_shader_module(words)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = words;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// シェーダモジュールを破棄します。
    pub fn destroy_shader_module(&self, module: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_shader_module(module);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = module;
    }

    /// デスクリプタセットレイアウトを作成します。
    pub fn create_descriptor_set_layout(&self, bindings: &[PalBindingDesc]) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_descriptor_set_layout(bindings)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = bindings;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// デスクリプタセットレイアウトを破棄します。
    pub fn destroy_descriptor_set_layout(&self, layout: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_descriptor_set_layout(layout);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = layout;
    }

    /// デスクリプタプールとセットを確保・更新し `(pool, set)` を返します。
    pub fn create_descriptor_pool_and_set(
        &self,
        layout: u64,
        entries: &[PalBufferBindEntry],
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_descriptor_pool_and_set(layout, entries)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (layout, entries);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// デスクリプタプールとセットを確保・更新し `(pool, set)` を返します（画像・サンプラー対応）。
    pub fn create_descriptor_pool_and_set_ex(
        &self,
        layout: u64,
        entries: &[PalDescriptorBindEntry],
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner
                .create_descriptor_pool_and_set_ex(layout, entries)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (layout, entries);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// デスクリプタプールを破棄します。
    pub fn destroy_descriptor_pool(&self, pool: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_descriptor_pool(pool);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = pool;
    }

    /// Compute パイプラインを作成し `(pipeline_layout, pipeline)` を返します。
    pub fn create_compute_pipeline(
        &self,
        set_layouts: &[u64],
        push_constant_size: u32,
        shader_module: u64,
        entry_point: &str,
    ) -> PalResult<(u64, u64)> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_compute_pipeline(
                set_layouts,
                push_constant_size,
                shader_module,
                entry_point,
            )
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (set_layouts, push_constant_size, shader_module, entry_point);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// Compute パイプラインとレイアウトを破棄します。
    pub fn destroy_compute_pipeline(&self, layout: u64, pipeline: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_compute_pipeline(layout, pipeline);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = (layout, pipeline);
    }

    /// タイムスタンプクエリプールを作成します。
    pub fn create_query_pool(&self, count: u32) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.create_query_pool(count)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = count;
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }

    /// タイムスタンプクエリプールを破棄します。
    pub fn destroy_query_pool(&self, pool: u64) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        self.inner.destroy_query_pool(pool);
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = pool;
    }

    /// タイムスタンプクエリ結果を待機付きで読み取ります。
    pub fn read_query_results_u64(&self, pool: u64, first: u32, count: u32) -> PalResult<Vec<u64>> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.read_query_results_u64(pool, first, count)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (pool, first, count);
            Ok(Vec::new())
        }
    }

    /// 抽象コマンド配列を提出し、Timeline 完了チケットを返します。
    pub fn submit_commands(&self, role: PalQueueRole, commands: &[PalCommand]) -> PalResult<u64> {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            self.inner.submit_commands(role, commands)
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            let _ = (role, commands);
            Err(PalError::new(
                PalErrorKind::UnsupportedPlatform,
                "非対応プラットフォームです",
            ))
        }
    }
}
