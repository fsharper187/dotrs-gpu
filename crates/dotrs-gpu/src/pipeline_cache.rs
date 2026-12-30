use alloc::format;
use alloc::vec::Vec;
use dotrs::System::IO::Hashing::XxHash64;

use crate::capabilities::AdapterInfo;
use crate::device::{Device, DeviceBackend};
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::PipelineCacheId;

/// 厳密 48 バイト自己検証封筒ヘッダサイズです。
pub const PIPELINE_CACHE_ENVELOPE_SIZE: usize = 48;

const ENVELOPE_MAGIC_PREFIX: [u8; 6] = *b"DGPUPC";
const ENVELOPE_FORMAT_VERSION: u8 = 1;

const fn host_arch_tag() -> u8 {
    core::mem::size_of::<usize>() as u8
}

/// `PipelineCache` 生成記述子です。
#[derive(Clone, Copy, Debug)]
pub struct PipelineCacheDescriptor<'a> {
    pub initial_data: Option<&'a [u8]>,
    pub fallback_on_mismatch: bool,
}

impl Default for PipelineCacheDescriptor<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> PipelineCacheDescriptor<'a> {
    /// 空キャッシュ生成記述子を作成します（既定 `fallback_on_mismatch = true`）。
    pub const fn new() -> Self {
        Self {
            initial_data: None,
            fallback_on_mismatch: true,
        }
    }

    /// 初期直列化データを指定します。
    pub const fn with_initial_data(mut self, data: &'a [u8]) -> Self {
        self.initial_data = Some(data);
        self
    }

    /// 封筒検証失敗時の安全コールドフォールバック有無を指定します。
    pub const fn with_fallback_on_mismatch(mut self, fallback: bool) -> Self {
        self.fallback_on_mismatch = fallback;
        self
    }
}

/// 封筒不一致・破損時のフォールバック理由です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheFallbackReason {
    Truncated,
    BadMagicOrVersion,
    ArchMismatch,
    DeviceOrUuidMismatch,
    DriverVersionMismatch,
    LengthMismatch,
    ChecksumMismatch,
}

/// `PipelineCache` ロード結果ステータスです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineCacheLoadStatus {
    ColdEmpty,
    WarmLoaded { payload_bytes: usize },
    ColdFallback(CacheFallbackReason),
}

pub(crate) struct PipelineCacheRes {
    pub(crate) raw: u64,
}

/// 48 バイト自己検証封筒ヘッダをペイロード先頭へ付与して直列化します。
pub(crate) fn encode_pipeline_cache_envelope(adapter: &AdapterInfo, payload: &[u8]) -> Vec<u8> {
    let payload_len = payload.len() as u32;
    let hash = XxHash64::hash_to_u64(payload);
    let mut out = Vec::with_capacity(PIPELINE_CACHE_ENVELOPE_SIZE.saturating_add(payload.len()));
    out.extend_from_slice(&ENVELOPE_MAGIC_PREFIX);
    out.push(ENVELOPE_FORMAT_VERSION);
    out.push(host_arch_tag());
    out.extend_from_slice(&adapter.vendor_id.to_le_bytes());
    out.extend_from_slice(&adapter.device_id.to_le_bytes());
    out.extend_from_slice(&adapter.driver_version.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&adapter.pipeline_cache_uuid);
    out.extend_from_slice(&hash.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.saturating_add(4))?;
    let arr = <[u8; 4]>::try_from(slice).ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    let slice = bytes.get(off..off.saturating_add(8))?;
    let arr = <[u8; 8]>::try_from(slice).ok()?;
    Some(u64::from_le_bytes(arr))
}

/// 48 バイト自己検証封筒ヘッダとペイロード整合性を Safe Rust で検査します。
pub(crate) fn verify_pipeline_cache_envelope<'a>(
    adapter: &AdapterInfo,
    data: &'a [u8],
) -> Result<&'a [u8], CacheFallbackReason> {
    if data.len() < PIPELINE_CACHE_ENVELOPE_SIZE {
        return Err(CacheFallbackReason::Truncated);
    }
    if data.get(0..6) != Some(&ENVELOPE_MAGIC_PREFIX)
        || data.get(6).copied() != Some(ENVELOPE_FORMAT_VERSION)
    {
        return Err(CacheFallbackReason::BadMagicOrVersion);
    }
    if data.get(7).copied() != Some(host_arch_tag()) {
        return Err(CacheFallbackReason::ArchMismatch);
    }
    let Some(vendor_id) = read_u32_le(data, 8) else {
        return Err(CacheFallbackReason::Truncated);
    };
    let Some(device_id) = read_u32_le(data, 12) else {
        return Err(CacheFallbackReason::Truncated);
    };
    let Some(driver_version) = read_u32_le(data, 16) else {
        return Err(CacheFallbackReason::Truncated);
    };
    let Some(payload_len) = read_u32_le(data, 20) else {
        return Err(CacheFallbackReason::Truncated);
    };
    let Some(uuid_slice) = data.get(24..40) else {
        return Err(CacheFallbackReason::Truncated);
    };
    let Some(expected_hash) = read_u64_le(data, 40) else {
        return Err(CacheFallbackReason::Truncated);
    };

    if vendor_id != adapter.vendor_id
        || device_id != adapter.device_id
        || uuid_slice != adapter.pipeline_cache_uuid.as_slice()
    {
        return Err(CacheFallbackReason::DeviceOrUuidMismatch);
    }
    if driver_version != adapter.driver_version {
        return Err(CacheFallbackReason::DriverVersionMismatch);
    }
    let payload = data
        .get(PIPELINE_CACHE_ENVELOPE_SIZE..)
        .ok_or(CacheFallbackReason::Truncated)?;
    if payload.len() != payload_len as usize {
        return Err(CacheFallbackReason::LengthMismatch);
    }
    if XxHash64::hash_to_u64(payload) != expected_hash {
        return Err(CacheFallbackReason::ChecksumMismatch);
    }
    Ok(payload)
}

impl Device {
    /// 48B 自己検証封筒検査付きの `PipelineCacheId` を作成します。
    pub fn try_create_pipeline_cache(
        &self,
        desc: &PipelineCacheDescriptor<'_>,
    ) -> GpuResult<(PipelineCacheId, PipelineCacheLoadStatus)> {
        let (validated_payload, status) = match desc.initial_data {
            None => (None, PipelineCacheLoadStatus::ColdEmpty),
            Some(bytes) => match verify_pipeline_cache_envelope(&self.adapter_info, bytes) {
                Ok(payload) => (
                    Some(payload),
                    PipelineCacheLoadStatus::WarmLoaded {
                        payload_bytes: payload.len(),
                    },
                ),
                Err(reason) => {
                    if !desc.fallback_on_mismatch {
                        return Err(GpuError::new(
                            GpuErrorKind::InvalidPipelineCache,
                            format!("PipelineCache 封筒検証に失敗しました: {reason:?}"),
                        ));
                    }
                    // 不正バイト列は C ドライバへ 1 バイトも渡さず空キャッシュへフォールバックする。
                    (None, PipelineCacheLoadStatus::ColdFallback(reason))
                }
            },
        };

        let mut state = self.state.lock();
        let raw = match &mut state.backend {
            DeviceBackend::Vulkan(pal) => pal.create_pipeline_cache(validated_payload)?,
            DeviceBackend::Mock(mock) => mock.create_pipeline_cache(validated_payload),
            DeviceBackend::BareMetal(_) => 1,
        };
        let (index, generation) = state.pipeline_caches.insert(PipelineCacheRes { raw })?;
        Ok((
            PipelineCacheId::from_parts(index, generation, self.device_id),
            status,
        ))
    }

    /// `PipelineCache` を 48 バイト自己検証封筒ヘッダ付きバイト列へ直列化します。
    pub fn try_serialize_pipeline_cache(&self, id: PipelineCacheId) -> GpuResult<Vec<u8>> {
        let state = self.state.lock();
        let raw = state
            .pipeline_caches
            .get(id.index, id.generation, id.device_id)?
            .raw;
        let payload = match &state.backend {
            DeviceBackend::Vulkan(pal) => pal.get_pipeline_cache_data(raw)?,
            DeviceBackend::Mock(mock) => mock.get_pipeline_cache_data(raw)?,
            DeviceBackend::BareMetal(_) => Vec::new(),
        };
        Ok(encode_pipeline_cache_envelope(&self.adapter_info, &payload))
    }

    /// 複数の `PipelineCache` を `dst_cache_id` へ統合します。
    pub fn try_merge_pipeline_caches(
        &self,
        dst_cache_id: PipelineCacheId,
        src_cache_ids: &[PipelineCacheId],
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let dst_raw = state
            .pipeline_caches
            .get(
                dst_cache_id.index,
                dst_cache_id.generation,
                dst_cache_id.device_id,
            )?
            .raw;
        let mut src_raws = Vec::with_capacity(src_cache_ids.len());
        for s in src_cache_ids {
            src_raws.push(
                state
                    .pipeline_caches
                    .get(s.index, s.generation, s.device_id)?
                    .raw,
            );
        }
        match &mut state.backend {
            DeviceBackend::Vulkan(pal) => Ok(pal.merge_pipeline_caches(dst_raw, &src_raws)?),
            DeviceBackend::Mock(mock) => mock.merge_pipeline_caches(dst_raw, &src_raws),
            DeviceBackend::BareMetal(_) => Ok(()),
        }
    }

    /// `PipelineCache` を破棄要求します。
    pub fn try_destroy_pipeline_cache(&self, id: PipelineCacheId) -> GpuResult<()> {
        let mut state = self.state.lock();
        state
            .pipeline_caches
            .retire(id.index, id.generation, id.device_id)
    }
}
