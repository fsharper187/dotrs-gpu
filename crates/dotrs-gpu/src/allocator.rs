use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};

/// 小〜中サイズをチャンクプールへ振り分ける既定しきい値（4 MiB）です。
pub const SUBALLOC_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024;
/// チャンクプールの既定ブロックサイズ（16 MiB）です。
pub const DEFAULT_CHUNK_SIZE_BYTES: u64 = 16 * 1024 * 1024;

/// サブアロケータの配置ドメイン（Buffer Linear / Optimal Image 分離）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocationDomain {
    Linear,
    Optimal,
}

/// 2 経路サブアロケータの稼働統計です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AllocatorStats {
    pub chunk_count: usize,
    pub linear_chunk_count: usize,
    pub optimal_chunk_count: usize,
    pub dedicated_count: usize,
    pub free_region_count: usize,
    pub total_allocated_bytes: u64,
    pub used_bytes: u64,
    pub coalesce_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeRegion {
    offset: u64,
    size: u64,
}

pub(crate) struct PoolChunk {
    pub(crate) memory: u64,
    pub(crate) size: u64,
    pub(crate) memory_type_index: u32,
    pub(crate) domain: AllocationDomain,
    pub(crate) device_address: bool,
    pub(crate) mapped: bool,
    free_regions: Vec<FreeRegion>,
}

impl PoolChunk {
    pub(crate) const fn new(
        memory: u64,
        size: u64,
        memory_type_index: u32,
        domain: AllocationDomain,
        device_address: bool,
        mapped: bool,
    ) -> Self {
        Self {
            memory,
            size,
            memory_type_index,
            domain,
            device_address,
            mapped,
            free_regions: Vec::new(),
        }
    }
}

/// 確保された単一バッファのバッキング領域情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubAllocation {
    pub(crate) memory: u64,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) dedicated: bool,
    pub(crate) mapped: bool,
}

/// フリーリスト＋隣接空き領域結合（coalescing）と大口専用確保の 2 経路サブアロケータです。
pub(crate) struct TwoPathAllocator {
    chunks: Vec<PoolChunk>,
    dedicated: Vec<(u64, u64)>,
    used_bytes: u64,
    total_allocated_bytes: u64,
    coalesce_count: u64,
}

impl TwoPathAllocator {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            dedicated: Vec::new(),
            used_bytes: 0,
            total_allocated_bytes: 0,
            coalesce_count: 0,
        }
    }

    pub(crate) fn stats(&self) -> AllocatorStats {
        let mut free_regions = 0usize;
        let mut linear_chunks = 0usize;
        let mut optimal_chunks = 0usize;
        for c in &self.chunks {
            free_regions = free_regions.saturating_add(c.free_regions.len());
            match c.domain {
                AllocationDomain::Linear => linear_chunks = linear_chunks.saturating_add(1),
                AllocationDomain::Optimal => optimal_chunks = optimal_chunks.saturating_add(1),
            }
        }
        AllocatorStats {
            chunk_count: self.chunks.len(),
            linear_chunk_count: linear_chunks,
            optimal_chunk_count: optimal_chunks,
            dedicated_count: self.dedicated.len(),
            free_region_count: free_regions,
            total_allocated_bytes: self.total_allocated_bytes,
            used_bytes: self.used_bytes,
            coalesce_count: self.coalesce_count,
        }
    }

    pub(crate) fn dedicated_bytes(&self) -> u64 {
        let mut sum = 0u64;
        for &(_, sz) in &self.dedicated {
            sum = sum.saturating_add(sz);
        }
        sum
    }

    pub(crate) fn register_chunk(&mut self, mut chunk: PoolChunk) {
        chunk.free_regions = alloc::vec![FreeRegion {
            offset: 0,
            size: chunk.size,
        }];
        self.total_allocated_bytes = self.total_allocated_bytes.saturating_add(chunk.size);
        self.chunks.push(chunk);
    }

    pub(crate) fn register_dedicated(
        &mut self,
        memory: u64,
        size: u64,
        mapped: bool,
    ) -> SubAllocation {
        self.dedicated.push((memory, size));
        self.total_allocated_bytes = self.total_allocated_bytes.saturating_add(size);
        self.used_bytes = self.used_bytes.saturating_add(size);
        SubAllocation {
            memory,
            offset: 0,
            size,
            dedicated: true,
            mapped,
        }
    }

    pub(crate) fn try_suballoc(
        &mut self,
        memory_type_index: u32,
        domain: AllocationDomain,
        device_address: bool,
        size: u64,
        alignment: u64,
    ) -> Option<SubAllocation> {
        let align = alignment.max(1);
        for chunk in &mut self.chunks {
            if chunk.memory_type_index != memory_type_index
                || chunk.domain != domain
                || chunk.device_address != device_address
            {
                continue;
            }
            if let Some((reg_idx, aligned_off, alloc_end)) =
                find_fit(&chunk.free_regions, size, align)
            {
                let orig = chunk.free_regions.remove(reg_idx);
                let orig_end = orig.offset.saturating_add(orig.size);
                if aligned_off > orig.offset {
                    chunk.free_regions.push(FreeRegion {
                        offset: orig.offset,
                        size: aligned_off.saturating_sub(orig.offset),
                    });
                }
                if orig_end > alloc_end {
                    chunk.free_regions.push(FreeRegion {
                        offset: alloc_end,
                        size: orig_end.saturating_sub(alloc_end),
                    });
                }
                chunk.free_regions.sort_by_key(|r| r.offset);
                let consumed = alloc_end.saturating_sub(aligned_off);
                self.used_bytes = self.used_bytes.saturating_add(consumed);
                return Some(SubAllocation {
                    memory: chunk.memory,
                    offset: aligned_off,
                    size: consumed,
                    dedicated: false,
                    mapped: chunk.mapped,
                });
            }
        }
        None
    }

    /// 領域を解放し、プール領域なら隣接する空きブロックを結合します。
    /// 専用ブロックを解放する場合は `Some(memory_handle)` を返します。
    pub(crate) fn free(&mut self, alloc: SubAllocation) -> GpuResult<Option<u64>> {
        if alloc.dedicated {
            if let Some(pos) = self.dedicated.iter().position(|&(m, _)| m == alloc.memory) {
                let (_, sz) = self.dedicated.swap_remove(pos);
                self.used_bytes = self.used_bytes.saturating_sub(sz);
                self.total_allocated_bytes = self.total_allocated_bytes.saturating_sub(sz);
                return Ok(Some(alloc.memory));
            }
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "専用メモリブロックが見つかりません",
            ));
        }

        let chunk = self
            .chunks
            .iter_mut()
            .find(|c| c.memory == alloc.memory)
            .ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidHandle,
                    "サブアロケータチャンクが見つかりません",
                )
            })?;
        self.used_bytes = self.used_bytes.saturating_sub(alloc.size);
        chunk.free_regions.push(FreeRegion {
            offset: alloc.offset,
            size: alloc.size,
        });
        chunk.free_regions.sort_by_key(|r| r.offset);

        let mut merged: Vec<FreeRegion> = Vec::with_capacity(chunk.free_regions.len());
        for region in chunk.free_regions.drain(..) {
            if let Some(last) = merged.last_mut() {
                let last_end = last.offset.saturating_add(last.size);
                if last_end == region.offset {
                    last.size = last.size.saturating_add(region.size);
                    self.coalesce_count = self.coalesce_count.saturating_add(1);
                    continue;
                }
            }
            merged.push(region);
        }
        chunk.free_regions = merged;
        Ok(None)
    }

    pub(crate) fn drain_all_memories(&mut self) -> Vec<u64> {
        let mut out = Vec::new();
        for c in self.chunks.drain(..) {
            out.push(c.memory);
        }
        for (m, _) in self.dedicated.drain(..) {
            out.push(m);
        }
        self.used_bytes = 0;
        self.total_allocated_bytes = 0;
        out
    }
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align.saturating_sub(rem))
    }
}

fn find_fit(regions: &[FreeRegion], size: u64, align: u64) -> Option<(usize, u64, u64)> {
    for (idx, r) in regions.iter().enumerate() {
        let aligned = align_up(r.offset, align)?;
        let end = aligned.checked_add(size)?;
        let reg_end = r.offset.checked_add(r.size)?;
        if end <= reg_end {
            return Some((idx, aligned, end));
        }
    }
    None
}
