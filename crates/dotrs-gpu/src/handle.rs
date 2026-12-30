use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};

/// GPU コマンド提出の完了追跡チケット（Timeline Semaphore 値）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SubmissionTicket(pub u64);

/// バッファの GPU 64-bit 仮想アドレス（Buffer Device Address）です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct GpuAddress(pub u64);

macro_rules! define_handle {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name {
            pub index: u32,
            pub generation: u32,
            pub device_id: u16,
        }

        impl $name {
            /// 生スロット構成値からハンドルを作成します。
            pub const fn from_parts(index: u32, generation: u32, device_id: u16) -> Self {
                Self {
                    index,
                    generation,
                    device_id,
                }
            }
        }
    };
}

define_handle!(BufferId, "世代付きバッファハンドルです。");
define_handle!(TextureId, "世代付きテクスチャハンドルです。");
define_handle!(TextureViewId, "世代付きテクスチャビューハンドルです。");
define_handle!(SamplerId, "世代付きサンプラーハンドルです。");
define_handle!(ShaderModuleId, "世代付きシェーダモジュールハンドルです。");
define_handle!(
    BindGroupLayoutId,
    "世代付きバインドグループレイアウトハンドルです。"
);
define_handle!(BindGroupId, "世代付きバインドグループハンドルです。");
define_handle!(
    BindlessTableId,
    "世代付き Bindless リソーステーブルハンドルです。"
);
define_handle!(PipelineCacheId, "世代付き PipelineCache ハンドルです。");
define_handle!(
    ComputePipelineId,
    "世代付き Compute パイプラインハンドルです。"
);
define_handle!(
    RenderPipelineId,
    "世代付き Render パイプラインハンドルです。"
);
define_handle!(QueryPoolId, "世代付きクエリプールハンドルです。");
define_handle!(SurfaceId, "世代付きサーフェスハンドルです。");
define_handle!(SwapchainId, "世代付きスワップチェーンハンドルです。");

struct PoolSlot<T> {
    generation: u32,
    value: Option<T>,
    last_ticket: SubmissionTicket,
}

/// 破棄要求済みで GPU 完了待機中の遅延回収アイテム（Graveyard エントリ）です。
pub(crate) struct RetiredResource<T> {
    pub(crate) ticket: SubmissionTicket,
    pub(crate) value: T,
}

/// 境界検査・世代検証・Timeline 連動遅延破棄を備えたハンドルプールです。
pub(crate) struct HandlePool<T> {
    device_id: u16,
    slots: Vec<PoolSlot<T>>,
    free_list: Vec<u32>,
    graveyard: Vec<RetiredResource<T>>,
}

impl<T> HandlePool<T> {
    pub(crate) const fn new(device_id: u16) -> Self {
        Self {
            device_id,
            slots: Vec::new(),
            free_list: Vec::new(),
            graveyard: Vec::new(),
        }
    }

    pub(crate) fn insert(&mut self, value: T) -> GpuResult<(u32, u32)> {
        if let Some(idx) = self.free_list.pop() {
            if let Some(slot) = self.slots.get_mut(idx as usize) {
                slot.value = Some(value);
                slot.last_ticket = SubmissionTicket(0);
                return Ok((idx, slot.generation));
            }
        }
        let idx = u32::try_from(self.slots.len()).map_err(|_| {
            GpuError::new(GpuErrorKind::OutOfMemory, "ハンドルプール上限に達しました")
        })?;
        self.slots.push(PoolSlot {
            generation: 1,
            value: Some(value),
            last_ticket: SubmissionTicket(0),
        });
        Ok((idx, 1))
    }

    pub(crate) fn get(&self, index: u32, generation: u32, device_id: u16) -> GpuResult<&T> {
        if device_id != self.device_id || generation == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "別デバイスまたは無効なハンドルです",
            ));
        }
        let slot = self.slots.get(index as usize).ok_or_else(|| {
            GpuError::new(GpuErrorKind::InvalidHandle, "ハンドル番号が範囲外です")
        })?;
        if slot.generation != generation {
            return Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄された旧世代ハンドルです",
            ));
        }
        match slot.value.as_ref() {
            Some(v) => Ok(v),
            None => Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄されたハンドルです",
            )),
        }
    }

    pub(crate) fn get_mut(
        &mut self,
        index: u32,
        generation: u32,
        device_id: u16,
    ) -> GpuResult<&mut T> {
        if device_id != self.device_id || generation == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "別デバイスまたは無効なハンドルです",
            ));
        }
        let slot = self.slots.get_mut(index as usize).ok_or_else(|| {
            GpuError::new(GpuErrorKind::InvalidHandle, "ハンドル番号が範囲外です")
        })?;
        if slot.generation != generation {
            return Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄された旧世代ハンドルです",
            ));
        }
        match slot.value.as_mut() {
            Some(v) => Ok(v),
            None => Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄されたハンドルです",
            )),
        }
    }

    pub(crate) fn mark_used(
        &mut self,
        index: u32,
        generation: u32,
        device_id: u16,
        ticket: SubmissionTicket,
    ) -> GpuResult<()> {
        if device_id != self.device_id || generation == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "別デバイスまたは無効なハンドルです",
            ));
        }
        let slot = self.slots.get_mut(index as usize).ok_or_else(|| {
            GpuError::new(GpuErrorKind::InvalidHandle, "ハンドル番号が範囲外です")
        })?;
        if slot.generation != generation || slot.value.is_none() {
            return Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄されたハンドルです",
            ));
        }
        if ticket > slot.last_ticket {
            slot.last_ticket = ticket;
        }
        Ok(())
    }

    /// 世代を即座に進めて再利用・二重解放を遮断し、実リソースは遅延回収キューへ送ります。
    pub(crate) fn retire(&mut self, index: u32, generation: u32, device_id: u16) -> GpuResult<()> {
        if device_id != self.device_id || generation == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidHandle,
                "別デバイスまたは無効なハンドルです",
            ));
        }
        let slot = self.slots.get_mut(index as usize).ok_or_else(|| {
            GpuError::new(GpuErrorKind::InvalidHandle, "ハンドル番号が範囲外です")
        })?;
        if slot.generation != generation {
            return Err(GpuError::new(
                GpuErrorKind::StaleHandle,
                "すでに破棄された旧世代ハンドルです",
            ));
        }
        let value = slot
            .value
            .take()
            .ok_or_else(|| GpuError::new(GpuErrorKind::StaleHandle, "二重破棄が検出されました"))?;
        let next_gen = slot.generation.wrapping_add(1);
        slot.generation = if next_gen == 0 { 1 } else { next_gen };
        let ticket = slot.last_ticket;
        slot.last_ticket = SubmissionTicket(0);
        self.free_list.push(index);
        self.graveyard.push(RetiredResource { ticket, value });
        Ok(())
    }

    /// 完了済み Timeline 値以下の遅延破棄アイテムを取り出して返します。
    pub(crate) fn drain_completed(&mut self, completed: SubmissionTicket) -> Vec<T> {
        let mut ready = Vec::new();
        let mut keep = Vec::new();
        let items = core::mem::take(&mut self.graveyard);
        for item in items {
            if item.ticket <= completed {
                ready.push(item.value);
            } else {
                keep.push(item);
            }
        }
        self.graveyard = keep;
        ready
    }

    /// デバイス破棄時に全生存・全遅延リソースを取り出して返します。
    pub(crate) fn drain_all(&mut self) -> Vec<T> {
        let mut all = Vec::new();
        for slot in &mut self.slots {
            if let Some(v) = slot.value.take() {
                all.push(v);
            }
        }
        let retired = core::mem::take(&mut self.graveyard);
        for r in retired {
            all.push(r.value);
        }
        self.free_list.clear();
        all
    }

    pub(crate) fn retired_count(&self) -> usize {
        self.graveyard.len()
    }

    pub(crate) fn live_count(&self) -> usize {
        self.slots.iter().filter(|s| s.value.is_some()).count()
    }
}
