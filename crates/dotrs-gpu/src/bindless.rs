use alloc::vec;
use alloc::vec::Vec;

use dotrs_gpu_pal::{
    PalBindingDesc, PalBindingFlags, PalDescriptorBindEntry, PalDescriptorType, PalImageLayout,
};

use crate::command::{CommandEncoder, RecordedCommand};
use crate::device::{Device, DeviceBackend, DeviceState};
use crate::device_submit::mark_view_parent_used;
use crate::error::{GpuError, GpuErrorKind, GpuResult};
use crate::handle::{
    BindGroupLayoutId, BindlessTableId, BufferId, SamplerId, SubmissionTicket, TextureViewId,
};
use crate::texture::{TextureLayout, TextureUsage};
use crate::types::ShaderStage;

/// Bindless リソーステーブル生成記述子です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BindlessTableDescriptor {
    pub max_sampled_textures: u32,
    pub max_samplers: u32,
    pub max_storage_textures: u32,
    pub max_storage_buffers: u32,
    pub stages: ShaderStage,
}

impl Default for BindlessTableDescriptor {
    fn default() -> Self {
        Self::new(64, 16, 16, 16)
    }
}

impl BindlessTableDescriptor {
    /// 各スロット上限を指定した Bindless テーブル記述子を生成します。
    pub const fn new(
        max_sampled_textures: u32,
        max_samplers: u32,
        max_storage_textures: u32,
        max_storage_buffers: u32,
    ) -> Self {
        Self {
            max_sampled_textures,
            max_samplers,
            max_storage_textures,
            max_storage_buffers,
            stages: ShaderStage(
                ShaderStage::VERTEX.0 | ShaderStage::FRAGMENT.0 | ShaderStage::COMPUTE.0,
            ),
        }
    }

    /// 可視シェーダステージを設定します。
    pub const fn with_stages(mut self, stages: ShaderStage) -> Self {
        self.stages = stages;
        self
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum BindlessSlotRef {
    SampledTexture(TextureViewId),
    Sampler(SamplerId),
    StorageTexture(TextureViewId),
    StorageBuffer(BufferId),
}

pub(crate) struct SlotTracker {
    pub(crate) entries: Vec<Option<BindlessSlotRef>>,
    pub(crate) free_list: Vec<u32>,
}

impl SlotTracker {
    fn new(capacity: u32) -> Self {
        let cap = capacity as usize;
        let mut free_list = Vec::with_capacity(cap);
        for i in (0..capacity).rev() {
            free_list.push(i);
        }
        Self {
            entries: vec![None; cap],
            free_list,
        }
    }

    fn alloc_slot(&mut self) -> GpuResult<u32> {
        self.free_list.pop().ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::BindlessCapacityExceeded,
                "Bindless スロットに空きがありません",
            )
        })
    }

    fn set_slot(&mut self, slot: u32, val: BindlessSlotRef) -> GpuResult<Option<BindlessSlotRef>> {
        let idx = slot as usize;
        let cell = self.entries.get_mut(idx).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::BindlessSlotOutOfBounds,
                "Bindless スロット番号が範囲外です",
            )
        })?;
        let old = cell.replace(val);
        if old.is_none()
            && let Some(pos) = self.free_list.iter().position(|&x| x == slot)
        {
            let _ = self.free_list.swap_remove(pos);
        }
        Ok(old)
    }

    fn clear_slot(&mut self, slot: u32) -> GpuResult<Option<BindlessSlotRef>> {
        let idx = slot as usize;
        let cell = self.entries.get_mut(idx).ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::BindlessSlotOutOfBounds,
                "Bindless スロット番号が範囲外です",
            )
        })?;
        let old = cell.take();
        if old.is_some() && !self.free_list.contains(&slot) {
            self.free_list.push(slot);
        }
        Ok(old)
    }
}

pub(crate) struct BindlessTableRes {
    pub(crate) layout_id: BindGroupLayoutId,
    pub(crate) pool_raw: u64,
    pub(crate) set_raw: u64,
    pub(crate) sampled_textures: SlotTracker,
    pub(crate) samplers: SlotTracker,
    pub(crate) storage_textures: SlotTracker,
    pub(crate) storage_buffers: SlotTracker,
    pub(crate) last_submitted_ticket: SubmissionTicket,
}

impl BindlessTableRes {
    pub(crate) fn all_live_refs(&self) -> Vec<BindlessSlotRef> {
        let mut out = Vec::new();
        for tracker in [
            &self.sampled_textures,
            &self.samplers,
            &self.storage_textures,
            &self.storage_buffers,
        ] {
            for e in &tracker.entries {
                if let Some(r) = *e {
                    out.push(r);
                }
            }
        }
        out
    }
}

/// 旧参照リソースへチケットを伝播させ、`UPDATE_AFTER_BIND` 下の Use-After-Free を防ぎます。
pub(crate) fn propagate_slot_ref_ticket(
    state: &mut DeviceState,
    slot_ref: BindlessSlotRef,
    ticket: SubmissionTicket,
) {
    if ticket.0 == 0 {
        return;
    }
    match slot_ref {
        BindlessSlotRef::SampledTexture(vid) | BindlessSlotRef::StorageTexture(vid) => {
            let _ = state
                .texture_views
                .mark_used(vid.index, vid.generation, vid.device_id, ticket);
            mark_view_parent_used(state, vid, ticket);
        }
        BindlessSlotRef::Sampler(sid) => {
            let _ = state
                .samplers
                .mark_used(sid.index, sid.generation, sid.device_id, ticket);
        }
        BindlessSlotRef::StorageBuffer(bid) => {
            let _ = state
                .buffers
                .mark_used(bid.index, bid.generation, bid.device_id, ticket);
        }
    }
}

impl CommandEncoder {
    /// Bindless テーブルを Compute / Render 両パスで指定グループ番号へバインドします。
    pub fn try_set_bindless_table(
        &mut self,
        group_index: u32,
        table_id: BindlessTableId,
    ) -> GpuResult<()> {
        self.ensure_recording()?;
        if self.in_render_pass {
            let owner = self.bound_render_pipeline.ok_or_else(|| {
                GpuError::new(
                    GpuErrorKind::InvalidCommandState,
                    "BindlessTable 設定前に Render パイプラインをバインドしてください",
                )
            })?;
            self.referenced_bindless_tables.push(table_id);
            self.commands.push(RecordedCommand::BindRenderBindless {
                pipeline_layout_owner: owner,
                set_index: group_index,
                table: table_id,
            });
            return Ok(());
        }
        let owner = self.bound_pipeline.ok_or_else(|| {
            GpuError::new(
                GpuErrorKind::InvalidCommandState,
                "BindlessTable 設定前に Compute パイプラインをバインドしてください",
            )
        })?;
        self.referenced_bindless_tables.push(table_id);
        self.commands.push(RecordedCommand::BindComputeBindless {
            pipeline_layout_owner: owner,
            set_index: group_index,
            table: table_id,
        });
        Ok(())
    }
}

impl Device {
    /// 増分更新対応の `BindlessTableId` を作成します。
    pub fn try_create_bindless_table(
        &self,
        desc: &BindlessTableDescriptor,
    ) -> GpuResult<BindlessTableId> {
        let total = desc
            .max_sampled_textures
            .saturating_add(desc.max_samplers)
            .saturating_add(desc.max_storage_textures)
            .saturating_add(desc.max_storage_buffers);
        if total == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidDescriptor,
                "BindlessTable の全容量が 0 です",
            ));
        }
        let bc = self.capabilities.bindless;
        let mut pal_bindings = Vec::new();
        let mut pool_sizes = Vec::new();
        let mut need_uab = false;

        let make_flags = |uab_ok: bool| -> u32 {
            let mut f = PalBindingFlags::NONE;
            if bc.partially_bound {
                f |= PalBindingFlags::PARTIALLY_BOUND;
            }
            if bc.update_unused_while_pending {
                f |= PalBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
            }
            if uab_ok {
                f |= PalBindingFlags::UPDATE_AFTER_BIND;
            }
            f
        };

        if desc.max_sampled_textures > 0 {
            let f = make_flags(bc.sampled_image_update_after_bind);
            if (f & PalBindingFlags::UPDATE_AFTER_BIND) != 0 {
                need_uab = true;
            }
            pal_bindings.push(PalBindingDesc {
                binding: 0,
                descriptor_type: PalDescriptorType::SampledImage,
                count: desc.max_sampled_textures,
                stage_flags: desc.stages.to_pal(),
                binding_flags: f,
            });
            pool_sizes.push((PalDescriptorType::SampledImage, desc.max_sampled_textures));
        }
        if desc.max_samplers > 0 {
            let f = make_flags(bc.sampled_image_update_after_bind);
            if (f & PalBindingFlags::UPDATE_AFTER_BIND) != 0 {
                need_uab = true;
            }
            pal_bindings.push(PalBindingDesc {
                binding: 1,
                descriptor_type: PalDescriptorType::Sampler,
                count: desc.max_samplers,
                stage_flags: desc.stages.to_pal(),
                binding_flags: f,
            });
            pool_sizes.push((PalDescriptorType::Sampler, desc.max_samplers));
        }
        if desc.max_storage_textures > 0 {
            let f = make_flags(bc.storage_image_update_after_bind);
            if (f & PalBindingFlags::UPDATE_AFTER_BIND) != 0 {
                need_uab = true;
            }
            pal_bindings.push(PalBindingDesc {
                binding: 2,
                descriptor_type: PalDescriptorType::StorageImage,
                count: desc.max_storage_textures,
                stage_flags: desc.stages.to_pal(),
                binding_flags: f,
            });
            pool_sizes.push((PalDescriptorType::StorageImage, desc.max_storage_textures));
        }
        if desc.max_storage_buffers > 0 {
            let f = make_flags(bc.storage_buffer_update_after_bind);
            if (f & PalBindingFlags::UPDATE_AFTER_BIND) != 0 {
                need_uab = true;
            }
            pal_bindings.push(PalBindingDesc {
                binding: 3,
                descriptor_type: PalDescriptorType::StorageBuffer,
                count: desc.max_storage_buffers,
                stage_flags: desc.stages.to_pal(),
                binding_flags: f,
            });
            pool_sizes.push((PalDescriptorType::StorageBuffer, desc.max_storage_buffers));
        }

        let mut state = self.state.lock();
        let (layout_raw, pool_raw, set_raw) = match &state.backend {
            DeviceBackend::Vulkan(pal) => {
                let lraw = pal.create_descriptor_set_layout(&pal_bindings)?;
                let (praw, sraw) =
                    match pal.create_bindless_pool_and_set(lraw, &pool_sizes, need_uab, None) {
                        Ok(pair) => pair,
                        Err(e) => {
                            pal.destroy_descriptor_set_layout(lraw);
                            return Err(GpuError::from(e));
                        }
                    };
                (lraw, praw, sraw)
            }
            _ => (1, 1, 1),
        };
        let (l_idx, l_gen) = state
            .layouts
            .insert(crate::device::LayoutRes { raw: layout_raw })?;
        let layout_id = BindGroupLayoutId::from_parts(l_idx, l_gen, self.device_id);
        let (idx, generation) = state.bindless_tables.insert(BindlessTableRes {
            layout_id,
            pool_raw,
            set_raw,
            sampled_textures: SlotTracker::new(desc.max_sampled_textures),
            samplers: SlotTracker::new(desc.max_samplers),
            storage_textures: SlotTracker::new(desc.max_storage_textures),
            storage_buffers: SlotTracker::new(desc.max_storage_buffers),
            last_submitted_ticket: SubmissionTicket(0),
        })?;
        Ok(BindlessTableId::from_parts(idx, generation, self.device_id))
    }

    /// Bindless テーブルの内部 `BindGroupLayoutId`（PSO 構築用）を返します。
    pub fn try_bindless_table_layout(
        &self,
        table_id: BindlessTableId,
    ) -> GpuResult<BindGroupLayoutId> {
        let state = self.state.lock();
        Ok(state
            .bindless_tables
            .get(table_id.index, table_id.generation, table_id.device_id)?
            .layout_id)
    }

    /// Bindless テーブルを破棄要求します（旧参照リソースへチケットを伝播保護）。
    pub fn try_destroy_bindless_table(&self, table_id: BindlessTableId) -> GpuResult<()> {
        let mut state = self.state.lock();
        let (layout_id, ticket, refs) = {
            let t = state.bindless_tables.get(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            (t.layout_id, t.last_submitted_ticket, t.all_live_refs())
        };
        for r in refs {
            propagate_slot_ref_ticket(&mut state, r, ticket);
        }
        let _ = state.layouts.mark_used(
            layout_id.index,
            layout_id.generation,
            layout_id.device_id,
            ticket,
        );
        let _ = state
            .layouts
            .retire(layout_id.index, layout_id.generation, layout_id.device_id);
        state
            .bindless_tables
            .retire(table_id.index, table_id.generation, table_id.device_id)
    }

    /// Sampled Texture 用空きスロットを自動採番し登録します。
    pub fn try_allocate_bindless_sampled_texture(
        &self,
        table_id: BindlessTableId,
        view_id: TextureViewId,
        layout: TextureLayout,
    ) -> GpuResult<u32> {
        let slot = {
            let mut state = self.state.lock();
            state
                .bindless_tables
                .get_mut(table_id.index, table_id.generation, table_id.device_id)?
                .sampled_textures
                .alloc_slot()?
        };
        self.try_update_bindless_sampled_texture(table_id, slot, view_id, layout)?;
        Ok(slot)
    }

    /// Sampled Texture の指定スロットを上書き更新します（旧参照の遅延 GC 保護付き）。
    pub fn try_update_bindless_sampled_texture(
        &self,
        table_id: BindlessTableId,
        slot: u32,
        view_id: TextureViewId,
        layout: TextureLayout,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let raw_view = {
            let v =
                state
                    .texture_views
                    .get(view_id.index, view_id.generation, view_id.device_id)?;
            let tex = state.textures.get(
                v.parent_tex.index,
                v.parent_tex.generation,
                v.parent_tex.device_id,
            )?;
            if !tex.desc.usage.contains(TextureUsage::TEXTURE_BINDING) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "Bindless SampledTexture には TEXTURE_BINDING 用途が必要です",
                ));
            }
            v.raw_view
        };
        let (set_raw, ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t
                .sampled_textures
                .set_slot(slot, BindlessSlotRef::SampledTexture(view_id))?;
            (t.set_raw, t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            pal.update_descriptor_set_entries(
                set_raw,
                &[PalDescriptorBindEntry::Image {
                    binding: 0,
                    array_element: slot,
                    descriptor_type: PalDescriptorType::SampledImage,
                    image_view: raw_view,
                    layout: layout.to_pal(),
                    sampler: 0,
                }],
            );
        }
        Ok(())
    }

    /// Sampled Texture スロットをクリアしフリーリストへ返却します。
    pub fn try_clear_bindless_sampled_texture_slot(
        &self,
        table_id: BindlessTableId,
        slot: u32,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let (ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t.sampled_textures.clear_slot(slot)?;
            (t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        Ok(())
    }

    /// Sampler 用空きスロットを自動採番し登録します。
    pub fn try_allocate_bindless_sampler(
        &self,
        table_id: BindlessTableId,
        sampler_id: SamplerId,
    ) -> GpuResult<u32> {
        let slot = {
            let mut state = self.state.lock();
            state
                .bindless_tables
                .get_mut(table_id.index, table_id.generation, table_id.device_id)?
                .samplers
                .alloc_slot()?
        };
        self.try_update_bindless_sampler(table_id, slot, sampler_id)?;
        Ok(slot)
    }

    /// Sampler の指定スロットを上書き更新します。
    pub fn try_update_bindless_sampler(
        &self,
        table_id: BindlessTableId,
        slot: u32,
        sampler_id: SamplerId,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let raw_samp = state
            .samplers
            .get(
                sampler_id.index,
                sampler_id.generation,
                sampler_id.device_id,
            )?
            .raw;
        let (set_raw, ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t
                .samplers
                .set_slot(slot, BindlessSlotRef::Sampler(sampler_id))?;
            (t.set_raw, t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            pal.update_descriptor_set_entries(
                set_raw,
                &[PalDescriptorBindEntry::Sampler {
                    binding: 1,
                    array_element: slot,
                    sampler: raw_samp,
                }],
            );
        }
        Ok(())
    }

    /// Sampler スロットをクリアしフリーリストへ返却します。
    pub fn try_clear_bindless_sampler_slot(
        &self,
        table_id: BindlessTableId,
        slot: u32,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let (ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t.samplers.clear_slot(slot)?;
            (t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        Ok(())
    }

    /// Storage Texture 用空きスロットを自動採番し登録します。
    pub fn try_allocate_bindless_storage_texture(
        &self,
        table_id: BindlessTableId,
        view_id: TextureViewId,
        layout: TextureLayout,
    ) -> GpuResult<u32> {
        let slot = {
            let mut state = self.state.lock();
            state
                .bindless_tables
                .get_mut(table_id.index, table_id.generation, table_id.device_id)?
                .storage_textures
                .alloc_slot()?
        };
        self.try_update_bindless_storage_texture(table_id, slot, view_id, layout)?;
        Ok(slot)
    }

    /// Storage Texture の指定スロットを上書き更新します。
    pub fn try_update_bindless_storage_texture(
        &self,
        table_id: BindlessTableId,
        slot: u32,
        view_id: TextureViewId,
        layout: TextureLayout,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let raw_view = {
            let v =
                state
                    .texture_views
                    .get(view_id.index, view_id.generation, view_id.device_id)?;
            let tex = state.textures.get(
                v.parent_tex.index,
                v.parent_tex.generation,
                v.parent_tex.device_id,
            )?;
            if !tex.desc.usage.contains(TextureUsage::STORAGE_BINDING) {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidDescriptor,
                    "Bindless StorageTexture には STORAGE_BINDING 用途が必要です",
                ));
            }
            v.raw_view
        };
        let eff_layout = if matches!(layout, TextureLayout::General) {
            PalImageLayout::General
        } else {
            layout.to_pal()
        };
        let (set_raw, ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t
                .storage_textures
                .set_slot(slot, BindlessSlotRef::StorageTexture(view_id))?;
            (t.set_raw, t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            pal.update_descriptor_set_entries(
                set_raw,
                &[PalDescriptorBindEntry::Image {
                    binding: 2,
                    array_element: slot,
                    descriptor_type: PalDescriptorType::StorageImage,
                    image_view: raw_view,
                    layout: eff_layout,
                    sampler: 0,
                }],
            );
        }
        Ok(())
    }

    /// Storage Texture スロットをクリアしフリーリストへ返却します。
    pub fn try_clear_bindless_storage_texture_slot(
        &self,
        table_id: BindlessTableId,
        slot: u32,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let (ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t.storage_textures.clear_slot(slot)?;
            (t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        Ok(())
    }

    /// Storage Buffer 用空きスロットを自動採番し登録します。
    pub fn try_allocate_bindless_storage_buffer(
        &self,
        table_id: BindlessTableId,
        buffer_id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<u32> {
        let slot = {
            let mut state = self.state.lock();
            state
                .bindless_tables
                .get_mut(table_id.index, table_id.generation, table_id.device_id)?
                .storage_buffers
                .alloc_slot()?
        };
        self.try_update_bindless_storage_buffer(table_id, slot, buffer_id, offset, size)?;
        Ok(slot)
    }

    /// Storage Buffer の指定スロットを上書き更新します。
    pub fn try_update_bindless_storage_buffer(
        &self,
        table_id: BindlessTableId,
        slot: u32,
        buffer_id: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let raw_buf = {
            let b =
                state
                    .buffers
                    .get(buffer_id.index, buffer_id.generation, buffer_id.device_id)?;
            let end = offset.checked_add(size).ok_or_else(|| {
                GpuError::new(GpuErrorKind::OutOfBounds, "バインド範囲が溢れました")
            })?;
            if size == 0 || end > b.size {
                return Err(GpuError::new(
                    GpuErrorKind::OutOfBounds,
                    "Bindless StorageBuffer 範囲が境界外です",
                ));
            }
            b.raw
        };
        let (set_raw, ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t
                .storage_buffers
                .set_slot(slot, BindlessSlotRef::StorageBuffer(buffer_id))?;
            (t.set_raw, t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        if let DeviceBackend::Vulkan(pal) = &state.backend {
            pal.update_descriptor_set_entries(
                set_raw,
                &[PalDescriptorBindEntry::Buffer {
                    binding: 3,
                    array_element: slot,
                    descriptor_type: PalDescriptorType::StorageBuffer,
                    buffer: raw_buf,
                    offset,
                    range: size,
                }],
            );
        }
        Ok(())
    }

    /// Storage Buffer スロットをクリアしフリーリストへ返却します。
    pub fn try_clear_bindless_storage_buffer_slot(
        &self,
        table_id: BindlessTableId,
        slot: u32,
    ) -> GpuResult<()> {
        let mut state = self.state.lock();
        let (ticket, old) = {
            let t = state.bindless_tables.get_mut(
                table_id.index,
                table_id.generation,
                table_id.device_id,
            )?;
            let old = t.storage_buffers.clear_slot(slot)?;
            (t.last_submitted_ticket, old)
        };
        if let Some(prev) = old {
            propagate_slot_ref_ticket(&mut state, prev, ticket);
        }
        Ok(())
    }
}
