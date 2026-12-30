use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{
    BuiltIn, Decoration, Dim, ExecutionModel, ImageFormat, SpirvBuilder, StorageClass,
};
use dotrs_gpu::{
    BackendPreference, BindlessTableDescriptor, BufferDescriptor, BufferTextureCopyRegion,
    BufferUsage, ColorAttachment, ColorTargetState, CommandEncoder, Device, DeviceDescriptor,
    FragmentState, GpuErrorKind, Instance, InstanceDescriptor, MemoryLocation, PrimitiveState,
    QueueRole, RenderArea, RenderPassDescriptor, RenderPipelineDescriptor, SamplerDescriptor,
    ShaderStage, TextureBarrier, TextureDescriptor, TextureFormat, TextureLayout, TextureUsage,
    TextureViewDescriptor, VertexState,
};

fn build_fullscreen_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let i32_ty = b.type_i32();
    let v4 = b.type_vec4();
    let p_in_i = b.type_pointer(StorageClass::Input, i32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let v_idx = b.global_var(p_in_i, StorageClass::Input);
    b.decorate(v_idx, Decoration::BuiltIn, &[BuiltIn::VertexIndex as u32]);
    let out_pos = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let vi = b.load(i32_ty, v_idx);
    let ci0 = b.const_i32(0);
    let ci1 = b.const_i32(1);
    let cm1 = b.const_f32(-1.0);
    let c0 = b.const_f32(0.0);
    let c1 = b.const_f32(1.0);
    let c3 = b.const_f32(3.0);
    let p0 = b.const_composite(v4, &[cm1, cm1, c0, c1]);
    let p1 = b.const_composite(v4, &[c3, cm1, c0, c1]);
    let p2 = b.const_composite(v4, &[cm1, c3, c0, c1]);
    let eq0 = b.iequal(vi, ci0);
    let eq1 = b.iequal(vi, ci1);
    let t = b.select(v4, eq1, p1, p2);
    let pos = b.select(v4, eq0, p0, t);
    b.store(out_pos, pos);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex()
}

fn build_bindless_quadrant_fs(non_uniform: bool) -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let f32_ty = b.type_f32();
    let u32_ty = b.type_u32();
    let v2 = b.type_vec2();
    let v4 = b.type_vec4();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 1, ImageFormat::Unknown);

    // PushConstant: [slot0, slot1, slot2, slot3] (16 bytes)
    let pc_struct = b.type_struct(&[u32_ty, u32_ty, u32_ty, u32_ty]);
    b.decorate(pc_struct, Decoration::Block, &[]);
    b.member_decorate(pc_struct, 0, Decoration::Offset, &[0]);
    b.member_decorate(pc_struct, 1, Decoration::Offset, &[4]);
    b.member_decorate(pc_struct, 2, Decoration::Offset, &[8]);
    b.member_decorate(pc_struct, 3, Decoration::Offset, &[12]);

    let p_pc = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let p_pc_u = b.type_pointer(StorageClass::PushConstant, u32_ty);
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);

    let pc_var = b.global_var(p_pc, StorageClass::PushConstant);
    let frag_coord = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(
        frag_coord,
        Decoration::BuiltIn,
        &[BuiltIn::FragCoord as u32],
    );
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);

    let tex_arr = b.bindless_texture_array(img_ty, 8, false, 0, 0);
    let samp_arr = b.bindless_sampler_array(4, false, 0, 1);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let fc = b.load(v4, frag_coord);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);
    let c32 = b.const_f32(32.0);
    let right = b.ford_greater_than_equal(fx, c32);
    let bottom = b.ford_greater_than_equal(fy, c32);

    let i0 = b.const_i32(0);
    let i1 = b.const_i32(1);
    let i2 = b.const_i32(2);
    let i3 = b.const_i32(3);
    let p0 = b.access_chain(p_pc_u, pc_var, &[i0]);
    let p1 = b.access_chain(p_pc_u, pc_var, &[i1]);
    let p2 = b.access_chain(p_pc_u, pc_var, &[i2]);
    let p3 = b.access_chain(p_pc_u, pc_var, &[i3]);
    let s0 = b.load(u32_ty, p0);
    let s1 = b.load(u32_ty, p1);
    let s2 = b.load(u32_ty, p2);
    let s3 = b.load(u32_ty, p3);

    let top_slot = b.select(u32_ty, right, s1, s0);
    let bot_slot = b.select(u32_ty, right, s3, s2);
    let dyn_slot = b.select(u32_ty, bottom, bot_slot, top_slot);

    let c05 = b.const_f32(0.5);
    let c0 = b.const_f32(0.0);
    let uv = b.const_composite(v2, &[c05, c05]);
    let samp_idx = b.const_u32(0);
    let color = b.sample_bindless_texture_lod(
        v4,
        img_ty,
        tex_arr,
        dyn_slot,
        samp_arr,
        samp_idx,
        uv,
        c0,
        non_uniform,
    );
    b.store(out_col, color);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn create_solid_texture(
    dev: &Device,
    rgba: [u8; 4],
) -> Result<(dotrs_gpu::TextureId, dotrs_gpu::TextureViewId), String> {
    let (tex, view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            4,
            4,
            TextureFormat::Rgba8Unorm,
            TextureUsage::COPY_DST.union(TextureUsage::TEXTURE_BINDING),
        ))
        .map_err(|e| format!("単色テクスチャ作成失敗: {e}"))?;
    let mut bytes = Vec::with_capacity(64);
    for _ in 0..16 {
        bytes.extend_from_slice(&rgba);
    }
    let st = dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::COPY_SRC,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("upload buf 失敗: {e}"))?;
    dev.try_write_buffer(st, 0, &bytes)
        .map_err(|e| format!("upload write 失敗: {e}"))?;
    let mut enc = CommandEncoder::new();
    enc.try_texture_barrier(&[TextureBarrier::new(
        tex,
        TextureLayout::Undefined,
        TextureLayout::TransferDst,
    )])
    .map_err(|e| format!("bar1: {e}"))?;
    enc.try_copy_buffer_to_texture(st, tex, &[BufferTextureCopyRegion::new_2d(4, 4)])
        .map_err(|e| format!("copy: {e}"))?;
    enc.try_texture_barrier(&[TextureBarrier::new(
        tex,
        TextureLayout::TransferDst,
        TextureLayout::ShaderReadOnly,
    )])
    .map_err(|e| format!("bar2: {e}"))?;
    let cb = enc.try_finish().map_err(|e| format!("finish: {e}"))?;
    let tk = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("submit: {e}"))?;
    let _ = dev.try_wait(tk, 5_000_000_000);
    let _ = dev.try_destroy_buffer(st);
    Ok((tex, view))
}

fn read_px(buf: &[u8], w: usize, x: usize, y: usize) -> Result<[u8; 4], String> {
    let off = y.saturating_mul(w).saturating_add(x).saturating_mul(4);
    let s = buf
        .get(off..off.saturating_add(4))
        .ok_or_else(|| String::from("Readback 範囲外"))?;
    <[u8; 4]>::try_from(s).map_err(|_| String::from("RGBA 変換失敗"))
}

/// v1.0 実証 ①: Bindless 4 象限動的インデックス描画 ＆ UPDATE_AFTER_BIND 上書き遅延 GC 検証
pub fn run_bindless_dynamic_indexing_and_update(dev: &Device) -> Result<String, String> {
    const RES: u32 = 64;
    let non_uniform = dev
        .capabilities()
        .bindless
        .sampled_image_non_uniform_indexing;

    let (rt_tex, rt_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            RES,
            RES,
            TextureFormat::Rgba8Unorm,
            TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("RT 作成失敗: {e}"))?;
    let rb = dev
        .try_create_buffer(&BufferDescriptor::new(
            (RES * RES * 4) as u64,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("RB 作成失敗: {e}"))?;
    let sampler = dev
        .try_create_sampler(&SamplerDescriptor::new_nearest())
        .map_err(|e| format!("Sampler 作成失敗: {e}"))?;

    let (t0, v0) = create_solid_texture(dev, [255, 0, 0, 255])?;
    let (t1, v1) = create_solid_texture(dev, [0, 255, 0, 255])?;
    let (t2, v2) = create_solid_texture(dev, [0, 0, 255, 255])?;
    let (t3, v3) = create_solid_texture(dev, [255, 255, 0, 255])?;

    let table = dev
        .try_create_bindless_table(&BindlessTableDescriptor::new(8, 4, 0, 0))
        .map_err(|e| format!("BindlessTable 作成失敗: {e}"))?;
    let bt_layout = dev
        .try_bindless_table_layout(table)
        .map_err(|e| format!("Bindless レイアウト取得失敗: {e}"))?;
    let s0 = dev
        .try_allocate_bindless_sampled_texture(table, v0, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("slot0: {e}"))?;
    let s1 = dev
        .try_allocate_bindless_sampled_texture(table, v1, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("slot1: {e}"))?;
    let s2 = dev
        .try_allocate_bindless_sampled_texture(table, v2, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("slot2: {e}"))?;
    let s3 = dev
        .try_allocate_bindless_sampled_texture(table, v3, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("slot3: {e}"))?;
    let _samp_slot = dev
        .try_allocate_bindless_sampler(table, sampler)
        .map_err(|e| format!("samp slot: {e}"))?;

    let vs = dev
        .try_create_shader_module(&build_fullscreen_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS mod: {e}"))?;
    let fs = dev
        .try_create_shader_module(
            &build_bindless_quadrant_fs(non_uniform).map_err(|e| format!("FS: {e}"))?,
        )
        .map_err(|e| format!("FS mod: {e}"))?;
    let pipe = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[bt_layout],
            push_constant_size: 16,
            vertex: VertexState {
                module: vs,
                entry_point: "main",
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: fs,
                entry_point: "main",
                targets: &[ColorTargetState::replace(TextureFormat::Rgba8Unorm)],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            cache: None,
        })
        .map_err(|e| format!("Bindless PSO 作成失敗: {e}"))?;

    let mut pc = [0u8; 16];
    for (i, val) in [s0, s1, s2, s3].iter().enumerate() {
        if let Some(dst) = pc.get_mut(i * 4..(i + 1) * 4) {
            dst.copy_from_slice(&val.to_le_bytes());
        }
    }

    let draw_once = |first: bool| -> Result<Vec<u8>, String> {
        let mut enc = CommandEncoder::new();
        enc.try_texture_barrier(&[TextureBarrier::new(
            rt_tex,
            if first {
                TextureLayout::Undefined
            } else {
                TextureLayout::TransferSrc
            },
            TextureLayout::ColorAttachment,
        )])
        .map_err(|e| format!("bar1: {e}"))?;
        enc.try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(rt_view, [0.0, 0.0, 0.0, 1.0])],
            depth_stencil_attachment: None,
            render_area: RenderArea::new(RES, RES),
        })
        .map_err(|e| format!("pass: {e}"))?;
        enc.try_set_render_pipeline(pipe)
            .map_err(|e| format!("set pipe: {e}"))?;
        enc.try_set_bindless_table(0, table)
            .map_err(|e| format!("set bindless: {e}"))?;
        enc.try_set_push_constants(ShaderStage::FRAGMENT, 0, &pc)
            .map_err(|e| format!("pc: {e}"))?;
        enc.try_draw(3, 1, 0, 0).map_err(|e| format!("draw: {e}"))?;
        enc.try_end_render_pass().map_err(|e| format!("end: {e}"))?;
        enc.try_texture_barrier(&[TextureBarrier::new(
            rt_tex,
            TextureLayout::ColorAttachment,
            TextureLayout::TransferSrc,
        )])
        .map_err(|e| format!("bar2: {e}"))?;
        enc.try_copy_texture_to_buffer(rt_tex, rb, &[BufferTextureCopyRegion::new_2d(RES, RES)])
            .map_err(|e| format!("rb copy: {e}"))?;
        let tk = dev
            .try_submit_on_queue(QueueRole::Unified, enc, &[])
            .map_err(|e| format!("submit: {e}"))?;
        let _ = dev.try_wait(tk, 5_000_000_000);
        let mut out = vec![0u8; (RES * RES * 4) as usize];
        dev.try_read_buffer(rb, 0, &mut out)
            .map_err(|e| format!("rb read: {e}"))?;
        Ok(out)
    };

    let px1 = draw_once(true)?;
    let checks1 = [
        (16, 16, [255, 0, 0, 255]),
        (48, 16, [0, 255, 0, 255]),
        (16, 48, [0, 0, 255, 255]),
        (48, 48, [255, 255, 0, 255]),
    ];
    for (x, y, exp) in checks1 {
        let got = read_px(&px1, RES as usize, x, y)?;
        if got != exp {
            return Err(format!(
                "初回 4 象限不一致 ({x},{y}): got={got:?} exp={exp:?}"
            ));
        }
    }

    // UPDATE_AFTER_BIND スロット 0 上書き更新 + 旧 View / Texture 即破棄（遅延 GC 保護）
    let (t_new, v_new) = create_solid_texture(dev, [255, 0, 255, 255])?;
    dev.try_update_bindless_sampled_texture(table, s0, v_new, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("slot0 update 失敗: {e}"))?;
    dev.try_destroy_texture_view(v0)
        .map_err(|e| format!("old v0 destroy 失敗: {e}"))?;
    dev.try_destroy_texture(t0)
        .map_err(|e| format!("old t0 destroy 失敗: {e}"))?;

    let px2 = draw_once(false)?;
    let checks2 = [
        (16, 16, [255, 0, 255, 255]),
        (48, 16, [0, 255, 0, 255]),
        (16, 48, [0, 0, 255, 255]),
        (48, 48, [255, 255, 0, 255]),
    ];
    for (x, y, exp) in checks2 {
        let got = read_px(&px2, RES as usize, x, y)?;
        if got != exp {
            return Err(format!(
                "更新後 4 象限不一致 ({x},{y}): got={got:?} exp={exp:?}"
            ));
        }
    }

    let _ = dev.try_destroy_render_pipeline(pipe);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_bindless_table(table);
    let _ = dev.try_destroy_sampler(sampler);
    let _ = dev.try_destroy_texture_view(v_new);
    let _ = dev.try_destroy_texture_view(v1);
    let _ = dev.try_destroy_texture_view(v2);
    let _ = dev.try_destroy_texture_view(v3);
    let _ = dev.try_destroy_texture_view(rt_view);
    let _ = dev.try_destroy_texture(t_new);
    let _ = dev.try_destroy_texture(t1);
    let _ = dev.try_destroy_texture(t2);
    let _ = dev.try_destroy_texture(t3);
    let _ = dev.try_destroy_texture(rt_tex);
    let _ = dev.try_destroy_buffer(rb);
    let _ = dev.try_collect_garbage();

    // Mock 境界異常系検証（範囲外・上限超過・StaleHandle）
    let m_inst = Instance::try_create(
        &InstanceDescriptor::new("mock-bindless").with_backend(BackendPreference::Mock),
    )
    .map_err(|e| format!("mock inst: {e}"))?;
    let m_dev = m_inst
        .try_create_device(&DeviceDescriptor::new())
        .map_err(|e| format!("mock dev: {e}"))?;
    let mt = m_dev
        .try_create_texture(&TextureDescriptor::new_2d(
            2,
            2,
            TextureFormat::Rgba8Unorm,
            TextureUsage::TEXTURE_BINDING,
        ))
        .map_err(|e| format!("mtex: {e}"))?;
    let mv = m_dev
        .try_create_texture_view(&TextureViewDescriptor::new(mt))
        .map_err(|e| format!("mview: {e}"))?;
    let mbt = m_dev
        .try_create_bindless_table(&BindlessTableDescriptor::new(2, 1, 0, 0))
        .map_err(|e| format!("mbt: {e}"))?;
    let _ = m_dev
        .try_allocate_bindless_sampled_texture(mbt, mv, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("alloc0: {e}"))?;
    let _ = m_dev
        .try_allocate_bindless_sampled_texture(mbt, mv, TextureLayout::ShaderReadOnly)
        .map_err(|e| format!("alloc1: {e}"))?;
    if !matches!(
        m_dev.try_allocate_bindless_sampled_texture(mbt, mv, TextureLayout::ShaderReadOnly),
        Err(e) if e.kind() == GpuErrorKind::BindlessCapacityExceeded
    ) {
        return Err(String::from(
            "Bindless 容量超過が BindlessCapacityExceeded になりませんでした",
        ));
    }
    if !matches!(
        m_dev.try_update_bindless_sampled_texture(mbt, 99, mv, TextureLayout::ShaderReadOnly),
        Err(e) if e.kind() == GpuErrorKind::BindlessSlotOutOfBounds
    ) {
        return Err(String::from(
            "Bindless 範囲外スロットが BindlessSlotOutOfBounds になりませんでした",
        ));
    }
    let _ = m_dev.try_destroy_bindless_table(mbt);
    if !matches!(
        m_dev.try_bindless_table_layout(mbt),
        Err(e) if e.kind() == GpuErrorKind::StaleHandle
    ) {
        return Err(String::from(
            "破棄済み BindlessTable が StaleHandle になりませんでした",
        ));
    }

    Ok(format!(
        "4象限完全一致(0LSB), NonUniform={non_uniform}, スロット0更新＆旧View即破棄保護OK"
    ))
}
