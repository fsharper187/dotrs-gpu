use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{
    BuiltIn, Decoration, Dim, ExecutionModel, ImageFormat, SpirvBuilder, StorageClass,
};
use dotrs_gpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingFlags, BufferDescriptor, BufferTextureCopyRegion, BufferUsage, ColorAttachment,
    ColorTargetState, CommandEncoder, ComputePipelineDescriptor, DescriptorType, Device,
    FragmentState, MemoryLocation, PrimitiveState, QueueRole, RenderArea, RenderPassDescriptor,
    RenderPipelineDescriptor, SamplerDescriptor, ShaderStage, TextureBarrier, TextureDescriptor,
    TextureFormat, TextureLayout, TextureUsage, TransferBatch, VertexState,
};

fn build_mul2_cs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let uv3 = b.type_uvec3();
    let rt = b.type_runtime_array(u32_ty);
    b.decorate(rt, Decoration::ArrayStride, &[4]);
    let st = b.type_struct(&[rt]);
    b.decorate(st, Decoration::Block, &[]);
    b.member_decorate(st, 0, Decoration::Offset, &[0]);
    let p_sb = b.type_pointer(StorageClass::StorageBuffer, st);
    let p_sb_u = b.type_pointer(StorageClass::StorageBuffer, u32_ty);
    let p_in_uv3 = b.type_pointer(StorageClass::Input, uv3);
    let p_in_u = b.type_pointer(StorageClass::Input, u32_ty);

    let in_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(in_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(in_buf, Decoration::Binding, &[0]);
    let out_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[1]);
    let gid = b.global_var(p_in_uv3, StorageClass::Input);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let px = b.access_chain(p_in_u, gid, &[c0]);
    let idx = b.load(u32_ty, px);
    let pi = b.access_chain(p_sb_u, in_buf, &[c0, idx]);
    let v = b.load(u32_ty, pi);
    let doubled = b.imul(u32_ty, v, c2);
    let res = b.iadd(u32_ty, doubled, c1);
    let po = b.access_chain(p_sb_u, out_buf, &[c0, idx]);
    b.store(po, res);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [32, 1, 1]);
    b.finish_compute()
}

fn build_fs_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let i32_ty = b.type_i32();
    let v4 = b.type_vec4();
    let p_in_i = b.type_pointer(StorageClass::Input, i32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let vi_var = b.global_var(p_in_i, StorageClass::Input);
    b.decorate(vi_var, Decoration::BuiltIn, &[BuiltIn::VertexIndex as u32]);
    let out_pos = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let vi = b.load(i32_ty, vi_var);
    let cm1 = b.const_f32(-1.0);
    let c0 = b.const_f32(0.0);
    let c1 = b.const_f32(1.0);
    let c3 = b.const_f32(3.0);
    let p0 = b.const_composite(v4, &[cm1, cm1, c0, c1]);
    let p1 = b.const_composite(v4, &[c3, cm1, c0, c1]);
    let p2 = b.const_composite(v4, &[cm1, c3, c0, c1]);
    let ci0 = b.const_i32(0);
    let ci1 = b.const_i32(1);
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

fn build_sample_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let f32_ty = b.type_f32();
    let v2 = b.type_vec2();
    let v4 = b.type_vec4();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 1, ImageFormat::Unknown);
    let samp_ty = b.type_sampler();
    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_samp = b.type_pointer(StorageClass::UniformConstant, samp_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);

    let tv = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(tv, Decoration::DescriptorSet, &[0]);
    b.decorate(tv, Decoration::Binding, &[0]);
    let sv = b.global_var(p_samp, StorageClass::UniformConstant);
    b.decorate(sv, Decoration::DescriptorSet, &[0]);
    b.decorate(sv, Decoration::Binding, &[1]);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_f32(0.0);
    let c075 = b.const_f32(0.75);
    let uv = b.const_composite(v2, &[c075, c075]);
    let texel = b.sample_texture_lod(v4, img_ty, tv, sv, uv, c0);
    b.store(out_col, texel);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

/// v1.0 実証 ③: `TransferBatch` 一括アップロード ＆ マルチキュー Timeline チケット連鎖検証
pub fn run_transfer_batch_and_multiqueue(dev: &Device) -> Result<String, String> {
    const COUNT: usize = 32;
    let in_bytes_len = (COUNT * 4) as u64;
    let src_a = dev
        .try_create_buffer(
            &BufferDescriptor::new(
                in_bytes_len,
                BufferUsage::STORAGE.union(BufferUsage::COPY_DST),
                MemoryLocation::GpuOnly,
            )
            .with_concurrent_queue_sharing(true),
        )
        .map_err(|e| format!("src_a: {e}"))?;
    let dst_b = dev
        .try_create_buffer(
            &BufferDescriptor::new(
                in_bytes_len,
                BufferUsage::STORAGE.union(BufferUsage::COPY_SRC),
                MemoryLocation::GpuToCpu,
            )
            .with_concurrent_queue_sharing(true),
        )
        .map_err(|e| format!("dst_b: {e}"))?;

    let (tex, tview) = dev
        .try_create_texture_with_view(
            &TextureDescriptor::new_2d(
                8,
                8,
                TextureFormat::Rgba8Unorm,
                TextureUsage::COPY_DST.union(TextureUsage::TEXTURE_BINDING),
            )
            .with_concurrent_queue_sharing(true),
        )
        .map_err(|e| format!("tex: {e}"))?;
    let (rt, rv) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            8,
            8,
            TextureFormat::Rgba8Unorm,
            TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("rt: {e}"))?;
    let rb = dev
        .try_create_buffer(&BufferDescriptor::new(
            256,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("rb: {e}"))?;

    let mut payload_a = Vec::with_capacity(COUNT * 4);
    for i in 0..COUNT as u32 {
        payload_a.extend_from_slice(&i.saturating_add(10).to_le_bytes());
    }
    let tex_full = vec![0x22u8; 8 * 8 * 4];
    let mut patch_4x4 = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        patch_4x4.extend_from_slice(&[12, 200, 99, 255]);
    }

    // 1. 単一 TransferBatch に Buffer + Texture 全体 + 部分矩形パッチを一括登録
    let mut batch = TransferBatch::new();
    batch
        .try_write_buffer(src_a, 0, &payload_a)
        .map_err(|e| format!("batch buf: {e}"))?;
    batch
        .try_write_texture(
            tex,
            BufferTextureCopyRegion::new_2d(8, 8),
            TextureLayout::Undefined,
            TextureLayout::ShaderReadOnly,
            &tex_full,
        )
        .map_err(|e| format!("batch tex full: {e}"))?;
    let tk_tr1 = dev
        .try_submit_transfer_batch(&batch, QueueRole::DedicatedTransfer, &[])
        .map_err(|e| format!("submit batch1: {e}"))?;

    let staging_after_first = dev
        .try_resource_stats()
        .map_err(|e| format!("stats1: {e}"))?
        .staging_pool_bytes;
    if staging_after_first == 0 {
        return Err(String::from("内部 Staging プールバイト数が 0 です"));
    }

    // 2. 2 回目 TransferBatch で部分矩形 (4,4)-(8,8) 上書き（プールリサイクル確認）
    let mut batch2 = TransferBatch::new();
    batch2
        .try_write_texture(
            tex,
            BufferTextureCopyRegion::new_2d(4, 4).with_texture_offset(4, 4, 0),
            TextureLayout::ShaderReadOnly,
            TextureLayout::ShaderReadOnly,
            &patch_4x4,
        )
        .map_err(|e| format!("batch2 tex patch: {e}"))?;
    let tk_tr2 = dev
        .try_submit_transfer_batch(&batch2, QueueRole::DedicatedTransfer, &[tk_tr1])
        .map_err(|e| format!("submit batch2: {e}"))?;
    let staging_after_second = dev
        .try_resource_stats()
        .map_err(|e| format!("stats2: {e}"))?
        .staging_pool_bytes;
    if staging_after_second > staging_after_first {
        return Err(format!(
            "内部 Staging プールがリサイクルされていません: first={staging_after_first} second={staging_after_second}"
        ));
    }

    // 3. AsyncCompute キューで wait_tickets = [tk_tr1] 待機して並列変換 (x * 2 + 1)
    let cs = dev
        .try_create_shader_module(&build_mul2_cs().map_err(|e| format!("CS: {e}"))?)
        .map_err(|e| format!("CS mod: {e}"))?;
    let bgl_c = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    count: 1,
                    visibility: ShaderStage::COMPUTE,
                    flags: BindingFlags::NONE,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    count: 1,
                    visibility: ShaderStage::COMPUTE,
                    flags: BindingFlags::NONE,
                },
            ],
        })
        .map_err(|e| format!("bgl_c: {e}"))?;
    let bg_c = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl_c,
            entries: &[
                BindGroupEntry::Buffer {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: src_a,
                    offset: 0,
                    range: in_bytes_len,
                },
                BindGroupEntry::Buffer {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: dst_b,
                    offset: 0,
                    range: in_bytes_len,
                },
            ],
        })
        .map_err(|e| format!("bg_c: {e}"))?;
    let cpipe = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor::new(&[bgl_c], 0, cs, "main"))
        .map_err(|e| format!("cpipe: {e}"))?;

    let mut cenc = CommandEncoder::new();
    cenc.try_bind_compute_pipeline(cpipe)
        .map_err(|e| format!("bind cp: {e}"))?;
    cenc.try_bind_group(0, bg_c)
        .map_err(|e| format!("bind bg_c: {e}"))?;
    cenc.try_dispatch(1, 1, 1)
        .map_err(|e| format!("dispatch: {e}"))?;
    let tk_comp = dev
        .try_submit_on_queue(QueueRole::AsyncCompute, cenc, &[tk_tr1])
        .map_err(|e| format!("submit async compute: {e}"))?;

    // 4. Unified キューで [tk_tr2, tk_comp] を同時待機してテクスチャサンプル描画 & Readback
    let sampler = dev
        .try_create_sampler(&SamplerDescriptor::new_nearest())
        .map_err(|e| format!("sampler: {e}"))?;
    let vs = dev
        .try_create_shader_module(&build_fs_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS mod: {e}"))?;
    let fs = dev
        .try_create_shader_module(&build_sample_fs().map_err(|e| format!("FS: {e}"))?)
        .map_err(|e| format!("FS mod: {e}"))?;
    let bgl_r = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    descriptor_type: DescriptorType::SampledImage,
                    count: 1,
                    visibility: ShaderStage::FRAGMENT,
                    flags: BindingFlags::NONE,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    descriptor_type: DescriptorType::Sampler,
                    count: 1,
                    visibility: ShaderStage::FRAGMENT,
                    flags: BindingFlags::NONE,
                },
            ],
        })
        .map_err(|e| format!("bgl_r: {e}"))?;
    let bg_r = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl_r,
            entries: &[
                BindGroupEntry::SampledTexture {
                    binding: 0,
                    view: tview,
                    layout: TextureLayout::ShaderReadOnly,
                },
                BindGroupEntry::Sampler {
                    binding: 1,
                    sampler,
                },
            ],
        })
        .map_err(|e| format!("bg_r: {e}"))?;
    let rpipe = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[bgl_r],
            push_constant_size: 0,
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
        .map_err(|e| format!("rpipe: {e}"))?;

    let mut renc = CommandEncoder::new();
    renc.try_texture_barrier(&[TextureBarrier::new(
        rt,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("rbar1: {e}"))?;
    renc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(rv, [0.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(8, 8),
    })
    .map_err(|e| format!("rpass: {e}"))?;
    renc.try_set_render_pipeline(rpipe)
        .map_err(|e| format!("bind rp: {e}"))?;
    renc.try_set_bind_group(0, bg_r)
        .map_err(|e| format!("bind bg_r: {e}"))?;
    renc.try_draw(3, 1, 0, 0)
        .map_err(|e| format!("draw: {e}"))?;
    renc.try_end_render_pass()
        .map_err(|e| format!("rend: {e}"))?;
    renc.try_texture_barrier(&[TextureBarrier::new(
        rt,
        TextureLayout::ColorAttachment,
        TextureLayout::TransferSrc,
    )])
    .map_err(|e| format!("rbar2: {e}"))?;
    renc.try_copy_texture_to_buffer(rt, rb, &[BufferTextureCopyRegion::new_2d(8, 8)])
        .map_err(|e| format!("rcopy: {e}"))?;
    let tk_final = dev
        .try_submit_on_queue(QueueRole::Unified, renc, &[tk_tr2, tk_comp])
        .map_err(|e| format!("submit unified: {e}"))?;
    let _ = dev.try_wait(tk_final, 5_000_000_000);

    let mut out_b = vec![0u8; COUNT * 4];
    dev.try_read_buffer(dst_b, 0, &mut out_b)
        .map_err(|e| format!("read dst_b: {e}"))?;
    for i in 0..COUNT as u32 {
        let off = (i as usize).saturating_mul(4);
        let s = out_b
            .get(off..off.saturating_add(4))
            .ok_or_else(|| String::from("oob"))?;
        let got = u32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| String::from("conv"))?);
        let exp = (i.saturating_add(10)).saturating_mul(2).saturating_add(1);
        if got != exp {
            return Err(format!(
                "マルチキュー Compute 結果不一致 (i={i}): got={got} exp={exp}"
            ));
        }
    }

    let mut out_px = [0u8; 4];
    dev.try_read_buffer(rb, 0, &mut out_px)
        .map_err(|e| format!("read px: {e}"))?;
    if out_px != [12, 200, 99, 255] {
        return Err(format!("部分矩形パッチ描画不一致: got={out_px:?}"));
    }

    let _ = dev.try_destroy_render_pipeline(rpipe);
    let _ = dev.try_destroy_compute_pipeline(cpipe);
    let _ = dev.try_destroy_bind_group(bg_r);
    let _ = dev.try_destroy_bind_group(bg_c);
    let _ = dev.try_destroy_bind_group_layout(bgl_r);
    let _ = dev.try_destroy_bind_group_layout(bgl_c);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_shader_module(cs);
    let _ = dev.try_destroy_sampler(sampler);
    let _ = dev.try_destroy_texture_view(rv);
    let _ = dev.try_destroy_texture_view(tview);
    let _ = dev.try_destroy_texture(rt);
    let _ = dev.try_destroy_texture(tex);
    let _ = dev.try_destroy_buffer(rb);
    let _ = dev.try_destroy_buffer(dst_b);
    let _ = dev.try_destroy_buffer(src_a);
    let _ = dev.try_collect_garbage();

    Ok(format!(
        "Staging={}B(再利用OK), Transfer->AsyncCompute->Unified 3段連鎖完全一致",
        staging_after_second
    ))
}
