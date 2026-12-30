use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, ExecutionModel, SpirvBuilder, StorageClass};
use dotrs_gpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingFlags, BufferDescriptor, BufferTextureCopyRegion, BufferUsage, CacheFallbackReason,
    ColorAttachment, ColorTargetState, CommandEncoder, ComputePipelineDescriptor, DescriptorType,
    Device, FragmentState, GpuErrorKind, MemoryLocation, PIPELINE_CACHE_ENVELOPE_SIZE,
    PipelineCacheDescriptor, PipelineCacheLoadStatus, PrimitiveState, QueueRole, RenderArea,
    RenderPassDescriptor, RenderPipelineDescriptor, ShaderStage, TextureBarrier, TextureDescriptor,
    TextureFormat, TextureLayout, TextureUsage, VertexState,
};

fn build_add_const_cs() -> GpuResult<Vec<u32>> {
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

    let buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(buf, Decoration::DescriptorSet, &[0]);
    b.decorate(buf, Decoration::Binding, &[0]);
    let gid = b.global_var(p_in_uv3, StorageClass::Input);
    b.decorate(
        gid,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_u32(0);
    let c7 = b.const_u32(7);
    let px = b.access_chain(p_in_u, gid, &[c0]);
    let idx = b.load(u32_ty, px);
    let pval = b.access_chain(p_sb_u, buf, &[c0, idx]);
    let val = b.load(u32_ty, pval);
    let out = b.iadd(u32_ty, val, c7);
    b.store(pval, out);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [16, 1, 1]);
    b.finish_compute()
}

fn build_solid_vs() -> GpuResult<Vec<u32>> {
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

fn build_solid_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_f32(0.0);
    let c1 = b.const_f32(1.0);
    let col = b.const_composite(v4, &[c0, c1, c1, c1]);
    b.store(out_col, col);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

/// v1.0 実証 ②: 48B 自己検証封筒 `PipelineCache` 直列化・ウォーム再ロード・破損フォールバック検証
pub fn run_pipeline_cache_envelope_test(dev: &Device) -> Result<String, String> {
    let (cache1, st1) = dev
        .try_create_pipeline_cache(&PipelineCacheDescriptor::new())
        .map_err(|e| format!("cache1 作成失敗: {e}"))?;
    if st1 != PipelineCacheLoadStatus::ColdEmpty {
        return Err(format!("空キャッシュ初期状態不一致: {st1:?}"));
    }

    let cs = dev
        .try_create_shader_module(&build_add_const_cs().map_err(|e| format!("CS: {e}"))?)
        .map_err(|e| format!("CS mod: {e}"))?;
    let vs = dev
        .try_create_shader_module(&build_solid_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS mod: {e}"))?;
    let fs = dev
        .try_create_shader_module(&build_solid_fs().map_err(|e| format!("FS: {e}"))?)
        .map_err(|e| format!("FS mod: {e}"))?;
    let bgl = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                descriptor_type: DescriptorType::StorageBuffer,
                count: 1,
                visibility: ShaderStage::COMPUTE,
                flags: BindingFlags::NONE,
            }],
        })
        .map_err(|e| format!("bgl: {e}"))?;

    let cpipe1 = dev
        .try_create_compute_pipeline(
            &ComputePipelineDescriptor::new(&[bgl], 0, cs, "main").with_cache(cache1),
        )
        .map_err(|e| format!("cpipe1: {e}"))?;
    let rpipe1 = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[],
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
            cache: Some(cache1),
        })
        .map_err(|e| format!("rpipe1: {e}"))?;

    let blob = dev
        .try_serialize_pipeline_cache(cache1)
        .map_err(|e| format!("serialize 失敗: {e}"))?;
    if blob.len() < PIPELINE_CACHE_ENVELOPE_SIZE {
        return Err(format!("直列化サイズが 48B 未満です: {}", blob.len()));
    }

    // ウォーム再ロード
    let (cache2, st2) = dev
        .try_create_pipeline_cache(&PipelineCacheDescriptor::new().with_initial_data(&blob))
        .map_err(|e| format!("cache2 作成失敗: {e}"))?;
    let payload_len = match st2 {
        PipelineCacheLoadStatus::WarmLoaded { payload_bytes } => payload_bytes,
        other => return Err(format!("WarmLoaded 期待外: {other:?}")),
    };

    // cache2 で再構築して実演算・描画一致検証
    let cpipe2 = dev
        .try_create_compute_pipeline(
            &ComputePipelineDescriptor::new(&[bgl], 0, cs, "main").with_cache(cache2),
        )
        .map_err(|e| format!("cpipe2: {e}"))?;
    let rpipe2 = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[],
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
            cache: Some(cache2),
        })
        .map_err(|e| format!("rpipe2: {e}"))?;

    let buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("buf: {e}"))?;
    let mut init = Vec::with_capacity(64);
    for i in 0..16u32 {
        init.extend_from_slice(&i.to_le_bytes());
    }
    dev.try_write_buffer(buf, 0, &init)
        .map_err(|e| format!("buf write: {e}"))?;
    let bg = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl,
            entries: &[BindGroupEntry::Buffer {
                binding: 0,
                descriptor_type: DescriptorType::StorageBuffer,
                buffer: buf,
                offset: 0,
                range: 64,
            }],
        })
        .map_err(|e| format!("bg: {e}"))?;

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

    let mut enc = CommandEncoder::new();
    enc.try_bind_compute_pipeline(cpipe2)
        .map_err(|e| format!("bind cp2: {e}"))?;
    enc.try_bind_group(0, bg)
        .map_err(|e| format!("bind bg: {e}"))?;
    enc.try_dispatch(1, 1, 1)
        .map_err(|e| format!("dispatch: {e}"))?;
    enc.try_texture_barrier(&[TextureBarrier::new(
        rt,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("bar1: {e}"))?;
    enc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(rv, [0.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(8, 8),
    })
    .map_err(|e| format!("pass: {e}"))?;
    enc.try_set_render_pipeline(rpipe2)
        .map_err(|e| format!("bind rp2: {e}"))?;
    enc.try_draw(3, 1, 0, 0).map_err(|e| format!("draw: {e}"))?;
    enc.try_end_render_pass().map_err(|e| format!("end: {e}"))?;
    enc.try_texture_barrier(&[TextureBarrier::new(
        rt,
        TextureLayout::ColorAttachment,
        TextureLayout::TransferSrc,
    )])
    .map_err(|e| format!("bar2: {e}"))?;
    enc.try_copy_texture_to_buffer(rt, rb, &[BufferTextureCopyRegion::new_2d(8, 8)])
        .map_err(|e| format!("copy: {e}"))?;
    let tk = dev
        .try_submit_on_queue(QueueRole::Unified, enc, &[])
        .map_err(|e| format!("submit: {e}"))?;
    let _ = dev.try_wait(tk, 5_000_000_000);

    let mut out_c = [0u8; 64];
    dev.try_read_buffer(buf, 0, &mut out_c)
        .map_err(|e| format!("read c: {e}"))?;
    for i in 0..16u32 {
        let off = (i as usize).saturating_mul(4);
        let s = out_c
            .get(off..off.saturating_add(4))
            .ok_or_else(|| String::from("oob"))?;
        let got = u32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| String::from("conv"))?);
        if got != i.saturating_add(7) {
            return Err(format!("Warm Compute 結果不一致 (i={i}): got={got}"));
        }
    }
    let mut out_px = [0u8; 4];
    dev.try_read_buffer(rb, 0, &mut out_px)
        .map_err(|e| format!("read px: {e}"))?;
    if out_px != [0, 255, 255, 255] {
        return Err(format!("Warm Render 結果不一致: {out_px:?}"));
    }

    // マージ検証
    dev.try_merge_pipeline_caches(cache2, &[cache1])
        .map_err(|e| format!("merge 失敗: {e}"))?;

    // 4 種破損ケース: 既定モード ColdFallback & 厳格モード InvalidPipelineCache
    let truncated = vec![0u8; 24];
    let mut bad_magic = blob.clone();
    if let Some(b) = bad_magic.get_mut(0) {
        *b ^= 0xFF;
    }
    let mut bad_uuid = blob.clone();
    if let Some(b) = bad_uuid.get_mut(24) {
        *b ^= 0x01;
    }
    let mut bad_payload = blob.clone();
    if let Some(last) = bad_payload.last_mut() {
        *last ^= 0x01;
    }

    let cases = [
        (
            "truncated",
            truncated.as_slice(),
            CacheFallbackReason::Truncated,
        ),
        (
            "bad_magic",
            bad_magic.as_slice(),
            CacheFallbackReason::BadMagicOrVersion,
        ),
        (
            "bad_uuid",
            bad_uuid.as_slice(),
            CacheFallbackReason::DeviceOrUuidMismatch,
        ),
        (
            "bad_checksum",
            bad_payload.as_slice(),
            CacheFallbackReason::ChecksumMismatch,
        ),
    ];

    for (name, data, expected_reason) in cases {
        let (fc, fst) = dev
            .try_create_pipeline_cache(&PipelineCacheDescriptor::new().with_initial_data(data))
            .map_err(|e| format!("fallback {name} 失敗: {e}"))?;
        if fst != PipelineCacheLoadStatus::ColdFallback(expected_reason) {
            return Err(format!(
                "fallback {name} 理由不一致: got={fst:?} exp={expected_reason:?}"
            ));
        }
        let _ = dev.try_destroy_pipeline_cache(fc);

        let strict_res = dev.try_create_pipeline_cache(
            &PipelineCacheDescriptor::new()
                .with_initial_data(data)
                .with_fallback_on_mismatch(false),
        );
        if !matches!(strict_res, Err(e) if e.kind() == GpuErrorKind::InvalidPipelineCache) {
            return Err(format!(
                "strict {name} が InvalidPipelineCache で遮断されませんでした"
            ));
        }
    }

    let _ = dev.try_destroy_render_pipeline(rpipe2);
    let _ = dev.try_destroy_render_pipeline(rpipe1);
    let _ = dev.try_destroy_compute_pipeline(cpipe2);
    let _ = dev.try_destroy_compute_pipeline(cpipe1);
    let _ = dev.try_destroy_bind_group(bg);
    let _ = dev.try_destroy_bind_group_layout(bgl);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_shader_module(cs);
    let _ = dev.try_destroy_texture_view(rv);
    let _ = dev.try_destroy_texture(rt);
    let _ = dev.try_destroy_buffer(rb);
    let _ = dev.try_destroy_buffer(buf);
    let _ = dev.try_destroy_pipeline_cache(cache2);
    let _ = dev.try_destroy_pipeline_cache(cache1);
    let _ = dev.try_collect_garbage();

    Ok(format!(
        "envelope=48B, blob={}B, payload={payload_len}B, WarmLoaded一致, 破損4種Fallback/Strict OK",
        blob.len()
    ))
}
