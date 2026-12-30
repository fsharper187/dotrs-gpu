use alloc::format;
use alloc::string::String;
use alloc::vec;
use dotrs_gpu::spirv::{
    BuiltIn, Decoration, ExecutionModel, SpirvBuilder, StorageClass, verify_words,
};
use dotrs_gpu::{
    BackendPreference, BlendState, BufferDescriptor, BufferTextureCopyRegion, BufferUsage,
    ColorAttachment, ColorTargetState, ColorWriteMask, CommandEncoder, Device, DeviceDescriptor,
    FragmentState, GpuErrorKind, Instance, InstanceDescriptor, MemoryLocation, PrimitiveState,
    QueueRole, RenderArea, RenderPassDescriptor, RenderPipelineDescriptor, TextureBarrier,
    TextureDescriptor, TextureFormat, TextureLayout, TextureUsage, TextureViewDescriptor,
    VertexState,
};

fn build_min_vs() -> Result<alloc::vec::Vec<u32>, String> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let p_out = b.type_pointer(StorageClass::Output, v4);
    let pos = b.global_var(p_out, StorageClass::Output);
    b.decorate(pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let z = b.const_f32(0.0);
    let o = b.const_f32(1.0);
    let v = b.const_composite(v4, &[z, z, z, o]);
    b.store(pos, v);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex().map_err(|e| format!("{e}"))
}

fn build_min_fs() -> Result<alloc::vec::Vec<u32>, String> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let p_out = b.type_pointer(StorageClass::Output, v4);
    let col = b.global_var(p_out, StorageClass::Output);
    b.decorate(col, Decoration::Location, &[0]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let z = b.const_f32(0.0);
    let o = b.const_f32(1.0);
    let v = b.const_composite(v4, &[o, z, z, o]);
    b.store(col, v);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment().map_err(|e| format!("{e}"))
}

/// 実証テスト ④: 安全性・親子遅延回収順序・異常系・`MockBackend` バイト往復検証
pub fn run_graphics_safety_and_mock(dev: &Device) -> Result<String, String> {
    let desc = TextureDescriptor::new_2d(
        32,
        32,
        TextureFormat::Rgba8Unorm,
        TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
    );
    // 1. 親 Texture -> 子 TextureView 順の即時破棄（使用中 Submit 直後）
    let (t1, v1) = dev
        .try_create_texture_with_view(&desc)
        .map_err(|e| format!("t1: {e}"))?;
    let mut enc = CommandEncoder::new();
    enc.try_texture_barrier(&[TextureBarrier::new(
        t1,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("t1 barrier: {e}"))?;
    enc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(v1, [0.0, 1.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(32, 32),
    })
    .map_err(|e| format!("t1 pass: {e}"))?;
    enc.try_end_render_pass()
        .map_err(|e| format!("t1 end: {e}"))?;
    let cb = enc.try_finish().map_err(|e| format!("t1 finish: {e}"))?;
    let tk1 = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("t1 submit: {e}"))?;
    dev.try_destroy_texture(t1)
        .map_err(|e| format!("destroy t1: {e}"))?;
    if !matches!(
        dev.try_create_texture_view(&TextureViewDescriptor::new(t1)),
        Err(e) if e.kind() == GpuErrorKind::StaleHandle
    ) {
        return Err(String::from(
            "破棄済み親 Texture への View 作成が StaleHandle になりませんでした",
        ));
    }
    dev.try_destroy_texture_view(v1)
        .map_err(|e| format!("destroy v1: {e}"))?;
    if !matches!(dev.try_destroy_texture_view(v1), Err(e) if e.kind() == GpuErrorKind::StaleHandle)
    {
        return Err(String::from(
            "View 二重破棄が StaleHandle になりませんでした",
        ));
    }
    let _ = dev.try_wait(tk1, 5_000_000_000);
    let _ = dev.try_collect_garbage();
    let opt_after_first = dev.allocator_stats().optimal_chunk_count;

    // 2. 逆順: 子 View -> 親 Texture 破棄 ＆ Optimal チャンク再利用確認
    let (t2, v2) = dev
        .try_create_texture_with_view(&desc)
        .map_err(|e| format!("t2: {e}"))?;
    let opt_reused = dev.allocator_stats().optimal_chunk_count;
    if opt_after_first == 0 || opt_reused > opt_after_first {
        return Err(format!(
            "Optimal チャンクが再利用されていません: before={opt_after_first}, after={opt_reused}"
        ));
    }
    dev.try_destroy_texture_view(v2)
        .map_err(|e| format!("destroy v2: {e}"))?;
    dev.try_destroy_texture(t2)
        .map_err(|e| format!("destroy t2: {e}"))?;
    let _ = dev.try_collect_garbage();

    // 3. 異常系チェック（すべて Panic-Free な Err）
    let small_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::COPY_SRC.union(BufferUsage::COPY_DST),
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("small_buf: {e}"))?;
    let no_ra_tex = dev
        .try_create_texture(&TextureDescriptor::new_2d(
            16,
            16,
            TextureFormat::Rgba8Unorm,
            TextureUsage::COPY_DST,
        ))
        .map_err(|e| format!("no_ra_tex: {e}"))?;
    let no_ra_view = dev
        .try_create_texture_view(&TextureViewDescriptor::new(no_ra_tex))
        .map_err(|e| format!("no_ra_view: {e}"))?;

    // 3a. バッファ終端超過
    let mut e1 = CommandEncoder::new();
    e1.try_copy_buffer_to_texture(
        small_buf,
        no_ra_tex,
        &[BufferTextureCopyRegion::new_2d(16, 16)],
    )
    .map_err(|e| format!("rec e1: {e}"))?;
    let cb1 = e1.try_finish().map_err(|e| format!("fin e1: {e}"))?;
    if !matches!(dev.try_submit(QueueRole::Unified, &cb1), Err(e) if e.kind() == GpuErrorKind::OutOfBounds)
    {
        return Err(String::from("バッファ終端超過コピーが拒絶されませんでした"));
    }

    // 3b. 不正 bytes_per_row（ブロックバイト数非倍数）
    let mut e2 = CommandEncoder::new();
    e2.try_copy_buffer_to_texture(
        small_buf,
        no_ra_tex,
        &[BufferTextureCopyRegion {
            bytes_per_row: 13,
            ..BufferTextureCopyRegion::new_2d(2, 2)
        }],
    )
    .map_err(|e| format!("rec e2: {e}"))?;
    let cb2 = e2.try_finish().map_err(|e| format!("fin e2: {e}"))?;
    if dev.try_submit(QueueRole::Unified, &cb2).is_ok() {
        return Err(String::from("不正 bytes_per_row が拒絶されませんでした"));
    }

    // 3c. RENDER_ATTACHMENT 欠落テクスチャへの描画
    let mut e3 = CommandEncoder::new();
    e3.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(no_ra_view, [0.0; 4])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(16, 16),
    })
    .map_err(|e| format!("rec e3: {e}"))?;
    e3.try_end_render_pass()
        .map_err(|e| format!("end e3: {e}"))?;
    let cb3 = e3.try_finish().map_err(|e| format!("fin e3: {e}"))?;
    if dev.try_submit(QueueRole::Unified, &cb3).is_ok() {
        return Err(String::from(
            "RENDER_ATTACHMENT 欠落描画が拒絶されませんでした",
        ));
    }

    // 3d. レンダーパス重複開始 & 非整列 Indirect & IndexBuffer 未バインド DrawIndexed
    let vs = dev
        .try_create_shader_module(&build_min_vs()?)
        .map_err(|e| format!("vs: {e}"))?;
    let fs = dev
        .try_create_shader_module(&build_min_fs()?)
        .map_err(|e| format!("fs: {e}"))?;
    let rp = dev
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
            cache: None,
        })
        .map_err(|e| format!("rp: {e}"))?;

    let mut e4 = CommandEncoder::new();
    let pass_desc = RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(no_ra_view, [0.0; 4])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(16, 16),
    };
    e4.try_begin_render_pass(&pass_desc)
        .map_err(|e| format!("e4: {e}"))?;
    if e4.try_begin_render_pass(&pass_desc).is_ok() {
        return Err(String::from("レンダーパス重複開始が拒絶されませんでした"));
    }
    e4.try_set_render_pipeline(rp)
        .map_err(|e| format!("e4 rp: {e}"))?;
    if e4.try_draw_indexed(3, 1, 0, 0, 0).is_ok() {
        return Err(String::from(
            "IndexBuffer 未バインド DrawIndexed が拒絶されませんでした",
        ));
    }
    if e4.try_draw_indirect(small_buf, 2, 1, 16).is_ok() {
        return Err(String::from(
            "非 4B 整列 Indirect Draw が拒絶されませんでした",
        ));
    }
    e4.try_draw_indirect(small_buf, 0, 1, 16)
        .map_err(|e| format!("rec e4 ind: {e}"))?;
    e4.try_end_render_pass()
        .map_err(|e| format!("e4 end: {e}"))?;
    let cb4 = e4.try_finish().map_err(|e| format!("e4 fin: {e}"))?;
    if dev.try_submit(QueueRole::Unified, &cb4).is_ok() {
        return Err(String::from(
            "INDIRECT フラグ欠落 Indirect Draw が拒絶されませんでした",
        ));
    }

    // 3e. Dual-Source での 2 枚 MRT 拒否
    if dev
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
                targets: &[
                    ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: Some(BlendState::DUAL_SOURCE_OVER),
                        write_mask: ColorWriteMask::ALL,
                    },
                    ColorTargetState::replace(TextureFormat::Rgba8Unorm),
                ],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            cache: None,
        })
        .is_ok()
    {
        return Err(String::from("Dual-Source 2 枚 MRT が拒絶されませんでした"));
    }

    // 3f. OriginUpperLeft 欠落 Fragment SPIR-V の verify_words 拒否
    let mut bad_fs = build_min_fs()?;
    // OpExecutionMode (opcode 16, mode 7) を OpNop (1ワード x 3 = opcode 0) に置換
    let mut idx = 5usize;
    let mut patched = false;
    while idx < bad_fs.len() {
        let hdr = bad_fs.get(idx).copied().unwrap_or(0);
        let wc = (hdr >> 16) as usize;
        let op = hdr & 0xFFFF;
        if op == 16 && wc >= 3 {
            if let Some(s) = bad_fs.get_mut(idx..idx.saturating_add(wc)) {
                for w in s {
                    *w = 0x0001_0000;
                }
                patched = true;
                break;
            }
        }
        if wc == 0 {
            break;
        }
        idx = idx.saturating_add(wc);
    }
    if !patched
        || !matches!(verify_words(&bad_fs), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv)
    {
        return Err(String::from(
            "OriginUpperLeft 欠落 Fragment SPIR-V が拒絶されませんでした",
        ));
    }

    let _ = dev.try_destroy_render_pipeline(rp);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_texture_view(no_ra_view);
    let _ = dev.try_destroy_texture(no_ra_tex);
    let _ = dev.try_destroy_buffer(small_buf);
    let _ = dev.try_collect_garbage();

    // 4. MockBackend 単体: LoadOp::Clear + 行ストライド付き部分矩形 Upload + Readback バイト完全一致
    let mock_inst = Instance::try_create(
        &InstanceDescriptor::new("mock-gfx").with_backend(BackendPreference::Mock),
    )
    .map_err(|e| format!("mock inst: {e}"))?;
    let mock_dev = mock_inst
        .try_create_device(&DeviceDescriptor::new())
        .map_err(|e| format!("mock dev: {e}"))?;
    let (mtex, mview) = mock_dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            8,
            8,
            TextureFormat::Rgba8Unorm,
            TextureUsage::RENDER_ATTACHMENT
                .union(TextureUsage::COPY_DST)
                .union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("mtex: {e}"))?;
    let up_data = [
        10, 20, 30, 255, 40, 50, 60, 255, 0xAA, 0xAA, 0xAA, 0xAA, 70, 80, 90, 255, 100, 110, 120,
        255, 0xBB, 0xBB, 0xBB, 0xBB,
    ];
    let mbuf = mock_dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::COPY_SRC.union(BufferUsage::COPY_DST),
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("mbuf: {e}"))?;
    mock_dev
        .try_write_buffer(mbuf, 0, &up_data)
        .map_err(|e| format!("mbuf write: {e}"))?;

    let mut menc = CommandEncoder::new();
    menc.try_texture_barrier(&[TextureBarrier::new(
        mtex,
        TextureLayout::Undefined,
        TextureLayout::ColorAttachment,
    )])
    .map_err(|e| format!("mbar1: {e}"))?;
    menc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(mview, [1.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(8, 8),
    })
    .map_err(|e| format!("mpass: {e}"))?;
    menc.try_end_render_pass()
        .map_err(|e| format!("mend: {e}"))?;
    menc.try_texture_barrier(&[TextureBarrier::new(
        mtex,
        TextureLayout::ColorAttachment,
        TextureLayout::TransferDst,
    )])
    .map_err(|e| format!("mbar2: {e}"))?;
    menc.try_copy_buffer_to_texture(
        mbuf,
        mtex,
        &[BufferTextureCopyRegion {
            buffer_offset: 0,
            bytes_per_row: 12,
            rows_per_image: 0,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            texture_offset: (2, 2, 0),
            texture_extent: (2, 2, 1),
            aspect: dotrs_gpu::TextureAspect::Auto,
        }],
    )
    .map_err(|e| format!("mup: {e}"))?;
    menc.try_texture_barrier(&[TextureBarrier::new(
        mtex,
        TextureLayout::TransferDst,
        TextureLayout::TransferSrc,
    )])
    .map_err(|e| format!("mbar3: {e}"))?;
    menc.try_copy_texture_to_buffer(
        mtex,
        mbuf,
        &[BufferTextureCopyRegion {
            buffer_offset: 0,
            bytes_per_row: 16,
            rows_per_image: 0,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            texture_offset: (1, 2, 0),
            texture_extent: (3, 2, 1),
            aspect: dotrs_gpu::TextureAspect::Auto,
        }],
    )
    .map_err(|e| format!("mrb: {e}"))?;
    let mcb = menc.try_finish().map_err(|e| format!("mfin: {e}"))?;
    let _ = mock_dev
        .try_submit(QueueRole::Unified, &mcb)
        .map_err(|e| format!("msub: {e}"))?;
    let mut got = vec![0u8; 32];
    mock_dev
        .try_read_buffer(mbuf, 0, &mut got)
        .map_err(|e| format!("mread: {e}"))?;
    if got.get(0..12) != Some(&[255, 0, 0, 255, 10, 20, 30, 255, 40, 50, 60, 255])
        || got.get(16..28) != Some(&[255, 0, 0, 255, 70, 80, 90, 255, 100, 110, 120, 255])
    {
        return Err(format!("Mock 部分矩形ストライド往復不一致: {got:?}"));
    }
    let stats = mock_dev
        .mock_render_stats()
        .ok_or_else(|| String::from("MockRenderStats が取得できません"))?;
    if stats.render_pass_count != 1 || stats.texture_barrier_count != 3 {
        return Err(format!("MockRenderStats 不一致: {stats:?}"));
    }
    let _ = mock_dev.try_destroy_texture_view(mview);
    let _ = mock_dev.try_destroy_texture(mtex);
    let _ = mock_dev.try_destroy_buffer(mbuf);
    let _ = mock_dev.try_collect_garbage();

    Ok(format!(
        "親子両順GC/Optimal再利用={opt_reused}, 異常系6種Err, Mock往復完全一致"
    ))
}
