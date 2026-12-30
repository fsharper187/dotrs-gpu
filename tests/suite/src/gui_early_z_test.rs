use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, ExecutionModel, SpirvBuilder, StorageClass};
use dotrs_gpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingFlags, BlendState, BufferDescriptor, BufferTextureCopyRegion, BufferUsage,
    ColorAttachment, ColorTargetState, ColorWriteMask, CommandEncoder, CompareFunction,
    DepthStencilAttachment, DepthStencilState, DescriptorType, Device, FragmentState, GpuErrorKind,
    MemoryLocation, PrimitiveState, QueueRole, RenderArea, RenderPassDescriptor,
    RenderPipelineDescriptor, SamplerDescriptor, ShaderStage, TextureBarrier, TextureDescriptor,
    TextureFormat, TextureLayout, TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat,
    VertexState, VertexStepMode,
};

fn build_panel_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let v2 = b.type_vec2();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_in_v2 = b.type_pointer(StorageClass::Input, v2);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_out_v2 = b.type_pointer(StorageClass::Output, v2);

    let in_pos = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_pos, Decoration::Location, &[0]);
    let in_col = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_col, Decoration::Location, &[1]);
    let in_uv = b.global_var(p_in_v2, StorageClass::Input);
    b.decorate(in_uv, Decoration::Location, &[2]);

    let out_pos = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);
    let out_uv = b.global_var(p_out_v2, StorageClass::Output);
    b.decorate(out_uv, Decoration::Location, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let pos = b.load(v4, in_pos);
    let col = b.load(v4, in_col);
    let uv = b.load(v2, in_uv);
    b.store(out_pos, pos);
    b.store(out_col, col);
    b.store(out_uv, uv);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex()
}

fn build_solid_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let in_col = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_col, Decoration::Location, &[0]);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let col = b.load(v4, in_col);
    b.store(out_col, col);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn build_atlas_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let f32_ty = b.type_f32();
    let v4 = b.type_vec4();
    let v2 = b.type_vec2();
    let img_ty = b.type_image(
        f32_ty,
        dotrs_gpu::spirv::Dim::D2,
        0,
        0,
        0,
        1,
        dotrs_gpu::spirv::ImageFormat::Unknown,
    );
    let samp_ty = b.type_sampler();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_in_v2 = b.type_pointer(StorageClass::Input, v2);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_samp = b.type_pointer(StorageClass::UniformConstant, samp_ty);

    let in_col = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_col, Decoration::Location, &[0]);
    let in_uv = b.global_var(p_in_v2, StorageClass::Input);
    b.decorate(in_uv, Decoration::Location, &[1]);
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);

    let tex_var = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(tex_var, Decoration::DescriptorSet, &[0]);
    b.decorate(tex_var, Decoration::Binding, &[0]);
    let samp_var = b.global_var(p_samp, StorageClass::UniformConstant);
    b.decorate(samp_var, Decoration::DescriptorSet, &[0]);
    b.decorate(samp_var, Decoration::Binding, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let col = b.load(v4, in_col);
    let uv = b.load(v2, in_uv);
    let lod0 = b.const_f32(0.0);
    let texel = b.sample_texture_lod(v4, img_ty, tex_var, samp_var, uv, lod0);
    let mixed = b.fmul(v4, col, texel);
    b.store(out_col, mixed);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn build_dual_source_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let out0 = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out0, Decoration::Location, &[0]);
    b.decorate(out0, Decoration::Index, &[0]);
    let out1 = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out1, Decoration::Location, &[0]);
    b.decorate(out1, Decoration::Index, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    // src0 = (0.25, 0.5, 0.0, 1.0), src1 = (0.5, 0.5, 0.5, 1.0)
    let c0 = b.const_f32(0.0);
    let c025 = b.const_f32(0.25);
    let c05 = b.const_f32(0.5);
    let c1 = b.const_f32(1.0);
    let v_src0 = b.const_composite(v4, &[c025, c05, c0, c1]);
    let v_src1 = b.const_composite(v4, &[c05, c05, c05, c1]);
    b.store(out0, v_src0);
    b.store(out1, v_src1);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn px_to_ndc(px: u32, size: u32) -> f32 {
    ((px as f32) / (size as f32)) * 2.0 - 1.0
}

fn push_quad(
    out: &mut Vec<u8>,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
    res: u32,
    col: [f32; 4],
    uv0: [f32; 2],
    uv1: [f32; 2],
) {
    let lx = px_to_ndc(x0, res);
    let rx = px_to_ndc(x1, res);
    let ty = px_to_ndc(y0, res);
    let by = px_to_ndc(y1, res);
    let [u0, v0] = uv0;
    let [u1, v1] = uv1;
    let verts = [
        ([lx, ty, z, 1.0], [u0, v0]),
        ([rx, ty, z, 1.0], [u1, v0]),
        ([rx, by, z, 1.0], [u1, v1]),
        ([lx, ty, z, 1.0], [u0, v0]),
        ([rx, by, z, 1.0], [u1, v1]),
        ([lx, by, z, 1.0], [u0, v1]),
    ];
    for (p, uv) in verts {
        for f in p {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in col {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in uv {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
}

fn read_pixel_rgba(buf: &[u8], res: usize, x: usize, y: usize) -> Result<[u8; 4], String> {
    let off = y.saturating_mul(res).saturating_add(x).saturating_mul(4);
    let s = buf
        .get(off..off.saturating_add(4))
        .ok_or_else(|| String::from("Readback ピクセル範囲外"))?;
    <[u8; 4]>::try_from(s).map_err(|_| String::from("RGBA 変換失敗"))
}

fn approx_u8(a: u8, b: u8, tol: u8) -> bool {
    a.abs_diff(b) <= tol
}

/// 実証テスト ①: `dotrs-gui` 基盤（Early-Z 2 パス ＋ Glyph Atlas 行ストライド部分転送 ＋ Dual-Source Blending）
pub fn run_gui_early_z_atlas_blend(dev: &Device) -> Result<String, String> {
    const RES: u32 = 64;
    let color_desc = TextureDescriptor::new_2d(
        RES,
        RES,
        TextureFormat::Rgba8Unorm,
        TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
    );
    let depth_desc = TextureDescriptor::new_2d(
        RES,
        RES,
        TextureFormat::Depth32Float,
        TextureUsage::RENDER_ATTACHMENT,
    );
    let atlas_desc = TextureDescriptor::new_2d(
        RES,
        RES,
        TextureFormat::Rgba8Unorm,
        TextureUsage::COPY_DST.union(TextureUsage::TEXTURE_BINDING),
    );
    let (color_tex, color_view) = dev
        .try_create_texture_with_view(&color_desc)
        .map_err(|e| format!("color 作成失敗: {e}"))?;
    let (depth_tex, depth_view) = dev
        .try_create_texture_with_view(&depth_desc)
        .map_err(|e| format!("depth 作成失敗: {e}"))?;
    let (atlas_tex, atlas_view) = dev
        .try_create_texture_with_view(&atlas_desc)
        .map_err(|e| format!("atlas 作成失敗: {e}"))?;
    let sampler = dev
        .try_create_sampler(&SamplerDescriptor::new_nearest())
        .map_err(|e| format!("sampler 作成失敗: {e}"))?;

    // Glyph Atlas 部分矩形 (16,16)-(32,32) をパディング付き bytes_per_row = 96 (64B + 32B dummy) で転送
    let mut atlas_src = vec![0xEEu8; 96 * 16];
    for row in 0..16usize {
        for col in 0..16usize {
            let off = row.saturating_mul(96).saturating_add(col.saturating_mul(4));
            if let Some(px) = atlas_src.get_mut(off..off.saturating_add(4)) {
                px.copy_from_slice(&[255, 255, 255, 128]);
            }
        }
    }
    let atlas_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            atlas_src.len() as u64,
            BufferUsage::COPY_SRC,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("atlas_buf 作成失敗: {e}"))?;
    dev.try_write_buffer(atlas_buf, 0, &atlas_src)
        .map_err(|e| format!("atlas_buf write 失敗: {e}"))?;

    let mut vdata = Vec::new();
    // 0..6: 手前パネル (8..40, 8..40), z=0.25, 赤
    push_quad(
        &mut vdata,
        8,
        8,
        40,
        40,
        0.25,
        RES,
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
    );
    // 6..12: 奥パネル (24..56, 24..56), z=0.75, 青（重なり 24..40 は Early-Z で棄却される）
    push_quad(
        &mut vdata,
        24,
        24,
        56,
        56,
        0.75,
        RES,
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0],
        [1.0, 1.0],
    );
    // 12..18: 手前グリフ (16..32, 16..32), z=0.125, 緑 α=0.5 (atlas 領域 (16..32)/64 を参照)
    push_quad(
        &mut vdata,
        16,
        16,
        32,
        32,
        0.125,
        RES,
        [0.0, 1.0, 0.0, 1.0],
        [16.0 / 64.0, 16.0 / 64.0],
        [32.0 / 64.0, 32.0 / 64.0],
    );
    // 18..24: 奥グリフ (32..40, 8..16), z=0.5 (手前パネル z=0.25 より奥なので完全棄却)
    push_quad(
        &mut vdata,
        32,
        8,
        40,
        16,
        0.5,
        RES,
        [0.0, 1.0, 0.0, 1.0],
        [16.0 / 64.0, 16.0 / 64.0],
        [32.0 / 64.0, 32.0 / 64.0],
    );
    let vb = dev
        .try_create_buffer(&BufferDescriptor::new(
            vdata.len() as u64,
            BufferUsage::VERTEX,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("vb 作成失敗: {e}"))?;
    dev.try_write_buffer(vb, 0, &vdata)
        .map_err(|e| format!("vb write 失敗: {e}"))?;

    let readback_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            (RES * RES * 4) as u64,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("readback 作成失敗: {e}"))?;

    let vs = dev
        .try_create_shader_module(&build_panel_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS create: {e}"))?;
    let fs_solid = dev
        .try_create_shader_module(&build_solid_fs().map_err(|e| format!("FS solid: {e}"))?)
        .map_err(|e| format!("FS solid create: {e}"))?;
    let fs_atlas = dev
        .try_create_shader_module(&build_atlas_fs().map_err(|e| format!("FS atlas: {e}"))?)
        .map_err(|e| format!("FS atlas create: {e}"))?;

    let bgl = dev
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
        .map_err(|e| format!("bgl 作成失敗: {e}"))?;
    let bg = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl,
            entries: &[
                BindGroupEntry::SampledTexture {
                    binding: 0,
                    view: atlas_view,
                    layout: TextureLayout::ShaderReadOnly,
                },
                BindGroupEntry::Sampler {
                    binding: 1,
                    sampler,
                },
            ],
        })
        .map_err(|e| format!("bg 作成失敗: {e}"))?;

    let vattrs = [
        VertexAttribute {
            format: VertexFormat::Float32x4,
            offset: 0,
            shader_location: 0,
        },
        VertexAttribute {
            format: VertexFormat::Float32x4,
            offset: 16,
            shader_location: 1,
        },
        VertexAttribute {
            format: VertexFormat::Float32x2,
            offset: 32,
            shader_location: 2,
        },
    ];
    let vbl = [VertexBufferLayout {
        binding: 0,
        array_stride: 40,
        step_mode: VertexStepMode::Vertex,
        attributes: &vattrs,
    }];
    let pipe_opaque = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[],
            push_constant_size: 0,
            vertex: VertexState {
                module: vs,
                entry_point: "main",
                buffers: &vbl,
            },
            fragment: Some(FragmentState {
                module: fs_solid,
                entry_point: "main",
                targets: &[ColorTargetState::replace(TextureFormat::Rgba8Unorm)],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState::depth(
                TextureFormat::Depth32Float,
                true,
                CompareFunction::Less,
            )),
            cache: None,
        })
        .map_err(|e| format!("pipe_opaque: {e}"))?;
    let pipe_blend = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[bgl],
            push_constant_size: 0,
            vertex: VertexState {
                module: vs,
                entry_point: "main",
                buffers: &vbl,
            },
            fragment: Some(FragmentState {
                module: fs_atlas,
                entry_point: "main",
                targets: &[ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWriteMask::ALL,
                }],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState::depth(
                TextureFormat::Depth32Float,
                false,
                CompareFunction::Less,
            )),
            cache: None,
        })
        .map_err(|e| format!("pipe_blend: {e}"))?;

    let mut enc = CommandEncoder::new();
    enc.try_texture_barrier(&[
        TextureBarrier::new(
            atlas_tex,
            TextureLayout::Undefined,
            TextureLayout::TransferDst,
        ),
        TextureBarrier::new(
            color_tex,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        ),
        TextureBarrier::new(
            depth_tex,
            TextureLayout::Undefined,
            TextureLayout::DepthStencilAttachment,
        ),
    ])
    .map_err(|e| format!("barrier1: {e}"))?;
    enc.try_copy_buffer_to_texture(
        atlas_buf,
        atlas_tex,
        &[BufferTextureCopyRegion {
            buffer_offset: 0,
            bytes_per_row: 96,
            rows_per_image: 0,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
            texture_offset: (16, 16, 0),
            texture_extent: (16, 16, 1),
            aspect: dotrs_gpu::TextureAspect::Auto,
        }],
    )
    .map_err(|e| format!("atlas upload: {e}"))?;
    enc.try_texture_barrier(&[TextureBarrier::new(
        atlas_tex,
        TextureLayout::TransferDst,
        TextureLayout::ShaderReadOnly,
    )])
    .map_err(|e| format!("atlas barrier: {e}"))?;

    // 第 1 パス: Early-Z 不透明描画
    enc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(color_view, [0.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: Some(DepthStencilAttachment::clear_depth(depth_view, 1.0)),
        render_area: RenderArea::new(RES, RES),
    })
    .map_err(|e| format!("pass1 begin: {e}"))?;
    enc.try_set_render_pipeline(pipe_opaque)
        .map_err(|e| format!("pass1 pipe: {e}"))?;
    enc.try_set_vertex_buffer(0, vb, 0)
        .map_err(|e| format!("pass1 vb: {e}"))?;
    enc.try_draw(12, 1, 0, 0)
        .map_err(|e| format!("pass1 draw: {e}"))?;
    enc.try_end_render_pass()
        .map_err(|e| format!("pass1 end: {e}"))?;

    // パス間 Depth バリア
    enc.try_texture_barrier(&[TextureBarrier::new(
        depth_tex,
        TextureLayout::DepthStencilAttachment,
        TextureLayout::DepthStencilAttachment,
    )])
    .map_err(|e| format!("depth barrier: {e}"))?;

    // 第 2 パス: 半透明グリフオーバーレイ（Color Load + Depth Load + DepthWrite OFF）
    enc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::load(color_view)],
        depth_stencil_attachment: Some(DepthStencilAttachment::load_depth(depth_view, false)),
        render_area: RenderArea::new(RES, RES),
    })
    .map_err(|e| format!("pass2 begin: {e}"))?;
    enc.try_set_render_pipeline(pipe_blend)
        .map_err(|e| format!("pass2 pipe: {e}"))?;
    enc.try_set_bind_group(0, bg)
        .map_err(|e| format!("pass2 bg: {e}"))?;
    enc.try_set_vertex_buffer(0, vb, 0)
        .map_err(|e| format!("pass2 vb: {e}"))?;
    enc.try_draw(12, 1, 12, 0)
        .map_err(|e| format!("pass2 draw: {e}"))?;
    enc.try_end_render_pass()
        .map_err(|e| format!("pass2 end: {e}"))?;

    enc.try_texture_barrier(&[TextureBarrier::new(
        color_tex,
        TextureLayout::ColorAttachment,
        TextureLayout::TransferSrc,
    )])
    .map_err(|e| format!("rb barrier: {e}"))?;
    enc.try_copy_texture_to_buffer(
        color_tex,
        readback_buf,
        &[BufferTextureCopyRegion::new_2d(RES, RES)],
    )
    .map_err(|e| format!("rb copy: {e}"))?;
    let cb = enc.try_finish().map_err(|e| format!("finish: {e}"))?;
    let ticket = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("submit: {e}"))?;
    if !dev
        .try_wait(ticket, 5_000_000_000)
        .map_err(|e| format!("wait: {e}"))?
    {
        return Err(String::from("gui_early_z タイムアウト"));
    }

    let mut pixels = vec![0u8; (RES * RES * 4) as usize];
    dev.try_read_buffer(readback_buf, 0, &mut pixels)
        .map_err(|e| format!("readback: {e}"))?;

    // (2,2): クリア黒
    if read_pixel_rgba(&pixels, RES as usize, 2, 2)? != [0, 0, 0, 255] {
        return Err(format!(
            "背景クリア不一致: {:?}",
            read_pixel_rgba(&pixels, RES as usize, 2, 2)?
        ));
    }
    // (35,35): 手前赤パネル(8..40) vs 奥青パネル(24..56) の重なり（グリフ 16..32 外）-> 赤に完全一致 (誤差 0)
    if read_pixel_rgba(&pixels, RES as usize, 35, 35)? != [255, 0, 0, 255] {
        return Err(format!(
            "Early-Z 重なり不一致 (35,35): {:?}",
            read_pixel_rgba(&pixels, RES as usize, 35, 35)?
        ));
    }
    // (50,50): 奥青パネルのみ -> 青に完全一致 (誤差 0)
    if read_pixel_rgba(&pixels, RES as usize, 50, 50)? != [0, 0, 255, 255] {
        return Err(format!(
            "奥パネル不一致 (50,50): {:?}",
            read_pixel_rgba(&pixels, RES as usize, 50, 50)?
        ));
    }
    // (20,20): 赤背景 + 緑(α=128/255≈0.502) -> (127, 128, 0) ±1 LSB
    let blend_px = read_pixel_rgba(&pixels, RES as usize, 20, 20)?;
    if !approx_u8(blend_px.first().copied().unwrap_or(0), 127, 1)
        || !approx_u8(blend_px.get(1).copied().unwrap_or(0), 128, 1)
        || blend_px.get(2).copied().unwrap_or(255) != 0
    {
        return Err(format!("半透明グリフ合成不一致 (20,20): {blend_px:?}"));
    }
    // (36,12): 奥グリフ(z=0.5) は手前パネル(z=0.25)に完全棄却 -> 0 LSB 変化で赤
    if read_pixel_rgba(&pixels, RES as usize, 36, 12)? != [255, 0, 0, 255] {
        return Err(format!(
            "奥グリフ棄却失敗 (36,12): {:?}",
            read_pixel_rgba(&pixels, RES as usize, 36, 12)?
        ));
    }

    // Dual-Source Blending 検証
    let fs_dual = dev
        .try_create_shader_module(&build_dual_source_fs().map_err(|e| format!("FS dual: {e}"))?)
        .map_err(|e| format!("FS dual create: {e}"))?;
    let dual_res = dev.try_create_render_pipeline(&RenderPipelineDescriptor {
        layouts: &[],
        push_constant_size: 0,
        vertex: VertexState {
            module: vs,
            entry_point: "main",
            buffers: &vbl,
        },
        fragment: Some(FragmentState {
            module: fs_dual,
            entry_point: "main",
            targets: &[ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: Some(BlendState::DUAL_SOURCE_OVER),
                write_mask: ColorWriteMask::ALL,
            }],
        }),
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        cache: None,
    });
    let dual_note = if dev.capabilities().dual_source_blending {
        let dp = dual_res.map_err(|e| format!("Dual-Source pipe 失敗: {e}"))?;
        let mut denc = CommandEncoder::new();
        denc.try_texture_barrier(&[TextureBarrier::new(
            color_tex,
            TextureLayout::TransferSrc,
            TextureLayout::ColorAttachment,
        )])
        .map_err(|e| format!("dual barrier1: {e}"))?;
        denc.try_begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[ColorAttachment::clear(color_view, [0.5, 0.5, 0.5, 1.0])],
            depth_stencil_attachment: None,
            render_area: RenderArea::new(RES, RES),
        })
        .map_err(|e| format!("dual pass begin: {e}"))?;
        denc.try_set_render_pipeline(dp)
            .map_err(|e| format!("dual set pipe: {e}"))?;
        denc.try_set_vertex_buffer(0, vb, 0)
            .map_err(|e| format!("dual vb: {e}"))?;
        denc.try_draw(6, 1, 0, 0)
            .map_err(|e| format!("dual draw: {e}"))?;
        denc.try_end_render_pass()
            .map_err(|e| format!("dual end: {e}"))?;
        denc.try_texture_barrier(&[TextureBarrier::new(
            color_tex,
            TextureLayout::ColorAttachment,
            TextureLayout::TransferSrc,
        )])
        .map_err(|e| format!("dual barrier2: {e}"))?;
        denc.try_copy_texture_to_buffer(
            color_tex,
            readback_buf,
            &[BufferTextureCopyRegion::new_2d(RES, RES)],
        )
        .map_err(|e| format!("dual copy: {e}"))?;
        let dcb = denc.try_finish().map_err(|e| format!("dual finish: {e}"))?;
        let dt = dev
            .try_submit(QueueRole::Unified, &dcb)
            .map_err(|e| format!("dual submit: {e}"))?;
        let _ = dev.try_wait(dt, 5_000_000_000);
        dev.try_read_buffer(readback_buf, 0, &mut pixels)
            .map_err(|e| format!("dual rb: {e}"))?;
        // src0=(0.25,0.5,0.0) + dst=(0.5,0.5,0.5)*(1-0.5) = (0.5, 0.75, 0.25) -> (128, 191, 64) ±1
        let dpx = read_pixel_rgba(&pixels, RES as usize, 20, 20)?;
        if !approx_u8(dpx.first().copied().unwrap_or(0), 128, 1)
            || !approx_u8(dpx.get(1).copied().unwrap_or(0), 191, 1)
            || !approx_u8(dpx.get(2).copied().unwrap_or(0), 64, 1)
        {
            return Err(format!("Dual-Source 合成不一致: {dpx:?}"));
        }
        let _ = dev.try_destroy_render_pipeline(dp);
        "DualSource=OK"
    } else {
        if !matches!(dual_res, Err(e) if e.kind() == GpuErrorKind::FeatureNotSupported) {
            return Err(String::from(
                "Dual-Source 非対応環境で FeatureNotSupported が返りませんでした",
            ));
        }
        "DualSource=UnsupportedErrOK"
    };

    let _ = dev.try_destroy_render_pipeline(pipe_blend);
    let _ = dev.try_destroy_render_pipeline(pipe_opaque);
    let _ = dev.try_destroy_bind_group(bg);
    let _ = dev.try_destroy_bind_group_layout(bgl);
    let _ = dev.try_destroy_shader_module(fs_dual);
    let _ = dev.try_destroy_shader_module(fs_atlas);
    let _ = dev.try_destroy_shader_module(fs_solid);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_sampler(sampler);
    let _ = dev.try_destroy_texture_view(atlas_view);
    let _ = dev.try_destroy_texture_view(depth_view);
    let _ = dev.try_destroy_texture_view(color_view);
    let _ = dev.try_destroy_texture(atlas_tex);
    let _ = dev.try_destroy_texture(depth_tex);
    let _ = dev.try_destroy_texture(color_tex);
    let _ = dev.try_destroy_buffer(readback_buf);
    let _ = dev.try_destroy_buffer(vb);
    let _ = dev.try_destroy_buffer(atlas_buf);
    let _ = dev.try_collect_garbage();

    Ok(format!("Early-Z完全一致, Atlas(row=96)±1 LSB, {dual_note}"))
}
