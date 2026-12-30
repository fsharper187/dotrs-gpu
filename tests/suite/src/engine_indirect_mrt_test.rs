use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, ExecutionModel, SpirvBuilder, StorageClass};
use dotrs_gpu::{
    AccessFlags, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingFlags, BufferDescriptor, BufferTextureCopyRegion, BufferUsage,
    ColorAttachment, ColorTargetState, CommandEncoder, CompareFunction, ComputePipelineDescriptor,
    DepthStencilAttachment, DepthStencilState, DescriptorType, Device, FragmentState, IndexFormat,
    MemoryLocation, PipelineStage, PrimitiveState, QueueRole, RenderArea, RenderPassDescriptor,
    RenderPipelineDescriptor, ShaderStage, TextureBarrier, TextureDescriptor, TextureFormat,
    TextureLayout, TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat, VertexState,
    VertexStepMode,
};

fn build_cull_kernel() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let uvec3_ty = b.type_uvec3();
    let rt_u32 = b.type_runtime_array(u32_ty);
    b.decorate(rt_u32, Decoration::ArrayStride, &[4]);
    let st = b.type_struct(&[rt_u32]);
    b.decorate(st, Decoration::Block, &[]);
    b.member_decorate(st, 0, Decoration::Offset, &[0]);

    let p_sb = b.type_pointer(StorageClass::StorageBuffer, st);
    let p_sb_u32 = b.type_pointer(StorageClass::StorageBuffer, u32_ty);
    let p_in_uv3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_in_u32 = b.type_pointer(StorageClass::Input, u32_ty);

    let cand_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(cand_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(cand_buf, Decoration::Binding, &[0]);
    let ind_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(ind_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(ind_buf, Decoration::Binding, &[1]);
    let cnt_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(cnt_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(cnt_buf, Decoration::Binding, &[2]);

    let gid_var = b.global_var(p_in_uv3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c5 = b.const_u32(5);
    let c6 = b.const_u32(6);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let p_gx = b.access_chain(p_in_u32, gid_var, &[c0]);
    let id = b.load(u32_ty, p_gx);
    let in_bounds = b.uless_than(id, c4);
    let lbl_body = b.new_label();
    let lbl_vis = b.new_label();
    let lbl_end = b.new_label();
    b.selection_merge(lbl_end);
    b.branch_conditional(in_bounds, lbl_body, lbl_end);

    b.label(lbl_body);
    let base = b.imul(u32_ty, id, c2);
    let p_vis = b.access_chain(p_sb_u32, cand_buf, &[c0, base]);
    let vis = b.load(u32_ty, p_vis);
    let is_vis = b.inot_equal(vis, c0);
    let lbl_skip = b.new_label();
    b.selection_merge(lbl_skip);
    b.branch_conditional(is_vis, lbl_vis, lbl_skip);

    b.label(lbl_vis);
    let p_cnt = b.access_chain(p_sb_u32, cnt_buf, &[c0, c0]);
    let slot = b.atomic_iadd(u32_ty, p_cnt, 1, 0, c1);
    let fi_idx = b.iadd(u32_ty, base, c1);
    let p_fi = b.access_chain(p_sb_u32, cand_buf, &[c0, fi_idx]);
    let first_index = b.load(u32_ty, p_fi);

    let dst_base = b.imul(u32_ty, slot, c5);
    let d0 = b.access_chain(p_sb_u32, ind_buf, &[c0, dst_base]);
    b.store(d0, c6);
    let i1 = b.iadd(u32_ty, dst_base, c1);
    let d1 = b.access_chain(p_sb_u32, ind_buf, &[c0, i1]);
    b.store(d1, c1);
    let i2 = b.iadd(u32_ty, dst_base, c2);
    let d2 = b.access_chain(p_sb_u32, ind_buf, &[c0, i2]);
    b.store(d2, first_index);
    let i3 = b.iadd(u32_ty, dst_base, c3);
    let d3 = b.access_chain(p_sb_u32, ind_buf, &[c0, i3]);
    b.store(d3, c0);
    let i4 = b.iadd(u32_ty, dst_base, c4);
    let d4 = b.access_chain(p_sb_u32, ind_buf, &[c0, i4]);
    b.store(d4, slot);
    b.branch(lbl_skip);

    b.label(lbl_skip);
    b.branch(lbl_end);
    b.label(lbl_end);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [4, 1, 1]);
    b.finish_compute()
}

fn build_mrt_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let u32_ty = b.type_u32();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_in_u = b.type_pointer(StorageClass::Input, u32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_out_u = b.type_pointer(StorageClass::Output, u32_ty);

    let in_pos = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_pos, Decoration::Location, &[0]);
    let in_hdr = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_hdr, Decoration::Location, &[1]);
    let in_id = b.global_var(p_in_u, StorageClass::Input);
    b.decorate(in_id, Decoration::Location, &[2]);

    let out_pos = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_pos, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
    let out_hdr = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_hdr, Decoration::Location, &[0]);
    let out_id = b.global_var(p_out_u, StorageClass::Output);
    b.decorate(out_id, Decoration::Location, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let p = b.load(v4, in_pos);
    let h = b.load(v4, in_hdr);
    let id = b.load(u32_ty, in_id);
    b.store(out_pos, p);
    b.store(out_hdr, h);
    b.store(out_id, id);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex()
}

fn build_mrt_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4 = b.type_vec4();
    let u32_ty = b.type_u32();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_in_u = b.type_pointer(StorageClass::Input, u32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_out_u = b.type_pointer(StorageClass::Output, u32_ty);

    let in_hdr = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(in_hdr, Decoration::Location, &[0]);
    // Flat 未指定のまま -> SpirvBuilder::finish_fragment() が自動付与することを実証
    let in_id = b.global_var(p_in_u, StorageClass::Input);
    b.decorate(in_id, Decoration::Location, &[1]);

    let out_hdr = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_hdr, Decoration::Location, &[0]);
    let out_id = b.global_var(p_out_u, StorageClass::Output);
    b.decorate(out_id, Decoration::Location, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let h = b.load(v4, in_hdr);
    let id = b.load(u32_ty, in_id);
    b.store(out_hdr, h);
    b.store(out_id, id);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

fn px_to_ndc(px: u32, size: u32) -> f32 {
    ((px as f32) / (size as f32)) * 2.0 - 1.0
}

fn push_indexed_quad(
    vb: &mut Vec<u8>,
    ib: &mut Vec<u8>,
    base_v: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    z: f32,
    res: u32,
    hdr: [f32; 4],
    mat_id: u32,
) {
    let lx = px_to_ndc(x0, res);
    let rx = px_to_ndc(x1, res);
    let ty = px_to_ndc(y0, res);
    let by = px_to_ndc(y1, res);
    for pos in [
        [lx, ty, z, 1.0],
        [rx, ty, z, 1.0],
        [rx, by, z, 1.0],
        [lx, by, z, 1.0],
    ] {
        for f in pos {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        for f in hdr {
            vb.extend_from_slice(&f.to_le_bytes());
        }
        vb.extend_from_slice(&mat_id.to_le_bytes());
    }
    for idx in [
        base_v,
        base_v + 1,
        base_v + 2,
        base_v,
        base_v + 2,
        base_v + 3,
    ] {
        ib.extend_from_slice(&idx.to_le_bytes());
    }
}

/// 実証テスト ②: GPU-Driven Indirect Count ＋ MRT 2 枚（HDR `Rgba16Float` + 整数 `R32Uint` `Flat`）＋ Reverse-Z
pub fn run_engine_indirect_mrt_reverse_z(dev: &Device) -> Result<String, String> {
    const RES: u32 = 64;
    let (hdr_tex, hdr_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            RES,
            RES,
            TextureFormat::Rgba16Float,
            TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("hdr_tex: {e}"))?;
    let (id_tex, id_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            RES,
            RES,
            TextureFormat::R32Uint,
            TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("id_tex: {e}"))?;
    let (depth_tex, depth_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            RES,
            RES,
            TextureFormat::Depth32Float,
            TextureUsage::RENDER_ATTACHMENT,
        ))
        .map_err(|e| format!("depth_tex: {e}"))?;

    // 候補 4 件: (visible, first_index)
    let cands: [u32; 8] = [1, 0, 0, 6, 1, 12, 0, 18];
    let mut cand_bytes = Vec::with_capacity(32);
    for v in cands {
        cand_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let cand_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            32,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("cand_buf: {e}"))?;
    dev.try_write_buffer(cand_buf, 0, &cand_bytes)
        .map_err(|e| format!("cand write: {e}"))?;

    let ind_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            80,
            BufferUsage::STORAGE
                .union(BufferUsage::INDIRECT)
                .union(BufferUsage::COPY_DST),
            MemoryLocation::GpuOnly,
        ))
        .map_err(|e| format!("ind_buf: {e}"))?;
    let cnt_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            16,
            BufferUsage::STORAGE
                .union(BufferUsage::INDIRECT)
                .union(BufferUsage::COPY_DST),
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("cnt_buf: {e}"))?;

    let mut vdata = Vec::new();
    let mut idata = Vec::new();
    // 0 (可視, 遠): z=0.3, HDR=(1.25, 0.5, 0.25, 1.0), ID=101
    push_indexed_quad(
        &mut vdata,
        &mut idata,
        0,
        8,
        8,
        40,
        40,
        0.3,
        RES,
        [1.25, 0.5, 0.25, 1.0],
        101,
    );
    // 1 (カリング除外): ID=303
    push_indexed_quad(
        &mut vdata,
        &mut idata,
        4,
        40,
        8,
        56,
        24,
        0.9,
        RES,
        [9.0, 9.0, 9.0, 1.0],
        303,
    );
    // 2 (可視, 近): z=0.8, HDR=(2.5, 1.0, 0.5, 1.0), ID=202
    push_indexed_quad(
        &mut vdata,
        &mut idata,
        8,
        24,
        24,
        56,
        56,
        0.8,
        RES,
        [2.5, 1.0, 0.5, 1.0],
        202,
    );
    // 3 (カリング除外): ID=404
    push_indexed_quad(
        &mut vdata,
        &mut idata,
        12,
        8,
        40,
        24,
        56,
        0.9,
        RES,
        [8.0, 8.0, 8.0, 1.0],
        404,
    );

    let vb = dev
        .try_create_buffer(&BufferDescriptor::new(
            vdata.len() as u64,
            BufferUsage::VERTEX,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("vb: {e}"))?;
    let ib = dev
        .try_create_buffer(&BufferDescriptor::new(
            idata.len() as u64,
            BufferUsage::INDEX,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("ib: {e}"))?;
    dev.try_write_buffer(vb, 0, &vdata)
        .map_err(|e| format!("vb write: {e}"))?;
    dev.try_write_buffer(ib, 0, &idata)
        .map_err(|e| format!("ib write: {e}"))?;

    let rb_hdr = dev
        .try_create_buffer(&BufferDescriptor::new(
            (RES * RES * 8) as u64,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("rb_hdr: {e}"))?;
    let rb_id = dev
        .try_create_buffer(&BufferDescriptor::new(
            (RES * RES * 4) as u64,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("rb_id: {e}"))?;

    let cs = dev
        .try_create_shader_module(&build_cull_kernel().map_err(|e| format!("CS: {e}"))?)
        .map_err(|e| format!("CS create: {e}"))?;
    let vs = dev
        .try_create_shader_module(&build_mrt_vs().map_err(|e| format!("VS: {e}"))?)
        .map_err(|e| format!("VS create: {e}"))?;
    let fs = dev
        .try_create_shader_module(&build_mrt_fs().map_err(|e| format!("FS: {e}"))?)
        .map_err(|e| format!("FS create: {e}"))?;

    let bgl = dev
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
                BindGroupLayoutEntry {
                    binding: 2,
                    descriptor_type: DescriptorType::StorageBuffer,
                    count: 1,
                    visibility: ShaderStage::COMPUTE,
                    flags: BindingFlags::NONE,
                },
            ],
        })
        .map_err(|e| format!("bgl: {e}"))?;
    let bg = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl,
            entries: &[
                BindGroupEntry::Buffer {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: cand_buf,
                    offset: 0,
                    range: 32,
                },
                BindGroupEntry::Buffer {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: ind_buf,
                    offset: 0,
                    range: 80,
                },
                BindGroupEntry::Buffer {
                    binding: 2,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: cnt_buf,
                    offset: 0,
                    range: 16,
                },
            ],
        })
        .map_err(|e| format!("bg: {e}"))?;
    let cpipe = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[bgl],
            push_constant_size: 0,
            shader: cs,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("cpipe: {e}"))?;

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
            format: VertexFormat::Uint32,
            offset: 32,
            shader_location: 2,
        },
    ];
    let vbl = [VertexBufferLayout {
        binding: 0,
        array_stride: 36,
        step_mode: VertexStepMode::Vertex,
        attributes: &vattrs,
    }];
    let rpipe = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[],
            push_constant_size: 0,
            vertex: VertexState {
                module: vs,
                entry_point: "main",
                buffers: &vbl,
            },
            fragment: Some(FragmentState {
                module: fs,
                entry_point: "main",
                targets: &[
                    ColorTargetState::replace(TextureFormat::Rgba16Float),
                    ColorTargetState::replace(TextureFormat::R32Uint),
                ],
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState::depth(
                TextureFormat::Depth32Float,
                true,
                CompareFunction::Greater,
            )),
            cache: None,
        })
        .map_err(|e| format!("rpipe: {e}"))?;

    let mut enc = CommandEncoder::new();
    enc.try_fill_buffer(cnt_buf, 0, 16, 0)
        .map_err(|e| format!("fill cnt: {e}"))?;
    enc.try_fill_buffer(ind_buf, 0, 80, 0)
        .map_err(|e| format!("fill ind: {e}"))?;
    enc.try_memory_barrier(
        PipelineStage::ALL_TRANSFER,
        AccessFlags::TRANSFER_WRITE,
        PipelineStage::COMPUTE_SHADER,
        AccessFlags::SHADER_READ.union(AccessFlags::SHADER_WRITE),
    )
    .map_err(|e| format!("bar0: {e}"))?;
    enc.try_bind_compute_pipeline(cpipe)
        .map_err(|e| format!("bind cs: {e}"))?;
    enc.try_bind_group(0, bg)
        .map_err(|e| format!("bind bg: {e}"))?;
    enc.try_dispatch(1, 1, 1)
        .map_err(|e| format!("dispatch cull: {e}"))?;
    enc.try_memory_barrier(
        PipelineStage::COMPUTE_SHADER,
        AccessFlags::SHADER_WRITE,
        PipelineStage::DRAW_INDIRECT.union(PipelineStage::HOST),
        AccessFlags::INDIRECT_COMMAND_READ.union(AccessFlags::HOST_READ),
    )
    .map_err(|e| format!("bar1: {e}"))?;
    enc.try_texture_barrier(&[
        TextureBarrier::new(
            hdr_tex,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        ),
        TextureBarrier::new(
            id_tex,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        ),
        TextureBarrier::new(
            depth_tex,
            TextureLayout::Undefined,
            TextureLayout::DepthStencilAttachment,
        ),
    ])
    .map_err(|e| format!("tbar1: {e}"))?;

    enc.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[
            ColorAttachment::clear(hdr_view, [0.0, 0.0, 0.0, 0.0]),
            ColorAttachment::clear(id_view, [0.0, 0.0, 0.0, 0.0]),
        ],
        depth_stencil_attachment: Some(DepthStencilAttachment::clear_depth(depth_view, 0.0)),
        render_area: RenderArea::new(RES, RES),
    })
    .map_err(|e| format!("pass begin: {e}"))?;
    enc.try_set_render_pipeline(rpipe)
        .map_err(|e| format!("bind rp: {e}"))?;
    enc.try_set_vertex_buffer(0, vb, 0)
        .map_err(|e| format!("bind vb: {e}"))?;
    enc.try_set_index_buffer(ib, 0, IndexFormat::Uint32)
        .map_err(|e| format!("bind ib: {e}"))?;
    let draw_mode = if dev.capabilities().draw_indirect_count {
        enc.try_draw_indexed_indirect_count(ind_buf, 0, cnt_buf, 0, 4, 20)
            .map_err(|e| format!("draw_indexed_indirect_count: {e}"))?;
        "IndirectCount"
    } else {
        enc.try_draw_indexed_indirect(ind_buf, 0, 2, 20)
            .map_err(|e| format!("draw_indexed_indirect: {e}"))?;
        "IndirectFallback"
    };
    enc.try_end_render_pass()
        .map_err(|e| format!("pass end: {e}"))?;
    enc.try_texture_barrier(&[
        TextureBarrier::new(
            hdr_tex,
            TextureLayout::ColorAttachment,
            TextureLayout::TransferSrc,
        ),
        TextureBarrier::new(
            id_tex,
            TextureLayout::ColorAttachment,
            TextureLayout::TransferSrc,
        ),
    ])
    .map_err(|e| format!("tbar2: {e}"))?;
    enc.try_copy_texture_to_buffer(
        hdr_tex,
        rb_hdr,
        &[BufferTextureCopyRegion::new_2d(RES, RES)],
    )
    .map_err(|e| format!("rb hdr copy: {e}"))?;
    enc.try_copy_texture_to_buffer(id_tex, rb_id, &[BufferTextureCopyRegion::new_2d(RES, RES)])
        .map_err(|e| format!("rb id copy: {e}"))?;
    let cb = enc.try_finish().map_err(|e| format!("finish: {e}"))?;
    let tk = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("submit: {e}"))?;
    if !dev
        .try_wait(tk, 5_000_000_000)
        .map_err(|e| format!("wait: {e}"))?
    {
        return Err(String::from("engine_indirect_mrt タイムアウト"));
    }

    let mut cnt_rb = [0u8; 4];
    dev.try_read_buffer(cnt_buf, 0, &mut cnt_rb)
        .map_err(|e| format!("cnt rb: {e}"))?;
    let culled_count = u32::from_le_bytes(cnt_rb);
    if culled_count != 2 {
        return Err(format!(
            "カリング出力 count 不一致: got={culled_count}, expected=2"
        ));
    }

    let mut hdr_px = vec![0u8; (RES * RES * 8) as usize];
    let mut id_px = vec![0u8; (RES * RES * 4) as usize];
    dev.try_read_buffer(rb_hdr, 0, &mut hdr_px)
        .map_err(|e| format!("hdr rb: {e}"))?;
    dev.try_read_buffer(rb_id, 0, &mut id_px)
        .map_err(|e| format!("id rb: {e}"))?;

    let read_id = |x: usize, y: usize| -> Result<u32, String> {
        let off = y
            .saturating_mul(RES as usize)
            .saturating_add(x)
            .saturating_mul(4);
        let s = id_px
            .get(off..off.saturating_add(4))
            .ok_or_else(|| String::from("id oob"))?;
        let arr = <[u8; 4]>::try_from(s).map_err(|_| String::from("id conv"))?;
        Ok(u32::from_le_bytes(arr))
    };
    let read_hdr_r = |x: usize, y: usize| -> Result<f32, String> {
        let off = y
            .saturating_mul(RES as usize)
            .saturating_add(x)
            .saturating_mul(8);
        let s = hdr_px
            .get(off..off.saturating_add(2))
            .ok_or_else(|| String::from("hdr oob"))?;
        let arr = <[u8; 2]>::try_from(s).map_err(|_| String::from("hdr conv"))?;
        Ok(f16_to_f32(u16::from_le_bytes(arr)))
    };

    // (30,30): Reverse-Z で z=0.8 (ID=202, HDR R=2.5) が z=0.3 (ID=101) に勝つ
    let id_ov = read_id(30, 30)?;
    let hdr_ov = read_hdr_r(30, 30)?;
    if id_ov != 202 || (hdr_ov - 2.5).abs() > 0.01 {
        return Err(format!(
            "Reverse-Z 重なり不一致 (30,30): id={id_ov}, hdr_r={hdr_ov}"
        ));
    }
    // (16,16): 遠オブジェクトのみ (ID=101, HDR R=1.25)
    let id_far = read_id(16, 16)?;
    let hdr_far = read_hdr_r(16, 16)?;
    if id_far != 101 || (hdr_far - 1.25).abs() > 0.01 {
        return Err(format!(
            "遠オブジェクト不一致 (16,16): id={id_far}, hdr_r={hdr_far}"
        ));
    }
    // (48,16) / (16,48): カリング除外領域はクリア値 0 のまま
    if read_id(48, 16)? != 0 || read_id(16, 48)? != 0 {
        return Err(String::from("カリング除外オブジェクトが描画されています"));
    }

    let _ = dev.try_destroy_render_pipeline(rpipe);
    let _ = dev.try_destroy_compute_pipeline(cpipe);
    let _ = dev.try_destroy_bind_group(bg);
    let _ = dev.try_destroy_bind_group_layout(bgl);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_shader_module(cs);
    let _ = dev.try_destroy_buffer(rb_id);
    let _ = dev.try_destroy_buffer(rb_hdr);
    let _ = dev.try_destroy_buffer(ib);
    let _ = dev.try_destroy_buffer(vb);
    let _ = dev.try_destroy_buffer(cnt_buf);
    let _ = dev.try_destroy_buffer(ind_buf);
    let _ = dev.try_destroy_buffer(cand_buf);
    let _ = dev.try_destroy_texture_view(depth_view);
    let _ = dev.try_destroy_texture_view(id_view);
    let _ = dev.try_destroy_texture_view(hdr_view);
    let _ = dev.try_destroy_texture(depth_tex);
    let _ = dev.try_destroy_texture(id_tex);
    let _ = dev.try_destroy_texture(hdr_tex);
    let _ = dev.try_collect_garbage();

    Ok(format!(
        "Cull=2/4, {draw_mode}, HDR R={hdr_ov:.2}, Flat ID=202/101"
    ))
}
