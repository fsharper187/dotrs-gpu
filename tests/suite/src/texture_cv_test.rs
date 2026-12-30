use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingFlags, BufferDescriptor, BufferTextureCopyRegion, BufferUsage, ColorAttachment,
    ColorTargetState, CommandEncoder, ComputePipelineDescriptor, DescriptorType, Device,
    FragmentState, MemoryLocation, PrimitiveState, QueueRole, RenderArea, RenderPassDescriptor,
    RenderPipelineDescriptor, SamplerDescriptor, ShaderStage, TextureAspect, TextureBarrier,
    TextureDescriptor, TextureFormat, TextureLayout, TextureUsage, VertexState,
};

use crate::texture_cv_shaders::{
    build_array_sample_cs, build_copy_fs, build_cv_sad_cs, build_fullscreen_vs,
    build_storage_gen_cs,
};

/// 実証テスト ③: `D2Array` 複数 Mip 明示 LOD 選択 ＋ `StorageImage` 生成 → Compute SAD テンプレート探索 → Fragment 合成
pub fn run_texture_array_mip_storage_cv(dev: &Device) -> Result<String, String> {
    // Part A: D2Array (16x16, 3 layers x 2 mips)
    let arr_desc = TextureDescriptor::new_2d_array(
        16,
        16,
        3,
        TextureFormat::Rgba8Unorm,
        TextureUsage::COPY_DST.union(TextureUsage::TEXTURE_BINDING),
    )
    .with_mip_level_count(2);
    let (arr_tex, arr_view) = dev
        .try_create_texture_with_view(&arr_desc)
        .map_err(|e| format!("arr_tex: {e}"))?;
    let sampler = dev
        .try_create_sampler(&SamplerDescriptor::new_nearest())
        .map_err(|e| format!("sampler: {e}"))?;

    let colors: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
    ];
    let mut upload_bytes = Vec::new();
    let mut regions = Vec::new();
    for (ci, &col) in colors.iter().enumerate() {
        let layer = (ci / 2) as u32;
        let mip = (ci % 2) as u32;
        let dim = if mip == 0 { 16u32 } else { 8u32 };
        let off = upload_bytes.len() as u64;
        for _ in 0..(dim * dim) {
            upload_bytes.extend_from_slice(&col);
        }
        regions.push(BufferTextureCopyRegion {
            buffer_offset: off,
            bytes_per_row: 0,
            rows_per_image: 0,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
            texture_offset: (0, 0, 0),
            texture_extent: (dim, dim, 1),
            aspect: TextureAspect::Auto,
        });
    }
    let up_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            upload_bytes.len() as u64,
            BufferUsage::COPY_SRC,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("up_buf: {e}"))?;
    dev.try_write_buffer(up_buf, 0, &upload_bytes)
        .map_err(|e| format!("up write: {e}"))?;
    let arr_out = dev
        .try_create_buffer(&BufferDescriptor::new(
            6 * 16,
            BufferUsage::STORAGE,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("arr_out: {e}"))?;

    let cs_arr = dev
        .try_create_shader_module(&build_array_sample_cs().map_err(|e| format!("cs_arr: {e}"))?)
        .map_err(|e| format!("cs_arr mod: {e}"))?;
    let bgl_arr = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    descriptor_type: DescriptorType::SampledImage,
                    count: 1,
                    visibility: ShaderStage::COMPUTE,
                    flags: BindingFlags::NONE,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    descriptor_type: DescriptorType::Sampler,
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
        .map_err(|e| format!("bgl_arr: {e}"))?;
    let bg_arr = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl_arr,
            entries: &[
                BindGroupEntry::SampledTexture {
                    binding: 0,
                    view: arr_view,
                    layout: TextureLayout::ShaderReadOnly,
                },
                BindGroupEntry::Sampler {
                    binding: 1,
                    sampler,
                },
                BindGroupEntry::Buffer {
                    binding: 2,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: arr_out,
                    offset: 0,
                    range: 96,
                },
            ],
        })
        .map_err(|e| format!("bg_arr: {e}"))?;
    let pipe_arr = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[bgl_arr],
            push_constant_size: 0,
            shader: cs_arr,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("pipe_arr: {e}"))?;

    let mut enc = CommandEncoder::new();
    enc.try_texture_barrier(&[TextureBarrier::new(
        arr_tex,
        TextureLayout::Undefined,
        TextureLayout::TransferDst,
    )])
    .map_err(|e| format!("arr bar1: {e}"))?;
    enc.try_copy_buffer_to_texture(up_buf, arr_tex, &regions)
        .map_err(|e| format!("arr upload: {e}"))?;
    enc.try_texture_barrier(&[TextureBarrier::new(
        arr_tex,
        TextureLayout::TransferDst,
        TextureLayout::ShaderReadOnly,
    )])
    .map_err(|e| format!("arr bar2: {e}"))?;
    enc.try_bind_compute_pipeline(pipe_arr)
        .map_err(|e| format!("arr bind: {e}"))?;
    enc.try_bind_group(0, bg_arr)
        .map_err(|e| format!("arr bg: {e}"))?;
    enc.try_dispatch(1, 1, 1)
        .map_err(|e| format!("arr disp: {e}"))?;
    let cb = enc.try_finish().map_err(|e| format!("arr fin: {e}"))?;
    let tk = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("arr sub: {e}"))?;
    let _ = dev.try_wait(tk, 5_000_000_000);

    let mut rb = vec![0u8; 96];
    dev.try_read_buffer(arr_out, 0, &mut rb)
        .map_err(|e| format!("arr rb: {e}"))?;
    for (ci, &exp) in colors.iter().enumerate() {
        for ch in 0..4usize {
            let off = ci.saturating_mul(16).saturating_add(ch.saturating_mul(4));
            let s = rb
                .get(off..off.saturating_add(4))
                .ok_or_else(|| String::from("arr oob"))?;
            let f = f32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| String::from("conv"))?);
            let e = exp.get(ch).copied().unwrap_or(0) as f32 / 255.0;
            if (f - e).abs() > 1e-4 {
                return Err(format!(
                    "D2Array(layer={},mip={}) ch={ch} 不一致: got={f} exp={e}",
                    ci / 2,
                    ci % 2
                ));
            }
        }
    }

    // Part B: StorageImage 生成 -> General->ShaderReadOnly -> Compute SAD -> Fragment 合成
    const CV_RES: u32 = 32;
    let (cv_tex, cv_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            CV_RES,
            CV_RES,
            TextureFormat::Rgba8Unorm,
            TextureUsage::STORAGE_BINDING.union(TextureUsage::TEXTURE_BINDING),
        ))
        .map_err(|e| format!("cv_tex: {e}"))?;
    let (out_tex, out_view) = dev
        .try_create_texture_with_view(&TextureDescriptor::new_2d(
            CV_RES,
            CV_RES,
            TextureFormat::Rgba8Unorm,
            TextureUsage::RENDER_ATTACHMENT.union(TextureUsage::COPY_SRC),
        ))
        .map_err(|e| format!("out_tex: {e}"))?;
    let score_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            (29 * 29 * 4) as u64,
            BufferUsage::STORAGE,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("score_buf: {e}"))?;
    let rb_out = dev
        .try_create_buffer(&BufferDescriptor::new(
            (CV_RES * CV_RES * 4) as u64,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("rb_out: {e}"))?;

    let cs_gen = dev
        .try_create_shader_module(&build_storage_gen_cs().map_err(|e| format!("cs_gen: {e}"))?)
        .map_err(|e| format!("cs_gen mod: {e}"))?;
    let cs_sad = dev
        .try_create_shader_module(&build_cv_sad_cs().map_err(|e| format!("cs_sad: {e}"))?)
        .map_err(|e| format!("cs_sad mod: {e}"))?;
    let vs = dev
        .try_create_shader_module(&build_fullscreen_vs().map_err(|e| format!("vs: {e}"))?)
        .map_err(|e| format!("vs mod: {e}"))?;
    let fs = dev
        .try_create_shader_module(&build_copy_fs().map_err(|e| format!("fs: {e}"))?)
        .map_err(|e| format!("fs mod: {e}"))?;

    let bgl_gen = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                descriptor_type: DescriptorType::StorageImage,
                count: 1,
                visibility: ShaderStage::COMPUTE,
                flags: BindingFlags::NONE,
            }],
        })
        .map_err(|e| format!("bgl_gen: {e}"))?;
    let bg_gen = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl_gen,
            entries: &[BindGroupEntry::StorageTexture {
                binding: 0,
                view: cv_view,
            }],
        })
        .map_err(|e| format!("bg_gen: {e}"))?;
    let pipe_gen = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[bgl_gen],
            push_constant_size: 0,
            shader: cs_gen,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("pipe_gen: {e}"))?;

    let bgl_sad = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    descriptor_type: DescriptorType::SampledImage,
                    count: 1,
                    visibility: ShaderStage::COMPUTE.union(ShaderStage::FRAGMENT),
                    flags: BindingFlags::NONE,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    descriptor_type: DescriptorType::Sampler,
                    count: 1,
                    visibility: ShaderStage::COMPUTE.union(ShaderStage::FRAGMENT),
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
        .map_err(|e| format!("bgl_sad: {e}"))?;
    let bg_sad = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout: bgl_sad,
            entries: &[
                BindGroupEntry::SampledTexture {
                    binding: 0,
                    view: cv_view,
                    layout: TextureLayout::ShaderReadOnly,
                },
                BindGroupEntry::Sampler {
                    binding: 1,
                    sampler,
                },
                BindGroupEntry::Buffer {
                    binding: 2,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: score_buf,
                    offset: 0,
                    range: (29 * 29 * 4) as u64,
                },
            ],
        })
        .map_err(|e| format!("bg_sad: {e}"))?;
    let pipe_sad = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[bgl_sad],
            push_constant_size: 0,
            shader: cs_sad,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("pipe_sad: {e}"))?;
    let rpipe = dev
        .try_create_render_pipeline(&RenderPipelineDescriptor {
            layouts: &[bgl_sad],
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

    let mut enc2 = CommandEncoder::new();
    enc2.try_texture_barrier(&[
        TextureBarrier::new(cv_tex, TextureLayout::Undefined, TextureLayout::General),
        TextureBarrier::new(
            out_tex,
            TextureLayout::Undefined,
            TextureLayout::ColorAttachment,
        ),
    ])
    .map_err(|e| format!("cv bar1: {e}"))?;
    enc2.try_bind_compute_pipeline(pipe_gen)
        .map_err(|e| format!("gen pipe: {e}"))?;
    enc2.try_bind_group(0, bg_gen)
        .map_err(|e| format!("gen bg: {e}"))?;
    enc2.try_dispatch(4, 4, 1)
        .map_err(|e| format!("gen disp: {e}"))?;
    enc2.try_texture_barrier(&[TextureBarrier::new(
        cv_tex,
        TextureLayout::General,
        TextureLayout::ShaderReadOnly,
    )])
    .map_err(|e| format!("cv bar2: {e}"))?;
    enc2.try_bind_compute_pipeline(pipe_sad)
        .map_err(|e| format!("sad pipe: {e}"))?;
    enc2.try_bind_group(0, bg_sad)
        .map_err(|e| format!("sad bg: {e}"))?;
    enc2.try_dispatch(4, 4, 1)
        .map_err(|e| format!("sad disp: {e}"))?;
    enc2.try_begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[ColorAttachment::clear(out_view, [0.0, 0.0, 0.0, 1.0])],
        depth_stencil_attachment: None,
        render_area: RenderArea::new(CV_RES, CV_RES),
    })
    .map_err(|e| format!("cv pass: {e}"))?;
    enc2.try_set_render_pipeline(rpipe)
        .map_err(|e| format!("cv rp: {e}"))?;
    enc2.try_set_bind_group(0, bg_sad)
        .map_err(|e| format!("cv rbg: {e}"))?;
    enc2.try_draw(3, 1, 0, 0)
        .map_err(|e| format!("cv draw: {e}"))?;
    enc2.try_end_render_pass()
        .map_err(|e| format!("cv end: {e}"))?;
    enc2.try_texture_barrier(&[TextureBarrier::new(
        out_tex,
        TextureLayout::ColorAttachment,
        TextureLayout::TransferSrc,
    )])
    .map_err(|e| format!("cv bar3: {e}"))?;
    enc2.try_copy_texture_to_buffer(
        out_tex,
        rb_out,
        &[BufferTextureCopyRegion::new_2d(CV_RES, CV_RES)],
    )
    .map_err(|e| format!("cv rb copy: {e}"))?;
    let cb2 = enc2.try_finish().map_err(|e| format!("cv fin: {e}"))?;
    let tk2 = dev
        .try_submit(QueueRole::Unified, &cb2)
        .map_err(|e| format!("cv sub: {e}"))?;
    let _ = dev.try_wait(tk2, 5_000_000_000);

    let mut scores = vec![0u8; 29 * 29 * 4];
    dev.try_read_buffer(score_buf, 0, &mut scores)
        .map_err(|e| format!("scores rb: {e}"))?;
    let mut best_sad = f32::MAX;
    let mut best_xy = (0usize, 0usize);
    for y in 0..29usize {
        for x in 0..29usize {
            let off = y.saturating_mul(29).saturating_add(x).saturating_mul(4);
            let s = scores
                .get(off..off.saturating_add(4))
                .ok_or_else(|| String::from("score oob"))?;
            let val = f32::from_le_bytes(<[u8; 4]>::try_from(s).map_err(|_| String::from("conv"))?);
            if val < best_sad {
                best_sad = val;
                best_xy = (x, y);
            }
        }
    }
    if best_xy != (19, 11) || best_sad > 1e-4 {
        return Err(format!(
            "CV SAD 一致座標不一致: best={best_xy:?}, sad={best_sad}"
        ));
    }

    let mut out_px = vec![0u8; (CV_RES * CV_RES * 4) as usize];
    dev.try_read_buffer(rb_out, 0, &mut out_px)
        .map_err(|e| format!("out_px rb: {e}"))?;
    let off_hit = (12usize.saturating_mul(CV_RES as usize).saturating_add(20)).saturating_mul(4);
    if out_px.get(off_hit..off_hit.saturating_add(4)) != Some(&[255, 0, 0, 255]) {
        return Err(format!(
            "Fragment 合成結果不一致 (20,12): {:?}",
            out_px.get(off_hit..off_hit.saturating_add(4))
        ));
    }

    let _ = dev.try_destroy_render_pipeline(rpipe);
    let _ = dev.try_destroy_compute_pipeline(pipe_sad);
    let _ = dev.try_destroy_compute_pipeline(pipe_gen);
    let _ = dev.try_destroy_compute_pipeline(pipe_arr);
    let _ = dev.try_destroy_bind_group(bg_sad);
    let _ = dev.try_destroy_bind_group(bg_gen);
    let _ = dev.try_destroy_bind_group(bg_arr);
    let _ = dev.try_destroy_bind_group_layout(bgl_sad);
    let _ = dev.try_destroy_bind_group_layout(bgl_gen);
    let _ = dev.try_destroy_bind_group_layout(bgl_arr);
    let _ = dev.try_destroy_shader_module(fs);
    let _ = dev.try_destroy_shader_module(vs);
    let _ = dev.try_destroy_shader_module(cs_sad);
    let _ = dev.try_destroy_shader_module(cs_gen);
    let _ = dev.try_destroy_shader_module(cs_arr);
    let _ = dev.try_destroy_sampler(sampler);
    let _ = dev.try_destroy_texture_view(out_view);
    let _ = dev.try_destroy_texture_view(cv_view);
    let _ = dev.try_destroy_texture_view(arr_view);
    let _ = dev.try_destroy_texture(out_tex);
    let _ = dev.try_destroy_texture(cv_tex);
    let _ = dev.try_destroy_texture(arr_tex);
    let _ = dev.try_destroy_buffer(rb_out);
    let _ = dev.try_destroy_buffer(score_buf);
    let _ = dev.try_destroy_buffer(arr_out);
    let _ = dev.try_destroy_buffer(up_buf);
    let _ = dev.try_collect_garbage();

    Ok(format!(
        "D2Array 6/6完全一致, CV SAD=(19,11) err={best_sad:.4}"
    ))
}
