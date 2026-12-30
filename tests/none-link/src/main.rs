#![no_std]
#![no_main]
#![forbid(unsafe_code)]

extern crate alloc;

use core::hint::black_box;
use dotrs::System::Numerics::{Matrix4x4, Vector4};
use dotrs_gpu::spirv::{
    BuiltIn, Decoration, Dim, ExecutionModel, ImageFormat, SpirvBuilder, StorageClass, verify_words,
};
use dotrs_gpu::{
    AcquireOutcome, BackendPreference, BareMetalGpuDriver, BindlessTableDescriptor,
    BufferDescriptor, BufferTextureCopyRegion, BufferUsage, ColorAttachment, ColorTargetState,
    CommandEncoder, DeviceDescriptor, ExternalMemoryHandleKind, FragmentState, Instance,
    InstanceDescriptor, MemoryLocation, PipelineCacheDescriptor, PipelineCacheLoadStatus,
    PresentOutcome, PrimitiveState, QueueRole, ReconfigureOutcome, RenderArea,
    RenderPassDescriptor, RenderPipelineDescriptor, SamplerDescriptor, SurfaceDescriptor,
    SurfaceHandle, SwapchainDescriptor, TextureBarrier, TextureDescriptor, TextureFormat,
    TextureLayout, TextureUsage, TransferBatch, VertexState, Viewport, try_register_gpu_driver,
};
use dotrs_gpu_pal::{PalError, PalErrorKind, PalResult};

struct DummyDriver;

impl BareMetalGpuDriver for DummyDriver {
    fn adapter_name(&self) -> &str {
        "none-link-dummy-gpu"
    }

    fn create_buffer(&self, _size: u64, _usage: u32) -> PalResult<u64> {
        Ok(1)
    }

    fn destroy_buffer(&self, _handle: u64) -> PalResult<()> {
        Ok(())
    }

    fn write_buffer(&self, _handle: u64, _offset: u64, _data: &[u8]) -> PalResult<()> {
        Ok(())
    }

    fn read_buffer(&self, _handle: u64, _offset: u64, out: &mut [u8]) -> PalResult<()> {
        for b in out.iter_mut() {
            *b = 0x5A;
        }
        Ok(())
    }

    fn create_shader(&self, _words: &[u32]) -> PalResult<u64> {
        Ok(2)
    }

    fn destroy_shader(&self, _handle: u64) -> PalResult<()> {
        Ok(())
    }

    fn submit_compute(
        &self,
        _shader: u64,
        _buffers: &[u64],
        _push_constants: &[u8],
        _groups: [u32; 3],
    ) -> PalResult<u64> {
        Ok(1)
    }

    fn wait_ticket(&self, _ticket: u64) -> PalResult<()> {
        Ok(())
    }
}

static DUMMY_DRIVER: DummyDriver = DummyDriver;

fn build_min_vertex_shader() -> Option<alloc::vec::Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let v4_ty = b.type_vec4();
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4_ty);
    let pos_var = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(pos_var, Decoration::BuiltIn, &[BuiltIn::Position as u32]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_f32(0.0);
    let c1 = b.const_f32(1.0);
    let pos = b.const_composite(v4_ty, &[c0, c0, c0, c1]);
    b.store(pos_var, pos);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex().ok()
}

fn build_min_fragment_shader() -> Option<alloc::vec::Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let f32_ty = b.type_f32();
    let v2_ty = b.type_vec2();
    let v4_ty = b.type_vec4();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 1, ImageFormat::Unknown);
    let tex_arr = b.bindless_texture_array(img_ty, 4, false, 0, 0);
    let samp_arr = b.bindless_sampler_array(2, false, 0, 1);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4_ty);
    let col_var = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(col_var, Decoration::Location, &[0]);
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_f32(0.0);
    let c05 = b.const_f32(0.5);
    let uv = b.const_composite(v2_ty, &[c05, c05]);
    let idx0 = b.const_u32(0);
    let _sampled =
        b.sample_bindless_texture_lod(v4_ty, img_ty, tex_arr, idx0, samp_arr, idx0, uv, c0, true);
    let c1 = b.const_f32(1.0);
    let col = b.const_composite(v4_ty, &[c1, c0, c0, c1]);
    b.store(col_var, col);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment().ok()
}

fn none_main() -> i32 {
    let mut score = 0usize;

    let mut builder = SpirvBuilder::new();
    let void_ty = builder.type_void();
    let fn_ty = builder.type_function(void_ty, &[]);
    let (fid, _) = builder.begin_function(void_ty, fn_ty);
    builder.ret();
    builder.end_function();
    builder.set_entry_point("main", fid, [64, 1, 1]);
    if let Ok(words) = builder.finish_compute()
        && verify_words(&words).is_ok()
    {
        score = score.saturating_add(1);
    }

    let v = Vector4::new(
        black_box(1.0),
        black_box(2.0),
        black_box(3.0),
        black_box(1.0),
    );
    let m = Matrix4x4::create_translation_xyz(black_box(4.0), black_box(5.0), black_box(6.0));
    let out = v.transform_mat4x4(m);
    if out.x > 0.0 {
        score = score.saturating_add(1);
    }

    if let Ok(inst) = Instance::try_create(
        &InstanceDescriptor::new("none-mock").with_backend(BackendPreference::Mock),
    ) && let Ok(dev) = inst.try_create_device(&DeviceDescriptor::new())
        && let Ok(buf) = dev.try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::STORAGE
                .union(BufferUsage::COPY_SRC)
                .union(BufferUsage::COPY_DST),
            MemoryLocation::CpuToGpu,
        ))
        && dev.try_write_buffer(buf, 0, &[1, 2, 3, 4]).is_ok()
    {
        let mut enc = CommandEncoder::new();
        let _ = enc.try_fill_buffer(buf, 0, 16, 0x1122_3344);
        if let Ok(cb) = enc.try_finish()
            && dev.try_submit(QueueRole::Unified, &cb).is_ok()
        {
            score = score.saturating_add(1);
        }

        // v1.0 PipelineCache（48B 自己検証封筒直列化・再ロード・破損フォールバック）
        let mut pcache_opt = None;
        if let Ok((pc, PipelineCacheLoadStatus::ColdEmpty)) =
            dev.try_create_pipeline_cache(&PipelineCacheDescriptor::new())
            && let Ok(blob) = dev.try_serialize_pipeline_cache(pc)
            && blob.len() >= dotrs_gpu::PIPELINE_CACHE_ENVELOPE_SIZE
            && let Ok((pc2, PipelineCacheLoadStatus::WarmLoaded { .. })) = dev
                .try_create_pipeline_cache(&PipelineCacheDescriptor::new().with_initial_data(&blob))
            && let Ok((_, PipelineCacheLoadStatus::ColdFallback(_))) = dev
                .try_create_pipeline_cache(
                    &PipelineCacheDescriptor::new().with_initial_data(&[0xAA; 16]),
                )
        {
            let _ = dev.try_merge_pipeline_caches(pc2, &[pc]);
            pcache_opt = Some(pc2);
            score = score.saturating_add(1);
        }

        // v0.2/v1.0 Graphics / Texture / Bindless / TransferBatch カバレッジ（+soft-float 監査対象）
        if let (Some(vs_spv), Some(fs_spv)) =
            (build_min_vertex_shader(), build_min_fragment_shader())
            && verify_words(&vs_spv).is_ok()
            && verify_words(&fs_spv).is_ok()
            && let (Ok(vs), Ok(fs)) = (
                dev.try_create_shader_module(&vs_spv),
                dev.try_create_shader_module(&fs_spv),
            )
            && let Ok((tex, view)) = dev.try_create_texture_with_view(&TextureDescriptor::new_2d(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureUsage::COPY_SRC
                    .union(TextureUsage::COPY_DST)
                    .union(TextureUsage::TEXTURE_BINDING)
                    .union(TextureUsage::RENDER_ATTACHMENT),
            ))
            && let Ok(samp) = dev.try_create_sampler(&SamplerDescriptor::new_nearest())
            && let Ok(table) =
                dev.try_create_bindless_table(&BindlessTableDescriptor::new(4, 2, 0, 0))
            && let Ok(bt_layout) = dev.try_bindless_table_layout(table)
            && let Ok(slot0) = dev.try_allocate_bindless_sampled_texture(
                table,
                view,
                TextureLayout::ShaderReadOnly,
            )
            && dev.try_allocate_bindless_sampler(table, samp).is_ok()
            && let Ok(pipe) = dev.try_create_render_pipeline(&RenderPipelineDescriptor {
                layouts: &[bt_layout],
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
                cache: pcache_opt,
            })
        {
            let mut batch = TransferBatch::new();
            let _ = batch.try_write_buffer(buf, 0, &[9, 8, 7, 6]);
            let _ = batch.try_write_texture(
                tex,
                BufferTextureCopyRegion::new_2d(4, 4),
                TextureLayout::Undefined,
                TextureLayout::TransferDst,
                &[0u8; 64],
            );
            let tk_tr = dev
                .try_submit_transfer_batch(&batch, QueueRole::DedicatedTransfer, &[])
                .unwrap_or_default();

            let mut genc = CommandEncoder::new();
            let _ = genc.try_texture_barrier(&[TextureBarrier::new(
                tex,
                TextureLayout::TransferDst,
                TextureLayout::ColorAttachment,
            )]);
            let _ = genc.try_begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[ColorAttachment::clear(view, [1.0, 0.0, 0.0, 1.0])],
                depth_stencil_attachment: None,
                render_area: RenderArea::new(4, 4),
            });
            let _ = genc.try_set_viewport(Viewport::new(0.0, 0.0, 4.0, 4.0));
            let _ = genc.try_set_render_pipeline(pipe);
            let _ = genc.try_set_bindless_table(0, table);
            let _ = genc.try_draw(3, 1, 0, 0);
            let _ = genc.try_end_render_pass();
            let _ = genc.try_texture_barrier(&[TextureBarrier::new(
                tex,
                TextureLayout::ColorAttachment,
                TextureLayout::TransferSrc,
            )]);
            let _ =
                genc.try_copy_texture_to_buffer(tex, buf, &[BufferTextureCopyRegion::new_2d(4, 4)]);
            if dev
                .try_submit_on_queue(QueueRole::Unified, genc, &[tk_tr])
                .is_ok()
            {
                let mut rb = [0u8; 4];
                if dev.try_read_buffer(buf, 0, &mut rb).is_ok() && rb == [255, 0, 0, 255] {
                    score = score.saturating_add(1);
                }
            }
            let _ = dev.try_clear_bindless_sampled_texture_slot(table, slot0);
            let _ = dev.try_destroy_bindless_table(table);
        }

        // v1.0 ExternalMemory Mock 往復 + try_resource_stats カバレッジ
        let em_desc = BufferDescriptor::new(
            64,
            BufferUsage::STORAGE.union(BufferUsage::COPY_SRC),
            MemoryLocation::CpuToGpu,
        );
        if let Ok(eb) =
            dev.try_create_exportable_buffer(&em_desc, ExternalMemoryHandleKind::BareMetalShared)
            && let Ok(eh) =
                dev.try_export_buffer_memory(eb, ExternalMemoryHandleKind::BareMetalShared)
            && let Ok(ib) = dev.try_import_external_buffer(&em_desc, eh)
            && dev
                .try_write_buffer(eb, 0, &[0xDE, 0xAD, 0xBE, 0xEF])
                .is_ok()
        {
            let mut rb = [0u8; 4];
            if dev.try_read_buffer(ib, 0, &mut rb).is_ok()
                && rb == [0xDE, 0xAD, 0xBE, 0xEF]
                && dev.try_resource_stats().is_ok()
            {
                score = score.saturating_add(1);
            }
            let _ = dev.try_release_exported_external_handle(eh);
        }

        // v0.3 Surface / Swapchain カバレッジ（+soft-float 監査対象）
        if let Ok(surf) =
            inst.try_create_surface(&SurfaceDescriptor::new(SurfaceHandle::BareMetal {
                display_id: 0,
                framebuffer_token: 1,
            }))
            && let Ok(caps) = dev.try_surface_capabilities(surf)
            && !caps.formats.is_empty()
            && let Ok(sc) = dev.try_create_swapchain(&SwapchainDescriptor::new(surf, 64, 64))
            && let Ok(AcquireOutcome::Acquired(frame)) = dev.try_acquire_next_frame(sc, 0)
        {
            let mut senc = CommandEncoder::new();
            let _ = senc.try_texture_barrier(&[TextureBarrier::new(
                frame.texture,
                TextureLayout::Undefined,
                TextureLayout::ColorAttachment,
            )]);
            let _ = senc.try_begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[ColorAttachment::clear(frame.view, [0.0, 1.0, 0.0, 1.0])],
                depth_stencil_attachment: None,
                render_area: RenderArea::new(frame.width, frame.height),
            });
            let _ = senc.try_end_render_pass();
            let _ = senc.try_texture_barrier(&[TextureBarrier::new(
                frame.texture,
                TextureLayout::ColorAttachment,
                TextureLayout::PresentSrc,
            )]);
            if let Ok((_, PresentOutcome::Presented)) = dev.try_submit_and_present(senc, &frame)
                && matches!(
                    dev.try_reconfigure_swapchain(sc, 0, 0),
                    Ok(ReconfigureOutcome::Minimized)
                )
                && matches!(
                    dev.try_reconfigure_swapchain(sc, 128, 64),
                    Ok(ReconfigureOutcome::Ready {
                        width: 128,
                        height: 64,
                        ..
                    })
                )
                && dev.try_destroy_swapchain(sc).is_ok()
                && inst.try_destroy_surface(surf).is_ok()
            {
                score = score.saturating_add(1);
            }
        }
    }

    if try_register_gpu_driver(&DUMMY_DRIVER).is_ok()
        && let Ok(inst) = Instance::try_create(
            &InstanceDescriptor::new("none-bm").with_backend(BackendPreference::BareMetal),
        )
        && let Ok(dev) = inst.try_create_device(&DeviceDescriptor::new())
        && dev.adapter_info().name == "none-link-dummy-gpu"
    {
        score = score.saturating_add(1);
    }

    let err_probe = PalError::new(PalErrorKind::UnsupportedPlatform, "probe");
    if err_probe.kind() == PalErrorKind::UnsupportedPlatform {
        score = score.saturating_add(1);
    }

    if black_box(score) >= 9 { 0 } else { 1 }
}

dotrs::entry!(none_main);
