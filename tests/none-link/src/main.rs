#![no_std]
#![no_main]
#![forbid(unsafe_code)]

extern crate alloc;

use core::hint::black_box;
use dotrs::System::Numerics::{Matrix4x4, Vector4};
use dotrs_gpu::spirv::{SpirvBuilder, verify_words};
use dotrs_gpu::{
    BackendPreference, BareMetalGpuDriver, BufferDescriptor, BufferUsage, CommandEncoder,
    DeviceDescriptor, Instance, InstanceDescriptor, MemoryLocation, QueueRole,
    try_register_gpu_driver,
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
            BufferUsage::STORAGE.union(BufferUsage::COPY_DST),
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

    if black_box(score) >= 4 { 0 } else { 1 }
}

dotrs::entry!(none_main);
