#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use core::hint::black_box;
use dotrs::System::Numerics::{Matrix4x4, Vector4};
use dotrs_gpu::spirv::{SpirvBuilder, parse_and_verify_bytes, verify_words};
use dotrs_gpu::{
    BackendPreference, BufferDescriptor, BufferUsage, DeviceDescriptor, Instance,
    InstanceDescriptor, MemoryLocation,
};

#[used]
static LINK_ANCHOR: extern "C" fn(usize) -> usize = dotrs_gpu_pal::dotrs_gpu_cdylib_probe_anchor;

#[panic_handler]
fn probe_panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [1, 1, 1]);
    if let Ok(words) = b.finish_compute() {
        let _ = black_box(verify_words(&words));
    }
    let _ = black_box(parse_and_verify_bytes(&[]));
    let _ = black_box(Vector4::UNIT_X.transform_mat4x4(Matrix4x4::IDENTITY));

    let mock_desc = InstanceDescriptor::new("link-probe").with_backend(BackendPreference::Mock);
    if let Ok(inst) = Instance::try_create(&mock_desc)
        && let Ok(dev) = inst.try_create_device(&DeviceDescriptor::new())
    {
        let bdesc = BufferDescriptor::new(
            256,
            BufferUsage::STORAGE.union(BufferUsage::SHADER_DEVICE_ADDRESS),
            MemoryLocation::CpuToGpu,
        );
        if let Ok(buf) = dev.try_create_buffer(&bdesc) {
            let _ = black_box(dev.try_write_buffer(buf, 0, &[1, 2, 3, 4]));
            let _ = black_box(dev.try_buffer_device_address(buf));
            let _ = black_box(dev.try_destroy_buffer(buf));
        }
    }

    let vk_desc = InstanceDescriptor::new("link-probe")
        .with_backend(BackendPreference::Vulkan)
        .with_vulkan_loader_path("__dotrs_nonexistent_vulkan_loader__");
    let _ = black_box(Instance::try_create(&vk_desc));

    let _ = black_box(LINK_ANCHOR(32));
    dotrs::runtime::exit_process(101)
}
