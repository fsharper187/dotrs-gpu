#![no_std]
#![no_main]
#![forbid(unsafe_code)]
#![windows_subsystem = "console"]

extern crate alloc;

mod engine_indirect_mrt_test;
mod gpgpu_tests;
mod graphics_safety_test;
mod gui_early_z_test;
mod safety_tests;
mod sha256_shader;
mod swapchain_safety_mock_test;
mod swapchain_wsi_test;
mod texture_cv_shaders;
mod texture_cv_test;
mod xform_shader;

use alloc::format;
use dotrs::System::Console;
use dotrs_gpu::{BackendPreference, DeviceDescriptor, Instance, InstanceDescriptor, QueueRole};

fn suite_main() -> i32 {
    let mut pass = 0usize;
    let mut fail = 0usize;

    let mut record = |name: &str, res: Result<(), alloc::string::String>| match res {
        Ok(()) => {
            pass = pass.saturating_add(1);
            Console::write_line(&format!("PASS: {name}"));
        }
        Err(msg) => {
            fail = fail.saturating_add(1);
            Console::write_line(&format!("FAIL: {name} -> {msg}"));
        }
    };

    record(
        "ドライバ不在縮退 (LoaderNotFound)",
        safety_tests::test_missing_loader_degradation(),
    );
    record(
        "SPIR-V 検証ローダ異常系 7 ケース拒絶",
        safety_tests::test_spirv_verifier_rejections(),
    );
    record(
        "MockBackend ＆ BareMetalGpuDriver VTable",
        safety_tests::test_mock_and_bare_metal(),
    );

    let inst = match Instance::try_create(
        &InstanceDescriptor::new("dotrs-gpu-suite").with_backend(BackendPreference::Vulkan),
    ) {
        Ok(i) => i,
        Err(e) => {
            Console::write_line(&format!("FAIL: Vulkan 1.3 インスタンス作成 -> {e}"));
            return 1;
        }
    };
    let dev = match inst.try_create_device(&DeviceDescriptor::new()) {
        Ok(d) => d,
        Err(e) => {
            Console::write_line(&format!("FAIL: Vulkan 1.3 デバイス作成 -> {e}"));
            return 1;
        }
    };
    let ai = dev.adapter_info();
    Console::write_line(&format!(
        "ADAPTER: {} | API {}.{}.{} | Driver={} ({}) | Kind={:?}",
        ai.name,
        ai.api_version_major,
        ai.api_version_minor,
        ai.api_version_patch,
        ai.driver_name,
        ai.driver_info,
        ai.kind
    ));
    Console::write_line(&format!(
        "QUEUES: Unified={} AsyncCompute={} Transfer={} | int64={} subgroup={} bda={} sync2={} timeline={}",
        dev.queue_family_index(QueueRole::Unified),
        dev.queue_family_index(QueueRole::AsyncCompute),
        dev.queue_family_index(QueueRole::DedicatedTransfer),
        dev.capabilities().shader_int64,
        dev.capabilities().subgroup_size,
        dev.capabilities().buffer_device_address,
        dev.capabilities().synchronization2,
        dev.capabilities().timeline_semaphore
    ));

    record(
        "世代付きハンドル・遅延破棄・再利用分離",
        safety_tests::test_generational_handles(&dev),
    );
    match safety_tests::test_allocator_and_bda(&dev) {
        Ok(detail) => record(&format!("2 経路サブアロケータ＆BDA ({detail})"), Ok(())),
        Err(e) => record("2 経路サブアロケータ＆BDA", Err(e)),
    }
    match gpgpu_tests::run_sha256_test(&dev) {
        Ok(detail) => record(&format!("256 並列 GPU SHA-256 ({detail})"), Ok(())),
        Err(e) => record("256 並列 GPU SHA-256", Err(e)),
    }
    match gpgpu_tests::run_indirect_xform_test(&dev) {
        Ok(detail) => record(
            &format!("Indirect 引数生成＋dispatch_indirect＋1024 頂点変換 ({detail})"),
            Ok(()),
        ),
        Err(e) => record(
            "Indirect 引数生成＋dispatch_indirect＋1024 頂点変換",
            Err(e),
        ),
    }
    match gui_early_z_test::run_gui_early_z_atlas_blend(&dev) {
        Ok(detail) => record(&format!("gui_early_z_atlas_blend ({detail})"), Ok(())),
        Err(e) => record("gui_early_z_atlas_blend", Err(e)),
    }
    match engine_indirect_mrt_test::run_engine_indirect_mrt_reverse_z(&dev) {
        Ok(detail) => record(&format!("engine_indirect_mrt_reverse_z ({detail})"), Ok(())),
        Err(e) => record("engine_indirect_mrt_reverse_z", Err(e)),
    }
    match texture_cv_test::run_texture_array_mip_storage_cv(&dev) {
        Ok(detail) => record(&format!("texture_array_mip_storage_cv ({detail})"), Ok(())),
        Err(e) => record("texture_array_mip_storage_cv", Err(e)),
    }
    match graphics_safety_test::run_graphics_safety_and_mock(&dev) {
        Ok(detail) => record(&format!("graphics_safety_and_mock ({detail})"), Ok(())),
        Err(e) => record("graphics_safety_and_mock", Err(e)),
    }
    match swapchain_wsi_test::run_wsi_swapchain_multiframe() {
        Ok(detail) => record(
            &format!("wsi_swapchain_multiframe_render_and_present ({detail})"),
            Ok(()),
        ),
        Err(e) => record("wsi_swapchain_multiframe_render_and_present", Err(e)),
    }
    match swapchain_wsi_test::run_wsi_swapchain_reconfigure_and_minimize() {
        Ok(detail) => record(
            &format!("wsi_swapchain_reconfigure_and_minimize ({detail})"),
            Ok(()),
        ),
        Err(e) => record("wsi_swapchain_reconfigure_and_minimize", Err(e)),
    }
    match swapchain_safety_mock_test::run_swapchain_safety_and_mock() {
        Ok(detail) => record(
            &format!("swapchain_safety_and_mock_state_machine ({detail})"),
            Ok(()),
        ),
        Err(e) => record("swapchain_safety_and_mock_state_machine", Err(e)),
    }

    Console::write_line(&format!("SUMMARY: PASS={pass} FAIL={fail}"));
    if fail == 0 { 0 } else { 1 }
}

dotrs::entry!(suite_main);
