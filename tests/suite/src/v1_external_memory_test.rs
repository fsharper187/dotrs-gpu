use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs_gpu::{
    BackendPreference, BufferDescriptor, BufferUsage, CommandEncoder, Device, DeviceDescriptor,
    ExternalMemoryHandle, ExternalMemoryHandleKind, GpuErrorKind, Instance, InstanceDescriptor,
    MemoryLocation, QueueRole,
};

/// v1.0 実証 ④: External Memory 境界安全性・Mock 往復・実動 OS ハンドル Export/Import 往復検証
pub fn run_external_memory_test(dev: &Device) -> Result<String, String> {
    let base_desc = BufferDescriptor::new(
        1024,
        BufferUsage::STORAGE
            .union(BufferUsage::COPY_SRC)
            .union(BufferUsage::COPY_DST),
        MemoryLocation::CpuToGpu,
    );

    // 1. 不正ハンドル（FFI 突入前遮断）
    let invalid_handles = [
        ExternalMemoryHandle::Win32 {
            kind: ExternalMemoryHandleKind::OpaqueWin32,
            handle: 0,
        },
        ExternalMemoryHandle::Fd {
            kind: ExternalMemoryHandleKind::OpaqueFd,
            fd: -1,
        },
        ExternalMemoryHandle::BareMetal {
            token: 0,
            size: 1024,
        },
        ExternalMemoryHandle::Win32 {
            kind: ExternalMemoryHandleKind::OpaqueFd,
            handle: 123,
        },
        ExternalMemoryHandle::Fd {
            kind: ExternalMemoryHandleKind::OpaqueWin32,
            fd: 5,
        },
    ];
    for h in invalid_handles {
        if !matches!(
            dev.try_import_external_buffer(&base_desc, h),
            Err(e) if e.kind() == GpuErrorKind::InvalidExternalHandle
        ) {
            return Err(format!(
                "不正ハンドルが InvalidExternalHandle で遮断されませんでした: {h:?}"
            ));
        }
    }

    // 2. MockBackend 共有メモリ Export -> Import 往復
    let m_inst = Instance::try_create(
        &InstanceDescriptor::new("mock-ext-mem").with_backend(BackendPreference::Mock),
    )
    .map_err(|e| format!("mock inst: {e}"))?;
    let m_dev = m_inst
        .try_create_device(&DeviceDescriptor::new())
        .map_err(|e| format!("mock dev: {e}"))?;
    let m_exp = m_dev
        .try_create_exportable_buffer(&base_desc, ExternalMemoryHandleKind::BareMetalShared)
        .map_err(|e| format!("mock export buf: {e}"))?;
    let m_handle = m_dev
        .try_export_buffer_memory(m_exp, ExternalMemoryHandleKind::BareMetalShared)
        .map_err(|e| format!("mock export handle: {e}"))?;
    let m_imp = m_dev
        .try_import_external_buffer(&base_desc, m_handle)
        .map_err(|e| format!("mock import buf: {e}"))?;
    let mut pattern = Vec::with_capacity(1024);
    for i in 0..1024usize {
        pattern.push(((i.wrapping_mul(31)).wrapping_add(17) & 0xFF) as u8);
    }
    m_dev
        .try_write_buffer(m_exp, 0, &pattern)
        .map_err(|e| format!("mock write: {e}"))?;
    let mut m_rb = vec![0u8; 1024];
    m_dev
        .try_read_buffer(m_imp, 0, &mut m_rb)
        .map_err(|e| format!("mock read: {e}"))?;
    if m_rb != pattern {
        return Err(String::from("Mock ExternalMemory 共有バイト列が不一致です"));
    }
    let _ = m_dev.try_release_exported_external_handle(m_handle);
    let _ = m_dev.try_destroy_buffer(m_imp);
    let _ = m_dev.try_destroy_buffer(m_exp);

    // 3. 実 Vulkan デバイスでの OpaqueWin32 / OpaqueFd Export -> Import 往復実証
    let em = dev.capabilities().external_memory;
    let host_kind = if em.opaque_win32 {
        Some(ExternalMemoryHandleKind::OpaqueWin32)
    } else if em.opaque_fd {
        Some(ExternalMemoryHandleKind::OpaqueFd)
    } else {
        None
    };

    let Some(kind) = host_kind else {
        let res = dev.try_create_exportable_buffer(&base_desc, ExternalMemoryHandleKind::OpaqueFd);
        if !matches!(
            res,
            Err(e) if e.kind() == GpuErrorKind::ExternalMemoryNotSupported
                || e.kind() == GpuErrorKind::UnsupportedPlatform
        ) {
            return Err(String::from(
                "ExternalMemory 非対応ドライバで適切な縮退エラーが返りませんでした",
            ));
        }
        return Ok(String::from(
            "不正5種遮断, Mock往復1024/1024, 実Vulkan=ExternalMemoryNotSupported縮退OK",
        ));
    };

    // Export 側: GpuOnly バッファではなく Host-Visible または Staging -> GPU 経路で往復
    let shared_desc = BufferDescriptor::new(
        1024,
        BufferUsage::STORAGE
            .union(BufferUsage::COPY_SRC)
            .union(BufferUsage::COPY_DST),
        MemoryLocation::GpuOnly,
    );
    let stage_in = dev
        .try_create_buffer(&BufferDescriptor::new(
            1024,
            BufferUsage::COPY_SRC,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("stage_in: {e}"))?;
    let stage_out = dev
        .try_create_buffer(&BufferDescriptor::new(
            1024,
            BufferUsage::COPY_DST,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("stage_out: {e}"))?;
    dev.try_write_buffer(stage_in, 0, &pattern)
        .map_err(|e| format!("stage_in write: {e}"))?;

    let exp_buf = dev
        .try_create_exportable_buffer(&shared_desc, kind)
        .map_err(|e| format!("exportable buf ({kind:?}): {e}"))?;
    let handle = dev
        .try_export_buffer_memory(exp_buf, kind)
        .map_err(|e| format!("export handle ({kind:?}): {e}"))?;
    let imp_buf = dev
        .try_import_external_buffer(&shared_desc, handle)
        .map_err(|e| format!("import buf ({kind:?}): {e}"))?;

    // stage_in -> exp_buf (同一物理メモリ) -> imp_buf -> stage_out
    let mut enc1 = CommandEncoder::new();
    enc1.try_copy_buffer_to_buffer(stage_in, 0, exp_buf, 0, 1024)
        .map_err(|e| format!("copy in->exp: {e}"))?;
    let tk1 = dev
        .try_submit_on_queue(QueueRole::Unified, enc1, &[])
        .map_err(|e| format!("submit1: {e}"))?;

    let mut enc2 = CommandEncoder::new();
    enc2.try_copy_buffer_to_buffer(imp_buf, 0, stage_out, 0, 1024)
        .map_err(|e| format!("copy imp->out: {e}"))?;
    let tk2 = dev
        .try_submit_on_queue(QueueRole::Unified, enc2, &[tk1])
        .map_err(|e| format!("submit2: {e}"))?;
    let _ = dev.try_wait(tk2, 5_000_000_000);

    let mut rb = vec![0u8; 1024];
    dev.try_read_buffer(stage_out, 0, &mut rb)
        .map_err(|e| format!("stage_out read: {e}"))?;
    if rb != pattern {
        return Err(format!(
            "実 Vulkan ExternalMemory ({kind:?}) 1024B 往復不一致"
        ));
    }

    // 逆方向 fill 確認: imp_buf を 0xA5A5_5A5A で埋めて exp_buf から読む
    let mut enc3 = CommandEncoder::new();
    enc3.try_fill_buffer(imp_buf, 0, 1024, 0xA5A5_5A5A)
        .map_err(|e| format!("fill imp: {e}"))?;
    let tk3 = dev
        .try_submit_on_queue(QueueRole::Unified, enc3, &[])
        .map_err(|e| format!("submit3: {e}"))?;
    let mut enc4 = CommandEncoder::new();
    enc4.try_copy_buffer_to_buffer(exp_buf, 0, stage_out, 0, 1024)
        .map_err(|e| format!("copy exp->out: {e}"))?;
    let tk4 = dev
        .try_submit_on_queue(QueueRole::Unified, enc4, &[tk3])
        .map_err(|e| format!("submit4: {e}"))?;
    let _ = dev.try_wait(tk4, 5_000_000_000);
    dev.try_read_buffer(stage_out, 0, &mut rb)
        .map_err(|e| format!("stage_out read2: {e}"))?;
    for chunk in rb.chunks_exact(4) {
        if chunk != [0x5A, 0x5A, 0xA5, 0xA5] {
            return Err(format!(
                "実 Vulkan ExternalMemory ({kind:?}) 逆方向共有 fill 不一致: {chunk:?}"
            ));
        }
    }

    // Win32 HANDLE クローズ / Linux 所有権移転済み FD の二重クローズ防止確認
    dev.try_release_exported_external_handle(handle)
        .map_err(|e| format!("handle release 失敗: {e}"))?;
    let _ = dev.try_destroy_buffer(imp_buf);
    let _ = dev.try_destroy_buffer(exp_buf);
    let _ = dev.try_destroy_buffer(stage_out);
    let _ = dev.try_destroy_buffer(stage_in);
    let _ = dev.try_collect_garbage();

    Ok(format!(
        "不正5種遮断, Mock往復1024/1024, 実Vulkan({kind:?})双方向1024/1024完全一致＆クリーン解放OK"
    ))
}
