use alloc::format;
use alloc::string::String;
use alloc::vec;
use dotrs_gpu::spirv::{SPIRV_MAGIC, SPIRV_MAX_BOUND, parse_and_verify_bytes, verify_words};
use dotrs_gpu::{
    BackendPreference, BareMetalGpuDriver, BindGroupDescriptor, BindGroupEntry,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingFlags, BufferDescriptor, BufferId,
    BufferUsage, CommandEncoder, DescriptorType, Device, DeviceDescriptor, GpuErrorKind, Instance,
    InstanceDescriptor, MemoryLocation, PalResult, QueueRole, ShaderStage, try_register_gpu_driver,
};

struct TestBareMetalDriver;

impl BareMetalGpuDriver for TestBareMetalDriver {
    fn adapter_name(&self) -> &str {
        "dotrs-gpu TestBareMetal"
    }

    fn create_buffer(&self, _size: u64, _usage: u32) -> PalResult<u64> {
        Ok(77)
    }

    fn destroy_buffer(&self, _handle: u64) -> PalResult<()> {
        Ok(())
    }

    fn write_buffer(&self, _handle: u64, _offset: u64, _data: &[u8]) -> PalResult<()> {
        Ok(())
    }

    fn read_buffer(&self, _handle: u64, _offset: u64, out: &mut [u8]) -> PalResult<()> {
        for (i, b) in out.iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(0x41);
        }
        Ok(())
    }

    fn create_shader(&self, _words: &[u32]) -> PalResult<u64> {
        Ok(88)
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
        Ok(99)
    }

    fn wait_ticket(&self, _ticket: u64) -> PalResult<()> {
        Ok(())
    }
}

static TEST_BM_DRIVER: TestBareMetalDriver = TestBareMetalDriver;

/// 存在しないローダパス指定時の縮退（`LoaderNotFound`）を検証します。
pub fn test_missing_loader_degradation() -> Result<(), String> {
    let desc = InstanceDescriptor::new("missing-loader-test")
        .with_backend(BackendPreference::Vulkan)
        .with_vulkan_loader_path("__dotrs_nonexistent_vulkan_loader__.missing");
    match Instance::try_create(&desc) {
        Err(e) if e.kind() == GpuErrorKind::LoaderNotFound => Ok(()),
        Err(e) => Err(format!(
            "期待外のエラー種別です: {:?} ({})",
            e.kind(),
            e.message()
        )),
        Ok(_) => Err(String::from("存在しないローダパスで成功してしまいました")),
    }
}

/// SPIR-V 検証ローダ異常系 7 ケースを検証します。
pub fn test_spirv_verifier_rejections() -> Result<(), String> {
    let check_invalid = |name: &str, ok: bool| -> Result<(), String> {
        if ok {
            Ok(())
        } else {
            Err(format!("SPIR-V 異常系が拒絶されませんでした: {name}"))
        }
    };
    // 1. 空スライス
    check_invalid(
        "empty",
        matches!(parse_and_verify_bytes(&[]), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 2. 非 4 バイト倍数
    check_invalid(
        "unaligned",
        matches!(parse_and_verify_bytes(&[1, 2, 3]), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 3. 不正マジック
    let bad_magic = [0x1234_5678, 0x0001_0500, 0, 2, 0];
    check_invalid(
        "bad_magic",
        matches!(verify_words(&bad_magic), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 4. Bound 0 / 上限超過
    let zero_bound = [SPIRV_MAGIC, 0x0001_0500, 0, 0, 0];
    let over_bound = [SPIRV_MAGIC, 0x0001_0500, 0, SPIRV_MAX_BOUND + 1, 0];
    check_invalid(
        "zero_bound",
        matches!(verify_words(&zero_bound), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    check_invalid(
        "over_bound",
        matches!(verify_words(&over_bound), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 5. 命令語数 0
    let zero_wc = [SPIRV_MAGIC, 0x0001_0500, 0, 4, 0, 0x0000_000E];
    check_invalid(
        "zero_word_count",
        matches!(verify_words(&zero_wc), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 6. スライス終端超過命令
    let truncated = [SPIRV_MAGIC, 0x0001_0500, 0, 4, 0, (10u32 << 16) | 14];
    check_invalid(
        "truncated_inst",
        matches!(verify_words(&truncated), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    // 7. OpEntryPoint 欠落（OpMemoryModel のみ）
    let no_ep = [SPIRV_MAGIC, 0x0001_0500, 0, 4, 0, (3u32 << 16) | 14, 0, 1];
    check_invalid(
        "missing_entry_point",
        matches!(verify_words(&no_ep), Err(e) if e.kind() == GpuErrorKind::InvalidSpirv),
    )?;
    Ok(())
}

/// 世代付きハンドル（`StaleHandle` / `InvalidHandle` / 再利用分離）を検証します。
pub fn test_generational_handles(dev: &Device) -> Result<(), String> {
    let bdesc = BufferDescriptor::new(256, BufferUsage::STORAGE, MemoryLocation::CpuToGpu);
    let b1 = dev
        .try_create_buffer(&bdesc)
        .map_err(|e| format!("b1 作成失敗: {e}"))?;
    dev.try_destroy_buffer(b1)
        .map_err(|e| format!("b1 破棄失敗: {e}"))?;

    let mut tmp = [0u8; 4];
    if !matches!(dev.try_read_buffer(b1, 0, &mut tmp), Err(e) if e.kind() == GpuErrorKind::StaleHandle)
    {
        return Err(String::from(
            "破棄済み read が StaleHandle を返しませんでした",
        ));
    }
    if !matches!(dev.try_write_buffer(b1, 0, &[1, 2, 3, 4]), Err(e) if e.kind() == GpuErrorKind::StaleHandle)
    {
        return Err(String::from(
            "破棄済み write が StaleHandle を返しませんでした",
        ));
    }
    if !matches!(dev.try_destroy_buffer(b1), Err(e) if e.kind() == GpuErrorKind::StaleHandle) {
        return Err(String::from("二重破棄が StaleHandle を返しませんでした"));
    }
    let layout = dev
        .try_create_bind_group_layout(&BindGroupLayoutDescriptor {
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                descriptor_type: DescriptorType::StorageBuffer,
                count: 1,
                visibility: ShaderStage::COMPUTE,
                flags: BindingFlags::NONE,
            }],
        })
        .map_err(|e| format!("layout 作成失敗: {e}"))?;
    if !matches!(
        dev.try_create_bind_group(&BindGroupDescriptor {
            layout,
            entries: &[BindGroupEntry::Buffer {
                binding: 0,
                descriptor_type: DescriptorType::StorageBuffer,
                buffer: b1,
                offset: 0,
                range: 64,
            }],
        }),
        Err(e) if e.kind() == GpuErrorKind::StaleHandle
    ) {
        return Err(String::from(
            "破棄済み bind が StaleHandle を返しませんでした",
        ));
    }

    let b2 = dev
        .try_create_buffer(&bdesc)
        .map_err(|e| format!("b2 作成失敗: {e}"))?;
    if b2.index == b1.index && b2.generation <= b1.generation {
        return Err(String::from("スロット再利用後に世代が進んでいません"));
    }
    dev.try_write_buffer(b2, 0, &[9, 8, 7, 6])
        .map_err(|e| format!("b2 write 失敗: {e}"))?;
    if !matches!(dev.try_read_buffer(b1, 0, &mut tmp), Err(e) if e.kind() == GpuErrorKind::StaleHandle)
    {
        return Err(String::from("再利用後も旧世代 b1 が拒絶されませんでした"));
    }
    let wrong_dev = BufferId::from_parts(b2.index, b2.generation, b2.device_id.wrapping_add(1));
    if !matches!(dev.try_read_buffer(wrong_dev, 0, &mut tmp), Err(e) if e.kind() == GpuErrorKind::InvalidHandle)
    {
        return Err(String::from(
            "別デバイスハンドルが InvalidHandle を返しませんでした",
        ));
    }
    let _ = dev.try_destroy_buffer(b2);
    let _ = dev.try_destroy_bind_group_layout(layout);
    let _ = dev.try_collect_garbage();
    Ok(())
}

/// 2 経路サブアロケータ（coalescing・専用ブロック確保・境界エラー・BDA）を検証します。
pub fn test_allocator_and_bda(dev: &Device) -> Result<String, String> {
    let mut small = vec![];
    for _ in 0..8 {
        let id = dev
            .try_create_buffer(&BufferDescriptor::new(
                4_096,
                BufferUsage::STORAGE,
                MemoryLocation::CpuToGpu,
            ))
            .map_err(|e| format!("小バッファ確保失敗: {e}"))?;
        small.push(id);
    }
    // 境界外書き込み・読み取り検査
    if let Some(&first) = small.first() {
        if !matches!(dev.try_write_buffer(first, 4_092, &[1, 2, 3, 4, 5]), Err(e) if e.kind() == GpuErrorKind::OutOfBounds)
        {
            return Err(String::from("境界外 write が拒絶されませんでした"));
        }
        let mut over = [0u8; 8];
        if !matches!(dev.try_read_buffer(first, 4_092, &mut over), Err(e) if e.kind() == GpuErrorKind::OutOfBounds)
        {
            return Err(String::from("境界外 read が拒絶されませんでした"));
        }
    }

    // 乱順解放して隣接空きブロック結合（coalescing）を誘発
    for &idx in &[1usize, 3, 5, 2, 4, 0, 6, 7] {
        if let Some(&id) = small.get(idx) {
            dev.try_destroy_buffer(id)
                .map_err(|e| format!("小バッファ破棄失敗: {e}"))?;
        }
    }
    let _ = dev
        .try_collect_garbage()
        .map_err(|e| format!("GC 失敗: {e}"))?;
    let stats_after_pool = dev.allocator_stats();
    if stats_after_pool.chunk_count == 0 || stats_after_pool.coalesce_count == 0 {
        return Err(format!(
            "サブアロケータ結合が確認できませんでした: {stats_after_pool:?}"
        ));
    }

    // 大口専用ブロック確保（5 MiB > 4 MiB しきい値）
    let big = dev
        .try_create_buffer(&BufferDescriptor::new(
            5 * 1024 * 1024,
            BufferUsage::STORAGE,
            MemoryLocation::GpuOnly,
        ))
        .map_err(|e| format!("大口専用バッファ確保失敗: {e}"))?;
    let stats_big = dev.allocator_stats();
    if stats_big.dedicated_count == 0 {
        return Err(String::from("大口バッファが専用経路で確保されませんでした"));
    }
    let _ = dev.try_destroy_buffer(big);
    let _ = dev.try_collect_garbage();

    let bda_info = if dev.capabilities().buffer_device_address {
        let bda_buf = dev
            .try_create_buffer(&BufferDescriptor::new(
                256,
                BufferUsage::STORAGE.union(BufferUsage::SHADER_DEVICE_ADDRESS),
                MemoryLocation::GpuOnly,
            ))
            .map_err(|e| format!("BDA バッファ作成失敗: {e}"))?;
        let addr = dev
            .try_buffer_device_address(bda_buf)
            .map_err(|e| format!("BDA 取得失敗: {e}"))?;
        let _ = dev.try_destroy_buffer(bda_buf);
        let _ = dev.try_collect_garbage();
        if addr.0 == 0 {
            return Err(String::from("BDA が 0 を返しました"));
        }
        format!("BDA=0x{:x}", addr.0)
    } else {
        String::from("BDA=unsupported")
    };

    Ok(format!(
        "chunks={}, coalesce={}, dedicated={}, {bda_info}",
        stats_after_pool.chunk_count, stats_after_pool.coalesce_count, stats_big.dedicated_count
    ))
}

/// `MockBackend` と `BareMetalGpuDriver` VTable 登録・呼び出しを検証します。
pub fn test_mock_and_bare_metal() -> Result<(), String> {
    let mock_inst = Instance::try_create(
        &InstanceDescriptor::new("mock-test").with_backend(BackendPreference::Mock),
    )
    .map_err(|e| format!("Mock Instance 失敗: {e}"))?;
    let mock_dev = mock_inst
        .try_create_device(&DeviceDescriptor::new())
        .map_err(|e| format!("Mock Device 失敗: {e}"))?;
    let src = mock_dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::STORAGE.union(BufferUsage::COPY_SRC),
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("Mock src 失敗: {e}"))?;
    let dst = mock_dev
        .try_create_buffer(&BufferDescriptor::new(
            64,
            BufferUsage::STORAGE.union(BufferUsage::COPY_DST),
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("Mock dst 失敗: {e}"))?;
    mock_dev
        .try_write_buffer(src, 0, b"DOTRS-MOCK-COPY!")
        .map_err(|e| format!("Mock write 失敗: {e}"))?;

    // パイプライン未バインドでの Dispatch はエラーになること
    let mut bad_enc = CommandEncoder::new();
    if !matches!(bad_enc.try_dispatch(1, 1, 1), Err(e) if e.kind() == GpuErrorKind::InvalidCommandState)
    {
        return Err(String::from("未バインド Dispatch が拒絶されませんでした"));
    }

    let mut enc = CommandEncoder::new();
    enc.try_copy_buffer_to_buffer(src, 0, dst, 0, 16)
        .map_err(|e| format!("Mock copy 記録失敗: {e}"))?;
    enc.try_fill_buffer(dst, 16, 16, 0xA5A5_5A5A)
        .map_err(|e| format!("Mock fill 記録失敗: {e}"))?;
    let cb = enc
        .try_finish()
        .map_err(|e| format!("Mock finish 失敗: {e}"))?;
    let ticket = mock_dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("Mock submit 失敗: {e}"))?;
    let _ = mock_dev.try_wait(ticket, 1_000_000);
    let mut out = [0u8; 20];
    mock_dev
        .try_read_buffer(dst, 0, &mut out)
        .map_err(|e| format!("Mock read 失敗: {e}"))?;
    if out.get(0..16) != Some(b"DOTRS-MOCK-COPY!".as_slice())
        || out.get(16..20) != Some(&[0x5A, 0x5A, 0xA5, 0xA5])
    {
        return Err(String::from("Mock copy/fill の Readback が不一致です"));
    }

    // BareMetalGpuDriver VTable 登録・呼び出し確認
    try_register_gpu_driver(&TEST_BM_DRIVER).map_err(|e| format!("BareMetal 登録失敗: {e}"))?;
    let bm_inst = Instance::try_create(
        &InstanceDescriptor::new("bm-test").with_backend(BackendPreference::BareMetal),
    )
    .map_err(|e| format!("BareMetal Instance 失敗: {e}"))?;
    let bm_dev = bm_inst
        .try_create_device(&DeviceDescriptor::new())
        .map_err(|e| format!("BareMetal Device 失敗: {e}"))?;
    let bm_buf = bm_dev
        .try_create_buffer(&BufferDescriptor::new(
            16,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("BareMetal buffer 失敗: {e}"))?;
    let mut bm_out = [0u8; 4];
    bm_dev
        .try_read_buffer(bm_buf, 0, &mut bm_out)
        .map_err(|e| format!("BareMetal read 失敗: {e}"))?;
    if bm_out != [0x41, 0x42, 0x43, 0x44] {
        return Err(String::from("BareMetal VTable read 結果が不一致です"));
    }
    Ok(())
}
