use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use dotrs::System::Numerics::{Matrix4x4, Vector4};
use dotrs::System::Security::Cryptography::Sha256;
use dotrs_gpu::{
    AccessFlags, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingFlags, BufferDescriptor, BufferUsage, CommandEncoder,
    ComputePipelineDescriptor, DescriptorType, Device, MemoryLocation, PipelineStage, QueueRole,
    ShaderStage, TimestampStage,
};

use crate::sha256_shader::build_sha256_kernel;
use crate::xform_shader::{build_indirect_args_kernel, build_xform_kernel};

/// GPGPU 実証テスト ①: 256 並列 GPU SHA-256 バッチ計算 + QueryPool 計測
pub fn run_sha256_test(dev: &Device) -> Result<String, String> {
    const JOBS: usize = 256;
    const MSG_BYTES: usize = 36;
    const DIGEST_BYTES: usize = 32;

    let mut input_bytes = Vec::with_capacity(JOBS * MSG_BYTES);
    let mut expected_digests = Vec::with_capacity(JOBS);
    for i in 0..JOBS {
        let mut msg = [0u8; MSG_BYTES];
        let prefix = b"DOTRS-GPU-V01-SHA256-BENCH-NONCE";
        for (dst, &src) in msg.iter_mut().zip(prefix.iter()) {
            *dst = src;
        }
        let nonce_le = (i as u32)
            .wrapping_mul(0x0101_0007)
            .wrapping_add(0x1357_9BDF)
            .to_le_bytes();
        if let Some(tail) = msg.get_mut(32..36) {
            tail.copy_from_slice(&nonce_le);
        }
        expected_digests.push(Sha256::hash(&msg));
        input_bytes.extend_from_slice(&msg);
    }

    let in_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            input_bytes.len() as u64,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("SHA-256 入力バッファ作成失敗: {e}"))?;
    let out_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            (JOBS * DIGEST_BYTES) as u64,
            BufferUsage::STORAGE,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("SHA-256 出力バッファ作成失敗: {e}"))?;
    dev.try_write_buffer(in_buf, 0, &input_bytes)
        .map_err(|e| format!("SHA-256 入力転送失敗: {e}"))?;

    let spv = build_sha256_kernel().map_err(|e| format!("SHA-256 SPIR-V 生成失敗: {e}"))?;
    let shader = dev
        .try_create_shader_module(&spv)
        .map_err(|e| format!("SHA-256 シェーダ作成失敗: {e}"))?;
    let layout = dev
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
            ],
        })
        .map_err(|e| format!("SHA-256 レイアウト作成失敗: {e}"))?;
    let bg = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout,
            entries: &[
                BindGroupEntry::Buffer {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: in_buf,
                    offset: 0,
                    range: input_bytes.len() as u64,
                },
                BindGroupEntry::Buffer {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: out_buf,
                    offset: 0,
                    range: (JOBS * DIGEST_BYTES) as u64,
                },
            ],
        })
        .map_err(|e| format!("SHA-256 BindGroup 作成失敗: {e}"))?;
    let pipeline = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[layout],
            push_constant_size: 0,
            shader,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("SHA-256 パイプライン作成失敗: {e}"))?;

    let use_query = dev.capabilities().timestamp_compute_and_graphics
        && dev.capabilities().timestamp_period_nanos > 0.0;
    let qp = if use_query {
        Some(
            dev.try_create_query_pool(2)
                .map_err(|e| format!("QueryPool 作成失敗: {e}"))?,
        )
    } else {
        None
    };

    let mut enc = CommandEncoder::new();
    if let Some(q) = qp {
        enc.try_reset_query_pool(q, 0, 2)
            .map_err(|e| format!("QueryPool reset 失敗: {e}"))?;
        enc.try_write_timestamp(q, TimestampStage::TopOfPipe, 0)
            .map_err(|e| format!("Timestamp(0) 失敗: {e}"))?;
    }
    enc.try_bind_compute_pipeline(pipeline)
        .map_err(|e| format!("bind pipeline 失敗: {e}"))?;
    enc.try_bind_group(0, bg)
        .map_err(|e| format!("bind group 失敗: {e}"))?;
    enc.try_dispatch(4, 1, 1)
        .map_err(|e| format!("dispatch 失敗: {e}"))?;
    enc.try_memory_barrier(
        PipelineStage::COMPUTE_SHADER,
        AccessFlags::SHADER_WRITE,
        PipelineStage::HOST,
        AccessFlags::HOST_READ,
    )
    .map_err(|e| format!("barrier 失敗: {e}"))?;
    if let Some(q) = qp {
        enc.try_write_timestamp(q, TimestampStage::BottomOfPipe, 1)
            .map_err(|e| format!("Timestamp(1) 失敗: {e}"))?;
    }
    let cb = enc.try_finish().map_err(|e| format!("finish 失敗: {e}"))?;
    let ticket = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("submit 失敗: {e}"))?;
    let done = dev
        .try_wait(ticket, 5_000_000_000)
        .map_err(|e| format!("wait 失敗: {e}"))?;
    if !done {
        return Err(String::from("SHA-256 GPU 実行がタイムアウトしました"));
    }

    let mut readback = vec![0u8; JOBS * DIGEST_BYTES];
    dev.try_read_buffer(out_buf, 0, &mut readback)
        .map_err(|e| format!("SHA-256 Readback 失敗: {e}"))?;

    for (i, expected) in expected_digests.iter().enumerate() {
        let start = i.saturating_mul(DIGEST_BYTES);
        let end = start.saturating_add(DIGEST_BYTES);
        let got = readback
            .get(start..end)
            .ok_or_else(|| String::from("SHA-256 Readback スライス範囲外です"))?;
        if got != expected.as_slice() {
            return Err(format!("SHA-256 不一致 (job={i})"));
        }
    }

    let elapsed_ns = if let Some(q) = qp {
        let ts = dev
            .try_read_timestamps_nanos(q, 0, 2)
            .map_err(|e| format!("QueryPool 読み取り失敗: {e}"))?;
        let dt = ts.get(1).copied().unwrap_or(0.0);
        if dt < 0.0 || !dt.is_finite() {
            return Err(format!("不正な GPU タイムスタンプ経過時間です: {dt}"));
        }
        let _ = dev.try_destroy_query_pool(q);
        dt
    } else {
        0.0
    };

    let _ = dev.try_destroy_compute_pipeline(pipeline);
    let _ = dev.try_destroy_bind_group(bg);
    let _ = dev.try_destroy_bind_group_layout(layout);
    let _ = dev.try_destroy_shader_module(shader);
    let _ = dev.try_destroy_buffer(out_buf);
    let _ = dev.try_destroy_buffer(in_buf);
    let _ = dev.try_collect_garbage();

    Ok(format!("256/256 完全一致, GPU時間={elapsed_ns:.0}ns"))
}

/// GPGPU 実証テスト ②: Indirect 引数生成 + dispatch_indirect + 1,024 頂点 Matrix4x4 並列座標変換
pub fn run_indirect_xform_test(dev: &Device) -> Result<String, String> {
    const VERTICES: usize = 1_024;
    const VEC4_BYTES: usize = 16;

    let count_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            16,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("Indirect count バッファ作成失敗: {e}"))?;
    let indirect_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            16,
            BufferUsage::STORAGE.union(BufferUsage::INDIRECT),
            MemoryLocation::GpuOnly,
        ))
        .map_err(|e| format!("Indirect 引数バッファ作成失敗: {e}"))?;
    let in_verts_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            (VERTICES * VEC4_BYTES) as u64,
            BufferUsage::STORAGE,
            MemoryLocation::CpuToGpu,
        ))
        .map_err(|e| format!("頂点入力バッファ作成失敗: {e}"))?;
    let out_verts_buf = dev
        .try_create_buffer(&BufferDescriptor::new(
            (VERTICES * VEC4_BYTES) as u64,
            BufferUsage::STORAGE,
            MemoryLocation::GpuToCpu,
        ))
        .map_err(|e| format!("頂点出力バッファ作成失敗: {e}"))?;

    dev.try_write_buffer(count_buf, 0, &(VERTICES as u32).to_le_bytes())
        .map_err(|e| format!("count 書き込み失敗: {e}"))?;

    let mut verts = Vec::with_capacity(VERTICES);
    let mut vert_bytes = Vec::with_capacity(VERTICES * VEC4_BYTES);
    for i in 0..VERTICES {
        let fi = i as f32;
        let y = (((i.wrapping_mul(37)) % 1900) as f32) * 0.01 - 9.0;
        let v = Vector4::new((fi * 0.125) - 64.0, y, (fi * 0.05) + 1.0, 1.0);
        verts.push(v);
        for c in v.to_array() {
            vert_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    dev.try_write_buffer(in_verts_buf, 0, &vert_bytes)
        .map_err(|e| format!("頂点データ転送失敗: {e}"))?;

    // アフィン＋射影合成行列（dotrs 行ベクトル規約）
    let scale = Matrix4x4::create_scale(1.5, 0.75, 2.0);
    let rot_y = Matrix4x4::create_rotation_y(0.65);
    let trans = Matrix4x4::create_translation_xyz(3.25, -1.5, 8.0);
    let proj = Matrix4x4::new(
        1.2, 0.0, 0.0, 0.0, 0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.02, 1.0, 0.0, 0.0, -0.2, 0.0,
    );
    let mvp = scale * rot_y * trans * proj;
    let mut pc_bytes = Vec::with_capacity(64);
    for val in mvp.to_array() {
        pc_bytes.extend_from_slice(&val.to_le_bytes());
    }

    let spv_a = build_indirect_args_kernel().map_err(|e| format!("Kernel A SPIR-V 失敗: {e}"))?;
    let spv_b =
        build_xform_kernel(VERTICES as u32).map_err(|e| format!("Kernel B SPIR-V 失敗: {e}"))?;
    let sh_a = dev
        .try_create_shader_module(&spv_a)
        .map_err(|e| format!("Kernel A シェーダ作成失敗: {e}"))?;
    let sh_b = dev
        .try_create_shader_module(&spv_b)
        .map_err(|e| format!("Kernel B シェーダ作成失敗: {e}"))?;

    let layout = dev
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
            ],
        })
        .map_err(|e| format!("レイアウト作成失敗: {e}"))?;

    let bg_a = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout,
            entries: &[
                BindGroupEntry::Buffer {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: count_buf,
                    offset: 0,
                    range: 16,
                },
                BindGroupEntry::Buffer {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: indirect_buf,
                    offset: 0,
                    range: 16,
                },
            ],
        })
        .map_err(|e| format!("bg_a 作成失敗: {e}"))?;
    let bg_b = dev
        .try_create_bind_group(&BindGroupDescriptor {
            layout,
            entries: &[
                BindGroupEntry::Buffer {
                    binding: 0,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: in_verts_buf,
                    offset: 0,
                    range: (VERTICES * VEC4_BYTES) as u64,
                },
                BindGroupEntry::Buffer {
                    binding: 1,
                    descriptor_type: DescriptorType::StorageBuffer,
                    buffer: out_verts_buf,
                    offset: 0,
                    range: (VERTICES * VEC4_BYTES) as u64,
                },
            ],
        })
        .map_err(|e| format!("bg_b 作成失敗: {e}"))?;

    let pipe_a = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[layout],
            push_constant_size: 0,
            shader: sh_a,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("pipe_a 作成失敗: {e}"))?;
    let pipe_b = dev
        .try_create_compute_pipeline(&ComputePipelineDescriptor {
            layouts: &[layout],
            push_constant_size: 64,
            shader: sh_b,
            entry_point: "main",
            cache: None,
        })
        .map_err(|e| format!("pipe_b 作成失敗: {e}"))?;

    let mut enc = CommandEncoder::new();
    enc.try_bind_compute_pipeline(pipe_a)
        .map_err(|e| format!("bind pipe_a 失敗: {e}"))?;
    enc.try_bind_group(0, bg_a)
        .map_err(|e| format!("bind bg_a 失敗: {e}"))?;
    enc.try_dispatch(1, 1, 1)
        .map_err(|e| format!("dispatch Kernel A 失敗: {e}"))?;
    enc.try_buffer_barrier(
        PipelineStage::COMPUTE_SHADER,
        AccessFlags::SHADER_WRITE,
        PipelineStage::DRAW_INDIRECT.union(PipelineStage::COMPUTE_SHADER),
        AccessFlags::INDIRECT_COMMAND_READ.union(AccessFlags::SHADER_READ),
        indirect_buf,
        0,
        16,
    )
    .map_err(|e| format!("indirect barrier 失敗: {e}"))?;
    enc.try_bind_compute_pipeline(pipe_b)
        .map_err(|e| format!("bind pipe_b 失敗: {e}"))?;
    enc.try_bind_group(0, bg_b)
        .map_err(|e| format!("bind bg_b 失敗: {e}"))?;
    enc.try_push_constants(ShaderStage::COMPUTE, 0, &pc_bytes)
        .map_err(|e| format!("push_constants 失敗: {e}"))?;
    enc.try_dispatch_indirect(indirect_buf, 0)
        .map_err(|e| format!("dispatch_indirect 失敗: {e}"))?;
    enc.try_memory_barrier(
        PipelineStage::COMPUTE_SHADER,
        AccessFlags::SHADER_WRITE,
        PipelineStage::HOST,
        AccessFlags::HOST_READ,
    )
    .map_err(|e| format!("host barrier 失敗: {e}"))?;

    let cb = enc.try_finish().map_err(|e| format!("finish 失敗: {e}"))?;
    let ticket = dev
        .try_submit(QueueRole::Unified, &cb)
        .map_err(|e| format!("submit 失敗: {e}"))?;
    let done = dev
        .try_wait(ticket, 5_000_000_000)
        .map_err(|e| format!("wait 失敗: {e}"))?;
    if !done {
        return Err(String::from(
            "Indirect Xform GPU 実行がタイムアウトしました",
        ));
    }

    let mut readback = vec![0u8; VERTICES * VEC4_BYTES];
    dev.try_read_buffer(out_verts_buf, 0, &mut readback)
        .map_err(|e| format!("頂点 Readback 失敗: {e}"))?;

    let mut max_err: f32 = 0.0;
    for (i, &v) in verts.iter().enumerate() {
        let expected = v.transform_mat4x4(mvp).to_array();
        let base = i.saturating_mul(VEC4_BYTES);
        for (c, &exp_c) in expected.iter().enumerate() {
            let off = base.saturating_add(c.saturating_mul(4));
            let slice = readback
                .get(off..off.saturating_add(4))
                .ok_or_else(|| String::from("頂点 Readback スライス範囲外です"))?;
            let arr = <[u8; 4]>::try_from(slice).map_err(|_| String::from("f32 変換失敗"))?;
            let got_c = f32::from_le_bytes(arr);
            let diff = (got_c - exp_c).abs();
            if !diff.is_finite() || diff > 1e-4 {
                return Err(format!(
                    "頂点変換誤差超過 (v={i}, comp={c}): got={got_c} expected={exp_c} diff={diff}"
                ));
            }
            if diff > max_err {
                max_err = diff;
            }
        }
    }

    let _ = dev.try_destroy_compute_pipeline(pipe_b);
    let _ = dev.try_destroy_compute_pipeline(pipe_a);
    let _ = dev.try_destroy_bind_group(bg_b);
    let _ = dev.try_destroy_bind_group(bg_a);
    let _ = dev.try_destroy_bind_group_layout(layout);
    let _ = dev.try_destroy_shader_module(sh_b);
    let _ = dev.try_destroy_shader_module(sh_a);
    let _ = dev.try_destroy_buffer(out_verts_buf);
    let _ = dev.try_destroy_buffer(in_verts_buf);
    let _ = dev.try_destroy_buffer(indirect_buf);
    let _ = dev.try_destroy_buffer(count_buf);
    let _ = dev.try_collect_garbage();

    Ok(format!("1024/1024 一致, max_err={max_err:.6}"))
}
