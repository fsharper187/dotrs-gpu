use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, SpirvBuilder, StorageClass};

/// Kernel A: 要素数 `N` を読み取り、`(ceil(N / 64), 1, 1)` を Indirect バッファへ出力します。
///
/// binding 0: 入力 `u32` パラメータバッファ (`count = params[0]`)
/// binding 1: 出力 Indirect 引数バッファ (`[x, y, z]`)
pub fn build_indirect_args_kernel() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let fn_ty = b.type_function(void_ty, &[]);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c63 = b.const_u32(63);
    let c64 = b.const_u32(64);

    let rt_u32 = b.type_runtime_array(u32_ty);
    b.decorate(rt_u32, Decoration::ArrayStride, &[4]);
    let in_st = b.type_struct(&[rt_u32]);
    b.decorate(in_st, Decoration::Block, &[]);
    b.member_decorate(in_st, 0, Decoration::Offset, &[0]);
    let out_st = b.type_struct(&[rt_u32]);
    b.decorate(out_st, Decoration::Block, &[]);
    b.member_decorate(out_st, 0, Decoration::Offset, &[0]);

    let p_in = b.type_pointer(StorageClass::StorageBuffer, in_st);
    let p_out = b.type_pointer(StorageClass::StorageBuffer, out_st);
    let p_u32 = b.type_pointer(StorageClass::StorageBuffer, u32_ty);

    let in_buf = b.global_var(p_in, StorageClass::StorageBuffer);
    b.decorate(in_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(in_buf, Decoration::Binding, &[0]);

    let out_buf = b.global_var(p_out, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[1]);

    let (fn_id, _) = b.begin_function(void_ty, fn_ty);
    let p_n = b.access_chain(p_u32, in_buf, &[c0, c0]);
    let n = b.load(u32_ty, p_n);
    let num = b.iadd(u32_ty, n, c63);
    let gx = b.udiv(u32_ty, num, c64);

    let px = b.access_chain(p_u32, out_buf, &[c0, c0]);
    let py = b.access_chain(p_u32, out_buf, &[c0, c1]);
    let pz = b.access_chain(p_u32, out_buf, &[c0, c2]);
    b.store(px, gx);
    b.store(py, c1);
    b.store(pz, c1);
    b.ret();
    b.end_function();

    b.set_entry_point("main", fn_id, [1, 1, 1]);
    b.finish_compute()
}

/// Kernel B: Push Constants の `Matrix4x4`（`ColMajor` 格納）を用いて
/// `Vector4` 頂点配列を GPU 並列変換します（`dotrs` 行ベクトル規約 `v * M` 完全一致）。
///
/// binding 0: 入力 `vec4` 配列
/// binding 1: 出力 `vec4` 配列
/// PushConstant: `mat4` (64 バイト)
pub fn build_xform_kernel(vertex_count: u32) -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let vec4_ty = b.type_vec4();
    let mat4_ty = b.type_mat4();
    let uvec3_ty = b.type_uvec3();
    let fn_ty = b.type_function(void_ty, &[]);

    let c0 = b.const_u32(0);
    let c_count = b.const_u32(vertex_count);

    let rt_vec4 = b.type_runtime_array(vec4_ty);
    b.decorate(rt_vec4, Decoration::ArrayStride, &[16]);
    let in_st = b.type_struct(&[rt_vec4]);
    b.decorate(in_st, Decoration::Block, &[]);
    b.member_decorate(in_st, 0, Decoration::Offset, &[0]);
    let out_st = b.type_struct(&[rt_vec4]);
    b.decorate(out_st, Decoration::Block, &[]);
    b.member_decorate(out_st, 0, Decoration::Offset, &[0]);

    let pc_st = b.type_struct(&[mat4_ty]);
    b.decorate(pc_st, Decoration::Block, &[]);
    b.member_decorate(pc_st, 0, Decoration::Offset, &[0]);
    b.member_decorate(pc_st, 0, Decoration::ColMajor, &[]);
    b.member_decorate(pc_st, 0, Decoration::MatrixStride, &[16]);

    let p_in = b.type_pointer(StorageClass::StorageBuffer, in_st);
    let p_out = b.type_pointer(StorageClass::StorageBuffer, out_st);
    let p_sb_v4 = b.type_pointer(StorageClass::StorageBuffer, vec4_ty);
    let p_pc_st = b.type_pointer(StorageClass::PushConstant, pc_st);
    let p_pc_m4 = b.type_pointer(StorageClass::PushConstant, mat4_ty);
    let p_in_uv3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_in_u32 = b.type_pointer(StorageClass::Input, u32_ty);

    let in_buf = b.global_var(p_in, StorageClass::StorageBuffer);
    b.decorate(in_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(in_buf, Decoration::Binding, &[0]);

    let out_buf = b.global_var(p_out, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[1]);

    let pc_var = b.global_var(p_pc_st, StorageClass::PushConstant);

    let gid_var = b.global_var(p_in_uv3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let (fn_id, _) = b.begin_function(void_ty, fn_ty);
    let p_gx = b.access_chain(p_in_u32, gid_var, &[c0]);
    let idx = b.load(u32_ty, p_gx);
    let cond = b.uless_than(idx, c_count);

    let body_lbl = b.new_label();
    let end_lbl = b.new_label();
    b.selection_merge(end_lbl);
    b.branch_conditional(cond, body_lbl, end_lbl);

    b.label(body_lbl);
    let p_mat = b.access_chain(p_pc_m4, pc_var, &[c0]);
    let mat = b.load(mat4_ty, p_mat);
    let p_src = b.access_chain(p_sb_v4, in_buf, &[c0, idx]);
    let v_in = b.load(vec4_ty, p_src);
    let v_out = b.matrix_times_vector(vec4_ty, mat, v_in);
    let p_dst = b.access_chain(p_sb_v4, out_buf, &[c0, idx]);
    b.store(p_dst, v_out);
    b.branch(end_lbl);

    b.label(end_lbl);
    b.ret();
    b.end_function();

    b.set_entry_point("main", fn_id, [64, 1, 1]);
    b.finish_compute()
}
