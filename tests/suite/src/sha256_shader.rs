use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{BuiltIn, Decoration, SpirvBuilder, StorageClass};

const K256: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// FIPS 180-4 準拠 SHA-256（36B Nonce 付きメッセージ → 32B ダイジェスト）Compute カーネルを
/// 内製 `SpirvBuilder` のみで構築します（`local_size_x = 64`）。
///
/// binding 0: 入力 `u32` 配列（1 ジョブ 9 ワード = 36 バイト）
/// binding 1: 出力 `u32` 配列（1 ジョブ 8 ワード = 32 バイト、BE 表現）
pub fn build_sha256_kernel() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let uvec3_ty = b.type_uvec3();
    let fn_ty = b.type_function(void_ty, &[]);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c7 = b.const_u32(7);
    let c8 = b.const_u32(8);
    let c9 = b.const_u32(9);
    let c10 = b.const_u32(10);
    let c15 = b.const_u32(15);
    let c16 = b.const_u32(16);
    let c64 = b.const_u32(64);
    let c256 = b.const_u32(256);

    let rt_u32 = b.type_runtime_array(u32_ty);
    b.decorate(rt_u32, Decoration::ArrayStride, &[4]);
    let in_struct = b.type_struct(&[rt_u32]);
    b.decorate(in_struct, Decoration::Block, &[]);
    b.member_decorate(in_struct, 0, Decoration::Offset, &[0]);
    let out_struct = b.type_struct(&[rt_u32]);
    b.decorate(out_struct, Decoration::Block, &[]);
    b.member_decorate(out_struct, 0, Decoration::Offset, &[0]);

    let p_sb_in = b.type_pointer(StorageClass::StorageBuffer, in_struct);
    let p_sb_out = b.type_pointer(StorageClass::StorageBuffer, out_struct);
    let p_sb_u32 = b.type_pointer(StorageClass::StorageBuffer, u32_ty);
    let p_in_uvec3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_in_u32 = b.type_pointer(StorageClass::Input, u32_ty);

    let in_buf = b.global_var(p_sb_in, StorageClass::StorageBuffer);
    b.decorate(in_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(in_buf, Decoration::Binding, &[0]);

    let out_buf = b.global_var(p_sb_out, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[1]);

    let gid_var = b.global_var(p_in_uvec3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let arr64_ty = b.type_array(u32_ty, c64);
    let p_fn_arr64 = b.type_pointer(StorageClass::Function, arr64_ty);
    let p_fn_u32 = b.type_pointer(StorageClass::Function, u32_ty);

    let k_ids: Vec<_> = K256.iter().map(|&k| b.const_u32(k)).collect();
    let k_const_arr = b.const_composite(arr64_ty, &k_ids);

    let (fn_id, _entry) = b.begin_function(void_ty, fn_ty);
    let w_var = b.local_var(p_fn_arr64);
    let k_var = b.local_var(p_fn_arr64);
    let a_var = b.local_var(p_fn_u32);
    let b_var = b.local_var(p_fn_u32);
    let c_var = b.local_var(p_fn_u32);
    let d_var = b.local_var(p_fn_u32);
    let e_var = b.local_var(p_fn_u32);
    let f_var = b.local_var(p_fn_u32);
    let g_var = b.local_var(p_fn_u32);
    let h_var = b.local_var(p_fn_u32);
    let i_var = b.local_var(p_fn_u32);

    b.store(k_var, k_const_arr);

    let gid_x_ptr = b.access_chain(p_in_u32, gid_var, &[c0]);
    let gid = b.load(u32_ty, gid_x_ptr);

    let in_bounds = b.uless_than(gid, c256);
    let body_lbl = b.new_label();
    let exit_lbl = b.new_label();
    b.selection_merge(exit_lbl);
    b.branch_conditional(in_bounds, body_lbl, exit_lbl);

    b.label(body_lbl);
    let in_base = b.imul(u32_ty, gid, c9);
    let out_base = b.imul(u32_ty, gid, c8);

    // W[0..9] <- BE(input[in_base + i])
    b.store(i_var, c0);
    let l1_hdr = b.new_label();
    let l1_body = b.new_label();
    let l1_cont = b.new_label();
    let l1_end = b.new_label();
    b.branch(l1_hdr);
    b.label(l1_hdr);
    let l1_i = b.load(u32_ty, i_var);
    let l1_cond = b.uless_than(l1_i, c9);
    b.loop_merge(l1_end, l1_cont);
    b.branch_conditional(l1_cond, l1_body, l1_end);
    b.label(l1_body);
    let src_idx = b.iadd(u32_ty, in_base, l1_i);
    let src_ptr = b.access_chain(p_sb_u32, in_buf, &[c0, src_idx]);
    let raw_w = b.load(u32_ty, src_ptr);
    let be_w = b.bswap_u32(raw_w);
    let w_ptr = b.access_chain(p_fn_u32, w_var, &[l1_i]);
    b.store(w_ptr, be_w);
    b.branch(l1_cont);
    b.label(l1_cont);
    let l1_next = b.iadd(u32_ty, l1_i, c1);
    b.store(i_var, l1_next);
    b.branch(l1_hdr);
    b.label(l1_end);

    // SHA-256 padding for 36-byte (288-bit) message: W[9] = 0x80000000, W[10..15] = 0, W[15] = 288
    let pad_mark = b.const_u32(0x8000_0000);
    let bit_len = b.const_u32(36 * 8);
    let w9_ptr = b.access_chain(p_fn_u32, w_var, &[c9]);
    b.store(w9_ptr, pad_mark);
    for idx in 10u32..15 {
        let ci = b.const_u32(idx);
        let wp = b.access_chain(p_fn_u32, w_var, &[ci]);
        b.store(wp, c0);
    }
    let w15_ptr = b.access_chain(p_fn_u32, w_var, &[c15]);
    b.store(w15_ptr, bit_len);

    // Message schedule expansion: W[16..64]
    b.store(i_var, c16);
    let l2_hdr = b.new_label();
    let l2_body = b.new_label();
    let l2_cont = b.new_label();
    let l2_end = b.new_label();
    b.branch(l2_hdr);
    b.label(l2_hdr);
    let i2 = b.load(u32_ty, i_var);
    let cnd2 = b.uless_than(i2, c64);
    b.loop_merge(l2_end, l2_cont);
    b.branch_conditional(cnd2, l2_body, l2_end);
    b.label(l2_body);
    let idx16 = b.isub(u32_ty, i2, c16);
    let idx15 = b.isub(u32_ty, i2, c15);
    let idx7 = b.isub(u32_ty, i2, c7);
    let idx2 = b.isub(u32_ty, i2, c2);
    let p16 = b.access_chain(p_fn_u32, w_var, &[idx16]);
    let p15 = b.access_chain(p_fn_u32, w_var, &[idx15]);
    let p7 = b.access_chain(p_fn_u32, w_var, &[idx7]);
    let p2 = b.access_chain(p_fn_u32, w_var, &[idx2]);
    let w16 = b.load(u32_ty, p16);
    let w15 = b.load(u32_ty, p15);
    let w7 = b.load(u32_ty, p7);
    let w2 = b.load(u32_ty, p2);
    let r15_7 = b.rotr_u32(w15, 7);
    let r15_18 = b.rotr_u32(w15, 18);
    let s15_3 = b.shift_right_logical(u32_ty, w15, c3);
    let s0 = b.bitwise_xor(u32_ty, r15_7, r15_18);
    let s0 = b.bitwise_xor(u32_ty, s0, s15_3);
    let r2_17 = b.rotr_u32(w2, 17);
    let r2_19 = b.rotr_u32(w2, 19);
    let s2_10 = b.shift_right_logical(u32_ty, w2, c10);
    let s1 = b.bitwise_xor(u32_ty, r2_17, r2_19);
    let s1 = b.bitwise_xor(u32_ty, s1, s2_10);
    let tmp = b.iadd(u32_ty, w16, s0);
    let tmp = b.iadd(u32_ty, tmp, w7);
    let next_w = b.iadd(u32_ty, tmp, s1);
    let dst_w = b.access_chain(p_fn_u32, w_var, &[i2]);
    b.store(dst_w, next_w);
    b.branch(l2_cont);
    b.label(l2_cont);
    let i2_next = b.iadd(u32_ty, i2, c1);
    b.store(i_var, i2_next);
    b.branch(l2_hdr);
    b.label(l2_end);

    // Initialize working state
    let h0_init = b.const_u32(0x6a09_e667);
    let h1_init = b.const_u32(0xbb67_ae85);
    let h2_init = b.const_u32(0x3c6e_f372);
    let h3_init = b.const_u32(0xa54f_f53a);
    let h4_init = b.const_u32(0x510e_527f);
    let h5_init = b.const_u32(0x9b05_688c);
    let h6_init = b.const_u32(0x1f83_d9ab);
    let h7_init = b.const_u32(0x5be0_cd19);
    b.store(a_var, h0_init);
    b.store(b_var, h1_init);
    b.store(c_var, h2_init);
    b.store(d_var, h3_init);
    b.store(e_var, h4_init);
    b.store(f_var, h5_init);
    b.store(g_var, h6_init);
    b.store(h_var, h7_init);

    // 64 compression rounds
    b.store(i_var, c0);
    let l3_hdr = b.new_label();
    let l3_body = b.new_label();
    let l3_cont = b.new_label();
    let l3_end = b.new_label();
    b.branch(l3_hdr);
    b.label(l3_hdr);
    let t = b.load(u32_ty, i_var);
    let cnd3 = b.uless_than(t, c64);
    b.loop_merge(l3_end, l3_cont);
    b.branch_conditional(cnd3, l3_body, l3_end);
    b.label(l3_body);
    let va = b.load(u32_ty, a_var);
    let vb = b.load(u32_ty, b_var);
    let vc = b.load(u32_ty, c_var);
    let vd = b.load(u32_ty, d_var);
    let ve = b.load(u32_ty, e_var);
    let vf = b.load(u32_ty, f_var);
    let vg = b.load(u32_ty, g_var);
    let vh = b.load(u32_ty, h_var);
    let pk = b.access_chain(p_fn_u32, k_var, &[t]);
    let kt = b.load(u32_ty, pk);
    let pw = b.access_chain(p_fn_u32, w_var, &[t]);
    let wt = b.load(u32_ty, pw);

    let re6 = b.rotr_u32(ve, 6);
    let re11 = b.rotr_u32(ve, 11);
    let re25 = b.rotr_u32(ve, 25);
    let big_s1 = b.bitwise_xor(u32_ty, re6, re11);
    let big_s1 = b.bitwise_xor(u32_ty, big_s1, re25);
    let ef = b.bitwise_and(u32_ty, ve, vf);
    let not_e = b.not(u32_ty, ve);
    let neg_g = b.bitwise_and(u32_ty, not_e, vg);
    let ch = b.bitwise_xor(u32_ty, ef, neg_g);
    let t1 = b.iadd(u32_ty, vh, big_s1);
    let t1 = b.iadd(u32_ty, t1, ch);
    let t1 = b.iadd(u32_ty, t1, kt);
    let t1 = b.iadd(u32_ty, t1, wt);

    let ra2 = b.rotr_u32(va, 2);
    let ra13 = b.rotr_u32(va, 13);
    let ra22 = b.rotr_u32(va, 22);
    let big_s0 = b.bitwise_xor(u32_ty, ra2, ra13);
    let big_s0 = b.bitwise_xor(u32_ty, big_s0, ra22);
    let ab = b.bitwise_and(u32_ty, va, vb);
    let ac = b.bitwise_and(u32_ty, va, vc);
    let bc = b.bitwise_and(u32_ty, vb, vc);
    let maj = b.bitwise_xor(u32_ty, ab, ac);
    let maj = b.bitwise_xor(u32_ty, maj, bc);
    let t2 = b.iadd(u32_ty, big_s0, maj);

    b.store(h_var, vg);
    b.store(g_var, vf);
    b.store(f_var, ve);
    let new_e = b.iadd(u32_ty, vd, t1);
    b.store(e_var, new_e);
    b.store(d_var, vc);
    b.store(c_var, vb);
    b.store(b_var, va);
    let new_a = b.iadd(u32_ty, t1, t2);
    b.store(a_var, new_a);
    b.branch(l3_cont);
    b.label(l3_cont);
    let t_next = b.iadd(u32_ty, t, c1);
    b.store(i_var, t_next);
    b.branch(l3_hdr);
    b.label(l3_end);

    let finals = [
        (a_var, h0_init, 0u32),
        (b_var, h1_init, 1),
        (c_var, h2_init, 2),
        (d_var, h3_init, 3),
        (e_var, h4_init, 4),
        (f_var, h5_init, 5),
        (g_var, h6_init, 6),
        (h_var, h7_init, 7),
    ];
    for (var, init_id, off) in finals {
        let v = b.load(u32_ty, var);
        let sum = b.iadd(u32_ty, init_id, v);
        let be_sum = b.bswap_u32(sum);
        let coff = b.const_u32(off);
        let oidx = b.iadd(u32_ty, out_base, coff);
        let optr = b.access_chain(p_sb_u32, out_buf, &[c0, oidx]);
        b.store(optr, be_sum);
    }

    b.branch(exit_lbl);
    b.label(exit_lbl);
    b.ret();
    b.end_function();

    b.set_entry_point("main", fn_id, [64, 1, 1]);
    b.finish_compute()
}
