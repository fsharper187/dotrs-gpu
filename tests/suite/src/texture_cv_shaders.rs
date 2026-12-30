use alloc::vec::Vec;
use dotrs_gpu::error::GpuResult;
use dotrs_gpu::spirv::{
    BuiltIn, Decoration, Dim, ExecutionModel, ImageFormat, SpirvBuilder, StorageClass,
};

pub(crate) fn build_fullscreen_vs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let f32_ty = b.type_f32();
    let v4 = b.type_vec4();
    let p_in_u = b.type_pointer(StorageClass::Input, u32_ty);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let vid_var = b.global_var(p_in_u, StorageClass::Input);
    b.decorate(vid_var, Decoration::BuiltIn, &[BuiltIn::VertexIndex as u32]);
    let pos_var = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(pos_var, Decoration::BuiltIn, &[BuiltIn::Position as u32]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let vid = b.load(u32_ty, vid_var);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);
    let cf4 = b.const_f32(4.0);
    let cfn1 = b.const_f32(-1.0);
    let p3 = b.fadd(f32_ty, cfn1, cf4);
    // フルスクリーン三角形: (-1,-1), (3,-1), (-1,3)
    let sx = b.bitwise_and(u32_ty, vid, c1);
    let bx = b.inot_equal(sx, c0);
    let x = b.select(f32_ty, bx, p3, cfn1);
    let sy = b.bitwise_and(u32_ty, vid, c2);
    let by = b.inot_equal(sy, c0);
    let y = b.select(f32_ty, by, p3, cfn1);
    let pos = b.vector_compose(v4, &[x, y, cf0, cf1]);
    b.store(pos_var, pos);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Vertex, "main", fid);
    b.finish_vertex()
}

pub(crate) fn build_array_sample_cs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let f32_ty = b.type_f32();
    let v3 = b.type_vec3();
    let v4 = b.type_vec4();
    let uvec3_ty = b.type_uvec3();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 1, 0, 1, ImageFormat::Unknown);
    let samp_ty = b.type_sampler();
    let rt_v4 = b.type_runtime_array(v4);
    b.decorate(rt_v4, Decoration::ArrayStride, &[16]);
    let st = b.type_struct(&[rt_v4]);
    b.decorate(st, Decoration::Block, &[]);
    b.member_decorate(st, 0, Decoration::Offset, &[0]);

    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_samp = b.type_pointer(StorageClass::UniformConstant, samp_ty);
    let p_sb = b.type_pointer(StorageClass::StorageBuffer, st);
    let p_sb_v4 = b.type_pointer(StorageClass::StorageBuffer, v4);
    let p_uv3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_u32 = b.type_pointer(StorageClass::Input, u32_ty);

    let tex_var = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(tex_var, Decoration::DescriptorSet, &[0]);
    b.decorate(tex_var, Decoration::Binding, &[0]);
    let samp_var = b.global_var(p_samp, StorageClass::UniformConstant);
    b.decorate(samp_var, Decoration::DescriptorSet, &[0]);
    b.decorate(samp_var, Decoration::Binding, &[1]);
    let out_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[2]);
    let gid_var = b.global_var(p_uv3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_u32(0);
    let c2 = b.const_u32(2);
    let c6 = b.const_u32(6);
    let cf05 = b.const_f32(0.5);
    let p_gx = b.access_chain(p_u32, gid_var, &[c0]);
    let idx = b.load(u32_ty, p_gx);
    let ok = b.uless_than(idx, c6);
    let lbl_b = b.new_label();
    let lbl_e = b.new_label();
    b.selection_merge(lbl_e);
    b.branch_conditional(ok, lbl_b, lbl_e);
    b.label(lbl_b);
    let layer_u = b.udiv(u32_ty, idx, c2);
    let mip_u = b.umod(u32_ty, idx, c2);
    let layer_f = b.convert_u_to_f(f32_ty, layer_u);
    let mip_f = b.convert_u_to_f(f32_ty, mip_u);
    let coord = b.vector_compose(v3, &[cf05, cf05, layer_f]);
    let val = b.sample_texture_lod(v4, img_ty, tex_var, samp_var, coord, mip_f);
    let p_dst = b.access_chain(p_sb_v4, out_buf, &[c0, idx]);
    b.store(p_dst, val);
    b.branch(lbl_e);
    b.label(lbl_e);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [6, 1, 1]);
    b.finish_compute()
}

pub(crate) fn build_storage_gen_cs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let f32_ty = b.type_f32();
    let v4 = b.type_vec4();
    let uvec2_ty = b.type_uvec2();
    let uvec3_ty = b.type_uvec3();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 2, ImageFormat::Rgba8);
    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_uv3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_u32 = b.type_pointer(StorageClass::Input, u32_ty);

    let img_var = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(img_var, Decoration::DescriptorSet, &[0]);
    b.decorate(img_var, Decoration::Binding, &[0]);
    let gid_var = b.global_var(p_uv3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c11 = b.const_u32(11);
    let c15 = b.const_u32(15);
    let c19 = b.const_u32(19);
    let c23 = b.const_u32(23);
    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);
    let cf_bg = b.const_f32(0.2);

    let px = b.access_chain(p_u32, gid_var, &[c0]);
    let py = b.access_chain(p_u32, gid_var, &[c1]);
    let x = b.load(u32_ty, px);
    let y = b.load(u32_ty, py);

    // (19..23, 11..15) にユニークなテンプレートパターンを書き込み
    let x_ge = b.ugreater_than_equal(x, c19);
    let x_lt = b.uless_than(x, c23);
    let y_ge = b.ugreater_than_equal(y, c11);
    let y_lt = b.uless_than(y, c15);
    let ix_inner = b.select(u32_ty, x_lt, c1, c0);
    let inside_x = b.select(u32_ty, x_ge, ix_inner, c0);
    let iy_inner = b.select(u32_ty, y_lt, c1, c0);
    let inside_y = b.select(u32_ty, y_ge, iy_inner, c0);
    let inside_both = b.bitwise_and(u32_ty, inside_x, inside_y);
    let inside = b.iequal(inside_both, c1);

    let pat_r = b.const_f32(1.0);
    let pat_g = b.const_f32(0.0);
    let r = b.select(f32_ty, inside, pat_r, cf_bg);
    let g = b.select(f32_ty, inside, pat_g, cf_bg);
    let col = b.vector_compose(v4, &[r, g, cf0, cf1]);
    let coord = b.vector_compose(uvec2_ty, &[x, y]);
    let img = b.load(img_ty, img_var);
    b.image_write(img, coord, col);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [8, 8, 1]);
    b.finish_compute()
}

pub(crate) fn build_cv_sad_cs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let u32_ty = b.type_u32();
    let f32_ty = b.type_f32();
    let v2 = b.type_vec2();
    let v4 = b.type_vec4();
    let uvec3_ty = b.type_uvec3();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 1, ImageFormat::Unknown);
    let samp_ty = b.type_sampler();
    let rt_f32 = b.type_runtime_array(f32_ty);
    b.decorate(rt_f32, Decoration::ArrayStride, &[4]);
    let st = b.type_struct(&[rt_f32]);
    b.decorate(st, Decoration::Block, &[]);
    b.member_decorate(st, 0, Decoration::Offset, &[0]);

    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_samp = b.type_pointer(StorageClass::UniformConstant, samp_ty);
    let p_sb = b.type_pointer(StorageClass::StorageBuffer, st);
    let p_sb_f32 = b.type_pointer(StorageClass::StorageBuffer, f32_ty);
    let p_uv3 = b.type_pointer(StorageClass::Input, uvec3_ty);
    let p_u32 = b.type_pointer(StorageClass::Input, u32_ty);
    let p_fn_u32 = b.type_pointer(StorageClass::Function, u32_ty);
    let p_fn_f32 = b.type_pointer(StorageClass::Function, f32_ty);

    let tex_var = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(tex_var, Decoration::DescriptorSet, &[0]);
    b.decorate(tex_var, Decoration::Binding, &[0]);
    let samp_var = b.global_var(p_samp, StorageClass::UniformConstant);
    b.decorate(samp_var, Decoration::DescriptorSet, &[0]);
    b.decorate(samp_var, Decoration::Binding, &[1]);
    let out_buf = b.global_var(p_sb, StorageClass::StorageBuffer);
    b.decorate(out_buf, Decoration::DescriptorSet, &[0]);
    b.decorate(out_buf, Decoration::Binding, &[2]);
    let gid_var = b.global_var(p_uv3, StorageClass::Input);
    b.decorate(
        gid_var,
        Decoration::BuiltIn,
        &[BuiltIn::GlobalInvocationId as u32],
    );

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let dy_var = b.local_var(p_fn_u32);
    let dx_var = b.local_var(p_fn_u32);
    let sad_var = b.local_var(p_fn_f32);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);
    let c29 = b.const_u32(29);
    let cf0 = b.const_f32(0.0);
    let cf05 = b.const_f32(0.5);
    let cf1 = b.const_f32(1.0);
    let inv32 = b.const_f32(1.0 / 32.0);

    let px = b.access_chain(p_u32, gid_var, &[c0]);
    let py = b.access_chain(p_u32, gid_var, &[c1]);
    let tx = b.load(u32_ty, px);
    let ty = b.load(u32_ty, py);
    let bx = b.uless_than(tx, c29);
    let by = b.uless_than(ty, c29);
    let bx_u = b.select(u32_ty, bx, c1, c0);
    let by_u = b.select(u32_ty, by, c1, c0);
    let bxy = b.bitwise_and(u32_ty, bx_u, by_u);
    let ok = b.iequal(bxy, c1);
    let lbl_body = b.new_label();
    let lbl_end = b.new_label();
    b.selection_merge(lbl_end);
    b.branch_conditional(ok, lbl_body, lbl_end);

    b.label(lbl_body);
    b.store(sad_var, cf0);
    b.store(dy_var, c0);
    let ly_hdr = b.new_label();
    let ly_body = b.new_label();
    let ly_cont = b.new_label();
    let ly_end = b.new_label();
    b.branch(ly_hdr);
    b.label(ly_hdr);
    let dy = b.load(u32_ty, dy_var);
    let cy = b.uless_than(dy, c4);
    b.loop_merge(ly_end, ly_cont);
    b.branch_conditional(cy, ly_body, ly_end);
    b.label(ly_body);
    b.store(dx_var, c0);
    let lx_hdr = b.new_label();
    let lx_body = b.new_label();
    let lx_cont = b.new_label();
    let lx_end = b.new_label();
    b.branch(lx_hdr);
    b.label(lx_hdr);
    let dx = b.load(u32_ty, dx_var);
    let cx = b.uless_than(dx, c4);
    b.loop_merge(lx_end, lx_cont);
    b.branch_conditional(cx, lx_body, lx_end);
    b.label(lx_body);
    let sx_u = b.iadd(u32_ty, tx, dx);
    let sx_f = b.convert_u_to_f(f32_ty, sx_u);
    let sx = b.fadd(f32_ty, sx_f, cf05);
    let sy_u = b.iadd(u32_ty, ty, dy);
    let sy_f = b.convert_u_to_f(f32_ty, sy_u);
    let sy = b.fadd(f32_ty, sy_f, cf05);
    let u = b.fmul(f32_ty, sx, inv32);
    let v = b.fmul(f32_ty, sy, inv32);
    let uv = b.vector_compose(v2, &[u, v]);
    let texel = b.sample_texture_lod(v4, img_ty, tex_var, samp_var, uv, cf0);
    let r = b.composite_extract(f32_ty, texel, &[0]);
    let g = b.composite_extract(f32_ty, texel, &[1]);
    let dr = b.fsub(f32_ty, r, cf1);
    let dr_neg = b.fnegate(f32_ty, dr);
    let dr_lt = b.ford_less_than(dr, cf0);
    let dr_abs = b.select(f32_ty, dr_lt, dr_neg, dr);
    let dg_neg = b.fnegate(f32_ty, g);
    let dg_lt = b.ford_less_than(g, cf0);
    let dg_abs = b.select(f32_ty, dg_lt, dg_neg, g);
    let err = b.fadd(f32_ty, dr_abs, dg_abs);
    let acc = b.load(f32_ty, sad_var);
    let new_acc = b.fadd(f32_ty, acc, err);
    b.store(sad_var, new_acc);
    b.branch(lx_cont);
    b.label(lx_cont);
    let next_dx = b.iadd(u32_ty, dx, c1);
    b.store(dx_var, next_dx);
    b.branch(lx_hdr);
    b.label(lx_end);
    b.branch(ly_cont);
    b.label(ly_cont);
    let next_dy = b.iadd(u32_ty, dy, c1);
    b.store(dy_var, next_dy);
    b.branch(ly_hdr);
    b.label(ly_end);

    let row_off = b.imul(u32_ty, ty, c29);
    let out_idx = b.iadd(u32_ty, row_off, tx);
    let p_dst = b.access_chain(p_sb_f32, out_buf, &[c0, out_idx]);
    let final_sad = b.load(f32_ty, sad_var);
    b.store(p_dst, final_sad);
    b.branch(lbl_end);
    b.label(lbl_end);
    b.ret();
    b.end_function();
    b.set_entry_point("main", fid, [8, 8, 1]);
    b.finish_compute()
}

pub(crate) fn build_copy_fs() -> GpuResult<Vec<u32>> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.type_void();
    let f32_ty = b.type_f32();
    let v2 = b.type_vec2();
    let v4 = b.type_vec4();
    let img_ty = b.type_image(f32_ty, Dim::D2, 0, 0, 0, 1, ImageFormat::Unknown);
    let samp_ty = b.type_sampler();
    let p_in_v4 = b.type_pointer(StorageClass::Input, v4);
    let p_out_v4 = b.type_pointer(StorageClass::Output, v4);
    let p_img = b.type_pointer(StorageClass::UniformConstant, img_ty);
    let p_samp = b.type_pointer(StorageClass::UniformConstant, samp_ty);
    let frag_coord = b.global_var(p_in_v4, StorageClass::Input);
    b.decorate(
        frag_coord,
        Decoration::BuiltIn,
        &[BuiltIn::FragCoord as u32],
    );
    let out_col = b.global_var(p_out_v4, StorageClass::Output);
    b.decorate(out_col, Decoration::Location, &[0]);
    let tex_var = b.global_var(p_img, StorageClass::UniformConstant);
    b.decorate(tex_var, Decoration::DescriptorSet, &[0]);
    b.decorate(tex_var, Decoration::Binding, &[0]);
    let samp_var = b.global_var(p_samp, StorageClass::UniformConstant);
    b.decorate(samp_var, Decoration::DescriptorSet, &[0]);
    b.decorate(samp_var, Decoration::Binding, &[1]);

    let fn_ty = b.type_function(void_ty, &[]);
    let (fid, _) = b.begin_function(void_ty, fn_ty);
    let fc = b.load(v4, frag_coord);
    let inv32 = b.const_f32(1.0 / 32.0);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);
    let u = b.fmul(f32_ty, fx, inv32);
    let v = b.fmul(f32_ty, fy, inv32);
    let uv = b.vector_compose(v2, &[u, v]);
    let lod0 = b.const_f32(0.0);
    let col = b.sample_texture_lod(v4, img_ty, tex_var, samp_var, uv, lod0);
    b.store(out_col, col);
    b.ret();
    b.end_function();
    b.set_entry_point_stage(ExecutionModel::Fragment, "main", fid);
    b.finish_fragment()
}
