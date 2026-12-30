use alloc::vec::Vec;

use crate::spirv::SpirvId;
use crate::spirv::builder_core::{SpirvBuilder, push_inst};

impl SpirvBuilder {
    pub(crate) fn emit_body(&mut self, opcode: u16, operands: &[u32]) {
        if let Some(f) = self.active_fn.as_mut() {
            push_inst(&mut f.body, opcode, operands);
        }
    }

    pub(crate) fn emit_res1(&mut self, opcode: u16, ty: SpirvId, a: SpirvId) -> SpirvId {
        let id = self.alloc_id();
        self.emit_body(opcode, &[ty.0, id.0, a.0]);
        id
    }

    pub(crate) fn emit_res2(
        &mut self,
        opcode: u16,
        ty: SpirvId,
        a: SpirvId,
        b: SpirvId,
    ) -> SpirvId {
        let id = self.alloc_id();
        self.emit_body(opcode, &[ty.0, id.0, a.0, b.0]);
        id
    }

    pub fn iadd(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(128, ty, a, b)
    }

    pub fn isub(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(130, ty, a, b)
    }

    pub fn imul(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(132, ty, a, b)
    }

    pub fn udiv(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(134, ty, a, b)
    }

    pub fn umod(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(137, ty, a, b)
    }

    pub fn snegate(&mut self, ty: SpirvId, a: SpirvId) -> SpirvId {
        self.emit_res1(126, ty, a)
    }

    pub fn iadd_carry(&mut self, result_struct_ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(149, result_struct_ty, a, b)
    }

    pub fn umul_extended(&mut self, result_struct_ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(151, result_struct_ty, a, b)
    }

    pub fn bitwise_and(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(199, ty, a, b)
    }

    pub fn bitwise_or(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(197, ty, a, b)
    }

    pub fn bitwise_xor(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(198, ty, a, b)
    }

    pub fn not(&mut self, ty: SpirvId, a: SpirvId) -> SpirvId {
        self.emit_res1(200, ty, a)
    }

    pub fn shift_left_logical(&mut self, ty: SpirvId, base: SpirvId, shift: SpirvId) -> SpirvId {
        self.emit_res2(196, ty, base, shift)
    }

    pub fn shift_right_logical(&mut self, ty: SpirvId, base: SpirvId, shift: SpirvId) -> SpirvId {
        self.emit_res2(194, ty, base, shift)
    }

    /// 32-bit 符号なし右回転 `(x >> n) | (x << (32 - n))` を合成します。
    pub fn rotr_u32(&mut self, x: SpirvId, n: u32) -> SpirvId {
        let shift = n & 31;
        if shift == 0 {
            return x;
        }
        let u32_ty = self.type_u32();
        let c_r = self.const_u32(shift);
        let c_l = self.const_u32(32u32.saturating_sub(shift));
        let right = self.shift_right_logical(u32_ty, x, c_r);
        let left = self.shift_left_logical(u32_ty, x, c_l);
        self.bitwise_or(u32_ty, right, left)
    }

    /// 32-bit エンディアン反転（Big-Endian ⇄ Little-Endian）を合成します。
    pub fn bswap_u32(&mut self, x: SpirvId) -> SpirvId {
        let u32_ty = self.type_u32();
        let m1 = self.const_u32(0x00FF_00FF);
        let m2 = self.const_u32(0xFF00_FF00);
        let c8 = self.const_u32(8);
        let c16 = self.const_u32(16);
        let a = self.shift_right_logical(u32_ty, x, c8);
        let a = self.bitwise_and(u32_ty, a, m1);
        let b = self.shift_left_logical(u32_ty, x, c8);
        let b = self.bitwise_and(u32_ty, b, m2);
        let swapped = self.bitwise_or(u32_ty, a, b);
        let hi = self.shift_right_logical(u32_ty, swapped, c16);
        let lo = self.shift_left_logical(u32_ty, swapped, c16);
        self.bitwise_or(u32_ty, hi, lo)
    }

    pub fn fnegate(&mut self, ty: SpirvId, a: SpirvId) -> SpirvId {
        self.emit_res1(127, ty, a)
    }

    pub fn fadd(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(129, ty, a, b)
    }

    pub fn fsub(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(131, ty, a, b)
    }

    pub fn fmul(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(133, ty, a, b)
    }

    pub fn fdiv(&mut self, ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(136, ty, a, b)
    }

    pub fn convert_f_to_u(&mut self, dst_ty: SpirvId, val: SpirvId) -> SpirvId {
        self.emit_res1(109, dst_ty, val)
    }

    pub fn convert_f_to_s(&mut self, dst_ty: SpirvId, val: SpirvId) -> SpirvId {
        self.emit_res1(110, dst_ty, val)
    }

    pub fn convert_s_to_f(&mut self, dst_ty: SpirvId, val: SpirvId) -> SpirvId {
        self.emit_res1(111, dst_ty, val)
    }

    pub fn convert_u_to_f(&mut self, dst_ty: SpirvId, val: SpirvId) -> SpirvId {
        self.emit_res1(112, dst_ty, val)
    }

    pub fn bitcast(&mut self, dst_ty: SpirvId, val: SpirvId) -> SpirvId {
        self.emit_res1(124, dst_ty, val)
    }

    pub fn vector_compose(&mut self, vec_ty: SpirvId, elems: &[SpirvId]) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(elems.len().saturating_add(2));
        ops.push(vec_ty.0);
        ops.push(id.0);
        for e in elems {
            ops.push(e.0);
        }
        self.emit_body(80, &ops);
        id
    }

    pub fn composite_extract(
        &mut self,
        ty: SpirvId,
        composite: SpirvId,
        indices: &[u32],
    ) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(indices.len().saturating_add(3));
        ops.push(ty.0);
        ops.push(id.0);
        ops.push(composite.0);
        ops.extend_from_slice(indices);
        self.emit_body(81, &ops);
        id
    }

    pub fn vector_shuffle(
        &mut self,
        vec_ty: SpirvId,
        v1: SpirvId,
        v2: SpirvId,
        comps: &[u32],
    ) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(comps.len().saturating_add(4));
        ops.push(vec_ty.0);
        ops.push(id.0);
        ops.push(v1.0);
        ops.push(v2.0);
        ops.extend_from_slice(comps);
        self.emit_body(79, &ops);
        id
    }

    pub fn vector_times_scalar(&mut self, vec_ty: SpirvId, v: SpirvId, s: SpirvId) -> SpirvId {
        self.emit_res2(142, vec_ty, v, s)
    }

    pub fn matrix_times_vector(
        &mut self,
        vec_ty: SpirvId,
        matrix: SpirvId,
        vector: SpirvId,
    ) -> SpirvId {
        self.emit_res2(145, vec_ty, matrix, vector)
    }

    pub fn dot(&mut self, f32_ty: SpirvId, a: SpirvId, b: SpirvId) -> SpirvId {
        self.emit_res2(148, f32_ty, a, b)
    }

    pub fn iequal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(170, bty, a, b)
    }

    pub fn inot_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(171, bty, a, b)
    }

    pub fn ugreater_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(172, bty, a, b)
    }

    pub fn sgreater_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(173, bty, a, b)
    }

    pub fn ugreater_than_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(174, bty, a, b)
    }

    pub fn uless_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(176, bty, a, b)
    }

    pub fn sless_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(177, bty, a, b)
    }

    pub fn uless_than_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(178, bty, a, b)
    }

    pub fn ford_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(180, bty, a, b)
    }

    pub fn ford_not_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(182, bty, a, b)
    }

    pub fn ford_less_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(184, bty, a, b)
    }

    pub fn ford_greater_than(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(186, bty, a, b)
    }

    pub fn ford_less_than_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(188, bty, a, b)
    }

    pub fn ford_greater_than_equal(&mut self, a: SpirvId, b: SpirvId) -> SpirvId {
        let bty = self.type_bool();
        self.emit_res2(190, bty, a, b)
    }

    pub fn select(
        &mut self,
        ty: SpirvId,
        cond: SpirvId,
        on_true: SpirvId,
        on_false: SpirvId,
    ) -> SpirvId {
        let id = self.alloc_id();
        self.emit_body(169, &[ty.0, id.0, cond.0, on_true.0, on_false.0]);
        id
    }

    pub fn new_label(&mut self) -> SpirvId {
        self.alloc_id()
    }

    pub fn label(&mut self, lbl: SpirvId) {
        self.emit_body(248, &[lbl.0]);
    }

    pub fn branch(&mut self, target: SpirvId) {
        self.emit_body(249, &[target.0]);
    }

    pub fn branch_conditional(&mut self, cond: SpirvId, true_lbl: SpirvId, false_lbl: SpirvId) {
        self.emit_body(250, &[cond.0, true_lbl.0, false_lbl.0]);
    }

    pub fn selection_merge(&mut self, merge_lbl: SpirvId) {
        self.emit_body(247, &[merge_lbl.0, 0]);
    }

    pub fn loop_merge(&mut self, merge_lbl: SpirvId, continue_lbl: SpirvId) {
        self.emit_body(246, &[merge_lbl.0, continue_lbl.0, 0]);
    }

    pub fn ret(&mut self) {
        self.emit_body(253, &[]);
    }
}
