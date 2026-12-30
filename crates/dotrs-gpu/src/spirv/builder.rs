use alloc::string::String;
use alloc::vec::Vec;

use crate::error::GpuResult;
use crate::spirv::verify::verify_words;

/// SPIR-V ID 値型です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvId(pub u32);

/// SPIR-V Capability 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Capability {
    Shader = 1,
    Int64 = 11,
    Int16 = 22,
    VariablePointersStorageBuffer = 4441,
}

/// SPIR-V StorageClass 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum StorageClass {
    UniformConstant = 0,
    Input = 1,
    Uniform = 2,
    Output = 3,
    Workgroup = 4,
    Private = 6,
    Function = 7,
    PushConstant = 9,
    StorageBuffer = 12,
}

/// SPIR-V BuiltIn 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BuiltIn {
    WorkgroupId = 26,
    LocalInvocationId = 27,
    GlobalInvocationId = 28,
}

/// SPIR-V Decoration 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Decoration {
    Block = 2,
    ColMajor = 5,
    ArrayStride = 6,
    MatrixStride = 7,
    BuiltIn = 11,
    DescriptorSet = 34,
    Binding = 33,
    Offset = 35,
}

/// 関数定義の内部保持構造体（ローカル変数の先頭ブロック自動集約対応）です。
pub(crate) struct BuiltFunction {
    pub(crate) header: Vec<u32>,
    pub(crate) first_label: Vec<u32>,
    pub(crate) locals: Vec<u32>,
    pub(crate) body: Vec<u32>,
}

/// Vulkan 1.3 / Mesa NIR 厳格準拠の型付き最小 SPIR-V ビルダです。
pub struct SpirvBuilder {
    next_id: u32,
    pub(crate) capabilities: Vec<u32>,
    pub(crate) names: Vec<u32>,
    pub(crate) decorations: Vec<u32>,
    pub(crate) globals: Vec<u32>,
    pub(crate) interface_vars: Vec<u32>,
    pub(crate) functions: Vec<BuiltFunction>,
    pub(crate) active_fn: Option<BuiltFunction>,
    pub(crate) entry_name: String,
    pub(crate) entry_id: Option<SpirvId>,
    pub(crate) local_size: [u32; 3],
    // 重複禁止型・定数キャッシュ
    void_ty: Option<SpirvId>,
    bool_ty: Option<SpirvId>,
    int_tys: Vec<(u32, u32, SpirvId)>,
    float_tys: Vec<(u32, SpirvId)>,
    vec_tys: Vec<(SpirvId, u32, SpirvId)>,
    mat_tys: Vec<(SpirvId, u32, SpirvId)>,
    ptr_tys: Vec<(StorageClass, SpirvId, SpirvId)>,
    fn_tys: Vec<(SpirvId, Vec<SpirvId>, SpirvId)>,
    const_u32: Vec<(u32, SpirvId)>,
    const_i32: Vec<(i32, SpirvId)>,
    const_bool: Vec<(bool, SpirvId)>,
    const_f32: Vec<(u32, SpirvId)>,
}

pub(crate) fn push_inst(dst: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let wc = operands.len().saturating_add(1) as u32;
    dst.push((wc << 16) | (opcode as u32));
    dst.extend_from_slice(operands);
}

pub(crate) fn encode_spirv_string(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total = bytes.len().saturating_add(1);
    let words = total.div_ceil(4);
    let mut out = Vec::with_capacity(words);
    for w in 0..words {
        let base = w.saturating_mul(4);
        let b0 = bytes.get(base).copied().unwrap_or(0);
        let b1 = bytes.get(base.saturating_add(1)).copied().unwrap_or(0);
        let b2 = bytes.get(base.saturating_add(2)).copied().unwrap_or(0);
        let b3 = bytes.get(base.saturating_add(3)).copied().unwrap_or(0);
        out.push(u32::from_le_bytes([b0, b1, b2, b3]));
    }
    out
}

impl Default for SpirvBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SpirvBuilder {
    /// 空の SPIR-V Compute シェーダビルダを生成します（`Capability::Shader` 自動登録）。
    pub fn new() -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            globals: Vec::new(),
            interface_vars: Vec::new(),
            functions: Vec::new(),
            active_fn: None,
            entry_name: String::from("main"),
            entry_id: None,
            local_size: [1, 1, 1],
            void_ty: None,
            bool_ty: None,
            int_tys: Vec::new(),
            float_tys: Vec::new(),
            vec_tys: Vec::new(),
            mat_tys: Vec::new(),
            ptr_tys: Vec::new(),
            fn_tys: Vec::new(),
            const_u32: Vec::new(),
            const_i32: Vec::new(),
            const_bool: Vec::new(),
            const_f32: Vec::new(),
        };
        b.capability(Capability::Shader);
        b
    }

    pub(crate) fn alloc_id(&mut self) -> SpirvId {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        SpirvId(id)
    }

    /// Capability を重複なく追加します。
    pub fn capability(&mut self, cap: Capability) {
        let val = cap as u32;
        if !self.capabilities.contains(&val) {
            self.capabilities.push(val);
        }
    }

    /// エントリポイント名と `LocalSize` を設定します。
    pub fn set_entry_point(&mut self, name: &str, func: SpirvId, local_size: [u32; 3]) {
        self.entry_name = String::from(name);
        self.entry_id = Some(func);
        self.local_size = local_size;
    }

    /// デバッグ名（`OpName`）を付与します。
    pub fn name(&mut self, target: SpirvId, name: &str) {
        let mut ops = alloc::vec![target.0];
        ops.extend(encode_spirv_string(name));
        push_inst(&mut self.names, 5, &ops);
    }

    /// 構造体メンバ名（`OpMemberName`）を付与します。
    pub fn member_name(&mut self, struct_ty: SpirvId, member: u32, name: &str) {
        let mut ops = alloc::vec![struct_ty.0, member];
        ops.extend(encode_spirv_string(name));
        push_inst(&mut self.names, 6, &ops);
    }

    /// `OpDecorate` を追加します。
    pub fn decorate(&mut self, target: SpirvId, decoration: Decoration, args: &[u32]) {
        let mut ops = alloc::vec![target.0, decoration as u32];
        ops.extend_from_slice(args);
        push_inst(&mut self.decorations, 71, &ops);
    }

    /// `OpMemberDecorate` を追加します。
    pub fn member_decorate(
        &mut self,
        struct_ty: SpirvId,
        member: u32,
        decoration: Decoration,
        args: &[u32],
    ) {
        let mut ops = alloc::vec![struct_ty.0, member, decoration as u32];
        ops.extend_from_slice(args);
        push_inst(&mut self.decorations, 72, &ops);
    }

    pub fn type_void(&mut self) -> SpirvId {
        if let Some(id) = self.void_ty {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 19, &[id.0]);
        self.void_ty = Some(id);
        id
    }

    pub fn type_bool(&mut self) -> SpirvId {
        if let Some(id) = self.bool_ty {
            return id;
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 20, &[id.0]);
        self.bool_ty = Some(id);
        id
    }

    pub fn type_int(&mut self, width: u32, signedness: u32) -> SpirvId {
        for &(w, s, id) in &self.int_tys {
            if w == width && s == signedness {
                return id;
            }
        }
        if width == 64 {
            self.capability(Capability::Int64);
        } else if width == 16 {
            self.capability(Capability::Int16);
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 21, &[id.0, width, signedness]);
        self.int_tys.push((width, signedness, id));
        id
    }

    pub fn type_u32(&mut self) -> SpirvId {
        self.type_int(32, 0)
    }

    pub fn type_i32(&mut self) -> SpirvId {
        self.type_int(32, 1)
    }

    pub fn type_u64(&mut self) -> SpirvId {
        self.type_int(64, 0)
    }

    pub fn type_float(&mut self, width: u32) -> SpirvId {
        for &(w, id) in &self.float_tys {
            if w == width {
                return id;
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 22, &[id.0, width]);
        self.float_tys.push((width, id));
        id
    }

    pub fn type_f32(&mut self) -> SpirvId {
        self.type_float(32)
    }

    pub fn type_vector(&mut self, elem: SpirvId, count: u32) -> SpirvId {
        for &(e, c, id) in &self.vec_tys {
            if e == elem && c == count {
                return id;
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 23, &[id.0, elem.0, count]);
        self.vec_tys.push((elem, count, id));
        id
    }

    pub fn type_vec4(&mut self) -> SpirvId {
        let f = self.type_f32();
        self.type_vector(f, 4)
    }

    pub fn type_uvec3(&mut self) -> SpirvId {
        let u = self.type_u32();
        self.type_vector(u, 3)
    }

    pub fn type_matrix(&mut self, col_vec: SpirvId, col_count: u32) -> SpirvId {
        for &(cv, cc, id) in &self.mat_tys {
            if cv == col_vec && cc == col_count {
                return id;
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 24, &[id.0, col_vec.0, col_count]);
        self.mat_tys.push((col_vec, col_count, id));
        id
    }

    pub fn type_mat4(&mut self) -> SpirvId {
        let v4 = self.type_vec4();
        self.type_matrix(v4, 4)
    }

    pub fn type_array(&mut self, elem: SpirvId, len_const: SpirvId) -> SpirvId {
        let id = self.alloc_id();
        push_inst(&mut self.globals, 28, &[id.0, elem.0, len_const.0]);
        id
    }

    pub fn type_runtime_array(&mut self, elem: SpirvId) -> SpirvId {
        let id = self.alloc_id();
        push_inst(&mut self.globals, 29, &[id.0, elem.0]);
        id
    }

    pub fn type_struct(&mut self, members: &[SpirvId]) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(members.len().saturating_add(1));
        ops.push(id.0);
        for m in members {
            ops.push(m.0);
        }
        push_inst(&mut self.globals, 30, &ops);
        id
    }

    pub fn type_pointer(&mut self, storage: StorageClass, pointee: SpirvId) -> SpirvId {
        for &(sc, pt, id) in &self.ptr_tys {
            if sc == storage && pt == pointee {
                return id;
            }
        }
        let id = self.alloc_id();
        push_inst(&mut self.globals, 32, &[id.0, storage as u32, pointee.0]);
        self.ptr_tys.push((storage, pointee, id));
        id
    }

    pub fn type_function(&mut self, ret: SpirvId, params: &[SpirvId]) -> SpirvId {
        for (r, ps, id) in &self.fn_tys {
            if *r == ret && ps.as_slice() == params {
                return *id;
            }
        }
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(params.len().saturating_add(2));
        ops.push(id.0);
        ops.push(ret.0);
        for p in params {
            ops.push(p.0);
        }
        push_inst(&mut self.globals, 33, &ops);
        self.fn_tys.push((ret, params.to_vec(), id));
        id
    }

    pub fn const_bool(&mut self, val: bool) -> SpirvId {
        for &(v, id) in &self.const_bool {
            if v == val {
                return id;
            }
        }
        let ty = self.type_bool();
        let id = self.alloc_id();
        push_inst(&mut self.globals, if val { 41 } else { 42 }, &[ty.0, id.0]);
        self.const_bool.push((val, id));
        id
    }

    pub fn const_u32(&mut self, val: u32) -> SpirvId {
        for &(v, id) in &self.const_u32 {
            if v == val {
                return id;
            }
        }
        let ty = self.type_u32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, 43, &[ty.0, id.0, val]);
        self.const_u32.push((val, id));
        id
    }

    pub fn const_i32(&mut self, val: i32) -> SpirvId {
        for &(v, id) in &self.const_i32 {
            if v == val {
                return id;
            }
        }
        let ty = self.type_i32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, 43, &[ty.0, id.0, val as u32]);
        self.const_i32.push((val, id));
        id
    }

    pub fn const_u64(&mut self, val: u64) -> SpirvId {
        let ty = self.type_u64();
        let id = self.alloc_id();
        let lo = (val & 0xFFFF_FFFF) as u32;
        let hi = (val >> 32) as u32;
        push_inst(&mut self.globals, 43, &[ty.0, id.0, lo, hi]);
        id
    }

    pub fn const_f32(&mut self, val: f32) -> SpirvId {
        let bits = val.to_bits();
        for &(b, id) in &self.const_f32 {
            if b == bits {
                return id;
            }
        }
        let ty = self.type_f32();
        let id = self.alloc_id();
        push_inst(&mut self.globals, 43, &[ty.0, id.0, bits]);
        self.const_f32.push((bits, id));
        id
    }

    pub fn const_composite(&mut self, ty: SpirvId, elems: &[SpirvId]) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(elems.len().saturating_add(2));
        ops.push(ty.0);
        ops.push(id.0);
        for e in elems {
            ops.push(e.0);
        }
        push_inst(&mut self.globals, 44, &ops);
        id
    }

    /// グローバル変数（StorageBuffer / PushConstant / Workgroup / Input 等）を宣言します。
    pub fn global_var(&mut self, ptr_ty: SpirvId, storage: StorageClass) -> SpirvId {
        let id = self.alloc_id();
        push_inst(&mut self.globals, 59, &[ptr_ty.0, id.0, storage as u32]);
        self.interface_vars.push(id.0);
        id
    }

    /// 関数定義を開始し、先頭ラベルを返します。
    pub fn begin_function(&mut self, ret_ty: SpirvId, fn_ty: SpirvId) -> (SpirvId, SpirvId) {
        let fn_id = self.alloc_id();
        let entry_lbl = self.alloc_id();
        let mut header = Vec::new();
        push_inst(&mut header, 54, &[ret_ty.0, fn_id.0, 0, fn_ty.0]);
        let mut first_label = Vec::new();
        push_inst(&mut first_label, 248, &[entry_lbl.0]);
        self.active_fn = Some(BuiltFunction {
            header,
            first_label,
            locals: Vec::new(),
            body: Vec::new(),
        });
        (fn_id, entry_lbl)
    }

    /// 現在の関数のローカル変数（`StorageClass::Function`）を先頭ブロックへ自動集約宣言します。
    pub fn local_var(&mut self, ptr_ty: SpirvId) -> SpirvId {
        let id = self.alloc_id();
        if let Some(f) = self.active_fn.as_mut() {
            push_inst(
                &mut f.locals,
                59,
                &[ptr_ty.0, id.0, StorageClass::Function as u32],
            );
        }
        id
    }

    /// 現在の関数定義を終了します。
    pub fn end_function(&mut self) {
        if let Some(mut f) = self.active_fn.take() {
            push_inst(&mut f.body, 56, &[]);
            self.functions.push(f);
        }
    }

    /// SPIR-V Section 2.4 順序で組み立て、構造検証を通過したワード列を返します。
    pub fn finish_compute(self) -> GpuResult<Vec<u32>> {
        let entry_id = self.entry_id.ok_or_else(|| {
            crate::error::GpuError::new(
                crate::error::GpuErrorKind::InvalidSpirv,
                "エントリポイントが設定されていません",
            )
        })?;
        let mut words = Vec::with_capacity(256);
        // 1. Header (SPIR-V 1.5)
        words.push(crate::spirv::verify::SPIRV_MAGIC);
        words.push(0x0001_0500);
        words.push(0);
        words.push(self.next_id);
        words.push(0);
        // 2. OpCapability
        for cap in &self.capabilities {
            push_inst(&mut words, 17, &[*cap]);
        }
        // 3. OpMemoryModel(Logical, GLSL450)
        push_inst(&mut words, 14, &[0, 1]);
        // 4. OpEntryPoint(GLCompute) + 全関連グローバル OpVariable ID
        let mut ep_ops = alloc::vec![5, entry_id.0];
        ep_ops.extend(encode_spirv_string(&self.entry_name));
        ep_ops.extend_from_slice(&self.interface_vars);
        push_inst(&mut words, 15, &ep_ops);
        // 5. OpExecutionMode(LocalSize)
        push_inst(
            &mut words,
            16,
            &[
                entry_id.0,
                17,
                self.local_size.first().copied().unwrap_or(1),
                self.local_size.get(1).copied().unwrap_or(1),
                self.local_size.get(2).copied().unwrap_or(1),
            ],
        );
        // 6. OpName / OpMemberName
        words.extend_from_slice(&self.names);
        // 7. OpDecorate / OpMemberDecorate
        words.extend_from_slice(&self.decorations);
        // 8. Types / Constants / Global Variables
        words.extend_from_slice(&self.globals);
        // 9. Functions (locals hoisted to start of first block)
        for f in &self.functions {
            words.extend_from_slice(&f.header);
            words.extend_from_slice(&f.first_label);
            words.extend_from_slice(&f.locals);
            words.extend_from_slice(&f.body);
        }
        let _ = verify_words(&words)?;
        Ok(words)
    }
}
