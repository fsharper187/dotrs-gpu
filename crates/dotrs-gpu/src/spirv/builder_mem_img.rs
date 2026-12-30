use alloc::vec::Vec;

use crate::spirv::builder_core::SpirvBuilder;
use crate::spirv::{Capability, Decoration, ImageOperands, SpirvId, StorageClass};

impl SpirvBuilder {
    pub fn access_chain(&mut self, ptr_ty: SpirvId, base: SpirvId, indices: &[SpirvId]) -> SpirvId {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(indices.len().saturating_add(3));
        ops.push(ptr_ty.0);
        ops.push(id.0);
        ops.push(base.0);
        for idx in indices {
            ops.push(idx.0);
        }
        self.emit_body(65, &ops);
        id
    }

    pub fn load(&mut self, ty: SpirvId, ptr: SpirvId) -> SpirvId {
        self.emit_res1(61, ty, ptr)
    }

    pub fn store(&mut self, ptr: SpirvId, value: SpirvId) {
        self.emit_body(62, &[ptr.0, value.0]);
    }

    /// ワークグループ内制御・メモリバリアです。
    pub fn control_barrier(&mut self, exec_scope: u32, mem_scope: u32, semantics: u32) {
        let c_exec = self.const_u32(exec_scope);
        let c_mem = self.const_u32(mem_scope);
        let c_sem = self.const_u32(semantics);
        self.emit_body(224, &[c_exec.0, c_mem.0, c_sem.0]);
    }

    /// メモリバリア（`OpMemoryBarrier`）です。
    pub fn memory_barrier(&mut self, mem_scope: u32, semantics: u32) {
        let c_mem = self.const_u32(mem_scope);
        let c_sem = self.const_u32(semantics);
        self.emit_body(225, &[c_mem.0, c_sem.0]);
    }

    /// アトミック加算（`OpAtomicIAdd`、旧値を返します）。
    pub fn atomic_iadd(
        &mut self,
        res_ty: SpirvId,
        ptr: SpirvId,
        scope: u32,
        semantics: u32,
        value: SpirvId,
    ) -> SpirvId {
        let c_scope = self.const_u32(scope);
        let c_sem = self.const_u32(semantics);
        let id = self.alloc_id();
        self.emit_body(234, &[res_ty.0, id.0, ptr.0, c_scope.0, c_sem.0, value.0]);
        id
    }

    /// アトミック符号なし最小（`OpAtomicUMin`）。
    pub fn atomic_umin(
        &mut self,
        res_ty: SpirvId,
        ptr: SpirvId,
        scope: u32,
        semantics: u32,
        value: SpirvId,
    ) -> SpirvId {
        let c_scope = self.const_u32(scope);
        let c_sem = self.const_u32(semantics);
        let id = self.alloc_id();
        self.emit_body(236, &[res_ty.0, id.0, ptr.0, c_scope.0, c_sem.0, value.0]);
        id
    }

    /// アトミック符号なし最大（`OpAtomicUMax`）。
    pub fn atomic_umax(
        &mut self,
        res_ty: SpirvId,
        ptr: SpirvId,
        scope: u32,
        semantics: u32,
        value: SpirvId,
    ) -> SpirvId {
        let c_scope = self.const_u32(scope);
        let c_sem = self.const_u32(semantics);
        let id = self.alloc_id();
        self.emit_body(238, &[res_ty.0, id.0, ptr.0, c_scope.0, c_sem.0, value.0]);
        id
    }

    /// アトミック交換（`OpAtomicExchange`）。
    pub fn atomic_exchange(
        &mut self,
        res_ty: SpirvId,
        ptr: SpirvId,
        scope: u32,
        semantics: u32,
        value: SpirvId,
    ) -> SpirvId {
        let c_scope = self.const_u32(scope);
        let c_sem = self.const_u32(semantics);
        let id = self.alloc_id();
        self.emit_body(229, &[res_ty.0, id.0, ptr.0, c_scope.0, c_sem.0, value.0]);
        id
    }

    /// 画像とサンプラーを結合します（消費命令と同一基本ブロック直前で呼び出してください）。
    pub fn sampled_image(
        &mut self,
        sampled_img_ty: SpirvId,
        image: SpirvId,
        sampler: SpirvId,
    ) -> SpirvId {
        self.emit_res2(86, sampled_img_ty, image, sampler)
    }

    /// 暗黙 LOD サンプル（`OpImageSampleImplicitLod`、Fragment シェーダ専用）。
    pub fn image_sample_implicit_lod(
        &mut self,
        res_ty: SpirvId,
        sampled_img: SpirvId,
        coord: SpirvId,
    ) -> SpirvId {
        self.emit_res2(87, res_ty, sampled_img, coord)
    }

    /// 明示 LOD サンプル（`OpImageSampleExplicitLod`、Vertex / Fragment / Compute 全対応）。
    pub fn image_sample_explicit_lod(
        &mut self,
        res_ty: SpirvId,
        sampled_img: SpirvId,
        coord: SpirvId,
        lod: SpirvId,
    ) -> SpirvId {
        let id = self.alloc_id();
        self.emit_body(
            88,
            &[
                res_ty.0,
                id.0,
                sampled_img.0,
                coord.0,
                ImageOperands::Lod as u32,
                lod.0,
            ],
        );
        id
    }

    /// 分離 Image 変数＋Sampler 変数から同一ブロック内で結合し暗黙 LOD サンプルを行います。
    pub fn sample_texture_implicit(
        &mut self,
        res_ty: SpirvId,
        img_ty: SpirvId,
        img_var: SpirvId,
        sampler_var: SpirvId,
        coord: SpirvId,
    ) -> SpirvId {
        let sampler_ty = self.type_sampler();
        let si_ty = self.type_sampled_image(img_ty);
        let img = self.load(img_ty, img_var);
        let samp = self.load(sampler_ty, sampler_var);
        let si = self.sampled_image(si_ty, img, samp);
        self.image_sample_implicit_lod(res_ty, si, coord)
    }

    /// 分離 Image 変数＋Sampler 変数から同一ブロック内で結合し明示 LOD サンプルを行います。
    #[allow(clippy::too_many_arguments)]
    pub fn sample_texture_lod(
        &mut self,
        res_ty: SpirvId,
        img_ty: SpirvId,
        img_var: SpirvId,
        sampler_var: SpirvId,
        coord: SpirvId,
        lod: SpirvId,
    ) -> SpirvId {
        let sampler_ty = self.type_sampler();
        let si_ty = self.type_sampled_image(img_ty);
        let img = self.load(img_ty, img_var);
        let samp = self.load(sampler_ty, sampler_var);
        let si = self.sampled_image(si_ty, img, samp);
        self.image_sample_explicit_lod(res_ty, si, coord, lod)
    }

    /// 整数座標テクセル直接取得（`OpImageFetch`）。
    pub fn image_fetch(
        &mut self,
        res_ty: SpirvId,
        image: SpirvId,
        coord: SpirvId,
        lod: Option<SpirvId>,
    ) -> SpirvId {
        let id = self.alloc_id();
        match lod {
            Some(l) => self.emit_body(
                95,
                &[
                    res_ty.0,
                    id.0,
                    image.0,
                    coord.0,
                    ImageOperands::Lod as u32,
                    l.0,
                ],
            ),
            None => self.emit_body(95, &[res_ty.0, id.0, image.0, coord.0]),
        }
        id
    }

    /// Storage Image からのテクセル読み取り（`OpImageRead`）。
    pub fn image_read(&mut self, res_ty: SpirvId, image: SpirvId, coord: SpirvId) -> SpirvId {
        self.emit_res2(98, res_ty, image, coord)
    }

    /// Storage Image へのテクセル書き込み（`OpImageWrite`）。
    pub fn image_write(&mut self, image: SpirvId, coord: SpirvId, texel: SpirvId) {
        self.emit_body(99, &[image.0, coord.0, texel.0]);
    }

    /// 値コピー（`OpCopyObject`、NonUniform 修飾対象生成用）。
    pub fn copy_object(&mut self, ty: SpirvId, operand: SpirvId) -> SpirvId {
        self.emit_res1(83, ty, operand)
    }

    /// UniformConstant の固定長または可変長（`runtime_array = true`）テクスチャ配列変数を宣言します。
    pub fn bindless_texture_array(
        &mut self,
        img_ty: SpirvId,
        count: u32,
        runtime_array: bool,
        set: u32,
        binding: u32,
    ) -> SpirvId {
        let arr_ty = if runtime_array {
            self.capability(Capability::RuntimeDescriptorArray);
            self.type_runtime_array(img_ty)
        } else {
            let len_c = self.const_u32(count.max(1));
            self.type_array(img_ty, len_c)
        };
        let p_arr = self.type_pointer(StorageClass::UniformConstant, arr_ty);
        let var = self.global_var(p_arr, StorageClass::UniformConstant);
        self.decorate(var, Decoration::DescriptorSet, &[set]);
        self.decorate(var, Decoration::Binding, &[binding]);
        var
    }

    /// UniformConstant の固定長または可変長サンプラー配列変数を宣言します。
    pub fn bindless_sampler_array(
        &mut self,
        count: u32,
        runtime_array: bool,
        set: u32,
        binding: u32,
    ) -> SpirvId {
        let samp_ty = self.type_sampler();
        let arr_ty = if runtime_array {
            self.capability(Capability::RuntimeDescriptorArray);
            self.type_runtime_array(samp_ty)
        } else {
            let len_c = self.const_u32(count.max(1));
            self.type_array(samp_ty, len_c)
        };
        let p_arr = self.type_pointer(StorageClass::UniformConstant, arr_ty);
        let var = self.global_var(p_arr, StorageClass::UniformConstant);
        self.decorate(var, Decoration::DescriptorSet, &[set]);
        self.decorate(var, Decoration::Binding, &[binding]);
        var
    }

    /// Bindless テクスチャ配列・サンプラー配列から動的インデックスで明示 LOD サンプルします。
    #[allow(clippy::too_many_arguments)]
    pub fn sample_bindless_texture_lod(
        &mut self,
        res_ty: SpirvId,
        img_ty: SpirvId,
        tex_arr_var: SpirvId,
        tex_index: SpirvId,
        samp_arr_var: SpirvId,
        samp_index: SpirvId,
        coord: SpirvId,
        lod: SpirvId,
        non_uniform: bool,
    ) -> SpirvId {
        let u32_ty = self.type_u32();
        let eff_tex_idx = if non_uniform {
            self.capability(Capability::ShaderNonUniform);
            self.capability(Capability::SampledImageArrayNonUniformIndexing);
            let nu = self.copy_object(u32_ty, tex_index);
            self.decorate(nu, Decoration::NonUniform, &[]);
            nu
        } else {
            tex_index
        };
        let p_img = self.type_pointer(StorageClass::UniformConstant, img_ty);
        let tex_ptr = self.access_chain(p_img, tex_arr_var, &[eff_tex_idx]);
        let img = self.load(img_ty, tex_ptr);
        if non_uniform {
            self.decorate(img, Decoration::NonUniform, &[]);
        }
        let samp_ty = self.type_sampler();
        let p_samp = self.type_pointer(StorageClass::UniformConstant, samp_ty);
        let samp_ptr = self.access_chain(p_samp, samp_arr_var, &[samp_index]);
        let samp = self.load(samp_ty, samp_ptr);
        let si_ty = self.type_sampled_image(img_ty);
        let si = self.sampled_image(si_ty, img, samp);
        self.image_sample_explicit_lod(res_ty, si, coord, lod)
    }
}
