use alloc::format;
use alloc::vec::Vec;

use crate::error::{GpuError, GpuErrorKind, GpuResult};

/// SPIR-V マジックナンバーです。
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// 受け入れる Bound ID 上限です。
pub const SPIRV_MAX_BOUND: u32 = 4_194_304;

const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_MATRIX: u16 = 24;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COPY_OBJECT: u16 = 83;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_SNEGATE: u16 = 126;
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_UDIV: u16 = 134;
const OP_FDIV: u16 = 136;
const OP_UMOD: u16 = 137;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_MATRIX_TIMES_VECTOR: u16 = 145;
const OP_DOT: u16 = 148;
const OP_IADD_CARRY: u16 = 149;
const OP_UMUL_EXTENDED: u16 = 151;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_UGREATER_THAN: u16 = 172;
const OP_SGREATER_THAN: u16 = 173;
const OP_UGREATER_THAN_EQUAL: u16 = 174;
const OP_ULESS_THAN: u16 = 176;
const OP_SLESS_THAN: u16 = 177;
const OP_ULESS_THAN_EQUAL: u16 = 178;
const OP_FORD_EQUAL: u16 = 180;
const OP_FORD_NOT_EQUAL: u16 = 182;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_IADD: u16 = 234;
const OP_ATOMIC_UMIN: u16 = 236;
const OP_ATOMIC_UMAX: u16 = 238;
const OP_LABEL: u16 = 248;

const EXECUTION_MODEL_FRAGMENT: u32 = 4;
const EXECUTION_MODE_ORIGIN_UPPER_LEFT: u32 = 7;

/// 検証済み SPIR-V モジュールの概要情報です。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedSpirvInfo {
    pub version_major: u8,
    pub version_minor: u8,
    pub bound: u32,
    pub word_count: usize,
    pub entry_point_count: usize,
}

fn result_id_word_index(opcode: u16) -> Option<usize> {
    match opcode {
        OP_TYPE_VOID
        | OP_TYPE_BOOL
        | OP_TYPE_INT
        | OP_TYPE_FLOAT
        | OP_TYPE_VECTOR
        | OP_TYPE_MATRIX
        | OP_TYPE_IMAGE
        | OP_TYPE_SAMPLER
        | OP_TYPE_SAMPLED_IMAGE
        | OP_TYPE_ARRAY
        | OP_TYPE_RUNTIME_ARRAY
        | OP_TYPE_STRUCT
        | OP_TYPE_POINTER
        | OP_TYPE_FUNCTION
        | OP_LABEL => Some(1),
        OP_CONSTANT_TRUE
        | OP_CONSTANT_FALSE
        | OP_CONSTANT
        | OP_CONSTANT_COMPOSITE
        | OP_FUNCTION
        | OP_VARIABLE
        | OP_LOAD
        | OP_ACCESS_CHAIN
        | OP_VECTOR_SHUFFLE
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COPY_OBJECT
        | OP_SAMPLED_IMAGE
        | OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ
        | OP_CONVERT_F_TO_U
        | OP_CONVERT_F_TO_S
        | OP_CONVERT_S_TO_F
        | OP_CONVERT_U_TO_F
        | OP_BITCAST
        | OP_SNEGATE
        | OP_FNEGATE
        | OP_IADD
        | OP_FADD
        | OP_ISUB
        | OP_FSUB
        | OP_IMUL
        | OP_FMUL
        | OP_UDIV
        | OP_FDIV
        | OP_UMOD
        | OP_VECTOR_TIMES_SCALAR
        | OP_MATRIX_TIMES_VECTOR
        | OP_DOT
        | OP_IADD_CARRY
        | OP_UMUL_EXTENDED
        | OP_SELECT
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_UGREATER_THAN
        | OP_SGREATER_THAN
        | OP_UGREATER_THAN_EQUAL
        | OP_ULESS_THAN
        | OP_SLESS_THAN
        | OP_ULESS_THAN_EQUAL
        | OP_FORD_EQUAL
        | OP_FORD_NOT_EQUAL
        | OP_FORD_LESS_THAN
        | OP_FORD_GREATER_THAN
        | OP_FORD_LESS_THAN_EQUAL
        | OP_FORD_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_LEFT_LOGICAL
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_NOT
        | OP_ATOMIC_EXCHANGE
        | OP_ATOMIC_IADD
        | OP_ATOMIC_UMIN
        | OP_ATOMIC_UMAX => Some(2),
        _ => None,
    }
}

fn is_valid_execution_model(model: u32) -> bool {
    matches!(model, 0..=6 | 5313 | 5314 | 5364 | 5365)
}

/// バイト列をリトルエンディアン 32-bit ワード列へ変換しつつ SPIR-V 構造検証を行います。
pub fn parse_and_verify_bytes(bytes: &[u8]) -> GpuResult<(Vec<u32>, VerifiedSpirvInfo)> {
    if bytes.is_empty() || (bytes.len() % 4) != 0 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "SPIR-V バイト列は空でなく 4 バイト倍数である必要があります",
        ));
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        let arr = <[u8; 4]>::try_from(chunk)
            .map_err(|_| GpuError::new(GpuErrorKind::InvalidSpirv, "SPIR-V 変換エラーです"))?;
        words.push(u32::from_le_bytes(arr));
    }
    let info = verify_words(&words)?;
    Ok((words, info))
}

/// SPIR-V ワード列の構造整合性をドライバ投入前に検証します。
pub fn verify_words(words: &[u32]) -> GpuResult<VerifiedSpirvInfo> {
    if words.len() < 5 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "SPIR-V ヘッダ（5 ワード）が不足しています",
        ));
    }
    let magic = words.first().copied().unwrap_or(0);
    if magic != SPIRV_MAGIC {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            format!("不正な SPIR-V マジックナンバーです: 0x{magic:08x}"),
        ));
    }
    let version = words.get(1).copied().unwrap_or(0);
    let major = ((version >> 16) & 0xFF) as u8;
    let minor = ((version >> 8) & 0xFF) as u8;
    let low_ok = (version & 0xFF00_00FF) == 0;
    if !low_ok || major != 1 || minor > 6 {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            format!("未対応の SPIR-V バージョンです: {major}.{minor}"),
        ));
    }
    let bound = words.get(3).copied().unwrap_or(0);
    if bound == 0 || bound > SPIRV_MAX_BOUND {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            format!("不正な SPIR-V Bound 値です: {bound}"),
        ));
    }

    let mut pos = 5usize;
    let mut entry_points: Vec<(u32, u32)> = Vec::new();
    let mut origin_upper_left_entries: Vec<u32> = Vec::new();
    let mut defined_functions: Vec<u32> = Vec::new();
    let mut has_memory_model = false;
    let mut in_function = false;
    let mut has_shader_non_uniform_cap = false;
    let mut uses_non_uniform_dec = false;

    while pos < words.len() {
        let header = words.get(pos).copied().unwrap_or(0);
        let word_count = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        if word_count == 0 {
            return Err(GpuError::new(
                GpuErrorKind::InvalidSpirv,
                "命令語数が 0 の不正な SPIR-V 命令が検出されました",
            ));
        }
        let end = pos.checked_add(word_count).ok_or_else(|| {
            GpuError::new(GpuErrorKind::InvalidSpirv, "SPIR-V 命令長が溢れました")
        })?;
        if end > words.len() {
            return Err(GpuError::new(
                GpuErrorKind::InvalidSpirv,
                "SPIR-V 命令がスライス終端を超過しています",
            ));
        }

        if let Some(id_off) = result_id_word_index(opcode) {
            if id_off >= word_count {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidSpirv,
                    "SPIR-V 結果 ID オペランドが欠落しています",
                ));
            }
            let rid = words.get(pos.saturating_add(id_off)).copied().unwrap_or(0);
            if rid == 0 || rid >= bound {
                return Err(GpuError::new(
                    GpuErrorKind::InvalidSpirv,
                    format!("SPIR-V 結果 ID ({rid}) が Bound ({bound}) の範囲外です"),
                ));
            }
        }

        match opcode {
            17 => {
                // OpCapability
                if word_count >= 2 && words.get(pos.saturating_add(1)).copied() == Some(5301) {
                    has_shader_non_uniform_cap = true;
                }
            }
            71 => {
                // OpDecorate
                if word_count >= 3 && words.get(pos.saturating_add(2)).copied() == Some(5300) {
                    uses_non_uniform_dec = true;
                }
            }
            OP_MEMORY_MODEL => {
                if word_count != 3 {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        "OpMemoryModel の語数が不正です",
                    ));
                }
                has_memory_model = true;
            }
            OP_ENTRY_POINT => {
                if word_count < 4 {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        "OpEntryPoint のオペランドが不足しています",
                    ));
                }
                let model = words
                    .get(pos.saturating_add(1))
                    .copied()
                    .unwrap_or(u32::MAX);
                if !is_valid_execution_model(model) {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        format!("不正な ExecutionModel です: {model}"),
                    ));
                }
                let eid = words.get(pos.saturating_add(2)).copied().unwrap_or(0);
                if eid == 0 || eid >= bound {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        "OpEntryPoint の関数 ID が範囲外です",
                    ));
                }
                entry_points.push((model, eid));
            }
            OP_EXECUTION_MODE => {
                if word_count >= 3 {
                    let eid = words.get(pos.saturating_add(1)).copied().unwrap_or(0);
                    let mode = words.get(pos.saturating_add(2)).copied().unwrap_or(0);
                    if mode == EXECUTION_MODE_ORIGIN_UPPER_LEFT {
                        origin_upper_left_entries.push(eid);
                    }
                }
            }
            OP_FUNCTION => {
                if in_function {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        "ネストされた OpFunction は無効です",
                    ));
                }
                let fid = words.get(pos.saturating_add(2)).copied().unwrap_or(0);
                defined_functions.push(fid);
                in_function = true;
            }
            OP_FUNCTION_END => {
                if !in_function {
                    return Err(GpuError::new(
                        GpuErrorKind::InvalidSpirv,
                        "対応する OpFunction のない OpFunctionEnd です",
                    ));
                }
                in_function = false;
            }
            _ => {}
        }

        pos = end;
    }

    if in_function {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "OpFunctionEnd が欠落しています",
        ));
    }
    if !has_memory_model {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "OpMemoryModel が欠落しています",
        ));
    }
    if uses_non_uniform_dec && !has_shader_non_uniform_cap {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "Decoration::NonUniform 使用時は Capability::ShaderNonUniform が必須です",
        ));
    }
    if entry_points.is_empty() {
        return Err(GpuError::new(
            GpuErrorKind::InvalidSpirv,
            "OpEntryPoint が存在しません",
        ));
    }
    for &(model, eid) in &entry_points {
        if !defined_functions.contains(&eid) {
            return Err(GpuError::new(
                GpuErrorKind::InvalidSpirv,
                "OpEntryPoint が指す関数定義が存在しません",
            ));
        }
        if model == EXECUTION_MODEL_FRAGMENT && !origin_upper_left_entries.contains(&eid) {
            return Err(GpuError::new(
                GpuErrorKind::InvalidSpirv,
                "Fragment エントリポイントには OpExecutionMode OriginUpperLeft が必須です",
            ));
        }
    }

    Ok(VerifiedSpirvInfo {
        version_major: major,
        version_minor: minor,
        bound,
        word_count: words.len(),
        entry_point_count: entry_points.len(),
    })
}
