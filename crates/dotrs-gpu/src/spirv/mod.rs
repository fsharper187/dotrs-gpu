pub use builder_core::SpirvBuilder;
pub use verify::{
    SPIRV_MAGIC, SPIRV_MAX_BOUND, VerifiedSpirvInfo, parse_and_verify_bytes, verify_words,
};

pub mod builder_alu;
pub mod builder_core;
pub mod builder_mem_img;
pub mod verify;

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
    SampledCubeArray = 34,
    StorageImageExtendedFormats = 55,
    VariablePointersStorageBuffer = 4441,
    ShaderNonUniform = 5301,
    RuntimeDescriptorArray = 5302,
    UniformBufferArrayNonUniformIndexing = 5306,
    SampledImageArrayNonUniformIndexing = 5307,
    StorageBufferArrayNonUniformIndexing = 5308,
    StorageImageArrayNonUniformIndexing = 5309,
}

/// SPIR-V ExecutionModel 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ExecutionModel {
    Vertex = 0,
    Fragment = 4,
    GLCompute = 5,
}

/// SPIR-V ExecutionMode 列挙値です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ExecutionMode {
    OriginUpperLeft = 7,
    DepthReplacing = 12,
    LocalSize = 17,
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
    Position = 0,
    PointSize = 1,
    FragCoord = 15,
    FrontFacing = 17,
    FragDepth = 22,
    WorkgroupId = 26,
    LocalInvocationId = 27,
    GlobalInvocationId = 28,
    VertexIndex = 42,
    InstanceIndex = 43,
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
    Flat = 14,
    NonWritable = 24,
    NonReadable = 25,
    Location = 30,
    Component = 31,
    Index = 32,
    Binding = 33,
    DescriptorSet = 34,
    Offset = 35,
    NonUniform = 5300,
}

/// SPIR-V 画像次元です。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Dim {
    D1 = 0,
    D2 = 1,
    D3 = 2,
    Cube = 3,
}

/// SPIR-V 画像フォーマットです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ImageFormat {
    Unknown = 0,
    Rgba32f = 1,
    Rgba16f = 2,
    R32f = 3,
    Rgba8 = 4,
    Rg32f = 6,
    Rg16f = 7,
    R11fG11fB10f = 8,
    R16f = 9,
    Rgba16 = 10,
    Rg16 = 12,
    Rg8 = 13,
    R16 = 14,
    R8 = 15,
    R32i = 24,
    Rgba32ui = 30,
    R32ui = 33,
    Rg32ui = 35,
}

/// SPIR-V 画像オペランドビットマスクです。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ImageOperands {
    None = 0,
    Bias = 1,
    Lod = 2,
}
