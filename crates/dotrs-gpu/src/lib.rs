#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod allocator;
mod command;
mod device;
mod device_ops;
mod device_submit;
mod instance;
mod mock;

pub use allocator::AllocatorStats;
pub use capabilities::{
    AdapterInfo, AdapterKind, DeviceCapabilities, QueueRole, SubgroupOperations,
};
pub use command::{CommandBuffer, CommandEncoder};
pub use device::Device;
pub use dotrs_gpu_pal::{
    BareMetalGpuDriver, PalError, PalErrorKind, PalResult, try_register_gpu_driver,
};
pub use error::{GpuError, GpuErrorKind, GpuResult};
pub use handle::{
    BindGroupId, BindGroupLayoutId, BufferId, ComputePipelineId, GpuAddress, QueryPoolId,
    RenderPipelineId, SamplerId, ShaderModuleId, SubmissionTicket, SurfaceId, SwapchainId,
    TextureId, TextureViewId,
};
pub use instance::Instance;
pub use render_types::{
    BlendFactor, ColorAttachment, CompareOp, DrawIndexedIndirectCommand, DrawIndirectCommand,
    LoadOp, StoreOp, TextureFormat,
};
pub use surface::{SurfaceHandle, SwapchainDescriptor};
pub use types::{
    AccessFlags, BackendPreference, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingFlags, BufferDescriptor, BufferUsage, ComputePipelineDescriptor,
    DescriptorType, DeviceDescriptor, InstanceDescriptor, MemoryLocation, PipelineStage,
    ShaderStage, TimestampStage,
};

pub mod capabilities;
pub mod error;
pub mod handle;
pub mod render_types;
pub mod spirv;
pub mod surface;
pub mod types;
