#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod allocator;
mod command;
mod command_render;
mod device;
mod device_gfx;
mod device_ops;
mod device_submit;
mod device_submit_gfx;
mod device_swapchain;
mod device_swapchain_submit;
mod device_swapchain_util;
mod instance;
mod mock;
mod mock_gfx;
mod surface_registry;

pub use allocator::{AllocationDomain, AllocatorStats};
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
pub use mock_gfx::MockRenderStats;
pub use pipeline_graphics::{
    CullMode, DepthStencilState, FragmentState, FrontFace, PrimitiveState, PrimitiveTopology,
    RenderPipelineDescriptor, StencilFaceState, StencilOperation, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
};
pub use render_types::{
    BlendComponent, BlendFactor, BlendOperation, BlendState, ColorAttachment, ColorTargetState,
    ColorWriteMask, CompareFunction, CompareOp, DepthStencilAttachment, DrawIndexedIndirectArgs,
    DrawIndexedIndirectCommand, DrawIndirectArgs, DrawIndirectCommand, IndexFormat, LoadOp,
    RenderArea, RenderPassDescriptor, ScissorRect, StoreOp, TextureFormat, Viewport,
};
pub use surface::{
    AcquireOutcome, CompositeAlpha, CompositeAlphaFlags, HiddenTestSurfaceTarget,
    MockSwapchainStatus, PresentMode, PresentOutcome, ReconfigureOutcome, SurfaceCapabilities,
    SurfaceDescriptor, SurfaceFormatPreference, SurfaceHandle, SwapchainDescriptor, SwapchainFrame,
};
pub use texture::{
    AddressMode, BufferTextureCopyRegion, FilterMode, SamplerDescriptor, TextureAspect,
    TextureBarrier, TextureCopyRegion, TextureDescriptor, TextureDimension, TextureLayout,
    TextureUsage, TextureViewDescriptor, TextureViewDimension,
};
pub use types::{
    AccessFlags, BackendPreference, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingFlags, BufferDescriptor, BufferUsage, ComputePipelineDescriptor,
    DescriptorType, DeviceDescriptor, InstanceDescriptor, MemoryLocation, PipelineStage,
    ShaderStage, ShaderStages, TimestampStage,
};

pub mod capabilities;
pub mod error;
pub mod handle;
pub mod pipeline_graphics;
pub mod render_types;
pub mod spirv;
pub mod surface;
pub mod texture;
pub mod types;
