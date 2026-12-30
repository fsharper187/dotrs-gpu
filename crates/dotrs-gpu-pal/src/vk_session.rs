use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::mem::zeroed;
use dotrs::System::Threading::Mutex;

use crate::dynlib::DynamicLibrary;
use crate::error::{PalError, PalErrorKind, PalResult};
use crate::types::{
    PalAdapterInfo, PalAdapterKind, PalCapabilities, PalMemoryType, PalQueueFamilyInfo,
};
use crate::vk_defs::*;
use crate::vk_device::VkDeviceHandle;
use crate::vk_fns::{DeviceCore13Fns, DeviceExtFns, EntryFns, InstanceFns};
use crate::vk_wsi::{
    DeviceSwapchainFns, InstanceWsiFns, device_supports_swapchain, query_enabled_wsi_extensions,
};

pub fn vk_check(rc: VkResult, msg: &str) -> PalResult<()> {
    if rc == VK_SUCCESS {
        return Ok(());
    }
    let kind = match rc {
        VK_ERROR_OUT_OF_HOST_MEMORY | VK_ERROR_OUT_OF_DEVICE_MEMORY => PalErrorKind::OutOfMemory,
        VK_ERROR_DEVICE_LOST => PalErrorKind::DeviceLost,
        _ => PalErrorKind::BackendFailure,
    };
    Err(PalError::with_code(kind, rc, msg))
}

fn c_bytes_to_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let slice = bytes.get(..end).unwrap_or(&[]);
    String::from_utf8_lossy(slice).into_owned()
}

fn device_type_to_kind(dt: i32) -> PalAdapterKind {
    match dt {
        1 => PalAdapterKind::IntegratedGpu,
        2 => PalAdapterKind::DiscreteGpu,
        3 => PalAdapterKind::VirtualGpu,
        4 => PalAdapterKind::Cpu,
        _ => PalAdapterKind::Other,
    }
}

pub(crate) struct VkInstanceInner {
    _lib: DynamicLibrary,
    pub(crate) instance: VkInstance,
    pub(crate) fns: InstanceFns,
    pub(crate) wsi_fns: InstanceWsiFns,
    pub(crate) physical_devices: Vec<VkPhysicalDevice>,
    pub(crate) adapters: Vec<PalAdapterInfo>,
}

// Vulkan インスタンスは不変情報と同期済み関数ポインタを保持する。
unsafe impl Send for VkInstanceInner {}
unsafe impl Sync for VkInstanceInner {}

impl Drop for VkInstanceInner {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            unsafe {
                (self.fns.destroy_instance)(self.instance, core::ptr::null());
            }
            self.instance = core::ptr::null_mut();
        }
    }
}

#[derive(Clone)]
pub struct VkInstanceHandle {
    pub(crate) inner: Arc<VkInstanceInner>,
}

impl VkInstanceHandle {
    pub fn try_create(loader_path: Option<&str>, app_name: &str) -> PalResult<Self> {
        let lib = DynamicLibrary::load_vulkan(loader_path)?;
        let gipa_ptr = lib.symbol_raw(b"vkGetInstanceProcAddr\0").ok_or_else(|| {
            PalError::new(
                PalErrorKind::SymbolMissing,
                "vkGetInstanceProcAddr シンボルが見つかりません",
            )
        })?;
        let entry = unsafe { EntryFns::load(gipa_ptr)? };

        let mut loader_version: u32 = 1 << 22;
        if let Some(enum_ver) = entry.enumerate_instance_version {
            let rc = unsafe { enum_ver(&mut loader_version) };
            vk_check(rc, "vkEnumerateInstanceVersion に失敗しました")?;
        }
        if (loader_version & 0x1FFF_FFFF) < VK_API_VERSION_1_3 {
            return Err(PalError::new(
                PalErrorKind::UnsupportedApiVersion,
                format!(
                    "Vulkan 1.3 以上が必要です (検出バージョン: {}.{})",
                    (loader_version >> 22) & 0x7F,
                    (loader_version >> 12) & 0x3FF
                ),
            ));
        }

        let mut app_c: Vec<u8> = app_name.as_bytes().to_vec();
        app_c.push(0);
        let engine_c = b"dotrs-gpu\0";
        let app_info = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: core::ptr::null(),
            pApplicationName: app_c.as_ptr(),
            applicationVersion: 1,
            pEngineName: engine_c.as_ptr(),
            engineVersion: 1,
            apiVersion: VK_API_VERSION_1_3,
        };
        let enabled_wsi = query_enabled_wsi_extensions(&entry);
        let mut ext_names: Vec<*const u8> = Vec::new();
        enabled_wsi.push_c_names(&mut ext_names);

        let create_info = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: core::ptr::null(),
            flags: 0,
            pApplicationInfo: &app_info,
            enabledLayerCount: 0,
            ppEnabledLayerNames: core::ptr::null(),
            enabledExtensionCount: ext_names.len() as u32,
            ppEnabledExtensionNames: if ext_names.is_empty() {
                core::ptr::null()
            } else {
                ext_names.as_ptr()
            },
        };
        let mut instance: VkInstance = core::ptr::null_mut();
        let rc = unsafe { (entry.create_instance)(&create_info, core::ptr::null(), &mut instance) };
        vk_check(rc, "vkCreateInstance に失敗しました")?;

        let fns = match InstanceFns::load(entry.get_instance_proc_addr, instance) {
            Ok(f) => f,
            Err(e) => {
                if let Some(raw) = unsafe {
                    (entry.get_instance_proc_addr)(instance, b"vkDestroyInstance\0".as_ptr())
                } {
                    let destroy: unsafe extern "system" fn(VkInstance, *const c_void) =
                        unsafe { core::mem::transmute(raw) };
                    unsafe { destroy(instance, core::ptr::null()) };
                }
                return Err(e);
            }
        };

        let wsi_fns = InstanceWsiFns::load(entry.get_instance_proc_addr, instance, &enabled_wsi);

        let mut count: u32 = 0;
        let rc = unsafe {
            (fns.enumerate_physical_devices)(instance, &mut count, core::ptr::null_mut())
        };
        if rc != VK_SUCCESS || count == 0 {
            unsafe { (fns.destroy_instance)(instance, core::ptr::null()) };
            return Err(PalError::new(
                PalErrorKind::NoSuitableAdapter,
                "利用可能な Vulkan 物理デバイスが見つかりません",
            ));
        }

        let mut pdevs: Vec<VkPhysicalDevice> = vec![core::ptr::null_mut(); count as usize];
        let rc =
            unsafe { (fns.enumerate_physical_devices)(instance, &mut count, pdevs.as_mut_ptr()) };
        if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
            unsafe { (fns.destroy_instance)(instance, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "物理デバイス列挙に失敗しました",
            ));
        }
        pdevs.truncate(count as usize);

        let mut adapters: Vec<PalAdapterInfo> = Vec::with_capacity(pdevs.len());
        for (idx, &pd) in pdevs.iter().enumerate() {
            adapters.push(query_adapter_info(&fns, idx, pd));
        }

        Ok(Self {
            inner: Arc::new(VkInstanceInner {
                _lib: lib,
                instance,
                fns,
                wsi_fns,
                physical_devices: pdevs,
                adapters,
            }),
        })
    }

    pub fn adapters(&self) -> &[PalAdapterInfo] {
        &self.inner.adapters
    }

    pub fn create_device(&self, adapter_index: usize) -> PalResult<VkDeviceHandle> {
        self.create_device_for_surface(adapter_index, None)
    }

    pub fn create_device_for_surface(
        &self,
        adapter_index: usize,
        compatible_surface: Option<u64>,
    ) -> PalResult<VkDeviceHandle> {
        let &pd = self
            .inner
            .physical_devices
            .get(adapter_index)
            .ok_or_else(|| {
                PalError::new(
                    PalErrorKind::NoSuitableAdapter,
                    "指定されたアダプタ番号が範囲外です",
                )
            })?;
        let adapter = self.inner.adapters.get(adapter_index).ok_or_else(|| {
            PalError::new(
                PalErrorKind::NoSuitableAdapter,
                "指定されたアダプタ情報が見つかりません",
            )
        })?;
        if (adapter.api_version & 0x1FFF_FFFF) < VK_API_VERSION_1_3 {
            return Err(PalError::new(
                PalErrorKind::UnsupportedApiVersion,
                format!(
                    "選択されたアダプタ '{}' は Vulkan 1.3 非対応です",
                    adapter.name
                ),
            ));
        }

        let (unified_fam, compute_fam, transfer_fam) =
            pick_queue_families(self, pd, &adapter.queue_families, compatible_surface)?;
        let enable_swapchain = adapter.capabilities.swapchain_supported;
        if compatible_surface.is_some() && !enable_swapchain {
            return Err(PalError::new(
                PalErrorKind::NoSuitableAdapter,
                "指定アダプタは VK_KHR_swapchain 非対応です",
            ));
        }
        let mut unique_fams: Vec<u32> = Vec::new();
        for fam in [unified_fam, compute_fam, transfer_fam] {
            if !unique_fams.contains(&fam) {
                unique_fams.push(fam);
            }
        }
        let priority: f32 = 1.0;
        let qinfos: Vec<VkDeviceQueueCreateInfo> = unique_fams
            .iter()
            .map(|&fam| VkDeviceQueueCreateInfo {
                sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: core::ptr::null(),
                flags: 0,
                queueFamilyIndex: fam,
                queueCount: 1,
                pQueuePriorities: &priority,
            })
            .collect();

        // 物理デバイスの対応状況を確認し、dotrs-gpu が利用する機能のみ要求する。
        let mut sup_f13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
        sup_f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        let mut sup_f12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
        sup_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        sup_f12.pNext = (&mut sup_f13 as *mut VkPhysicalDeviceVulkan13Features).cast();
        let mut sup_f11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
        sup_f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        sup_f11.pNext = (&mut sup_f12 as *mut VkPhysicalDeviceVulkan12Features).cast();
        let mut sup_f2: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
        sup_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        sup_f2.pNext = (&mut sup_f11 as *mut VkPhysicalDeviceVulkan11Features).cast();
        unsafe {
            (self.inner.fns.get_physical_device_features2)(pd, &mut sup_f2);
        }

        if sup_f12.timelineSemaphore != VK_TRUE || sup_f13.synchronization2 != VK_TRUE {
            return Err(PalError::new(
                PalErrorKind::UnsupportedApiVersion,
                "Timeline Semaphore または Synchronization2 が非対応です",
            ));
        }
        if sup_f13.dynamicRendering != VK_TRUE {
            return Err(PalError::new(
                PalErrorKind::FeatureNotSupported,
                "Vulkan 1.3 Dynamic Rendering が非対応です",
            ));
        }

        let mut req_f13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
        req_f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        req_f13.synchronization2 = sup_f13.synchronization2;
        req_f13.dynamicRendering = sup_f13.dynamicRendering;
        req_f13.maintenance4 = sup_f13.maintenance4;

        let mut req_f12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
        req_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        req_f12.pNext = (&mut req_f13 as *mut VkPhysicalDeviceVulkan13Features).cast();
        req_f12.drawIndirectCount = sup_f12.drawIndirectCount;
        req_f12.storageBuffer8BitAccess = sup_f12.storageBuffer8BitAccess;
        req_f12.uniformAndStorageBuffer8BitAccess = sup_f12.uniformAndStorageBuffer8BitAccess;
        req_f12.descriptorIndexing = sup_f12.descriptorIndexing;
        req_f12.shaderSampledImageArrayNonUniformIndexing =
            sup_f12.shaderSampledImageArrayNonUniformIndexing;
        req_f12.shaderStorageBufferArrayNonUniformIndexing =
            sup_f12.shaderStorageBufferArrayNonUniformIndexing;
        req_f12.shaderStorageImageArrayNonUniformIndexing =
            sup_f12.shaderStorageImageArrayNonUniformIndexing;
        req_f12.descriptorBindingUniformBufferUpdateAfterBind =
            sup_f12.descriptorBindingUniformBufferUpdateAfterBind;
        req_f12.descriptorBindingSampledImageUpdateAfterBind =
            sup_f12.descriptorBindingSampledImageUpdateAfterBind;
        req_f12.descriptorBindingStorageImageUpdateAfterBind =
            sup_f12.descriptorBindingStorageImageUpdateAfterBind;
        req_f12.descriptorBindingStorageBufferUpdateAfterBind =
            sup_f12.descriptorBindingStorageBufferUpdateAfterBind;
        req_f12.descriptorBindingUpdateUnusedWhilePending =
            sup_f12.descriptorBindingUpdateUnusedWhilePending;
        req_f12.descriptorBindingPartiallyBound = sup_f12.descriptorBindingPartiallyBound;
        req_f12.descriptorBindingVariableDescriptorCount =
            sup_f12.descriptorBindingVariableDescriptorCount;
        req_f12.runtimeDescriptorArray = sup_f12.runtimeDescriptorArray;
        req_f12.scalarBlockLayout = sup_f12.scalarBlockLayout;
        req_f12.hostQueryReset = sup_f12.hostQueryReset;
        req_f12.timelineSemaphore = sup_f12.timelineSemaphore;
        req_f12.bufferDeviceAddress = sup_f12.bufferDeviceAddress;

        let mut req_f11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
        req_f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        req_f11.pNext = (&mut req_f12 as *mut VkPhysicalDeviceVulkan12Features).cast();
        req_f11.storageBuffer16BitAccess = sup_f11.storageBuffer16BitAccess;
        req_f11.uniformAndStorageBuffer16BitAccess = sup_f11.uniformAndStorageBuffer16BitAccess;
        req_f11.shaderDrawParameters = sup_f11.shaderDrawParameters;

        let mut req_f2: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
        req_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        req_f2.pNext = (&mut req_f11 as *mut VkPhysicalDeviceVulkan11Features).cast();
        req_f2.features.dualSrcBlend = sup_f2.features.dualSrcBlend;
        req_f2.features.independentBlend = sup_f2.features.independentBlend;
        req_f2.features.multiDrawIndirect = sup_f2.features.multiDrawIndirect;
        req_f2.features.samplerAnisotropy = sup_f2.features.samplerAnisotropy;
        req_f2.features.textureCompressionBC = sup_f2.features.textureCompressionBC;
        req_f2.features.imageCubeArray = sup_f2.features.imageCubeArray;
        req_f2.features.fragmentStoresAndAtomics = sup_f2.features.fragmentStoresAndAtomics;
        req_f2.features.vertexPipelineStoresAndAtomics =
            sup_f2.features.vertexPipelineStoresAndAtomics;
        req_f2.features.shaderStorageImageExtendedFormats =
            sup_f2.features.shaderStorageImageExtendedFormats;
        req_f2.features.shaderInt64 = sup_f2.features.shaderInt64;
        req_f2.features.shaderInt16 = sup_f2.features.shaderInt16;

        let dev_exts: Vec<*const u8> = if enable_swapchain {
            vec![b"VK_KHR_swapchain\0".as_ptr()]
        } else {
            Vec::new()
        };
        let dev_info = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: (&req_f2 as *const VkPhysicalDeviceFeatures2).cast(),
            flags: 0,
            queueCreateInfoCount: qinfos.len() as u32,
            pQueueCreateInfos: qinfos.as_ptr(),
            enabledLayerCount: 0,
            ppEnabledLayerNames: core::ptr::null(),
            enabledExtensionCount: dev_exts.len() as u32,
            ppEnabledExtensionNames: if dev_exts.is_empty() {
                core::ptr::null()
            } else {
                dev_exts.as_ptr()
            },
            pEnabledFeatures: core::ptr::null(),
        };
        let mut dev: VkDevice = core::ptr::null_mut();
        let rc =
            unsafe { (self.inner.fns.create_device)(pd, &dev_info, core::ptr::null(), &mut dev) };
        vk_check(rc, "vkCreateDevice に失敗しました")?;

        let fns = DeviceCore13Fns::load(self.inner.fns.get_device_proc_addr, dev)?;
        let ext_fns = DeviceExtFns::load_optional(self.inner.fns.get_device_proc_addr, dev);
        let swapchain_fns = if enable_swapchain {
            Some(DeviceSwapchainFns::load(
                self.inner.fns.get_device_proc_addr,
                dev,
            )?)
        } else {
            None
        };

        let get_queue = |fam: u32| -> VkQueue {
            let mut q: VkQueue = core::ptr::null_mut();
            unsafe { (fns.get_device_queue)(dev, fam, 0, &mut q) };
            q
        };
        let unified_q = get_queue(unified_fam);
        let compute_q = get_queue(compute_fam);
        let transfer_q = get_queue(transfer_fam);

        let tl_type = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: core::ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: 0,
        };
        let sem_info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&tl_type as *const VkSemaphoreTypeCreateInfo).cast(),
            flags: 0,
        };
        let mut timeline: VkSemaphore = 0;
        let rc =
            unsafe { (fns.create_semaphore)(dev, &sem_info, core::ptr::null(), &mut timeline) };
        if rc != VK_SUCCESS {
            unsafe { (fns.destroy_device)(dev, core::ptr::null()) };
            return Err(PalError::with_code(
                PalErrorKind::BackendFailure,
                rc,
                "Timeline Semaphore の生成に失敗しました",
            ));
        }

        let (unified_cmd_pool, unified_cmd_buf) =
            match create_command_pool_and_buf(&fns, dev, unified_fam) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        (fns.destroy_semaphore)(dev, timeline, core::ptr::null());
                        (fns.destroy_device)(dev, core::ptr::null());
                    }
                    return Err(e);
                }
            };
        let (compute_cmd_pool, compute_cmd_buf) =
            match create_command_pool_and_buf(&fns, dev, compute_fam) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        (fns.destroy_command_pool)(dev, unified_cmd_pool, core::ptr::null());
                        (fns.destroy_semaphore)(dev, timeline, core::ptr::null());
                        (fns.destroy_device)(dev, core::ptr::null());
                    }
                    return Err(e);
                }
            };
        let (transfer_cmd_pool, transfer_cmd_buf) =
            match create_command_pool_and_buf(&fns, dev, transfer_fam) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        (fns.destroy_command_pool)(dev, compute_cmd_pool, core::ptr::null());
                        (fns.destroy_command_pool)(dev, unified_cmd_pool, core::ptr::null());
                        (fns.destroy_semaphore)(dev, timeline, core::ptr::null());
                        (fns.destroy_device)(dev, core::ptr::null());
                    }
                    return Err(e);
                }
            };

        let mut caps = adapter.capabilities;
        caps.buffer_device_address = req_f12.bufferDeviceAddress == VK_TRUE;
        caps.descriptor_indexing = req_f12.descriptorIndexing == VK_TRUE;

        Ok(VkDeviceHandle {
            _instance: Arc::clone(&self.inner),
            physical_device: pd,
            device: dev,
            fns,
            _ext_fns: ext_fns,
            swapchain_fns,
            capabilities: caps,
            memory_types: adapter.memory_types.clone(),
            unified_queue: unified_q,
            compute_queue: compute_q,
            transfer_queue: transfer_q,
            unified_family: unified_fam,
            compute_family: compute_fam,
            transfer_family: transfer_fam,
            timeline,
            unified_cmd_pool,
            unified_cmd_bufs: Mutex::new(vec![(0, unified_cmd_buf)]),
            compute_cmd_pool,
            compute_cmd_bufs: Mutex::new(vec![(0, compute_cmd_buf)]),
            transfer_cmd_pool,
            transfer_cmd_bufs: Mutex::new(vec![(0, transfer_cmd_buf)]),
            submit_lock: Mutex::new(()),
            next_ticket: Mutex::new(0),
            mapped_chunks: Mutex::new(Vec::new()),
        })
    }
}

fn create_command_pool_and_buf(
    fns: &DeviceCore13Fns,
    dev: VkDevice,
    queue_family: u32,
) -> PalResult<(VkCommandPool, VkCommandBuffer)> {
    let cp_info = VkCommandPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        pNext: core::ptr::null(),
        flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        queueFamilyIndex: queue_family,
    };
    let mut cmd_pool: VkCommandPool = 0;
    let rc = unsafe { (fns.create_command_pool)(dev, &cp_info, core::ptr::null(), &mut cmd_pool) };
    vk_check(rc, "CommandPool の生成に失敗しました")?;
    let cb_info = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: core::ptr::null(),
        commandPool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: 1,
    };
    let mut cmd_buf: VkCommandBuffer = core::ptr::null_mut();
    let rc = unsafe { (fns.allocate_command_buffers)(dev, &cb_info, &mut cmd_buf) };
    if rc != VK_SUCCESS {
        unsafe {
            (fns.destroy_command_pool)(dev, cmd_pool, core::ptr::null());
        }
        return Err(PalError::with_code(
            PalErrorKind::BackendFailure,
            rc,
            "CommandBuffer の割り当てに失敗しました",
        ));
    }
    Ok((cmd_pool, cmd_buf))
}

fn query_adapter_info(fns: &InstanceFns, idx: usize, pd: VkPhysicalDevice) -> PalAdapterInfo {
    let mut p12: VkPhysicalDeviceVulkan12Properties = unsafe { zeroed() };
    p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    let mut p11: VkPhysicalDeviceVulkan11Properties = unsafe { zeroed() };
    p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    p11.pNext = (&mut p12 as *mut VkPhysicalDeviceVulkan12Properties).cast();
    let mut p2: VkPhysicalDeviceProperties2 = unsafe { zeroed() };
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = (&mut p11 as *mut VkPhysicalDeviceVulkan11Properties).cast();
    unsafe { (fns.get_physical_device_properties2)(pd, &mut p2) };

    let mut f13: VkPhysicalDeviceVulkan13Features = unsafe { zeroed() };
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    let mut f12: VkPhysicalDeviceVulkan12Features = unsafe { zeroed() };
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = (&mut f13 as *mut VkPhysicalDeviceVulkan13Features).cast();
    let mut f11: VkPhysicalDeviceVulkan11Features = unsafe { zeroed() };
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = (&mut f12 as *mut VkPhysicalDeviceVulkan12Features).cast();
    let mut f2: VkPhysicalDeviceFeatures2 = unsafe { zeroed() };
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = (&mut f11 as *mut VkPhysicalDeviceVulkan11Features).cast();
    unsafe { (fns.get_physical_device_features2)(pd, &mut f2) };

    let mut mem2: VkPhysicalDeviceMemoryProperties2 = unsafe { zeroed() };
    mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    unsafe { (fns.get_physical_device_memory_properties2)(pd, &mut mem2) };
    let mp = mem2.memoryProperties;
    let mut memory_types = Vec::new();
    let mcount = (mp.memoryTypeCount as usize).min(VK_MAX_MEMORY_TYPES);
    for i in 0..mcount {
        if let Some(mt) = mp.memoryTypes.get(i) {
            let mut flags = 0u32;
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
                flags |= PalMemoryType::DEVICE_LOCAL;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 {
                flags |= PalMemoryType::HOST_VISIBLE;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0 {
                flags |= PalMemoryType::HOST_COHERENT;
            }
            if (mt.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0 {
                flags |= PalMemoryType::HOST_CACHED;
            }
            let heap_size = mp
                .memoryHeaps
                .get(mt.heapIndex as usize)
                .map(|h| h.size)
                .unwrap_or(0);
            memory_types.push(PalMemoryType {
                index: i as u32,
                property_flags: flags,
                heap_index: mt.heapIndex,
                heap_size,
            });
        }
    }

    let mut qcount: u32 = 0;
    unsafe {
        (fns.get_physical_device_queue_family_properties2)(pd, &mut qcount, core::ptr::null_mut());
    }
    let mut raw_q: Vec<VkQueueFamilyProperties2> = vec![
        VkQueueFamilyProperties2 {
            sType: VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
            pNext: core::ptr::null_mut(),
            queueFamilyProperties: unsafe { zeroed() },
        };
        qcount as usize
    ];
    if qcount > 0 {
        unsafe {
            (fns.get_physical_device_queue_family_properties2)(pd, &mut qcount, raw_q.as_mut_ptr());
        }
    }
    let mut queue_families = Vec::new();
    let mut best_ts_bits = 0u32;
    for (i, q) in raw_q.iter().enumerate() {
        let qp = q.queueFamilyProperties;
        let mut qflags = 0u32;
        if (qp.queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::GRAPHICS;
        }
        if (qp.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::COMPUTE;
        }
        if (qp.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 {
            qflags |= PalQueueFamilyInfo::TRANSFER;
        }
        if (qflags & PalQueueFamilyInfo::COMPUTE) != 0 && qp.timestampValidBits > best_ts_bits {
            best_ts_bits = qp.timestampValidBits;
        }
        queue_families.push(PalQueueFamilyInfo {
            index: i as u32,
            queue_flags: qflags,
            queue_count: qp.queueCount,
            timestamp_valid_bits: qp.timestampValidBits,
        });
    }

    let limits = p2.properties.limits;
    let caps = PalCapabilities {
        shader_int64: f2.features.shaderInt64 == VK_TRUE,
        shader_int16: f2.features.shaderInt16 == VK_TRUE,
        storage_buffer_8bit: f12.storageBuffer8BitAccess == VK_TRUE,
        storage_buffer_16bit: f11.storageBuffer16BitAccess == VK_TRUE,
        max_compute_shared_memory_size: limits.maxComputeSharedMemorySize,
        max_compute_workgroup_invocations: limits.maxComputeWorkGroupInvocations,
        max_compute_workgroup_size: limits.maxComputeWorkGroupSize,
        max_storage_buffer_range: limits.maxStorageBufferRange,
        max_push_constants_size: limits.maxPushConstantsSize,
        subgroup_size: p11.subgroupSize,
        subgroup_supported_operations: p11.subgroupSupportedOperations,
        buffer_device_address: f12.bufferDeviceAddress == VK_TRUE,
        timestamp_compute_and_graphics: limits.timestampComputeAndGraphics == VK_TRUE,
        timestamp_period_nanos: limits.timestampPeriod,
        descriptor_indexing: f12.descriptorIndexing == VK_TRUE,
        bindless_max_sampled_images: p12.maxPerStageDescriptorUpdateAfterBindSampledImages,
        bindless_max_storage_buffers: p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers,
        draw_indirect_count: f12.drawIndirectCount == VK_TRUE,
        dynamic_rendering: f13.dynamicRendering == VK_TRUE,
        synchronization2: f13.synchronization2 == VK_TRUE,
        timeline_semaphore: f12.timelineSemaphore == VK_TRUE,
        dual_source_blend: f2.features.dualSrcBlend == VK_TRUE,
        dual_source_blending: f2.features.dualSrcBlend == VK_TRUE,
        independent_blend: f2.features.independentBlend == VK_TRUE,
        multi_draw_indirect: f2.features.multiDrawIndirect == VK_TRUE,
        sampler_anisotropy: f2.features.samplerAnisotropy == VK_TRUE,
        max_sampler_anisotropy: limits.maxSamplerAnisotropy,
        texture_compression_bc: f2.features.textureCompressionBC == VK_TRUE,
        image_cube_array: f2.features.imageCubeArray == VK_TRUE,
        fragment_stores_and_atomics: f2.features.fragmentStoresAndAtomics == VK_TRUE,
        vertex_pipeline_stores_and_atomics: f2.features.vertexPipelineStoresAndAtomics == VK_TRUE,
        max_color_attachments: limits.maxColorAttachments,
        max_image_dimension_2d: limits.maxImageDimension2D,
        max_image_dimension_3d: limits.maxImageDimension3D,
        max_image_array_layers: limits.maxImageArrayLayers,
        min_storage_buffer_offset_alignment: limits.minStorageBufferOffsetAlignment.max(1),
        min_uniform_buffer_offset_alignment: limits.minUniformBufferOffsetAlignment.max(1),
        non_coherent_atom_size: limits.nonCoherentAtomSize.max(1),
        timestamp_valid_bits: best_ts_bits,
        swapchain_supported: device_supports_swapchain(fns, pd),
    };

    PalAdapterInfo {
        index: idx,
        name: c_bytes_to_string(&p2.properties.deviceName),
        vendor_id: p2.properties.vendorID,
        device_id: p2.properties.deviceID,
        api_version: p2.properties.apiVersion,
        driver_version: p2.properties.driverVersion,
        driver_name: c_bytes_to_string(&p12.driverName),
        driver_info: c_bytes_to_string(&p12.driverInfo),
        kind: device_type_to_kind(p2.properties.deviceType),
        capabilities: caps,
        memory_types,
        queue_families,
    }
}

fn pick_queue_families(
    inst: &VkInstanceHandle,
    pd: VkPhysicalDevice,
    families: &[PalQueueFamilyInfo],
    compatible_surface: Option<u64>,
) -> PalResult<(u32, u32, u32)> {
    let unified = if let Some(surf) = compatible_surface {
        families
            .iter()
            .find(|q| {
                (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) != 0
                    && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
                    && inst.queue_supports_surface(pd, q.index, surf)
            })
            .ok_or_else(|| {
                PalError::new(
                    PalErrorKind::NoSuitableAdapter,
                    "指定サーフェスへ Present 可能な Unified キューファミリが見つかりません",
                )
            })?
            .index
    } else {
        families
            .iter()
            .find(|q| {
                (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) != 0
                    && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
            })
            .or_else(|| {
                families
                    .iter()
                    .find(|q| (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0)
            })
            .ok_or_else(|| {
                PalError::new(
                    PalErrorKind::NoSuitableAdapter,
                    "Compute 対応キューファミリが見つかりません",
                )
            })?
            .index
    };
    let async_compute = families
        .iter()
        .find(|q| {
            (q.queue_flags & PalQueueFamilyInfo::COMPUTE) != 0
                && (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) == 0
        })
        .map(|q| q.index)
        .unwrap_or(unified);
    let transfer = families
        .iter()
        .find(|q| {
            (q.queue_flags & PalQueueFamilyInfo::TRANSFER) != 0
                && (q.queue_flags & PalQueueFamilyInfo::COMPUTE) == 0
                && (q.queue_flags & PalQueueFamilyInfo::GRAPHICS) == 0
        })
        .map(|q| q.index)
        .unwrap_or(unified);
    Ok((unified, async_compute, transfer))
}
