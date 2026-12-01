//! Vulkan context: instance, surface, device, queue. Owns the loader.

use anyhow::{anyhow, Result};
use std::ffi::{c_void, CStr};
use std::ptr;

use ash::vk;
use ash::{Entry, Instance};

/// A device object that could not be released at the moment its owner failed:
/// the device might still have been referencing it then, and Vulkan forbids
/// destroying a resource that commands still use (`VUID-vkDestroyBuffer-buffer-00922`
/// and its siblings). Such objects are parked here and destroyed right before
/// the `VkDevice`, because leaving them behind would violate
/// `VUID-vkDestroyDevice-device-05137`.
// only the `profiling` feature's calibration parks objects today
#[cfg_attr(not(feature = "profiling"), allow(dead_code))]
pub(crate) enum Retained {
    CommandPool(vk::CommandPool),
    QueryPool(vk::QueryPool),
    /// buffer, its memory, and whether the memory is still mapped
    Buffer(vk::Buffer, vk::DeviceMemory, bool),
}

impl Retained {
    unsafe fn destroy(self, device: &ash::Device) {
        match self {
            Retained::CommandPool(p) => device.destroy_command_pool(p, None),
            Retained::QueryPool(q) => device.destroy_query_pool(q, None),
            Retained::Buffer(buf, mem, mapped) => {
                if mapped {
                    device.unmap_memory(mem);
                }
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
            }
        }
    }
}

pub struct GfxContext {
    /// keeps the Vulkan loader alive; must not be dropped early
    #[allow(dead_code)]
    entry: Entry,
    instance: Instance,
    surface: vk::SurfaceKHR,
    pub pdevice: vk::PhysicalDevice,
    device: ash::Device,
    pub queue_family: u32,
    pub queue: vk::Queue,
    /// queues created in the frame family
    pub queue_count: u32,
    surface_instance: ash::khr::surface::Instance,
    swapchain_loader: ash::khr::swapchain::Device,
    /// debug messenger, destroyed with the instance (leaking it makes VVL
    /// flag vkDestroyInstance: child objects must be destroyed first)
    debug_messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// device objects a failed owner could not release safely (see [`Retained`]);
    /// destroyed right before the device
    retained: std::sync::Mutex<Vec<Retained>>,
}

/// Debug utils callback: validation messages go to the log file.
unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user: *mut c_void,
) -> vk::Bool32 {
    if let Some(d) = data.as_ref() {
        let msg = if d.p_message.is_null() {
            "(no message)".to_string()
        } else {
            CStr::from_ptr(d.p_message).to_string_lossy().into_owned()
        };
        crate::elog!("[VVL {:?}] {}", severity, msg);
    }
    vk::FALSE
}

impl GfxContext {
    /// `hwnd` — Win32 window handle.
    pub unsafe fn new(hwnd: *mut c_void) -> Result<Self> {
        let entry = Entry::load().map_err(|e| anyhow!("vulkan loader: {e:?}"))?;

        // BMSNT_VALIDATE=1/true (or legacy VALIDATE=1/true) enables the
        // Khronos validation layer + debug utils; violations are logged via
        // elog. Layer settings (syncval / best practices / GPU-AV) come from
        // VK_LAYER_* env vars: VK_LAYER_VALIDATE_SYNC,
        // VK_LAYER_VALIDATE_BEST_PRACTICES, VK_LAYER_GPUAV_ENABLE —
        // see vvl/README-validation.md.
        let validate = ["VALIDATE", "BMSNT_VALIDATE"].iter().any(|k| {
            std::env::var(k).map(|v| {
                let v = v.trim().to_ascii_lowercase();
                v == "1" || v == "true"
            }) == Ok(true)
        });
        let mut debug_messenger: Option<(
            ash::ext::debug_utils::Instance,
            vk::DebugUtilsMessengerEXT,
        )> = None;
        let mut layers: Vec<*const i8> = Vec::new();
        // VK_EXT_debug_utils may only be enabled (and its functions called)
        // when the extension was actually requested for the instance
        let mut debug_utils_enabled = false;
        let mut inst_exts: Vec<*const i8> = vec![
            c"VK_KHR_surface".as_ptr(),
            c"VK_KHR_win32_surface".as_ptr(),
            c"VK_KHR_get_physical_device_properties2".as_ptr(),
        ];
        if validate {
            let has_layer = entry
                .enumerate_instance_layer_properties()
                .map_err(|e| anyhow!("layer enum: {e:?}"))?
                .iter()
                .any(|p| {
                    let name = unsafe { CStr::from_ptr(p.layer_name.as_ptr()) };
                    name == c"VK_LAYER_KHRONOS_validation"
                });
            if has_layer {
                layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
                inst_exts.push(c"VK_EXT_debug_utils".as_ptr());
                debug_utils_enabled = true;
                crate::elog!("validation layer enabled");
            } else {
                crate::elog!("validation layer not installed");
            }
        }
        let app_name = c"bmsnt".as_ptr();
        let app = vk::ApplicationInfo {
            p_application_name: app_name,
            api_version: vk::API_VERSION_1_4,
            ..Default::default()
        };
        let inst_info = vk::InstanceCreateInfo {
            p_application_info: &app,
            enabled_layer_count: layers.len() as u32,
            pp_enabled_layer_names: layers.as_ptr(),
            enabled_extension_count: inst_exts.len() as u32,
            pp_enabled_extension_names: inst_exts.as_ptr(),
            ..Default::default()
        };
        let instance = entry
            .create_instance(&inst_info, None)
            .map_err(|e| anyhow!("create_instance: {e:?}"))?;

        crate::elog!("instance created");

        // debug messenger (only when VK_EXT_debug_utils was enabled above)
        if debug_messenger.is_none() && debug_utils_enabled {
            let dbg = ash::ext::debug_utils::Instance::load(&entry, &instance);
            let name = c"bmsnt-framework".as_ptr();
            let info = vk::DebugUtilsMessengerCreateInfoEXT {
                message_severity: vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                    | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                message_type: vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                pfn_user_callback: Some(debug_callback),
                p_user_data: name as *const c_void as *mut _,
                ..Default::default()
            };
            let messenger = unsafe { dbg.create_debug_utils_messenger(&info, None) }
                .map_err(|e| anyhow!("debug messenger: {e:?}"))?;
            debug_messenger = Some((dbg, messenger));
        }

        // --- surface ---
        let hinstance = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(ptr::null());
        if hinstance.is_null() {
            return Err(anyhow!("GetModuleHandleW = null"));
        }
        let win32_surface = ash::khr::win32_surface::Instance::load(&entry, &instance);
        let surface_info = vk::Win32SurfaceCreateInfoKHR {
            hinstance: hinstance as isize,
            hwnd: hwnd as isize,
            ..Default::default()
        };
        let surface = {
            let fp = win32_surface.fp();
            let mut out = vk::SurfaceKHR::null();
            let r = (fp.create_win32_surface_khr)(
                instance.handle(),
                &surface_info,
                ptr::null(),
                &mut out,
            );
            if r != vk::Result::SUCCESS {
                return Err(anyhow!("create_win32_surface: {r:?}"));
            }
            out
        };
        crate::elog!("surface created");

        let surface_instance = ash::khr::surface::Instance::load(&entry, &instance);

        // --- device: first one with graphics+present ---
        let devices = instance
            .enumerate_physical_devices()
            .map_err(|e| anyhow!("enumerate_physical_devices: {e:?}"))?;
        if devices.is_empty() {
            return Err(anyhow!("no physical devices"));
        }
        let mut chosen: Option<(vk::PhysicalDevice, u32)> = None;
        for pd in &devices {
            let props = instance.get_physical_device_properties(*pd);
            let families = instance
                .get_physical_device_queue_family_properties(*pd)
                .into_iter()
                .enumerate();
            for (idx, qf) in families {
                let graphics = qf.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                let present = {
                    let mut ok = 0u32;
                    let r = (surface_instance
                        .fp()
                        .get_physical_device_surface_support_khr)(
                        *pd, idx as u32, surface, &mut ok,
                    );
                    r == vk::Result::SUCCESS && ok == 1
                };
                if graphics && present {
                    crate::elog!(
                        "device: {} (queue family {idx})",
                        CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy()
                    );
                    chosen = Some((*pd, idx as u32));
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        let (pdevice, qfi) =
            chosen.ok_or_else(|| anyhow!("no device with graphics+present queue"))?;
        // one queue of the frame family: submit and present run on it
        let queue_count = 1u32;

        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: qfi,
            queue_count,
            p_queue_priorities: queue_priorities.as_ptr(),
            ..Default::default()
        };
        let dev_exts = [c"VK_KHR_swapchain".as_ptr()];
        // dynamicRendering is core in 1.3 but must be enabled EXPLICITLY via
        // Vulkan13Features (validation checks it, the driver may not)
        let mut vulkan13_features = vk::PhysicalDeviceVulkan13Features {
            dynamic_rendering: vk::TRUE,
            ..Default::default()
        };
        let dev_info = vk::DeviceCreateInfo {
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_extension_count: dev_exts.len() as u32,
            pp_enabled_extension_names: dev_exts.as_ptr(),
            p_next: &mut vulkan13_features as *mut _ as *const c_void,
            ..Default::default()
        };
        let device = instance
            .create_device(pdevice, &dev_info, None)
            .map_err(|e| anyhow!("create_device: {e:?}"))?;
        let queue = device.get_device_queue(qfi, 0);
        let swapchain_loader = ash::khr::swapchain::Device::load(&instance, &device);

        Ok(Self {
            entry,
            instance,
            surface,
            pdevice,
            device,
            queue_family: qfi,
            queue,
            queue_count,
            surface_instance,
            swapchain_loader,
            debug_messenger,
            retained: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Park a device object that cannot be released yet: the device may still
    /// reference it. It is destroyed right before the `VkDevice`.
    #[cfg_attr(not(feature = "profiling"), allow(dead_code))]
    pub(crate) fn retain(&self, r: Retained) {
        // a poisoned lock still guards a valid Vec (a panic cannot leave a
        // half-pushed element), so recover it: dropping the object here would
        // lose the handle the whole mechanism exists to keep
        let mut parked = match self.retained.lock() {
            Ok(v) => v,
            Err(poisoned) => {
                crate::elog!("retained: lock poisoned, recovering the list");
                poisoned.into_inner()
            }
        };
        parked.push(r);
    }

    /// Destroy the parked objects, using the device that owns them.
    ///
    /// Call after `vkDeviceWaitIdle`: on success nothing references them any
    /// more. If the device is lost the in-use requirement no longer applies
    /// (the spec treats `VK_ERROR_DEVICE_LOST` as success when judging whether
    /// resources are in use), and `VUID-vkDestroyDevice-device-05137` still
    /// forbids leaving them behind.
    unsafe fn destroy_retained(&self) {
        // even a poisoned list is drained: every parked handle must reach an
        // explicit destroy, or VUID-vkDestroyDevice-device-05137 is violated
        let mut parked = match self.retained.lock() {
            Ok(mut v) => std::mem::take(&mut *v),
            Err(poisoned) => {
                crate::elog!("retained: lock poisoned, draining anyway");
                std::mem::take(&mut *poisoned.into_inner())
            }
        };
        for r in parked.drain(..) {
            r.destroy(&self.device);
        }
    }

    /// `Ok` when the device can be considered idle for teardown purposes.
    ///
    /// `VK_ERROR_DEVICE_LOST` counts as idle: the spec equates it with
    /// `VK_SUCCESS` when judging whether resources are still in use by the
    /// device. Every other result means the wait did not complete, so nothing
    /// may be destroyed yet.
    /// The one teardown decision: confirm the device may be torn down.
    ///
    /// `Ok` on `VK_SUCCESS` or `VK_ERROR_DEVICE_LOST` (the spec equates the
    /// latter with success when judging whether resources are still in use).
    /// Any other result means the wait did not complete: **no** device-level
    /// object may be destroyed afterwards, so callers must stop.
    ///
    /// # Safety
    ///
    /// Calls Vulkan on the context's device; `self` must hold a live,
    /// not-yet-destroyed `GfxContext`.
    pub unsafe fn confirm_idle(&self) -> Result<()> {
        Self::device_idle(&self.device)
    }

    unsafe fn device_idle(device: &ash::Device) -> Result<()> {
        match device.device_wait_idle() {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => Ok(()),
            Err(e) => Err(anyhow!("device not idle: {e:?}")),
        }
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    pub fn surface(&self) -> vk::SurfaceKHR {
        self.surface
    }

    pub fn surface_instance(&self) -> &ash::khr::surface::Instance {
        &self.surface_instance
    }

    pub fn swapchain_loader(&self) -> &ash::khr::swapchain::Device {
        &self.swapchain_loader
    }

    /// Recreate the VkDevice (after an unrecoverable device lost, e.g. an
    /// NVIDIA fullscreen-switch transition). Instance/surface are kept.
    /// All device-level objects (swapchain, renderer resources, fences) must
    /// be destroyed before and rebuilt after this call.
    pub unsafe fn recreate_device(&mut self) -> Result<()> {
        // nothing may be destroyed unless the old device is confirmed idle;
        // on any other failure the old device and every parked object stay
        // alive and the caller gets the error
        Self::device_idle(&self.device)?;
        // Build the replacement BEFORE destroying the old device: a failure
        // here used to leave `self.device` holding a destroyed handle, so every
        // later call (and the teardown) operated on dead state. Two devices
        // exist for a moment; one extra handle is far below any driver limit.
        crate::elog!("recreate_device: create new");
        let device = Self::create_device_for(
            &self.instance,
            self.pdevice,
            self.queue_family,
            self.queue_count,
        )?;
        let queue = device.get_device_queue(self.queue_family, 0);
        let swapchain_loader = ash::khr::swapchain::Device::load(&self.instance, &device);

        crate::elog!("recreate_device: destroy old");
        self.destroy_retained();
        self.device.destroy_device(None);

        self.device = device;
        self.queue = queue;
        self.swapchain_loader = swapchain_loader;
        crate::elog!("device recreated");
        Ok(())
    }

    /// Full teardown: parked objects -> device -> surface -> instance. Call
    /// after everything else (renderer/swapchain/frames) is destroyed.
    ///
    /// No idle check happens here: teardown confirms the device once through
    /// [`Self::confirm_idle`] and only then destroys anything, device-level
    /// children included.
    pub unsafe fn destroy(mut self) {
        if let Some((dbg, messenger)) = self.debug_messenger.take() {
            dbg.destroy_debug_utils_messenger(messenger, None);
        }
        self.destroy_retained();
        self.device.destroy_device(None);
        (self.surface_instance.fp().destroy_surface_khr)(
            self.instance.handle(),
            self.surface,
            ptr::null(),
        );
        self.instance.destroy_instance(None);
    }

    /// Device creation shared by `new` and `recreate_device`.
    unsafe fn create_device_for(
        instance: &Instance,
        pdevice: vk::PhysicalDevice,
        qfi: u32,
        queue_count: u32,
    ) -> Result<ash::Device> {
        let queue_priorities = [1.0f32, 1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: qfi,
            queue_count,
            p_queue_priorities: queue_priorities.as_ptr(),
            ..Default::default()
        };
        let dev_exts = [c"VK_KHR_swapchain".as_ptr()];
        // dynamicRendering is core in 1.3 but must be enabled EXPLICITLY via
        // Vulkan13Features (validation checks it, the driver may not)
        let mut vulkan13_features = vk::PhysicalDeviceVulkan13Features {
            dynamic_rendering: vk::TRUE,
            ..Default::default()
        };
        let dev_info = vk::DeviceCreateInfo {
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_extension_count: dev_exts.len() as u32,
            pp_enabled_extension_names: dev_exts.as_ptr(),
            p_next: &mut vulkan13_features as *mut _ as *const c_void,
            ..Default::default()
        };
        instance
            .create_device(pdevice, &dev_info, None)
            .map_err(|e| anyhow!("create_device: {e:?}"))
    }
}
