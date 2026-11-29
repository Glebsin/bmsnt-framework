//! Vulkan backend: device, swapchain, frames-in-flight sync and the
//! renderer.

#[path = "vulkan_device.rs"]
pub mod device;
#[path = "frame_sync.rs"]
pub mod frame_sync;
#[cfg(feature = "profiling")]
#[path = "gpu_timing.rs"]
pub mod gpu_timing;
#[path = "present_thread.rs"]
pub mod present_thread;
#[path = "vulkan_renderer.rs"]
pub mod renderer;
#[path = "vulkan_swapchain.rs"]
pub mod swapchain;
