//! Swapchain: deep queue (min+5, clamped to max), IMMEDIATE, per-image
//! done semaphores. Recreated on OUT_OF_DATE.

use anyhow::{anyhow, Result};
use std::ptr;

use ash::vk;

use super::device::GfxContext;

/// vkAcquireNextImageKHR result.
pub enum Acquire {
    Image(u32),
    /// VK_NOT_READY — the Windows+IMMEDIATE driver sometimes returns it even
    /// with an infinite timeout; just retry.
    NotReady,
    /// VK_ERROR_OUT_OF_DATE_KHR — recreate the swapchain.
    OutOfDate,
    /// VK_ERROR_DEVICE_LOST — fullscreen switches (Alt+Tab) can trigger it;
    /// recreate the swapchain, the device usually survives.
    DeviceLost,
}

pub struct Swapchain {
    handle: vk::SwapchainKHR,
    /// the loader OWNS the swapchain function table. A raw pointer into it is
    /// not usable: `GfxContext` is moved into the host after the swapchain is
    /// created, so a pointer taken here dangles the moment the context moves
    /// (the table read back as zero and `acquire` jumped through a null
    /// function pointer).
    loader: Option<ash::khr::swapchain::Device>,
    pub images: Vec<vk::Image>,
    /// done semaphores: one per SWAPCHAIN IMAGE, not per frame in flight.
    /// A fence only guarantees the end of queue_submit; present waits on the
    /// semaphore inside the presentation engine. The image comes back through
    /// acquire only after its presentation finishes, so its semaphore must not
    /// be re-signaled earlier than acquire hands the image out again.
    done_sems: Vec<vk::Semaphore>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub present_mode: vk::PresentModeKHR,
    /// images asked for at creation; the driver may hand back more
    pub requested_images: u32,
    /// the surface capability minimum, logged next to what was asked for
    pub caps_min_images: u32,
}

impl Swapchain {
    /// Current drawable extent, or None when the surface reports a zero
    /// size (minimized window): no valid swapchain can exist then. A Vulkan
    /// query error is returned as Err — it must not be conflated with the
    /// minimized state.
    pub fn drawable_extent(ctx: &GfxContext) -> Result<Option<vk::Extent2D>> {
        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        let sfp = ctx.surface_instance().fp();
        let r = unsafe {
            (sfp.get_physical_device_surface_capabilities_khr)(
                ctx.pdevice,
                ctx.surface(),
                &mut caps,
            )
        };
        if r != vk::Result::SUCCESS {
            return Err(anyhow!("surface capabilities query failed: {r:?}"));
        }
        if caps.current_extent.width == 0 || caps.current_extent.height == 0 {
            Ok(None)
        } else if caps.current_extent.width == u32::MAX {
            Ok(Some(vk::Extent2D {
                width: 1920,
                height: 1080,
            }))
        } else {
            Ok(Some(caps.current_extent))
        }
    }

    /// Create a swapchain. `old` is the swapchain being replaced: passing it
    /// lets the driver reuse the surface's images and memory instead of
    /// building a fresh chain from nothing, which is most of the cost of a
    /// mode switch. The caller owns the old handle and must keep it alive
    /// until this returns.
    pub unsafe fn new(ctx: &GfxContext, old: Option<vk::SwapchainKHR>) -> Result<Self> {
        let device = ctx.device();
        let sfp = ctx.surface_instance().fp();

        let mut caps = vk::SurfaceCapabilitiesKHR::default();
        if (sfp.get_physical_device_surface_capabilities_khr)(ctx.pdevice, ctx.surface(), &mut caps)
            != vk::Result::SUCCESS
        {
            return Err(anyhow!("surface capabilities"));
        }

        let formats = query_vec(
            |n, p| (sfp.get_physical_device_surface_formats_khr)(ctx.pdevice, ctx.surface(), n, p),
            "surface formats",
        )?;
        let present_modes = query_vec(
            |n, p| {
                (sfp.get_physical_device_surface_present_modes_khr)(
                    ctx.pdevice,
                    ctx.surface(),
                    n,
                    p,
                )
            },
            "present modes",
        )?;
        let formats = if formats.is_empty() {
            vec![vk::SurfaceFormatKHR::default()]
        } else {
            formats
        };
        let format = formats
            .iter()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .copied()
            .unwrap_or(formats[0]);

        let present_mode = if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        };

        let mut image_count = caps.min_image_count + 5;
        if caps.max_image_count > 0 && image_count > caps.max_image_count {
            image_count = caps.max_image_count;
        }
        // note: the ACTUAL returned count may still exceed this request; the
        // per-image mapped buffers follow it via ensure_region_capacity()

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: 1920,
                height: 1080,
            }
        };
        // a defined 0x0 extent means the drawable is unavailable (minimized
        // window): never create a swapchain at an invalid size
        if extent.width == 0 || extent.height == 0 {
            return Err(anyhow!("drawable extent is 0x0 (window minimized?)"));
        }

        // DEFAULT, not APPLICATION_CONTROLLED. Measured on NVIDIA 1.4.321:
        // APPLICATION_CONTROLLED needs a surface created with
        // VkSurfaceFullScreenExclusiveWin32InfoEXT, this loader refuses that
        // extension on the instance, chaining the structure anyway faults
        // inside vkCreateWin32SurfaceKHR, and creating the swapchain without it
        // fails with ERROR_INITIALIZATION_FAILED. Flip `use_fse` to true only
        // together with a working surface chain, then re-measure
        // `BMSNT_FLIP_AT`: a focus change should stop rebuilding the swapchain.
        let use_fse = false;
        let fse_info = vk::SurfaceFullScreenExclusiveInfoEXT {
            full_screen_exclusive: vk::FullScreenExclusiveEXT::APPLICATION_CONTROLLED,
            ..Default::default()
        };
        let sc_info = vk::SwapchainCreateInfoKHR {
            p_next: if use_fse {
                &fse_info as *const _ as *const _
            } else {
                ptr::null()
            },
            surface: ctx.surface(),
            min_image_count: image_count,
            image_format: format.format,
            image_color_space: format.color_space,
            image_extent: extent,
            image_array_layers: 1,
            image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            image_sharing_mode: vk::SharingMode::EXCLUSIVE,
            pre_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
            composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            present_mode,
            clipped: vk::TRUE,
            old_swapchain: old.unwrap_or(vk::SwapchainKHR::null()),
            ..Default::default()
        };

        let loader = ctx.swapchain_loader().clone();
        let fp = loader.fp();
        let handle = {
            let fp = loader.fp();
            let mut out = vk::SwapchainKHR::null();
            let r = (fp.create_swapchain_khr)(device.handle(), &sc_info, ptr::null(), &mut out);
            if r != vk::Result::SUCCESS {
                return Err(anyhow!("create_swapchain: {r:?}"));
            }
            out
        };
        let images = match query_vec(
            |n, p| (loader.fp().get_swapchain_images_khr)(device.handle(), handle, n, p),
            "swapchain images",
        ) {
            Ok(v) => v,
            Err(e) => {
                // partial: the swapchain itself is already created
                (fp.destroy_swapchain_khr)(device.handle(), handle, ptr::null());
                return Err(e);
            }
        };
        if images.is_empty() {
            // partial: the swapchain itself is already created
            (fp.destroy_swapchain_khr)(device.handle(), handle, ptr::null());
            return Err(anyhow!("swapchain has no images"));
        }
        let mut done_sems: Vec<vk::Semaphore> = Vec::with_capacity(images.len());
        for _ in 0..images.len() {
            match device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                Ok(s) => done_sems.push(s),
                Err(e) => {
                    // partial: semaphores for the images before this one
                    for s in done_sems.drain(..) {
                        device.destroy_semaphore(s, None);
                    }
                    (fp.destroy_swapchain_khr)(device.handle(), handle, ptr::null());
                    return Err(anyhow!("done sem: {e:?}"));
                }
            }
        }

        Ok(Self {
            handle,
            loader: Some(loader),
            images,
            done_sems,
            format: format.format,
            extent,
            present_mode,
            requested_images: image_count,
            caps_min_images: caps.min_image_count,
        })
    }

    /// vkAcquireNextImageKHR with an infinite timeout and the frame semaphore.
    pub unsafe fn acquire(&self, device: &ash::Device, img_sem: vk::Semaphore) -> Result<Acquire> {
        let mut idx = 0u32;
        let r = (self.fp().acquire_next_image_khr)(
            device.handle(),
            self.handle,
            u64::MAX,
            img_sem,
            vk::Fence::null(),
            &mut idx,
        );
        Ok(match r {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => Acquire::Image(idx),
            vk::Result::NOT_READY => Acquire::NotReady,
            vk::Result::ERROR_OUT_OF_DATE_KHR => Acquire::OutOfDate,
            vk::Result::ERROR_DEVICE_LOST => Acquire::DeviceLost,
            other => return Err(anyhow!("acquire: {other:?}")),
        })
    }

    /// vkQueuePresentKHR; OUT_OF_DATE is returned as Err(vk::Result) for recreation.
    pub unsafe fn present(
        &self,
        queue: vk::Queue,
        img_idx: u32,
        done_sem: vk::Semaphore,
    ) -> Result<(), vk::Result> {
        let present = vk::PresentInfoKHR {
            wait_semaphore_count: 1,
            p_wait_semaphores: &done_sem,
            swapchain_count: 1,
            p_swapchains: &self.handle,
            p_image_indices: &img_idx,
            ..Default::default()
        };
        let r = (self.fp().queue_present_khr)(queue, &present);
        match r {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => Ok(()),
            other => Err(other),
        }
    }

    /// Present again without waiting on a semaphore: legal only for an image
    /// whose content is already complete and unchanged, where no submission
    /// has to finish before the flip. This is the cheapest frame the app can
    /// make: one acquire and one present.
    pub unsafe fn present_without_wait(
        &self,
        queue: vk::Queue,
        img_idx: u32,
    ) -> Result<(), vk::Result> {
        let present = vk::PresentInfoKHR {
            wait_semaphore_count: 0,
            swapchain_count: 1,
            p_swapchains: &self.handle,
            p_image_indices: &img_idx,
            ..Default::default()
        };
        let r = (self.fp().queue_present_khr)(queue, &present);
        match r {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => Ok(()),
            other => Err(other),
        }
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    pub fn done_sem(&self, img_idx: usize) -> vk::Semaphore {
        self.done_sems[img_idx]
    }

    /// Take the exclusive fullscreen mode. Until this succeeds the swapchain is
    /// created but not shown exclusively; the point of the call is that a later
    /// focus change only needs [`release_exclusive`](Self::release_exclusive).
    pub unsafe fn acquire_exclusive(&self, ctx: &GfxContext) -> Result<()> {
        let Some(fse) = ctx.full_screen_exclusive() else {
            return Ok(());
        };
        match fse.acquire_full_screen_exclusive_mode(self.handle) {
            Ok(()) => Ok(()),
            Err(vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                Err(anyhow!("exclusive mode lost on acquire"))
            }
            Err(vk::Result::ERROR_INITIALIZATION_FAILED) => {
                Err(anyhow!("exclusive mode could not be acquired"))
            }
            Err(e) => Err(anyhow!("acquire exclusive: {e:?}")),
        }
    }

    /// Give the exclusive mode back (focus loss). The swapchain stays valid:
    /// this is the alternative to rebuilding it.
    pub unsafe fn release_exclusive(&self, ctx: &GfxContext) -> Result<()> {
        let Some(fse) = ctx.full_screen_exclusive() else {
            return Ok(());
        };
        fse.release_full_screen_exclusive_mode(self.handle)
            .map_err(|e| anyhow!("release exclusive: {e:?}"))
    }

    /// The swapchain function table, owned by this value and therefore valid
    /// wherever the swapchain itself is.
    fn fp(&self) -> &ash::khr::swapchain::DeviceFn {
        self.loader
            .as_ref()
            .expect("swapchain loader used after destroy")
            .fp()
    }

    /// Inert value: holds no Vulkan resource, so `destroy()` on it does nothing.
    /// Used when a stack has been torn down but the owning struct still exists.
    pub fn null() -> Self {
        Self {
            handle: vk::SwapchainKHR::null(),
            loader: None,
            images: Vec::new(),
            done_sems: Vec::new(),
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            present_mode: vk::PresentModeKHR::FIFO,
            requested_images: 0,
            caps_min_images: 0,
        }
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        // null: already torn down, nothing to release
        if self.handle == vk::SwapchainKHR::null() {
            return;
        }
        for s in &self.done_sems {
            device.destroy_semaphore(*s, None);
        }
        (self.fp().destroy_swapchain_khr)(device.handle(), self.handle, ptr::null());
    }
}

/// Two-step array query (count first, then data).
/// Two-step array query (count first, then data).
///
/// A failed query is an error, never an empty list: `n` after a failed call is
/// not a trustworthy count, and an empty result would silently degrade the
/// caller to defaults (a present mode falling back to FIFO, for instance).
pub unsafe fn query_vec<T>(
    mut call: impl FnMut(*mut u32, *mut T) -> vk::Result,
    what: &'static str,
) -> Result<Vec<T>> {
    let mut n = 0u32;
    let first = call(&mut n, ptr::null_mut());
    if first != vk::Result::SUCCESS {
        return Err(anyhow!("{what}: count query failed: {first:?}"));
    }
    let mut v: Vec<T> = Vec::with_capacity(n as usize);
    let r = call(&mut n, v.as_mut_ptr());
    match r {
        vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
        other => return Err(anyhow!("{what}: query failed: {other:?}")),
    }
    // on VK_INCOMPLETE the driver reports how many entries it actually wrote
    let written = (n as usize).min(v.capacity());
    v.set_len(written);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::query_vec;
    use ash::vk;

    #[test]
    fn failed_count_query_is_an_error() {
        let r: anyhow::Result<Vec<u32>> =
            unsafe { query_vec(|_, _| vk::Result::ERROR_OUT_OF_HOST_MEMORY, "test") };
        assert!(r.is_err());
    }

    #[test]
    fn failed_fetch_is_an_error() {
        let mut calls = 0;
        let r: anyhow::Result<Vec<u32>> = unsafe {
            query_vec(
                |n, p: *mut u32| {
                    calls += 1;
                    if p.is_null() {
                        *n = 3;
                        vk::Result::SUCCESS
                    } else {
                        vk::Result::ERROR_DEVICE_LOST
                    }
                },
                "test",
            )
        };
        assert!(r.is_err());
        assert_eq!(calls, 2);
    }

    #[test]
    fn incomplete_keeps_only_written_entries() {
        // the driver reports fewer entries than the allocated capacity: only
        // those actually written may become part of the vector
        let v: anyhow::Result<Vec<u32>> = unsafe {
            query_vec(
                |n, p: *mut u32| {
                    if p.is_null() {
                        *n = 4;
                        vk::Result::SUCCESS
                    } else {
                        std::slice::from_raw_parts_mut(p, 2)[0] = 7;
                        std::slice::from_raw_parts_mut(p, 2)[1] = 9;
                        *n = 2;
                        vk::Result::INCOMPLETE
                    }
                },
                "test",
            )
        };
        assert_eq!(v.unwrap(), vec![7, 9]);
    }
}
