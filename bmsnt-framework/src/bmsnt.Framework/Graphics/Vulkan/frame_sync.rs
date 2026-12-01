//! Frames in flight: per-slot acquire semaphores + slot ring bookkeeping.
//!
//! The slots no longer own fences: every frame's main queue_submit fences
//! the per-image fence (Renderer::image_fence), and the slot throttle waits
//! that fence via the slot_last_img ring in the caller. A slot only needs
//! its acquire semaphore, which must never be re-signaled while an earlier
//! submit on the same slot may still be pending on it — the ring wait
//! guarantees that.

use anyhow::{anyhow, Result};

use ash::vk;

/// frames in flight (and ring buffer slots)
/// 4 beats 8 measured on the target machine (GTX 1660 SUPER, IMMEDIATE,
/// exclusive fullscreen): sprite scene ~7.0-7.2k fps at FIF 3-5 vs ~5.3k at
/// FIF 8 — fewer images in flight keeps the driver's present path shallow.
/// BMSNT_FIF overrides for controlled 2/4/8 comparisons.
pub const FRAMES_IN_FLIGHT: usize = 4;

/// Configurable frame count for controlled comparisons (BMSNT_FIF env,
/// clamped to 2..=8). Read once; the same value must size every
/// slot-dependent buffer.
pub fn frames_in_flight() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("BMSNT_FIF")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(2, 8))
            .unwrap_or(FRAMES_IN_FLIGHT)
    })
}

pub struct FramesInFlight {
    img_sems: Vec<vk::Semaphore>,
    index: usize,
}

impl FramesInFlight {
    pub unsafe fn new(device: &ash::Device, count: usize) -> Result<Self> {
        let mut img_sems = Vec::with_capacity(count);
        for _ in 0..count {
            match device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                Ok(s) => img_sems.push(s),
                Err(e) => {
                    // partial: release the semaphores this call already made
                    for s in img_sems.drain(..) {
                        device.destroy_semaphore(s, None);
                    }
                    return Err(anyhow!("img sem: {e:?}"));
                }
            }
        }
        Ok(Self { img_sems, index: 0 })
    }

    /// Inert value: no semaphores, so `destroy()` does nothing.
    pub fn empty() -> Self {
        Self {
            img_sems: Vec::new(),
            index: 0,
        }
    }

    pub fn slot(&self) -> usize {
        self.index
    }

    /// Number of slots (the in-flight frame throttle ring size).
    pub fn slot_count(&self) -> usize {
        self.img_sems.len()
    }

    pub fn image_semaphore(&self, slot: usize) -> vk::Semaphore {
        self.img_sems[slot]
    }

    pub fn image_semaphore_ref(&self, slot: usize) -> &vk::Semaphore {
        &self.img_sems[slot]
    }

    pub fn advance(&mut self) {
        self.index = (self.index + 1) % self.img_sems.len();
    }

    pub unsafe fn destroy(&self, device: &ash::Device) {
        for s in &self.img_sems {
            device.destroy_semaphore(*s, None);
        }
    }
}
