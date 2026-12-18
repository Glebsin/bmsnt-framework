//! Tracy GPU timing layer (feature "profiling").
//!
//! One timestamp query pool + host-visible readback buffer per swapchain
//! image; timestamps are recorded inside the image's own command buffer, so
//! cached (resubmitted) CBs re-execute and overwrite the queries — the
//! existing command-buffer caching and frame pipeline are untouched.
//!
//! CPU readback happens in `gpu_flush` (called every frame right after
//! `ensure_image_idle`, before re-submit): the fence has signaled, so the
//! readback buffer holds the completed execution's results. No device-wide
//! waits at frame time; the only `vkDeviceWaitIdle` is the one-shot CPU/GPU
//! clock calibration at startup (before the first frame).
//!
//! Uploads are gated by a global submit sequence (assigned after each
//! successful queue_submit): fence readiness alone does not prove execution
//! order, since submissions to one queue may legally overlap. Only entries
//! older than the smallest unread sequence are uploaded, sorted by
//! (seq, gpu start) — globally monotonic across all swapchain images.
//!
//! All sequence/state bookkeeping lives in [`SeqState`], which is free of
//! device objects and covered by unit tests (lifecycle of cached-CB
//! re-executions included).

use super::device::{GfxContext, Retained};
use anyhow::{anyhow, Result};
use ash::vk;
use std::time::Instant;

/// Timestamp slots inside one CB execution.
pub const TS_TOTAL_BEGIN: u32 = 0;
pub const TS_SPR_BEGIN: u32 = 1;
pub const TS_SPR_END: u32 = 2;
pub const TS_TEXT_BEGIN: u32 = 3;
pub const TS_TEXT_END: u32 = 4;
pub const TS_TOTAL_END: u32 = 5;
pub const TS_COUNT: u32 = 6;

const SLOT_BYTES: vk::DeviceSize = 8;
const SPAN_NAMES: [&str; 3] = ["gpu-frame", "gpu-sprites", "gpu-text"];

/// Device-independent bookkeeping: submit sequence, per-image zone masks and
/// unread flags, pending span queue. Unit-testable without a Vulkan device.
struct SeqState {
    /// global submit sequence: assigned at queue_submit time, per image
    next_seq: u64,
    /// seq of each image's most recent (unread) CB execution
    submit_seq: Vec<u64>,
    /// per-image zone mask + unread flag
    states: Vec<ImageState>,
    /// pending spans: (span name index, gpu start, gpu end, submit seq)
    pending: Vec<(u8, i64, i64, u64)>,
}

#[derive(Clone, Copy)]
struct ImageState {
    /// [frame, sprites, text] — which spans the last CB execution recorded.
    /// Persistent: NOT cleared by collect (a cached CB re-executes the same
    /// zones over and over).
    zones: [bool; 3],
    /// true while this image has an execution whose results have not been
    /// read yet (set at submit time, cleared by collect). Drives the S_min
    /// watermark — deliberately separate from `zones`.
    unread: bool,
}

impl SeqState {
    fn new(image_count: usize) -> Self {
        Self {
            next_seq: 0,
            submit_seq: vec![0; image_count],
            states: vec![
                ImageState {
                    zones: [false; 3],
                    unread: false
                };
                image_count
            ],
            pending: Vec::new(),
        }
    }

    /// New swapchain generation: sequence restarts, pending results from the
    /// old generation (dead swapchain images) are dropped, masks cleared.
    fn reset_generation(&mut self, image_count: usize) {
        *self = Self::new(image_count);
    }

    /// Assign the global submit-sequence number to this image's CB execution
    /// and mark it unread. Called right after a successful queue_submit.
    fn mark_submit(&mut self, img_idx: usize) {
        if let Some(s) = self.submit_seq.get_mut(img_idx) {
            *s = self.next_seq;
            self.next_seq += 1;
        }
        if let Some(t) = self.states.get_mut(img_idx) {
            t.unread = true;
        }
    }

    /// Persistent zone mask of the last recorded execution (record_end).
    fn set_zones(&mut self, img_idx: usize, zones: [bool; 3]) {
        if let Some(t) = self.states.get_mut(img_idx) {
            t.zones = zones;
        }
    }

    /// Start collecting `img_idx`: if it has an unread execution, consume the
    /// unread flag and return (seq, zones) for the readback read. Exactly
    /// once: a second collect without a new submit returns None. The zone
    /// mask is NOT consumed — a cached CB re-executes the same zones.
    fn begin_collect(&mut self, img_idx: usize) -> Option<(u64, [bool; 3])> {
        let t = self.states.get_mut(img_idx)?;
        if !t.unread {
            return None;
        }
        t.unread = false;
        let seq = self.submit_seq.get(img_idx).copied().unwrap_or(0);
        Some((seq, t.zones))
    }

    /// Smallest submit sequence with unread results; MAX if none.
    fn s_min(&self) -> u64 {
        s_min_of(
            self.states
                .iter()
                .zip(self.submit_seq.iter())
                .filter(|(t, _)| t.unread)
                .map(|(_, &s)| s),
        )
    }
}

/// Tracy GPU context + per-image query pools + pending span queue.
/// Aggregated GPU zone durations in ns, reset on read: [frame, sprites, text].
/// Headless stats path: collect() adds each completed execution's zone spans
/// (ticks scaled by timestamp_period); the frame loop logs the averages.
static GPU_ZONE_NS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
static GPU_SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fetch-and-reset the accumulated GPU zone durations: returns
/// [frame_ns, sprites_ns, text_ns, samples].
pub fn gpu_stats_snapshot() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let f = GPU_ZONE_NS[0].swap(0, Relaxed);
    let s = GPU_ZONE_NS[1].swap(0, Relaxed);
    let tx = GPU_ZONE_NS[2].swap(0, Relaxed);
    let n = GPU_SAMPLES.swap(0, Relaxed);
    [f, s, tx, n]
}

pub struct GpuTiming {
    gpu_ctx: tracy_client::GpuContext,
    /// timestamp period of the queue family, read when a snapshot is built
    period: f32,
    /// device resources per swapchain image
    timers: Vec<GpuTimer>,
    /// sequence/state bookkeeping (unit-tested without a device)
    seq: SeqState,
}

/// Per-swapchain-image device resources.
struct GpuTimer {
    pool: vk::QueryPool,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    map: *mut u8,
}

/// Destroy-on-drop guard for the one-shot calibration in `GpuTiming::new`.
///
/// Every early return there (failed query pool, buffer allocation, submit or
/// calibration readback) must free what was already created: a disabled GPU
/// timing leaves the app running, so leaked device objects would accumulate
/// across device rebuilds.
/// Free one per-image timer: query pool, mapped buffer, memory.
unsafe fn destroy_timer(device: &ash::Device, t: GpuTimer) {
    device.destroy_query_pool(t.pool, None);
    device.unmap_memory(t.mem);
    device.destroy_buffer(t.buf, None);
    device.free_memory(t.mem, None);
}

struct CalibGuard<'a> {
    device: &'a ash::Device,
    pool: Option<vk::CommandPool>,
    qpool: Option<vk::QueryPool>,
    buf: Option<vk::Buffer>,
    mem: Option<vk::DeviceMemory>,
}

impl CalibGuard<'_> {
    /// Park every created object on the context instead of destroying it:
    /// the device may still reference them, so they are released right before
    /// the VkDevice. Nothing is destroyed here (all handles are taken, so the
    /// `Drop` below finds nothing left).
    fn park_all(mut self, ctx: &GfxContext) {
        if let Some(mem) = self.mem.take() {
            let buf = self.buf.take().unwrap_or(vk::Buffer::null());
            ctx.retain(Retained::Buffer(buf, mem, true));
        }
        if let Some(q) = self.qpool.take() {
            ctx.retain(Retained::QueryPool(q));
        }
        if let Some(p) = self.pool.take() {
            ctx.retain(Retained::CommandPool(p));
        }
    }
}

impl Drop for CalibGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            if let Some(m) = self.mem.take() {
                self.device.unmap_memory(m);
                if let Some(b) = self.buf.take() {
                    self.device.destroy_buffer(b, None);
                }
                self.device.free_memory(m, None);
            }
            if let Some(q) = self.qpool.take() {
                self.device.destroy_query_pool(q, None);
            }
            // destroys the pool's command buffers with it
            if let Some(p) = self.pool.take() {
                self.device.destroy_command_pool(p, None);
            }
        }
    }
}

impl GpuTiming {
    /// Accumulate one zone span into the headless stats (ticks -> ns).
    fn acc_zone(&self, zone: usize, start: u64, end: u64) {
        if end > start {
            let ns = ((end - start) as f64 * self.period as f64) as u64;
            GPU_ZONE_NS[zone].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// One-time setup: calibration (submit + wait idle, before the frame loop)
    /// and the Tracy GPU context. No per-image objects yet.
    pub unsafe fn new(ctx: &GfxContext) -> Result<Self> {
        let device = ctx.device();
        let props = ctx.instance().get_physical_device_properties(ctx.pdevice);
        let period = props.limits.timestamp_period;
        if props.limits.timestamp_compute_and_graphics == 0 {
            return Err(anyhow!("gpu timing: no timestamp support"));
        }

        // --- one-shot calibration: read the GPU clock once ---
        let mem_props = ctx
            .instance()
            .get_physical_device_memory_properties(ctx.pdevice);
        let cp_info = vk::CommandPoolCreateInfo {
            flags: vk::CommandPoolCreateFlags::TRANSIENT,
            queue_family_index: ctx.queue_family,
            ..Default::default()
        };
        let mut guard = CalibGuard {
            device,
            pool: None,
            qpool: None,
            buf: None,
            mem: None,
        };
        let pool = device
            .create_command_pool(&cp_info, None)
            .map_err(|e| anyhow!("gpu timing: calib cmd pool: {e:?}"))?;
        guard.pool = Some(pool);
        let qp_info = vk::QueryPoolCreateInfo {
            query_type: vk::QueryType::TIMESTAMP,
            query_count: 1,
            ..Default::default()
        };
        let qpool = device
            .create_query_pool(&qp_info, None)
            .map_err(|e| anyhow!("gpu timing: calib query pool: {e:?}"))?;
        guard.qpool = Some(qpool);
        let (buf, mem, map) = alloc_host(device, &mem_props, SLOT_BYTES)?;
        guard.buf = Some(buf);
        guard.mem = Some(mem);
        let cb = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo {
                command_pool: pool,
                level: vk::CommandBufferLevel::PRIMARY,
                command_buffer_count: 1,
                ..Default::default()
            })
            .map_err(|e| anyhow!("gpu timing: calib cb: {e:?}"))?[0];
        device
            .begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                },
            )
            .map_err(|e| anyhow!("gpu timing: calib begin cb: {e:?}"))?;
        device.cmd_reset_query_pool(cb, qpool, 0, 1);
        device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
        device.cmd_copy_query_pool_results(
            cb,
            qpool,
            0,
            1,
            buf,
            0,
            SLOT_BYTES,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
        device
            .end_command_buffer(cb)
            .map_err(|e| anyhow!("gpu timing: calib end cb: {e:?}"))?;
        // the CB must actually be submitted — an empty SubmitInfo would
        // execute nothing and the readback would hold a stale/zero value
        let submit = vk::SubmitInfo {
            command_buffer_count: 1,
            p_command_buffers: &cb,
            ..Default::default()
        };
        device
            .queue_submit(ctx.queue, &[submit], vk::Fence::null())
            .map_err(|e| anyhow!("gpu timing: calib submit: {e:?}"))?;
        match device.device_wait_idle() {
            Ok(()) => {}
            // For any command that may return VK_ERROR_DEVICE_LOST, the spec
            // treats that result as VK_SUCCESS when judging whether resources
            // are still in use by the device — so freeing here is valid.
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                return Err(anyhow!("gpu timing: calib idle: device lost"));
            }
            // Any other failure means the wait did NOT complete and the device
            // is not lost: the submitted calibration commands may still refer
            // to these objects, and vkDestroyBuffer's valid usage (VUID-vkDestroyBuffer-buffer-00922)
            // requires all submitted commands to have completed first.
            // Retain them deliberately instead of destroying objects in use;
            // they are freed with the device.
            Err(other) => {
                crate::elog!(
                    "gpu timing: calib idle: {other:?}; calibration objects parked for teardown"
                );
                // The wait did not complete and the device is not lost, so the
                // submitted calibration commands may still reference these
                // objects (VUID-vkDestroyBuffer-buffer-00922). Park them on the
                // context: it destroys them right before the VkDevice, when
                // nothing can use them any more.
                guard.park_all(ctx);
                return Err(anyhow!("gpu timing: calib idle: {other:?}"));
            }
        }
        let gpu_ts0_raw = *(map as *mut u64);
        if gpu_ts0_raw == 0 {
            return Err(anyhow!("gpu timing: calibration timestamp is zero"));
        }
        let gpu_ts0 = gpu_ts0_raw as i64;

        // calibration is read back and the device is idle: free the
        // one-shot resources (command buffers go with their pool)
        drop(guard);

        // correlate the just-read GPU timestamp with the CPU clock
        let gpu_ctx = tracy_client::Client::running()
            .ok_or_else(|| anyhow!("gpu timing: tracy client not started"))?
            .new_gpu_context(
                Some("vk-graphics"),
                tracy_client::GpuContextType::Vulkan,
                gpu_ts0,
                period,
            )
            .map_err(|e| anyhow!("gpu timing: tracy ctx: {e}"))?;

        Ok(Self {
            gpu_ctx,
            period,
            timers: Vec::new(),
            seq: SeqState::new(0),
        })
    }

    /// Per-image objects; called on swapchain creation and recreation.
    /// The query pool is created BEFORE the buffer: if either step fails,
    /// nothing partially created is left behind.
    pub unsafe fn create_image_timers(
        &mut self,
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        image_count: usize,
    ) -> Result<()> {
        // build the whole generation first: the old timers stay valid, so a
        // failure halfway leaves the renderer with a complete set instead of
        // fewer timers than images (record would index past the end)
        let mut fresh: Vec<GpuTimer> = Vec::with_capacity(image_count);
        for _ in 0..image_count {
            let pool = match device.create_query_pool(
                &vk::QueryPoolCreateInfo {
                    query_type: vk::QueryType::TIMESTAMP,
                    query_count: TS_COUNT,
                    ..Default::default()
                },
                None,
            ) {
                Ok(p) => p,
                Err(e) => {
                    for t in fresh.drain(..) {
                        destroy_timer(device, t);
                    }
                    return Err(anyhow!("gpu timing: query pool: {e:?}"));
                }
            };
            let (buf, mem, map) =
                match alloc_host(device, mem_props, TS_COUNT as vk::DeviceSize * SLOT_BYTES) {
                    Ok(b) => b,
                    Err(e) => {
                        device.destroy_query_pool(pool, None);
                        for t in fresh.drain(..) {
                            destroy_timer(device, t);
                        }
                        return Err(e);
                    }
                };
            fresh.push(GpuTimer {
                pool,
                buf,
                mem,
                map,
            });
        }
        // replacement complete: retire the old generation. New swapchain
        // generation: the sequence restarts and results pending for the dead
        // swapchain images are dropped.
        self.destroy_image_timers(device);
        self.seq.reset_generation(image_count);
        self.timers = fresh;
        Ok(())
    }

    pub unsafe fn destroy_image_timers(&mut self, device: &ash::Device) {
        for t in self.timers.drain(..) {
            destroy_timer(device, t);
        }
    }

    /// Assign the global submit-sequence number to this image's CB execution.
    /// MUST be called right after a successful queue_submit of the image's
    /// command buffer (one submit per frame).
    pub fn mark_submit(&mut self, img_idx: usize) {
        self.seq.mark_submit(img_idx);
    }

    /// Read the previous execution's timestamps for `img_idx` (results are
    /// valid: this call is only reachable after the image's fence signaled)
    /// into the pending queue. Does NOT upload anything — uploads happen in
    /// [`GpuTiming::process`] after ALL completed images have been collected.
    pub unsafe fn collect(&mut self, img_idx: usize) {
        let Some((seq, zones)) = self.seq.begin_collect(img_idx) else {
            return;
        };
        let Some(t) = self.timers.get(img_idx) else {
            return;
        };
        let q = std::slice::from_raw_parts(t.map as *const u64, TS_COUNT as usize);
        if zones[0] {
            self.acc_zone(0, q[0], q[TS_TOTAL_END as usize]);
            GPU_SAMPLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.seq
                .pending
                .push((0, q[0] as i64, q[TS_TOTAL_END as usize] as i64, seq));
        }
        if zones[1] {
            self.acc_zone(1, q[TS_SPR_BEGIN as usize], q[TS_SPR_END as usize]);
            self.seq.pending.push((
                1,
                q[TS_SPR_BEGIN as usize] as i64,
                q[TS_SPR_END as usize] as i64,
                seq,
            ));
        }
        if zones[2] {
            self.acc_zone(2, q[TS_TEXT_BEGIN as usize], q[TS_TEXT_END as usize]);
            self.seq.pending.push((
                2,
                q[TS_TEXT_BEGIN as usize] as i64,
                q[TS_TEXT_END as usize] as i64,
                seq,
            ));
        }
    }

    /// Upload pending spans in submit-sequence then GPU-start-time order.
    ///
    /// Fence readiness alone does not prove execution order (submissions to
    /// one queue may legally overlap), so uploads are gated by sequence: the
    /// watermark `S_min` is the smallest sequence among images with UNREAD
    /// results — after the collect sweep those are exactly the images whose
    /// fence is not signaled. Entries with seq < S_min are safe: every submit
    /// with a smaller sequence has already been collected (its results are in
    /// this queue or already uploaded), so nothing earlier can appear later.
    /// Entries with seq >= S_min wait in the queue until their predecessors
    /// complete and are collected on a subsequent flush. No CPU waits.
    ///
    /// On the first `span_alloc` failure STOP and keep that entry plus
    /// everything after it — order is preserved for the retry.
    pub fn process(&mut self) {
        let s_min = self.seq.s_min();
        // tracy requires uploads in monotonically increasing GPU time order;
        // within equal seqs (nested spans of one execution) sort by start
        self.seq.pending.sort_by_key(|&(_, s, _, seq)| (seq, s));
        // only entries older than the watermark may leave the queue
        let limit = uploadable_len(&self.seq.pending, s_min);
        let mut i = 0;
        while i < limit {
            let &(name, start, end, _) = &self.seq.pending[i];
            match self.gpu_ctx.span_alloc(
                SPAN_NAMES[name as usize],
                "record_frame",
                "renderer.rs",
                709,
            ) {
                Ok(mut span) => {
                    span.end_zone();
                    span.upload_timestamp_start(start);
                    span.upload_timestamp_end(end);
                    i += 1;
                }
                // keep this entry and everything after it — order preserved
                Err(_) => break,
            }
        }
        self.seq.pending.drain(..i);
    }

    /// Record into a freshly begun CB: reset queries, frame-start timestamp.
    pub unsafe fn record_begin(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        img_idx: usize,
    ) {
        if let Some(t) = self.timers.get(img_idx) {
            device.cmd_reset_query_pool(cmd, t.pool, 0, TS_COUNT);
            device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                t.pool,
                TS_TOTAL_BEGIN,
            );
        }
    }

    /// Sprites zone markers.
    pub unsafe fn record_sprites(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        img_idx: usize,
        begin: bool,
    ) {
        if let Some(t) = self.timers.get(img_idx) {
            let (q, stage) = if begin {
                (TS_SPR_BEGIN, vk::PipelineStageFlags::TOP_OF_PIPE)
            } else {
                (TS_SPR_END, vk::PipelineStageFlags::BOTTOM_OF_PIPE)
            };
            device.cmd_write_timestamp(cmd, stage, t.pool, q);
        }
    }

    /// Text zone markers.
    pub unsafe fn record_text(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        img_idx: usize,
        begin: bool,
    ) {
        if let Some(t) = self.timers.get(img_idx) {
            let (q, stage) = if begin {
                (TS_TEXT_BEGIN, vk::PipelineStageFlags::TOP_OF_PIPE)
            } else {
                (TS_TEXT_END, vk::PipelineStageFlags::BOTTOM_OF_PIPE)
            };
            device.cmd_write_timestamp(cmd, stage, t.pool, q);
        }
    }

    /// End-of-CB: frame-end timestamp + copy results to the mapped buffer
    /// (WAIT inside the same CB — no CPU-side sync). `sprites` — whether the
    /// sprites zone was actually recorded this execution.
    pub unsafe fn record_end(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        img_idx: usize,
        sprites: bool,
    ) {
        let Some(t) = self.timers.get_mut(img_idx) else {
            return;
        };
        device.cmd_write_timestamp(
            cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            t.pool,
            TS_TOTAL_END,
        );
        device.cmd_copy_query_pool_results(
            cmd,
            t.pool,
            0,
            TS_COUNT,
            t.buf,
            0,
            SLOT_BYTES,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        );
        self.seq.set_zones(img_idx, [true, sprites, true]);
    }
}

/// Watermark: smallest submit sequence with unread results; MAX if none.
/// Earlier submits than this have all been collected already.
fn s_min_of(unread_seqs: impl Iterator<Item = u64>) -> u64 {
    unread_seqs.min().unwrap_or(u64::MAX)
}

/// Number of leading pending entries safe to upload: all submits with a
/// smaller sequence have been collected, so nothing earlier can appear later.
/// Caller must have sorted pending by (seq, start) — entries past the first
/// seq >= s_min (and everything after it) must stay queued.
fn uploadable_len(pending: &[(u8, i64, i64, u64)], s_min: u64) -> usize {
    pending
        .iter()
        .take_while(|&&(_, _, _, seq)| seq < s_min)
        .count()
}

/// HOST_VISIBLE|HOST_COHERENT buffer of `size` bytes, persistently mapped.
/// On failure every partially created resource is destroyed before returning.
unsafe fn alloc_host(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    let buf = device
        .create_buffer(
            &vk::BufferCreateInfo {
                size,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| anyhow!("gpu timing: buffer: {e:?}"))?;
    let destroy_buf = |device: &ash::Device, buf: vk::Buffer| unsafe {
        device.destroy_buffer(buf, None);
    };
    let req = device.get_buffer_memory_requirements(buf);
    let Some(mem_type) = (0..mem_props.memory_type_count).find_map(|i| {
        let t = mem_props.memory_types[i as usize];
        (req.memory_type_bits & (1 << i) != 0
            && t.property_flags.contains(
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ))
        .then_some(i)
    }) else {
        destroy_buf(device, buf);
        return Err(anyhow!("gpu timing: no host-visible memory type"));
    };
    let mem = match device.allocate_memory(
        &vk::MemoryAllocateInfo {
            allocation_size: req.size,
            memory_type_index: mem_type,
            ..Default::default()
        },
        None,
    ) {
        Ok(m) => m,
        Err(e) => {
            destroy_buf(device, buf);
            return Err(anyhow!("gpu timing: alloc: {e:?}"));
        }
    };
    if let Err(e) = device.bind_buffer_memory(buf, mem, 0) {
        device.free_memory(mem, None);
        destroy_buf(device, buf);
        return Err(anyhow!("gpu timing: bind: {e:?}"));
    }
    let map = match device.map_memory(mem, 0, req.size, vk::MemoryMapFlags::empty()) {
        Ok(m) => m,
        Err(e) => {
            device.free_memory(mem, None);
            destroy_buf(device, buf);
            return Err(anyhow!("gpu timing: map: {e:?}"));
        }
    };
    Ok((buf, mem, map.cast()))
}

// silence unused import when tracy strips to no-op builds
#[allow(unused)]
fn _calibration_used_instant() {
    let _ = Instant::now();
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- pure helpers ---

    #[test]
    fn s_min_empty_is_max() {
        assert_eq!(s_min_of(std::iter::empty()), u64::MAX);
    }

    #[test]
    fn s_min_picks_smallest_unread() {
        let v = [7u64, 3, 9];
        assert_eq!(s_min_of(v.iter().copied()), 3);
    }

    #[test]
    fn all_collected_unlocks_everything() {
        let pending = [(0u8, 10i64, 20i64, 0u64), (2, 30, 40, 1), (1, 50, 60, 2)];
        assert_eq!(uploadable_len(&pending, u64::MAX), 3);
    }

    #[test]
    fn watermark_blocks_later_seqs() {
        let pending = [(0u8, 10i64, 20i64, 0u64), (2, 30, 40, 1), (1, 50, 60, 2)];
        assert_eq!(uploadable_len(&pending, 1), 1);
    }

    #[test]
    fn contiguous_prefix_only() {
        let pending = [(0u8, 1i64, 2i64, 0u64), (1, 3, 4, 2), (2, 5, 6, 3)];
        assert_eq!(uploadable_len(&pending, 2), 1);
    }

    #[test]
    fn nested_spans_same_seq_sorted_by_start() {
        let pending = [(2u8, 30i64, 35i64, 0u64), (0, 10, 40, 0), (1, 15, 25, 0)];
        assert_eq!(uploadable_len(&pending, 1), 3);
    }

    // --- SeqState lifecycle: mark_submit -> collect -> repeated submits ---

    fn collected(s: &mut SeqState, img: usize) -> Option<(u64, [bool; 3])> {
        s.begin_collect(img)
    }

    #[test]
    fn cached_cb_lifecycle() {
        // CB recorded once: zones mask set by record_end, then the SAME CB is
        // resubmitted many times — every submit must be collectable
        let mut s = SeqState::new(1);
        s.set_zones(0, [true, false, true]);

        s.mark_submit(0); // submit 0
        let (seq0, z) = collected(&mut s, 0).expect("first submit collectable");
        assert_eq!(seq0, 0);
        assert_eq!(z, [true, false, true]);

        // collect without a new submit: exactly-once, nothing to read
        assert!(collected(&mut s, 0).is_none());

        // cached resubmits 1..=3 keep collecting with increasing seqs and the
        // SAME zone mask (it must never be consumed by collect)
        for expected in 1..=3u64 {
            s.mark_submit(0);
            let (seq, z) = collected(&mut s, 0).expect("cached resubmit collectable");
            assert_eq!(seq, expected);
            assert_eq!(z, [true, false, true]);
        }
    }

    #[test]
    fn s_min_tracks_each_new_submit_after_collect() {
        // two images; watermark must account for a fresh submit even when the
        // previous results of that image were already collected
        let mut s = SeqState::new(2);
        s.set_zones(0, [true, true, true]);
        s.set_zones(1, [true, true, true]);

        s.mark_submit(0); // seq 0 -> img0
        s.mark_submit(1); // seq 1 -> img1
        assert!(collected(&mut s, 0).is_some()); // img0 collected, img1 unread
                                                 // img1 (seq 1) unread: watermark 1 — nothing newer may upload
        assert_eq!(s.s_min(), 1);

        s.mark_submit(0); // img0 resubmitted (seq 2), now unread again
                          // both unread: watermark = min(2, 1) = 1
        assert_eq!(s.s_min(), 1);
        assert!(collected(&mut s, 1).is_some());
        // img1 collected; only img0 (seq 2) unread: watermark 2
        assert_eq!(s.s_min(), 2);
        assert!(collected(&mut s, 0).is_some());
        // everything collected: nothing blocks uploads
        assert_eq!(s.s_min(), u64::MAX);
    }

    #[test]
    fn collect_without_submit_is_noop() {
        let mut s = SeqState::new(2);
        s.set_zones(1, [true, true, true]);
        // img1 has zones but was never submitted — nothing to collect
        assert!(collected(&mut s, 1).is_none());
        // and it must NOT affect the watermark
        assert_eq!(s.s_min(), u64::MAX);
    }

    #[test]
    fn recreation_resets_generation() {
        let mut s = SeqState::new(2);
        s.set_zones(0, [true, true, true]);
        s.mark_submit(0);
        s.mark_submit(1);
        s.mark_submit(0);
        assert!(collected(&mut s, 0).is_some());

        s.reset_generation(2);
        assert_eq!(s.s_min(), u64::MAX, "no unread results after recreation");
        assert!(s.pending.is_empty(), "old-generation results dropped");
        // first submit of the new generation starts at seq 0
        s.mark_submit(1);
        let (seq, z) = collected(&mut s, 1).expect("new generation collectable");
        assert_eq!(seq, 0);
        assert_eq!(
            z,
            [false, false, false],
            "masks cleared with the generation"
        );
    }

    #[test]
    fn watermark_uses_unread_not_zones() {
        // zones are persistent; they must not keep an image in the watermark
        // once its results are collected
        let mut s = SeqState::new(1);
        s.set_zones(0, [true, true, true]);
        s.mark_submit(0);
        assert_eq!(s.s_min(), 0);
        assert!(collected(&mut s, 0).is_some());
        // zones still [true;3], but unread=false — watermark is MAX
        assert_eq!(s.s_min(), u64::MAX);
    }
}
