//! The test stand's host: owns the window, the Vulkan stack and the frame loop
//! (input -> update -> draw -> present). Scenes arrive as `Vec<Box<dyn Scene>>`
//! the UI as a `Box<dyn UiLayer>`, the target as a [`RendererTarget`] and the
//! opening selection as an [`InitialSelection`], so nothing here names a type
//! of the application; the browser's own panels, layout and palette live in
//! `Ui/`.
//!
//! The environment keys it does read are the stand's own measurement triggers:
//! `BMSNT_NOSPRITES`, `BMSNT_SEEK_AT`, `BMSNT_SHOT_SECS`, `BMSNT_FLIP_AT` and
//! `BLACK_SCREEN_SECS`. It never reads a key that selects application content:
//! that decision arrives as `InitialSelection`.
//!
//! Exclusive fullscreen only. Top bar, collapsible test list, actions panel and
//! a 16:9 game view where the running scene renders (scissored).

use anyhow::{anyhow, Context, Result};
use std::time::Instant;

use ash::vk;

use crate::graphics::sprites::SpriteBatcher;
use crate::graphics::vulkan::device::GfxContext;
use crate::graphics::vulkan::frame_sync::FramesInFlight;
use crate::graphics::vulkan::renderer::{FrameError, Renderer};
use crate::graphics::vulkan::swapchain::{Acquire, Swapchain};
use crate::input::{Binding, InputCore};
use crate::platform::window::Window;
use crate::statistics::{FrameStats, Stage, WARMUP_MS};
use crate::text::MAX_VERTS;

use crate::graphics::primitives::Rect;
use crate::test_browser::{
    Hover, InitialSelection, LayoutConfig, RendererTarget, Scene, Scheduler, UiBuffers, UiLayer,
};

const STATS_WINDOW_MS: u64 = 250;

/// fixed-dt update stage (120 Hz)
const FIXED_DT: f64 = 1.0 / 120.0;

/// Frame signature: everything the idle UI's geometry depends on. When it
/// does not change and no scene runs, the sprite/text data and command
/// buffers are left untouched (zero re-record cost). The cursor enters it as
/// the hover state, not as raw coordinates: moving inside one row changes
/// nothing, crossing into another row redraws the frame.
type UiSig = (
    Hover, // what the cursor is over
    i64,
    u64,  // fps text
    bool, // flip status
    u64,  // the UI's own state (selection, expansion, transport)
    u32,
    u32, // framebuffer size
);

/// Off by default: two `GetThreadTimes` calls per frame cost ~2-4 us, which is
/// real money in a 130 us frame. Turn it on to re-measure whether the present
/// call burns CPU or waits on the flip queue (measured 2026-12-14: it burns —
/// cpu/wall was 1.0 on every window).
const PRESENT_CPU_PROBE: bool = false;

/// Thread CPU time in 100 ns units, for telling a spinning present from a
/// waiting one. Returns 0 on failure (the ratio then reads as 0).
unsafe fn thread_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    if GetThreadTimes(
        GetCurrentThread(),
        &mut created,
        &mut exited,
        &mut kernel,
        &mut user,
    ) == 0
    {
        return 0;
    }
    let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64;
    ticks(kernel) + ticks(user)
}

/// Run the test browser to completion. `Err` = fatal (logged by main).
/// No NVML clock locking: it requires admin rights; the boost governor

/// Outcome of one acquire attempt on the frame path.
enum Acquired {
    Image(u32),
    /// the swapchain is stale: recreate it
    RecreateSwapchain,
    /// the logical device is gone: rebuild it
    RebuildDevice,
}

/// What the caller must do after a submit + present.
///
/// `RebuildDevice` exists because a present that reports `VK_ERROR_DEVICE_LOST`
/// is a known state: waiting on the device again just to find out what we were
/// already told would waste a `vkDeviceWaitIdle`.
enum AfterSubmit {
    None,
    RecreateSwapchain,
    RebuildDevice,
}

pub struct GameHost {
    ctx: GfxContext,
    swapchain: Swapchain,
    renderer: Renderer,
    sprites: SpriteBatcher,
    frames: FramesInFlight,
    /// last image submitted on each slot (slot -> img). The slot throttle
    /// waits THIS image's fence: it was the main submit's fence N frames ago,
    /// so signaling implies that submit completed and consumed the slot's
    /// acquire semaphore, which can therefore be re-signaled safely.
    slot_last_img: Vec<Option<usize>>,
    /// revision each swapchain image currently holds
    img_rev: Vec<u64>,
    /// content revision of the picture the UI and the scene describe; every
    /// change bumps it, and an image that already holds this revision is
    /// presented again without any GPU work
    content_rev: u64,

    /// per-image in-flight flag: true from submit until the image's fence is
    /// waited. Slots < swapchain images (BMSNT_FIF 4, 7 images) means one
    /// image can be acquired again while its previous CB still executes —
    /// the slot throttle no longer covers that, so every reuse of an image
    /// waits THIS image's fence before its CB is touched or re-submitted.
    img_pending: Vec<bool>,
    input: InputCore,
    act_quit: crate::input::ActionId,
    act_shot: crate::input::ActionId,
    ui: Box<dyn UiLayer>,
    /// UI buffers: the frame is built into them, the host uploads them
    ui_buffers: UiBuffers,
    /// off-frame work: encoding, file writes, anything that must not happen
    /// inside a frame
    scheduler: Scheduler,
    /// mirror of the selection: which scene ticks and which is drawn
    selected: Option<usize>,
    /// mirror of the transport state
    playing: bool,
    screens: Vec<Box<dyn crate::test_browser::Scene>>,
    stats: FrameStats,
    /// seconds since app start; drives the test scenes
    t_start: Instant,
    /// previous frame signature for idle-change detection
    last_sig: Option<UiSig>,
    /// last state persisted to disk: (active scene, running); written on
    /// every change, not only at exit, so a hard kill also keeps it
    last_saved: Option<(usize, bool)>,
    /// last scene change signature (see Scene::sig); redraws are skipped
    /// while it stays equal
    last_scene_sig: Option<Option<u64>>,
    /// `BMSNT_OFFSCREEN=1`: render into one acquired image and never present.
    /// Gives `present == 0` so the frame cost (wait + upload + record + submit)
    /// can be measured without the flip queue.
    offscreen: bool,
    /// the image the offscreen target owns: acquired once, never handed back
    pinned_img: u32,
    /// BMSNT_NOSPRITES read once at init (not per frame)
    no_sprites: bool,
    /// scratch buffer: static UI text + dynamic scene text, uploaded as one
    /// text-vertex layer
    text_scratch: Vec<crate::text::Vertex>,
    /// the scene's own text vertices, reused every frame instead of allocating
    scene_text: Vec<crate::text::Vertex>,
    /// cached UI layer: instances after `UiLayer::draw` and text verts (reused while
    /// a scene runs — the UI does not change frame to frame)
    ui_snap: Vec<f32>,
    /// true while a swapchain recreation is deferred (drawable is 0x0)
    recreate_deferred: bool,
    /// status line, formatted in place instead of into a fresh `String`
    ui_status: String,
    /// design-space numbers the loop lays out with; the palette stays in the
    /// application and is handed over as values
    layout: LayoutConfig,
    /// last field: must be dropped AFTER ctx (the surface holds the hwnd)
    window: Window,
}

impl GameHost {
    /// Boot: window -> gfx context -> swapchain/renderer/sprites -> input/UI.
    /// Boot with the application's scenes and UI.
    pub unsafe fn new(
        target: RendererTarget,
        layout: LayoutConfig,
        mut scenes: Vec<Box<dyn Scene>>,
        mut ui: Box<dyn UiLayer>,
        initial: InitialSelection,
    ) -> Result<Self> {
        let window = Window::new("bmsnt-test-browser", 1920, 1080)?;
        let ctx = GfxContext::new(window.hwnd())?;
        let swapchain = Swapchain::new(&ctx, None)?;
        let mut renderer = Renderer::new(&ctx, swapchain.image_count())?;
        renderer.create_swapchain_objects(&ctx, &swapchain)?;
        let sprites = SpriteBatcher::new(&ctx, swapchain.image_count())?;
        crate::elog!(
            "mapped regions: vertex={} instance={} (actual images={})",
            renderer.vertex_region_capacity(),
            sprites.instance_region_capacity(),
            swapchain.image_count()
        );
        let frames = FramesInFlight::new(
            ctx.device(),
            crate::graphics::vulkan::frame_sync::frames_in_flight(),
        )?;
        let slot_last_img = vec![None; frames.slot_count()];

        let mut input = InputCore::new();
        let act_quit = input.map(
            "quit",
            &[
                Binding::Key(crate::input::actions::sdl::SDL_Scancode::ESCAPE),
                Binding::Pad(crate::input::actions::sdl::SDL_GamepadButton::START),
            ],
        );
        let act_shot = input.map(
            "screenshot",
            &[Binding::Key(crate::input::actions::sdl::SDL_Scancode::F12)],
        );

        // the selection comes from the environment or from the last clean
        // exit; the host only reports it to the UI and activates the scene
        let mut selected = initial.scene;
        let mut playing = initial.running;
        if selected.is_none() {
            if let Ok(s) = std::fs::read_to_string(state_path()) {
                // format: "<scene index> <running: 0|1>"
                let mut it = s.split_whitespace();
                let idx = it.next().and_then(|x| x.parse::<usize>().ok());
                let running = it
                    .next()
                    .and_then(|x| x.parse::<u8>().ok())
                    .map(|v| v != 0)
                    .unwrap_or(false);
                if let Some(i) = idx {
                    if i < scenes.len() {
                        selected = Some(i);
                        playing = running;
                    }
                }
            }
        }
        if let Some(i) = selected.filter(|&i| i < scenes.len()) {
            ui.select(Some(i));
            ui.set_running(playing);
            // the restored scene opens exactly as it would on a click
            scenes[i].activate();
        }

        crate::elog!(
            "bmsnt_test_browser swapchain: {}x{} images={} (min {}, requested {}) present_mode={:?}",
            swapchain.extent.width,
            swapchain.extent.height,
            swapchain.image_count(),
            swapchain.caps_min_images,
            swapchain.requested_images,
            swapchain.present_mode
        );

        let image_count = swapchain.image_count();
        Ok(Self {
            // window declared last in the struct so it is dropped after ctx
            ctx,
            swapchain,
            renderer,
            sprites,
            frames,
            slot_last_img,
            img_pending: vec![false; image_count],
            content_rev: 1,
            img_rev: vec![0; image_count],
            input,
            act_quit,
            act_shot,
            ui,
            ui_buffers: UiBuffers::default(),
            scheduler: Scheduler::new(8),
            selected,
            playing,
            screens: scenes,
            stats: FrameStats::new(crate::platform::ticks_ms()),
            t_start: Instant::now(),
            last_sig: None,
            // last state persisted to disk: (active scene, running); written
            // on every change, not only at exit, so a hard kill also keeps it
            last_saved: None,
            last_scene_sig: None,
            no_sprites: std::env::var("BMSNT_NOSPRITES").is_ok(),
            offscreen: matches!(target, RendererTarget::Offscreen),
            pinned_img: u32::MAX,
            text_scratch: Vec::new(),
            scene_text: Vec::new(),
            ui_snap: Vec::new(),
            ui_status: String::new(),
            recreate_deferred: false,
            layout,
            window,
        })
    }

    pub unsafe fn run(mut self) -> Result<()> {
        // the diagnostic triggers are read once: `env::var` allocates a `String`
        // and walks the process environment, and the frame loop runs thousands
        // of times a second for values that only a restart can change
        let seek_at: Option<u64> = std::env::var("BMSNT_SEEK_AT")
            .ok()
            .and_then(|s| s.parse().ok());
        let shot_at: Option<u64> = std::env::var("BMSNT_SHOT_SECS")
            .ok()
            .and_then(|s| s.parse().ok());
        // BMSNT_FLIP_AT=<secs>: recreate the swapchain once at that time. This
        // is the reproducible form of an Alt+Tab (present -> OUT_OF_DATE), and
        // it measures the recreation the same way every run.
        // BMSNT_SWITCH_AT=<secs>: leave the active scene and come back to it a
        // moment later. Leaving a scene is otherwise only reachable with a
        // mouse, and the leave/return path is exactly where the transport state
        // and the UI intent drifted apart twice.
        let switch_at: Option<u64> = std::env::var("BMSNT_SWITCH_AT")
            .ok()
            .and_then(|s| s.parse().ok());
        let flip_at: Option<u64> = std::env::var("BMSNT_FLIP_AT")
            .ok()
            .and_then(|s| s.parse().ok());
        let auto_exit_ms: Option<u64> = std::env::var("BLACK_SCREEN_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .map(|s| s * 1000);
        let start_ticks = crate::platform::ticks_ms();
        // One full frame before the statistics start. Pipeline compilation and
        // the first submission otherwise land in the first measured window and
        // every one of its frames looks like a GPU stall.
        // The warm-up is an out-of-loop frame: it must follow the same
        // semaphore ownership rules as the loop. It is here only to compile the
        // pipelines, so it submits without the swapchain at all — no acquire,
        // no image-available semaphore to wait on, no done semaphore to signal.
        // Going through `submit` here waits a semaphore nothing signals and the
        // loop's next acquire re-signals it while that wait is outstanding.
        // take the exclusive mode once: from here a focus change is a
        // release/acquire pair, not a display mode set
        if let Err(e) = self.set_exclusive(true) {
            crate::elog!("exclusive: initial acquire failed, staying on the default path: {e:#}");
        }
        let warm_up = Instant::now();
        {
            let img = 0usize;
            self.renderer.mark_dirty(img);
            self.renderer.write_image_verts(img)?;
            self.sprites.upload_region(img)?;
            self.sprites.set_time(img, 0.0);
            self.renderer
                .record_frame(self.ctx.device(), img, Some(&self.sprites))?;
            let submit = vk::SubmitInfo {
                command_buffer_count: 1,
                p_command_buffers: self.renderer.command_buffer(img),
                ..Default::default()
            };
            self.ctx.device().queue_submit(
                self.ctx.queue,
                &[submit],
                self.renderer.image_fence(img),
            )?;
            self.renderer.ensure_image_idle(self.ctx.device(), img)?;
        }
        crate::elog!("warm-up frame: {} us", warm_up.elapsed().as_micros());
        crate::logging::flush_log();
        // a frame-path failure does not skip teardown: it is carried out of the
        // loop, every resource is released in order, and then it is returned
        let mut running = true;
        let mut shown_fps: i64 = -1;
        let mut fps_ms: f64 = 0.0;
        let mut flip_lost = false;
        let mut last = Instant::now();
        let mut update_acc = 0.0f64;
        let mut shot_done = false;
        let mut seeked_once = false;
        let mut flipped = false;
        let mut switched: Option<usize> = None;
        let mut switch_back_at: Option<u64> = None;
        // the first window after start still carries the driver settling from the
        // previous process (a mode switch in the harness): drop it, the same way
        // a window carrying a scene activation is dropped
        let mut skip_first_window = true;

        // One exit path: a frame-path failure is carried out of the loop, so
        // teardown always runs, and only then returned to the caller.
        let mut fatal: Option<anyhow::Error> = None;
        // macro_rules cannot reference an outer loop label, so this uses an
        // unlabelled `break`: every use sits directly in the frame loop's body.
        macro_rules! frame_try {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        fatal = Some(e.into());
                        break;
                    }
                }
            };
        }
        'main: while running {
            #[cfg(feature = "profiling")]
            let _zone = tracy_client::span!("frame");
            if !frame_try!(self.poll_input()) {
                break;
            }
            // diagnostic: seek the active scene once at N seconds (BMSNT_SEEK_AT)
            if let Some(at) = seek_at {
                if !seeked_once && crate::platform::ticks_ms() - start_ticks >= at * 1000 {
                    seeked_once = true;
                    if let Some(i) = self.selected {
                        self.screens[i].seek_for_test();
                        crate::elog!("seek: fired at t={at}s");
                    }
                }
            }
            // the active scene advances before any render decision is taken:
            // a minimized window must not take its audio down with it
            if let Some(i) = self.active_scene() {
                let t_tick = Instant::now();
                self.screens[i].tick(&self.input);
                self.stats.max_tick = self.stats.max_tick.max(t_tick.elapsed().as_nanos());
            }

            // minimized: the drawable is 0x0 — skip the whole frame and wait
            // instead of spinning acquire/recreate against a dead surface
            if self.window.is_minimized() {
                std::thread::sleep(std::time::Duration::from_millis(30));
                continue;
            }

            // update stage: fixed 120 Hz step, free-running render
            let t_upd = Instant::now();
            let now_inst = Instant::now();
            update_acc += (now_inst - last).as_secs_f64();
            last = now_inst;
            while update_acc >= FIXED_DT {
                if self.input.pressed(self.act_shot) {
                    self.renderer.request_screenshot();
                }
                update_acc -= FIXED_DT;
            }
            self.stats.max_update = self.stats.max_update.max(t_upd.elapsed().as_nanos());

            let slot = self.frames.slot();
            let t0 = Instant::now();
            // bounded fence wait: wait for the image fence of the frame that
            // LAST used this slot (see slot_last_img) — an unsignaled
            // fence means the device is wedged — rebuild instead of
            // hanging the window
            let mut fence_ok = false;
            // DEVICE_LOST from a fence wait is the same failure a fullscreen
            // switch reports from submit/present: it must reach the rebuild
            // path, not end the run
            let mut fence_lost = false;
            for _ in 0..4 {
                match self.slot_last_img[slot] {
                    None => {
                        fence_ok = true;
                        break;
                    }
                    Some(img) => match self.ctx.device().wait_for_fences(
                        &[self.renderer.image_fence(img)],
                        true,
                        250_000_000,
                    ) {
                        Ok(()) => {
                            fence_ok = true;
                            break;
                        }
                        Err(vk::Result::TIMEOUT) => {}
                        Err(vk::Result::ERROR_DEVICE_LOST) => {
                            fence_lost = true;
                            break;
                        }
                        Err(e) => {
                            fatal = Some(e.into());
                            break 'main;
                        }
                    },
                }
            }
            self.stats.stage(Stage::Wait, t0.elapsed().as_nanos());
            if fence_lost {
                crate::elog!("frame fence: device lost \u{2014} full rebuild");
                frame_try!(self.full_rebuild());
                continue 'main;
            }
            if !fence_ok {
                crate::elog!("frame fence did not signal in 1 s — full rebuild");
                frame_try!(self.full_rebuild());
                continue 'main;
            }
            // --- acquire ---
            let img_idx = if self.offscreen && self.pinned_img != u32::MAX {
                self.pinned_img
            } else {
                match frame_try!(self.acquire(slot)) {
                    Acquired::Image(idx) => idx,
                    Acquired::RecreateSwapchain => {
                        if let Err(e) = self.recreate() {
                            crate::elog!("swapchain recreation failed: {e:#} — full rebuild");
                            frame_try!(self.full_rebuild());
                        }
                        continue;
                    }
                    Acquired::RebuildDevice => {
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                }
            };
            if self.offscreen {
                self.pinned_img = img_idx;
            }
            {
                self.slot_last_img[slot] = Some(img_idx as usize);
                // per-image guard: with slots < images the same image can be
                // re-acquired while its previous CB is still executing. Wait
                // its own fence before anything touches this image again.
                let img = img_idx as usize;
                if self.img_pending.get(img).copied().unwrap_or(false) {
                    let t1 = Instant::now();
                    let mut img_ok = false;
                    let mut img_lost = false;
                    for _ in 0..4 {
                        match self.ctx.device().wait_for_fences(
                            &[self.renderer.image_fence(img)],
                            true,
                            250_000_000,
                        ) {
                            Ok(()) => {
                                img_ok = true;
                                break;
                            }
                            Err(vk::Result::TIMEOUT) => {}
                            Err(vk::Result::ERROR_DEVICE_LOST) => {
                                img_lost = true;
                                break;
                            }
                            Err(e) => {
                                fatal = Some(e.into());
                                break 'main;
                            }
                        }
                    }
                    self.stats.stage(Stage::Wait, t1.elapsed().as_nanos());
                    if img_lost {
                        crate::elog!("image fence: device lost \u{2014} full rebuild");
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                    if !img_ok {
                        crate::elog!("image fence did not signal in 1 s — full rebuild");
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                    self.img_pending[img] = false;
                }
            }
            // per-image arrays must follow the CURRENT swapchain: a frame that
            // continues with an image index from a chain that was just rebuilt
            // panics on the next per-image access, and that is exactly the
            // class this line catches first
            debug_assert_eq!(
                self.img_rev.len(),
                self.swapchain.image_count(),
                "per-image arrays are stale: recreate() did not resize them"
            );
            debug_assert_eq!(
                self.img_pending.len(),
                self.swapchain.image_count(),
                "per-image pending flags are stale: recreate() did not resize them"
            );

            // --- draw: UI + the running test scene (skipped when idle and
            // nothing changed: sprite/text data and CBs stay valid) ---
            let (w, h) = self.framebuffer_size();
            let s = (w / self.layout.design_w).min(h / self.layout.design_h);
            let (mx, my) = (self.input.mouse_pos().0 / s, self.input.mouse_pos().1 / s);

            // one layout per frame: clicks and drawing share it
            self.clicks(mx, my);

            // rows and hover are built once per frame: the UI signature needs
            // them to know whether the cursor actually changed the picture
            let hover = self.ui.hover(mx, my);

            // active scene (None = idle): computed AFTER clicks, a click may
            // clear the selection and stop the scene
            let scene_idx = self.active_scene();

            // persist the open-scene state on every change (cheap: a small
            // text file written only when it differs). The selected scene is
            // saved even when idle — "last open" means selected, running or
            // not.
            let saved = self
                .selected
                .filter(|&i| i < self.screens.len())
                .map(|i| (i, self.playing));
            if saved != self.last_saved {
                self.last_saved = saved;
                let state = match self.last_saved {
                    Some((i, run)) => format!("{} {}", i, run as u8),
                    None => String::new(),
                };
                // off the frame thread: a synchronous write costs milliseconds
                // with a real-time scanner watching the directory, and that is
                // exactly the kind of hitch this loop must not have
                std::thread::spawn(move || {
                    let _ = std::fs::write(state_path(), state);
                });
            }
            let scene_running = scene_idx.is_some();

            let sig: UiSig = (
                hover,
                shown_fps,
                fps_ms.to_bits(),
                flip_lost,
                self.ui.sig(),
                w.to_bits(),
                h.to_bits(),
            );
            let ui_changed = self.last_sig != Some(sig) || self.renderer.shot_pending();
            self.last_sig = Some(sig);

            if ui_changed {
                use std::fmt::Write as _;
                self.ui_status.clear();
                let _ = write!(
                    self.ui_status,
                    "FPS {shown_fps}  {fps_ms:.2} MS  {}",
                    if flip_lost { "FLIP LOST" } else { "FLIP OK" }
                );
                let status = &self.ui_status;
                let t_ui0 = Instant::now();
                #[cfg(feature = "profiling")]
                let _zone = tracy_client::span!("ui-draw");
                let scene_full = scene_idx
                    .map(|i| self.screens[i].full_area())
                    .unwrap_or(false);
                let has_actions = self
                    .selected
                    .map(|i| i < self.screens.len() && !self.screens[i].auto_start())
                    .unwrap_or(false);
                self.sprites.begin();
                self.ui.draw(
                    &mut self.sprites,
                    &mut self.ui_buffers,
                    hover,
                    (w, h),
                    status,
                    scene_running,
                    scene_full,
                    has_actions,
                );
                self.stats.stage(Stage::Ui, t_ui0.elapsed().as_nanos());

                if self.ui_buffers.verts.len() > MAX_VERTS {
                    fatal = Some(anyhow!(
                        "ui frame too long: {} verts",
                        self.ui_buffers.verts.len()
                    ));
                    break;
                }

                // the static UI layer (instances pushed so far share the
                // full-frame scissor section created by `UiLayer::draw`)
                self.ui_snap.clear();
                self.ui_snap.extend_from_slice(self.sprites.instances());

                let t0 = Instant::now();
                // snapshot the new UI content; image regions are written in
                // write_image_verts/upload_region after each image's fence
                // signals — never while its CB may still be in flight
                self.renderer.upload_verts(&self.ui_buffers.verts);
                // the new picture is a new revision, not a dirty flag on every
                // image: marking images dirty without moving the revision made
                // the CB redraw with counters whose vertex data was never
                // uploaded (torn UI, dead buttons)
                self.content_rev = self.content_rev.wrapping_add(1);
                self.stats.stage(Stage::Rec, t0.elapsed().as_nanos());
            }

            if scene_running {
                // scene redraw gating: a static scene (sig -> Some(hash))
                // redraws only when its hash changes or the UI layer was
                // rebuilt; dynamic scenes (sig -> None) redraw every frame
                let scene_changed = match scene_idx {
                    Some(i) => match self.screens[i].sig(&self.input) {
                        None => true,
                        Some(sig) => {
                            let changed = self.last_scene_sig != Some(Some(sig));
                            self.last_scene_sig = Some(Some(sig));
                            changed
                        }
                    },
                    None => false,
                };
                if ui_changed || scene_changed {
                    if !ui_changed {
                        // restore the cached UI layer (one section, full frame)
                        self.sprites.begin();
                        frame_try!(self.sprites.push_cached(&self.ui_snap, [0.0, 0.0, w, h]));
                    }
                    if let Some(i) = scene_idx {
                        let full_area = self.screens[i].full_area();
                        let screen = self.screens[i].as_mut();
                        let t = self.t_start.elapsed().as_secs_f32();
                        // full-area scenes render over the whole right side; the
                        // rest stay inside the scissored 16:9 game view
                        let view = if full_area {
                            Rect::new(
                                self.layout.sidebar_w + self.layout.actions_w,
                                self.layout.top_bar_h,
                                self.layout.design_w
                                    - self.layout.sidebar_w
                                    - self.layout.actions_w,
                                self.layout.design_h - self.layout.top_bar_h,
                            )
                        } else {
                            self.layout.game_rect()
                        };
                        let mut scene_text = std::mem::take(&mut self.scene_text);
                        scene_text.clear();
                        let t_sc0 = Instant::now();
                        #[cfg(feature = "profiling")]
                        let _zone = tracy_client::span!("scene-draw");
                        frame_try!(screen.draw(
                            &mut self.sprites,
                            view,
                            s,
                            (w, h),
                            t,
                            &self.input,
                            &mut scene_text,
                        ));
                        self.stats.stage(Stage::Scene, t_sc0.elapsed().as_nanos());
                        // dynamic scene text joins the static UI text as one
                        // layer; uploaded per frame (write_image_verts below
                        // writes each image's region after its fence)
                        if !scene_text.is_empty() {
                            let mut combined = std::mem::take(&mut self.text_scratch);
                            combined.clear();
                            combined.extend_from_slice(&self.ui_buffers.verts);
                            combined.extend_from_slice(&scene_text);
                            if combined.len() > MAX_VERTS {
                                fatal = Some(anyhow!(
                                    "scene frame too long: {} text verts",
                                    combined.len()
                                ));
                                break;
                            }
                            self.renderer.upload_verts(&combined);
                            self.text_scratch = combined;
                        }
                        self.scene_text = scene_text;
                    }
                }
                // per-frame scene data: the composed list is written to the
                // acquired image's region below (after its fence wait), and
                // every image's CB is re-recorded with it — only when the
                // scene actually changed (else the cached CBs stay valid)
                if ui_changed || scene_changed {
                    self.content_rev = self.content_rev.wrapping_add(1);
                }
            }

            // --- record (only images whose CB is stale) ---
            let img_idx_u = img_idx as usize;
            if self.img_rev.len() != self.swapchain.image_count() {
                self.img_rev.clear();
                self.img_rev.resize(self.swapchain.image_count(), 0);
            }
            // this image is stale until it holds the current revision
            let stale = self.img_rev.get(img_idx_u).copied() != Some(self.content_rev);
            if stale {
                self.renderer.mark_dirty(img_idx_u);
            }
            let dirty = self.renderer.is_dirty(img_idx_u);
            // the image already holds this frame's picture: no upload, no
            // record, no submission, no fence wait — just present it again.
            // Guarded by this image's own fence so a flip can never show a
            // frame whose submission is still in flight.
            // a scene that animates on the GPU keeps the cached CB running
            // every frame; only a still picture may skip the submission
            let animated = scene_idx
                .map(|i| self.screens[i].animates())
                .unwrap_or(false);
            // no present exists in the offscreen target: the present-only path
            // would draw nothing at all
            let idle_ready = !self.offscreen
                && !animated
                && !dirty
                && !self.renderer.shot_pending()
                && matches!(
                    self.ctx
                        .device()
                        .get_fence_status(self.renderer.image_fence(img_idx_u)),
                    Ok(true)
                );
            if idle_ready {
                // this path is for a still picture only: a present executes no
                // command buffer, so a scene that animates on the GPU reaches
                // the same content through a cached-CB submit below instead
                let t0 = Instant::now();
                let r = self
                    .swapchain
                    .present_without_wait(self.ctx.queue, img_idx as u32);
                self.stats.stage(Stage::Present, t0.elapsed().as_nanos());
                match r {
                    Ok(()) => {}
                    Err(vk::Result::SUBOPTIMAL_KHR) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                        if let Err(e) = self.recreate() {
                            crate::elog!("swapchain recreation failed: {e:#}");
                            frame_try!(self.full_rebuild());
                        }
                    }
                    Err(vk::Result::ERROR_DEVICE_LOST) => {
                        crate::elog!("present: device lost — full rebuild");
                        frame_try!(self.full_rebuild());
                    }
                    Err(e) => {
                        fatal = Some(anyhow!("present: {e:?}"));
                        break 'main;
                    }
                }
            } else {
                // the image fence MUST be waited on before any write to this
                // image's mapped regions: the image owns its command buffer, so
                // its fence covers every submission that can read those regions
                // (cached resubmits from other frame slots included). It also
                // guarantees the CB is not pending for reset/record below.
                match self
                    .renderer
                    .ensure_image_idle(self.ctx.device(), img_idx_u)
                {
                    Ok(()) => {}
                    Err(FrameError::DeviceLost) => {
                        crate::elog!("image fence: device lost \u{2014} full rebuild");
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                    Err(e) => {
                        fatal = Some(e.into());
                        break 'main;
                    }
                }

                // upload the image's last CB-execution GPU timestamps to Tracy
                // (feature "profiling") — EVERY frame, cached resubmits included,
                // so static scenes keep a complete GPU track; the fence is
                // already waited, the CB is not executing and not yet resubmitted
                self.renderer.gpu_flush(self.ctx.device(), img_idx_u);
                // drive GPU-animated sprites: write the frame time into this
                // image's uniform region (16 B); animated scenes need no instance
                // re-upload and no CB re-record, the cached CB picks this up
                self.sprites
                    .set_time(img_idx_u, self.t_start.elapsed().as_secs_f32());
                // write the mapped regions ONLY when this image's CB is stale:
                // a cached CB resubmits reads of the same region content —
                // overwriting it with newer (smaller/different) instance data
                // while the CB still draws the old set shows as striped garbage
                // on the live swapchain (a screenshot is clean because it waits
                // for device idle before the copy)
                // one content change costs one re-record, on the image that is
                // acquired, not image_count of them at once
                if dirty {
                    // the regions are written exactly when the CB is recorded,
                    // so the two can never describe different frames
                    frame_try!(self.renderer.write_image_verts(img_idx_u));
                    frame_try!(self.sprites.upload_region(img_idx_u));
                }
                let sprites_ref = if self.no_sprites {
                    None
                } else {
                    Some(&self.sprites)
                };
                if self.renderer.is_dirty(img_idx_u) {
                    let t0 = Instant::now();
                    let recorded =
                        self.renderer
                            .record_frame(self.ctx.device(), img_idx_u, sprites_ref);
                    self.stats.stage(Stage::Rec, t0.elapsed().as_nanos());
                    match recorded {
                        Ok(()) => {}
                        Err(FrameError::DeviceLost) => {
                            crate::elog!("record: device lost \u{2014} full rebuild");
                            frame_try!(self.full_rebuild());
                            continue 'main;
                        }
                        Err(e) => {
                            fatal = Some(e.into());
                            break 'main;
                        }
                    }
                }
                let done_sem = self.swapchain.done_sem(img_idx_u);
                match frame_try!(self.submit(slot, done_sem, img_idx_u)) {
                    AfterSubmit::None => {
                        if let Some(rev) = self.img_rev.get_mut(img_idx_u) {
                            *rev = self.content_rev;
                        }
                    }
                    AfterSubmit::RecreateSwapchain => {
                        if let Err(e) = self.recreate() {
                            crate::elog!("swapchain recreation failed: {e:#} — full rebuild");
                            frame_try!(self.full_rebuild());
                        }
                        continue;
                    }
                    AfterSubmit::RebuildDevice => {
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                }
            }

            // Screenshot: the blit was recorded into the current command buffer
            // and the per-image fence this frame already waited, so the image is
            // idle and its bytes can be taken with one memcpy. Encoding and the
            // file write go to the scheduler: at 6 000 fps even 1 ms here is six
            // frames of budget.
            if let Some(source) = self.renderer.shot_source() {
                // the copy completes with that image's command buffer: wait its
                // fence before touching the buffer, or the read races the DMA
                if let Err(e) = self.renderer.ensure_image_idle(self.ctx.device(), source) {
                    crate::elog!("screenshot: wait for image {source} failed: {e:#}");
                }
                if let Some((buf, w, h)) = self.renderer.take_shot() {
                    let path = frame_try!(screenshot_path());
                    let path = path.to_string_lossy().into_owned();
                    self.scheduler.post_or_run(Box::new(move || {
                        match Renderer::write_png(&buf, w, h, &path) {
                            Ok(()) => crate::elog!("screenshot saved: {path}"),
                            Err(e) => crate::elog!("screenshot failed: {e:?}"),
                        }
                    }));
                }
            }

            self.frames.advance();
            self.stats.end_frame();

            // --- stats every STATS_WINDOW_MS (after warmup) ---
            let now = crate::platform::ticks_ms();
            if now - self.stats.window_start >= STATS_WINDOW_MS {
                if skip_first_window {
                    skip_first_window = false;
                    self.stats.reset_window();
                    self.stats.window_start = now;
                } else if now - start_ticks >= WARMUP_MS {
                    let window_ms = now - self.stats.window_start;
                    let log0 = Instant::now();
                    self.stats.inline_jobs = self.scheduler.inline_count();
                    let (fps, ms) = self.stats.report(window_ms);
                    self.stats.max_log = self.stats.max_log.max(log0.elapsed().as_nanos());
                    self.stats.window_start = now;
                    shown_fps = fps;
                    fps_ms = ms;
                    flip_lost = self.stats.flip_lost;
                    #[cfg(feature = "profiling")]
                    {
                        let [gf, gs, gt, n] =
                            crate::graphics::vulkan::gpu_timing::gpu_stats_snapshot();
                        if n > 0 {
                            crate::elog!(
                                "gpu avg us: frame {:.1} sprites {:.1} text {:.1} ({} frames)",
                                gf as f64 / 1000.0 / n as f64,
                                gs as f64 / 1000.0 / n as f64,
                                gt as f64 / 1000.0 / n as f64,
                                n
                            );
                        }
                    }
                } else {
                    self.stats.reset_window();
                    self.stats.window_start = now;
                }
            }

            // diagnostics: leave the scene and return after 2 s (BMSNT_SWITCH_AT)
            if let Some(at) = switch_at {
                let t = (now - start_ticks) / 1000;
                if switched.is_none() && switch_back_at.is_none() && t >= at {
                    switched = self.selected;
                    crate::elog!("switch: leaving scene {:?} at {}s", switched, at);
                    self.select(None);
                    switch_back_at = Some(t + 2);
                } else if let (Some(_), Some(back)) = (switched, switch_back_at) {
                    if t >= back {
                        crate::elog!("switch: returning to scene {:?}", switched);
                        self.select(switched);
                        switch_back_at = None;
                    }
                }
            }

            // diagnostics: one focus change at N seconds (BMSNT_FLIP_AT). With
            // VK_EXT_full_screen_exclusive this is release + acquire and the
            // swapchain survives; without it the old path rebuilds the chain.
            if let Some(at) = flip_at {
                if !flipped && now - start_ticks >= at * 1000 {
                    flipped = true;
                    let t0 = Instant::now();
                    let cycled = if self.ctx.full_screen_exclusive().is_some() {
                        self.set_exclusive(false)
                            .and_then(|()| self.set_exclusive(true))
                    } else {
                        Err(anyhow!("no VK_EXT_full_screen_exclusive"))
                    };
                    match cycled {
                        Ok(()) => crate::elog!(
                            "flip: exclusive released and re-acquired in {} us",
                            t0.elapsed().as_micros()
                        ),
                        Err(e) => {
                            crate::elog!("flip: {e:#} — falling back to a swapchain rebuild");
                            match self.recreate() {
                                Ok(()) => {
                                    crate::elog!(
                                        "flip: swapchain recreated in {} us",
                                        t0.elapsed().as_micros()
                                    );
                                    continue 'main;
                                }
                                Err(e) => crate::elog!("flip: recreate failed: {e:#}"),
                            }
                        }
                    }
                }
            }

            // diagnostics: auto-screenshot at N seconds (BMSNT_SHOT_SECS)
            if let Some(ms) = shot_at {
                if !shot_done && now - start_ticks >= ms * 1000 {
                    self.renderer.request_screenshot();
                    shot_done = true;
                }
            }

            if let Some(ms) = auto_exit_ms {
                if now - start_ticks >= ms {
                    running = false;
                }
            }

            // frame marker: delimits this frame in the Tracy capture
            #[cfg(feature = "profiling")]
            tracy_client::frame_mark();
        }

        // --- teardown ---
        // final sync of the persisted state (same data as the per-change save)
        let state = match self.selected.filter(|&i| i < self.screens.len()) {
            Some(i) => format!("{} {}", i, self.playing as u8),
            None => String::new(),
        };
        let _ = std::fs::write(state_path(), state);

        // the single teardown decision: on anything but SUCCESS/DEVICE_LOST
        // nothing device-level may be destroyed, the window included (its
        // surface still references the HWND)
        crate::elog!("teardown: idle");
        if let Err(e) = self.ctx.confirm_idle() {
            // nothing is destroyed and the process is about to exit: report it
            // as a failed teardown (non-zero exit), not as a clean shutdown
            crate::elog!("teardown: device not idle ({e:#}) — nothing destroyed, exiting");
            return Err(e.context("teardown: device not idle"));
        }
        crate::elog!("teardown: renderer");
        self.renderer.destroy(self.ctx.device());
        crate::elog!("teardown: sprites");
        self.sprites.destroy(self.ctx.device());
        crate::elog!("teardown: frames");
        self.frames.destroy(self.ctx.device());
        crate::elog!("teardown: swapchain");
        self.swapchain.destroy(self.ctx.device());
        crate::elog!("teardown: input");
        self.input.close();
        crate::elog!("teardown: ctx");
        self.ctx.destroy();
        // the surface is gone with the context: the HWND may be released
        crate::elog!("teardown: window");
        self.window.destroy();
        crate::elog!("teardown: done");
        match fatal {
            Some(e) => Err(e.context("frame loop")),
            None => Ok(()),
        }
    }

    /// Drain the event queue once per frame. Returns false when the app
    /// should quit.
    /// Take or give back the exclusive fullscreen mode. A focus change costs
    /// this pair instead of a swapchain rebuild (8 ms and a display mode set).
    unsafe fn set_exclusive(&mut self, want: bool) -> Result<()> {
        if self.ctx.full_screen_exclusive().is_none() {
            return Err(anyhow!("VK_EXT_full_screen_exclusive is not available"));
        }
        let t0 = Instant::now();
        let result = if want {
            self.swapchain.acquire_exclusive(&self.ctx)
        } else {
            self.swapchain.release_exclusive(&self.ctx)
        };
        match result {
            Ok(()) => crate::elog!(
                "exclusive: {} in {} us",
                if want { "acquired" } else { "released" },
                t0.elapsed().as_micros()
            ),
            Err(e) => {
                crate::elog!(
                    "exclusive: {} failed: {e:#}",
                    if want { "acquire" } else { "release" }
                );
                return Err(e);
            }
        }
        Ok(())
    }

    unsafe fn poll_input(&mut self) -> Result<bool> {
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("sdl-poll");
        let t_ev0 = Instant::now();
        let ev = self.input.poll();
        self.stats.stage(Stage::Events, t_ev0.elapsed().as_nanos());
        // the exclusive mode follows focus: give it back on the way out and take
        // it again on the way in, so the swapchain never has to be rebuilt
        if ev.focus_lost {
            if let Err(e) = self.set_exclusive(false) {
                crate::elog!("focus lost: release failed: {e:#}");
            }
        }
        if ev.focus_gained {
            if let Err(e) = self.set_exclusive(true) {
                crate::elog!("focus gained: acquire failed: {e:#}");
            }
        }
        Ok(!(ev.quit || self.input.pressed(self.act_quit)))
    }

    /// Acquire the next swapchain image. Reports what the caller must do on
    /// OUT_OF_DATE / device loss.
    /// and on device-lost (fullscreen switch); returns u32::MAX in that case.
    /// NOT_READY retries are bounded: if no image arrives in ~100 ms, recreate
    /// the swapchain instead of spinning forever (the window stops pumping).
    unsafe fn acquire(&mut self, slot: usize) -> Result<Acquired> {
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("vk-acquire");
        let img_sem = self.frames.image_semaphore(slot);
        let deadline = Instant::now() + std::time::Duration::from_millis(100);
        loop {
            self.stats.acq_calls += 1;
            let t0 = Instant::now();
            match self.swapchain.acquire(self.ctx.device(), img_sem)? {
                Acquire::Image(idx) => {
                    self.stats.stage(Stage::Acq, t0.elapsed().as_nanos());
                    return Ok(Acquired::Image(idx));
                }
                Acquire::NotReady => {
                    self.stats.acq_retries += 1;
                    if Instant::now() > deadline {
                        crate::elog!(
                            "acquire: no image for 100 ms ({} retries) — recreating",
                            self.stats.acq_retries
                        );
                        return Ok(Acquired::RecreateSwapchain);
                    }
                }
                Acquire::OutOfDate => {
                    self.stats.stage(Stage::Acq, t0.elapsed().as_nanos());
                    return Ok(Acquired::RecreateSwapchain);
                }
                Acquire::DeviceLost => {
                    self.stats.stage(Stage::Acq, t0.elapsed().as_nanos());
                    crate::elog!("acquire: device lost (fullscreen switch) — full rebuild");
                    return Ok(Acquired::RebuildDevice);
                }
            }
        }
    }

    /// The scene currently active: selected, and either started with RUN or
    /// auto-started on selection.
    fn active_scene(&self) -> Option<usize> {
        self.selected
            .filter(|&i| i < self.screens.len() && (self.playing || self.screens[i].auto_start()))
    }

    /// Click handling: buttons, test rows; empty space clears the selection
    /// and stops the scene.
    fn clicks(&mut self, mx: f32, my: f32) {
        if !self.input.mouse_pressed(1) {
            return;
        }
        if let Some(hit) = self.ui.hit_test(mx, my) {
            if hit.screenshot {
                self.renderer.request_screenshot();
            }
            if let Some(action) = hit.transport {
                if let Some(i) = self.selected.filter(|&i| i < self.screens.len()) {
                    self.screens[i].transport(action);
                }
                let running = matches!(
                    action,
                    crate::test_browser::TransportAction::Play
                        | crate::test_browser::TransportAction::Restart
                );
                self.playing = running;
                self.ui.set_running(running);
            }
            if let Some(next) = hit.scene {
                self.select(Some(next));
            }
            return;
        }
        // empty space: the full-area extent stays inert (the game view itself
        // is reported by the UI as a hit with no action)
        let full = match self
            .selected
            .filter(|&i| i < self.screens.len() && self.screens[i].full_area())
        {
            Some(_) => Rect::new(
                self.layout.sidebar_w + self.layout.actions_w,
                self.layout.top_bar_h,
                self.layout.design_w - self.layout.sidebar_w - self.layout.actions_w,
                self.layout.design_h - self.layout.top_bar_h,
            ),
            None => self.layout.game_rect(),
        };
        if !full.hit(mx, my) {
            self.select(None);
        }
    }

    /// Change the selected scene, telling the old one it is being left. A scene
    /// that owns audio cuts it here: its next draw may never run.
    fn select(&mut self, next: Option<usize>) {
        if self.selected == next {
            return;
        }
        if let Some(i) = self.selected.filter(|&i| i < self.screens.len()) {
            self.screens[i].deactivate();
        }
        self.selected = next;
        if let Some(i) = next.filter(|&i| i < self.screens.len()) {
            self.screens[i].activate();
        }
        if next.is_none() {
            self.playing = false;
        }
        self.ui.select(next);
        self.ui.set_running(self.playing);
        // the window that carries a scene activation measures chart load, not
        // frames: it is dropped instead of being reported as a stall
        self.stats.discard_window(crate::platform::ticks_ms());
    }

    /// Submit the frame; device-lost on submit is recovered like a fullscreen
    /// switch (the driver reports lost transiently) unless vkDeviceWaitIdle
    /// also fails — then the device is really gone.
    unsafe fn submit(
        &mut self,
        slot: usize,
        done_sem: vk::Semaphore,
        img_idx_u: usize,
    ) -> Result<AfterSubmit> {
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("vk-submit");
        // slot fence is no longer the submit fence: the throttle
        // above waits per-image fences, the main submit fences the image
        // per-image CB guard fence: the image's fence was awaited this frame
        // (ensure_image_idle, before gpu_flush), so it is signaled and can be
        // reset safely; it now signals from THIS submit when the CB completes
        match self
            .ctx
            .device()
            .reset_fences(&[self.renderer.image_fence(img_idx_u)])
        {
            Ok(()) => {}
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                crate::elog!("submit: device lost (reset fences) — full rebuild");
                return Ok(AfterSubmit::RebuildDevice);
            }
            Err(e) => return Err(anyhow!("reset img fence: {e:?}")),
        }
        let t0 = Instant::now();
        // offscreen: nothing signals the acquire semaphore, so waiting on it
        // would hang on the first frame
        let (wait_count, wait_sems, wait_stage) = if self.offscreen {
            (0, std::ptr::null(), std::ptr::null())
        } else {
            (
                1,
                self.frames.image_semaphore_ref(slot) as *const _,
                &vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT as *const _,
            )
        };
        let submit = vk::SubmitInfo {
            wait_semaphore_count: wait_count,
            p_wait_semaphores: wait_sems,
            p_wait_dst_stage_mask: wait_stage,
            command_buffer_count: 1,
            p_command_buffers: self.renderer.command_buffer(img_idx_u),
            signal_semaphore_count: 1,
            p_signal_semaphores: &done_sem,
            ..Default::default()
        };
        let result = self.ctx.device().queue_submit(
            self.ctx.queue,
            &[submit],
            self.renderer.image_fence(img_idx_u),
        );
        if result.is_ok() {
            // assign the GPU-timing submit sequence (feature "profiling")
            self.renderer.gpu_mark_submit(img_idx_u);
            // the image's CB is in flight until its fence signals again
            if img_idx_u < self.img_pending.len() {
                self.img_pending[img_idx_u] = true;
            }
        }
        if let Err(vk::Result::ERROR_DEVICE_LOST) = result {
            // VK_ERROR_DEVICE_LOST means the logical device is gone, whatever
            // call reported it: one policy for every frame-path call, straight
            // to the rebuild. (NVIDIA also reports it across exclusive
            // fullscreen switches, where it is sometimes transient — a rebuild
            // covers both cases.)
            crate::elog!("submit: device lost (fullscreen switch) — full rebuild");
            return Ok(AfterSubmit::RebuildDevice);
        }
        result.context("queue submit")?;
        self.stats.stage(Stage::Submit, t0.elapsed().as_nanos());

        if self.offscreen {
            // nothing to show: the frame ends at the submission
            return Ok(AfterSubmit::None);
        }
        // --- present ---
        let img_idx = img_idx_u as u32;
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("vk-present");
        let cpu0 = if PRESENT_CPU_PROBE {
            thread_cpu_100ns()
        } else {
            0
        };
        let t0 = Instant::now();
        let present_result = self.swapchain.present(self.ctx.queue, img_idx, done_sem);
        self.stats.stage(Stage::Present, t0.elapsed().as_nanos());
        if PRESENT_CPU_PROBE {
            self.stats.t_present_cpu += (thread_cpu_100ns().saturating_sub(cpu0) as u128) * 100;
        }
        match present_result {
            Ok(()) => Ok(AfterSubmit::None),
            // presented, but the surface no longer matches the swapchain
            Err(vk::Result::SUBOPTIMAL_KHR) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                Ok(AfterSubmit::RecreateSwapchain)
            }
            // the device is gone: go straight to the rebuild instead of asking
            // a dead device to confirm it is idle
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                crate::elog!("present: device lost (fullscreen switch) — full rebuild");
                Ok(AfterSubmit::RebuildDevice)
            }
            Err(e) => Err(anyhow!("present: {e:?}")),
        }
    }

    fn framebuffer_size(&self) -> (f32, f32) {
        let ext = self.swapchain.extent;
        (ext.width as f32, ext.height as f32)
    }

    /// Recreate the swapchain: idle -> destroy -> create -> rebuild views/CBs.
    /// If the device itself is lost (wait_idle fails), escalate to a full
    /// device-level rebuild.
    unsafe fn recreate(&mut self) -> Result<()> {
        // a zero drawable (minimized) means no valid replacement extent
        // exists: defer the whole recreation instead of destroying the old
        // swapchain and creating an invalid 0x0 one
        match Swapchain::drawable_extent(&self.ctx) {
            // genuinely zero drawable (minimized): defer, keep the old stack
            Ok(None) => {
                if !self.recreate_deferred {
                    self.recreate_deferred = true;
                    crate::elog!("recreation deferred: drawable extent is 0x0");
                }
                return Ok(());
            }
            // a real Vulkan error must not be masked as "0x0 minimized"
            Err(e) => {
                crate::elog!("surface query failed: {e:#} — full rebuild");
                return self.full_rebuild();
            }
            Ok(Some(_)) => {}
        }
        self.recreate_deferred = false;
        let t_idle = Instant::now();
        if self.ctx.device().device_wait_idle().is_err() {
            return self.full_rebuild();
        }
        let idle_us = t_idle.elapsed().as_micros();
        // same gate as teardown: swapchain objects may only go once the device
        // is confirmed idle or lost
        crate::elog!("rebuild: idle");
        self.ctx.confirm_idle()?;
        // image fences may be recreated with the swapchain objects —
        // stale ring entries would wait on dead handles
        for s in self.slot_last_img.iter_mut() {
            *s = None;
        }
        let t_destroy = Instant::now();
        self.renderer.destroy_swapchain_objects(self.ctx.device());
        let destroy_us = t_destroy.elapsed().as_micros();
        let t_create = Instant::now();
        // The old chain is destroyed BEFORE the new one is created: passing it
        // as `oldSwapchain` instead measured 63-72 ms per recreation against
        // 8.1 ms here (2026-12-16, BMSNT_FLIP_AT), because in exclusive
        // fullscreen the driver rebuilds the display mode instead of reusing
        // anything, and creating while the old one is alive fails outright
        // with ERROR_NATIVE_WINDOW_IN_USE_KHR. The lever for a genuinely free
        // Alt+Tab is VK_EXT_full_screen_exclusive (release/acquire), not this.
        self.swapchain.destroy(self.ctx.device());
        // leave an inert value behind so a failed creation below cannot leave a
        // destroyed handle in the field for the teardown to destroy twice
        self.swapchain = Swapchain::null();
        let new_swapchain = Swapchain::new(&self.ctx, None)?;
        self.swapchain = new_swapchain;
        let sc_us = t_create.elapsed().as_micros();
        let t_views = Instant::now();
        // fresh image fences start unsignaled and no CB is in flight; size
        // must follow the NEW swapchain's image count, not the old one
        self.img_pending = vec![false; self.swapchain.image_count()];
        // capacity follows the ACTUAL returned image count; the device is
        // idle here, so the mapped buffers can be replaced safely
        let t_regions = Instant::now();
        self.sprites
            .ensure_region_capacity(&self.ctx, self.swapchain.image_count())?;
        self.renderer
            .ensure_region_capacity(&self.ctx, self.swapchain.image_count())?;
        let regions_us = t_regions.elapsed().as_micros();
        self.renderer
            .create_swapchain_objects(&self.ctx, &self.swapchain)?;
        let views_us = t_views.elapsed().as_micros();
        crate::elog!(
            "recreate phases: idle {idle_us} destroy {destroy_us} swapchain {sc_us} views+cmds {views_us} regions {regions_us} us"
        );
        crate::elog!(
            "swapchain recreated: {}x{}",
            self.swapchain.extent.width,
            self.swapchain.extent.height
        );
        Ok(())
    }

    /// Full rebuild after a REAL device loss: destroy every device-level
    /// object, recreate the VkDevice and rebuild the whole gfx stack.
    /// Retries briefly — the lost state during a fullscreen switch can take
    /// a moment to clear.
    unsafe fn full_rebuild(&mut self) -> Result<()> {
        crate::elog!("device lost — full rebuild");
        // same rule as teardown: children may only go once the device is
        // confirmed idle or lost — a lost device counts as idle
        self.ctx.confirm_idle()?;
        crate::elog!("rebuild: renderer");
        self.renderer.destroy(self.ctx.device());
        crate::elog!("rebuild: sprites");
        self.sprites.destroy(self.ctx.device());
        crate::elog!("rebuild: frames");
        self.frames.destroy(self.ctx.device());
        crate::elog!("rebuild: swapchain");
        self.swapchain.destroy(self.ctx.device());
        // Every stack object is torn down now: replace them with inert values so
        // `self` holds nothing that looks alive. Without this, a failed rebuild
        // followed by teardown would destroy dead handles through the NEW device.
        self.renderer = Renderer::empty();
        self.sprites = SpriteBatcher::empty();
        self.frames = FramesInFlight::empty();
        self.swapchain = Swapchain::null();
        for s in self.slot_last_img.iter_mut() {
            *s = None;
        }
        self.img_pending.clear();
        for attempt in 1..=10u32 {
            match self.rebuild_device_stack() {
                Ok(()) => {
                    return Ok(());
                }
                Err(e) if attempt < 10 => {
                    crate::elog!("rebuild attempt {attempt} failed: {e:#}; retrying");
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!("retry loop returns explicitly")
    }

    unsafe fn rebuild_device_stack(&mut self) -> Result<()> {
        crate::elog!("rebuild_stack: device");
        // transactional: a failure keeps the current device usable
        self.ctx.recreate_device()?;
        let device = self.ctx.device();
        let fif = crate::graphics::vulkan::frame_sync::frames_in_flight();
        let images = |sc: &Swapchain| sc.image_count();

        // Build the whole stack before assigning anything. A failed attempt
        // used to leave its half-built objects in `self`, and the next attempt
        // then destroyed their device (VUID-vkDestroyDevice-device-05137).
        crate::elog!("rebuild_stack: frames");
        let frames = FramesInFlight::new(device, fif)?;
        // the swapchain comes first: its colour format feeds the pipelines
        crate::elog!("rebuild_stack: swapchain");
        let swapchain = match Swapchain::new(&self.ctx, None) {
            Ok(s) => s,
            Err(e) => {
                frames.destroy(device);
                return Err(e);
            }
        };
        crate::elog!("rebuild_stack: sprites");
        let mut sprites = match SpriteBatcher::new(&self.ctx, fif) {
            Ok(s) => s,
            Err(e) => {
                swapchain.destroy(device);
                frames.destroy(device);
                return Err(e);
            }
        };
        crate::elog!("rebuild_stack: renderer");
        let mut renderer = match Renderer::new(&self.ctx, images(&swapchain)) {
            Ok(r) => r,
            Err(e) => {
                swapchain.destroy(device);
                sprites.destroy(device);
                frames.destroy(device);
                return Err(e);
            }
        };
        // capacity follows the actual image count (the FIF-sized start guess
        // may need to grow); device is fresh — no pending work on old buffers
        crate::elog!("rebuild_stack: capacity");
        let mut built = || -> Result<()> {
            sprites.ensure_region_capacity(&self.ctx, images(&swapchain))?;
            renderer.ensure_region_capacity(&self.ctx, images(&swapchain))?;
            crate::elog!("rebuild_stack: sc objects");
            renderer.create_swapchain_objects(&self.ctx, &swapchain)?;
            Ok(())
        };
        if let Err(e) = built() {
            renderer.destroy(device);
            swapchain.destroy(device);
            sprites.destroy(device);
            frames.destroy(device);
            return Err(e);
        }

        // the replacement is complete: commit it
        self.frames = frames;
        self.sprites = sprites;
        self.swapchain = swapchain;
        self.renderer = renderer;
        // fresh image fences start unsignaled and no CB is in flight
        self.img_pending = vec![false; self.swapchain.image_count()];
        Ok(())
    }
}

/// Path of the persisted UI state: the scene index that was open at the
/// last clean exit (empty = idle).
fn state_path() -> std::path::PathBuf {
    let mut p = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("."));
    p.set_file_name("test_browser_state");
    p
}

/// Screenshots go to `<exe dir>/Screenshots/bmsnt_test_browser_<n>.png`; `n` is
/// the first free number so files never overwrite each other.
fn screenshot_path() -> Result<std::path::PathBuf> {
    let exe = std::env::current_exe().context("current_exe")?;
    let dir = exe
        .parent()
        .ok_or_else(|| anyhow!("no exe dir"))?
        .join("Screenshots");
    std::fs::create_dir_all(&dir).context("create Screenshots dir")?;
    let mut n = 1u32;
    loop {
        let p = dir.join(format!("bmsnt_test_browser_{n:04}.png"));
        if !p.exists() {
            return Ok(p);
        }
        n += 1;
    }
}
