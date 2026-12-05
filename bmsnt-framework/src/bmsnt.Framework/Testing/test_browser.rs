//! TestApp game host: owns the window, the gfx stack
//! and the frame loop (input -> update -> draw -> present). Tests live in
//! `screens`, immediate-mode UI in `ui`, palette/layout in `theme`.
//!
//! Exclusive fullscreen. Top bar, collapsible test list, actions panel and a
//! 16:9 game view where the running test scene renders (scissored).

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
use crate::statistics::{FrameStats, WARMUP_MS};
use crate::text::MAX_VERTS;

use crate::graphics::primitives::Rect;
use crate::testing::design_palette::{ACTIONS_W, DESIGN_H, DESIGN_W, SIDEBAR_W, TOP_BAR_H};
use crate::testing::scenes::{AudioPlayerScreen, KeyCombinationScreen, SpriteBatchScreen};
use crate::testing::test_scene::TestCase;
use crate::testing::ui;
use crate::testing::ui::{Layout, UiState};

const STATS_WINDOW_MS: u64 = 250;

/// fixed-dt update stage (120 Hz)
const FIXED_DT: f64 = 1.0 / 120.0;

/// Frame signature: everything the idle UI's geometry depends on. When it
/// does not change and no scene runs, the sprite/text data and command
/// buffers are left untouched (zero re-record cost).
type UiSig = (
    u32,
    u32, // mouse x, y
    i64,
    u64,           // fps text
    bool,          // flip status
    usize,         // ui.expanded_folders.len()
    Option<usize>, // ui.selected_test
    bool,          // ui.running
    u32,
    u32, // framebuffer size
);

/// Run the test browser to completion. `Err` = fatal (logged by main).
/// No NVML clock locking: it requires admin rights; the boost governor
/// raises clocks under load on its own.
pub unsafe fn run() -> Result<()> {
    // Tracy client (feature "profiling"); without the feature this is a no-op
    #[cfg(feature = "profiling")]
    let _tracy = tracy_client::Client::start();
    let result = Game::new()?.run();
    crate::elog!("exit: run complete");
    result
}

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

struct Game {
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
    /// per-image in-flight flag: true from submit until the image's fence is
    /// waited. Slots < swapchain images (BMSNT_FIF 4, 7 images) means one
    /// image can be acquired again while its previous CB still executes —
    /// the slot throttle no longer covers that, so every reuse of an image
    /// waits THIS image's fence before its CB is touched or re-submitted.
    img_pending: Vec<bool>,
    input: InputCore,
    act_quit: crate::input::ActionId,
    act_shot: crate::input::ActionId,
    ui: UiState,
    screens: Vec<Box<dyn TestCase>>,
    stats: FrameStats,
    /// seconds since app start; drives the test scenes
    t_start: Instant,
    /// previous frame signature for idle-change detection
    last_sig: Option<UiSig>,
    /// last state persisted to disk: (active scene, running); written on
    /// every change, not only at exit, so a hard kill also keeps it
    last_saved: Option<(usize, bool)>,
    /// last scene change signature (see TestCase::sig); redraws are skipped
    /// while it stays equal
    last_scene_sig: Option<Option<u64>>,
    /// BMSNT_NOSPRITES read once at init (not per frame)
    no_sprites: bool,
    /// static (display name, folder) of the tests (sidebar grouping)
    screen_items: Vec<(&'static str, &'static str)>,
    /// scratch buffer: static UI text + dynamic scene text, uploaded as one
    /// text-vertex layer
    text_scratch: Vec<crate::text::Vertex>,
    /// the scene's own text vertices, reused every frame instead of allocating
    scene_text: Vec<crate::text::Vertex>,
    /// cached UI layer: instances after ui::draw and text verts (reused while
    /// a scene runs — the UI does not change frame to frame)
    ui_snap: Vec<f32>,
    /// true while a swapchain recreation is deferred (drawable is 0x0)
    recreate_deferred: bool,
    /// UI text/rows/seen/caption buffers, reused every frame
    ui_buffers: crate::testing::ui::UiBuffers,
    /// status line, formatted in place instead of into a fresh `String`
    ui_status: String,
    /// last field: must be dropped AFTER ctx (the surface holds the hwnd)
    window: Window,
}

impl Game {
    /// Boot: window -> gfx context -> swapchain/renderer/sprites -> input/UI.
    unsafe fn new() -> Result<Self> {
        let window = Window::new("bmsnt-test-browser", 1920, 1080)?;
        let ctx = GfxContext::new(window.hwnd())?;
        let swapchain = Swapchain::new(&ctx)?;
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
                Binding::Key(sdl3_sys::everything::SDL_Scancode::ESCAPE),
                Binding::Pad(sdl3_sys::everything::SDL_GamepadButton::START),
            ],
        );
        let act_shot = input.map(
            "screenshot",
            &[Binding::Key(sdl3_sys::everything::SDL_Scancode::F12)],
        );

        let mut screens: Vec<Box<dyn TestCase>> = vec![
            Box::new(AudioPlayerScreen::new()),
            Box::new(SpriteBatchScreen::new()),
            Box::new(KeyCombinationScreen::new()),
        ];
        let screen_items: Vec<(&'static str, &'static str)> =
            screens.iter().map(|t| (t.name(), t.folder())).collect();

        // groups start collapsed; only the folder of the scene that was open
        // at the last clean exit is expanded (persisted next to the exe),
        // and the scene is restored in its last state (running or idle)
        let mut ui = UiState::from_env();
        if ui.selected_test.is_none() {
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
                    if i < screens.len() {
                        ui.selected_test = Some(i);
                        ui.running = running;
                    }
                }
            }
        }
        if let Some(i) = ui.selected_test.filter(|&i| i < screens.len()) {
            ui.expanded_folders.push(screens[i].folder());
            // the restored scene opens exactly as it would on a click
            screens[i].activate();
        }

        crate::elog!(
            "bmsnt_test_browser swapchain: {}x{} images={} present_mode={:?}",
            swapchain.extent.width,
            swapchain.extent.height,
            swapchain.image_count(),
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
            input,
            act_quit,
            act_shot,
            ui,
            screens,
            stats: FrameStats::new(sdl3_sys::everything::SDL_GetTicks()),
            t_start: Instant::now(),
            last_sig: None,
            // last state persisted to disk: (active scene, running); written
            // on every change, not only at exit, so a hard kill also keeps it
            last_saved: None,
            last_scene_sig: None,
            no_sprites: std::env::var("BMSNT_NOSPRITES").is_ok(),
            screen_items,
            text_scratch: Vec::new(),
            scene_text: Vec::new(),
            ui_snap: Vec::new(),
            ui_buffers: crate::testing::ui::UiBuffers::default(),
            ui_status: String::new(),
            recreate_deferred: false,
            window,
        })
    }

    unsafe fn run(mut self) -> Result<()> {
        // the diagnostic triggers are read once: `env::var` allocates a `String`
        // and walks the process environment, and the frame loop runs thousands
        // of times a second for values that only a restart can change
        let seek_at: Option<u64> = std::env::var("BMSNT_SEEK_AT")
            .ok()
            .and_then(|s| s.parse().ok());
        let shot_at: Option<u64> = std::env::var("BMSNT_SHOT_SECS")
            .ok()
            .and_then(|s| s.parse().ok());
        let auto_exit_ms: Option<u64> = std::env::var("BLACK_SCREEN_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .map(|s| s * 1000);
        let start_ticks = sdl3_sys::everything::SDL_GetTicks();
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
            // TEMP: seek like a bar click at N seconds
            if let Some(at) = seek_at {
                if !seeked_once && sdl3_sys::everything::SDL_GetTicks() - start_ticks >= at * 1000 {
                    seeked_once = true;
                    if let Some(i) = self.ui.selected_test {
                        self.screens[i].seek_for_test();
                        crate::elog!("TEMP: seek fired at t={at}s");
                    }
                }
            }
            // the active scene advances before any render decision is taken:
            // a minimized window must not take its audio down with it
            if let Some(i) = self.active_scene() {
                self.screens[i].tick(&self.input);
            }

            // minimized: the drawable is 0x0 — skip the whole frame and wait
            // instead of spinning acquire/recreate against a dead surface
            if self.window.is_minimized() {
                std::thread::sleep(std::time::Duration::from_millis(30));
                continue;
            }

            // update stage: fixed 120 Hz step, free-running render
            let now_inst = Instant::now();
            update_acc += (now_inst - last).as_secs_f64();
            last = now_inst;
            while update_acc >= FIXED_DT {
                if self.input.pressed(self.act_shot) {
                    self.renderer.request_screenshot();
                }
                update_acc -= FIXED_DT;
            }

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
            self.stats.t_wait += t0.elapsed().as_nanos();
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
            let img_idx = match frame_try!(self.acquire(slot)) {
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
            };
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
                    self.stats.t_wait += t1.elapsed().as_nanos();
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
            // --- draw: UI + the running test scene (skipped when idle and
            // nothing changed: sprite/text data and CBs stay valid) ---
            let (w, h) = self.framebuffer_size();
            let s = (w / DESIGN_W).min(h / DESIGN_H);
            let (mx, my) = (self.input.mouse_pos().0 / s, self.input.mouse_pos().1 / s);

            // one layout per frame: clicks and drawing share it
            let layout = Layout::new();
            self.clicks(&layout, mx, my);

            // active scene (None = idle): computed AFTER clicks, a click may
            // clear the selection and stop the scene
            let scene_idx = self.active_scene();

            // persist the open-scene state on every change (cheap: a small
            // text file written only when it differs). The selected scene is
            // saved even when idle — "last open" means selected, running or
            // not.
            let saved = self
                .ui
                .selected_test
                .filter(|&i| i < self.screens.len())
                .map(|i| (i, self.ui.running));
            if saved != self.last_saved {
                self.last_saved = saved;
                let state = match self.last_saved {
                    Some((i, run)) => format!("{} {}", i, run as u8),
                    None => String::new(),
                };
                let _ = std::fs::write(state_path(), state);
            }
            let scene_running = scene_idx.is_some();

            let sig: UiSig = (
                self.input.mouse_pos().0.to_bits(),
                self.input.mouse_pos().1.to_bits(),
                shown_fps,
                fps_ms.to_bits(),
                flip_lost,
                self.ui.expanded_folders.len(),
                self.ui.selected_test,
                self.ui.running,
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
                    .ui
                    .selected_test
                    .map(|i| i < self.screens.len() && !self.screens[i].auto_start())
                    .unwrap_or(false);
                self.sprites.begin();
                ui::draw(
                    &mut self.sprites,
                    &mut self.ui_buffers,
                    &layout,
                    &self.ui,
                    &self.screen_items,
                    mx,
                    my,
                    (w, h),
                    status,
                    scene_running,
                    scene_full,
                    has_actions,
                );
                self.stats.t_ui += t_ui0.elapsed().as_nanos();

                if self.ui_buffers.verts.len() > MAX_VERTS {
                    fatal = Some(anyhow!(
                        "ui frame too long: {} verts",
                        self.ui_buffers.verts.len()
                    ));
                    break;
                }

                // the static UI layer (instances pushed so far share the
                // full-frame scissor section created by ui::draw)
                self.ui_snap.clear();
                self.ui_snap.extend_from_slice(self.sprites.instances());

                let t0 = Instant::now();
                // snapshot the new UI content; image regions are written in
                // write_image_verts/upload_region after each image's fence
                // signals — never while its CB may still be in flight
                self.renderer.upload_verts(&self.ui_buffers.verts);
                for i in 0..self.swapchain.image_count() {
                    self.renderer.mark_dirty(i);
                }
                self.stats.t_rec += t0.elapsed().as_nanos();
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
                                SIDEBAR_W + ACTIONS_W,
                                TOP_BAR_H,
                                DESIGN_W - SIDEBAR_W - ACTIONS_W,
                                DESIGN_H - TOP_BAR_H,
                            )
                        } else {
                            layout.game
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
                        self.stats.t_scene += t_sc0.elapsed().as_nanos();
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
                    for i in 0..self.swapchain.image_count() {
                        self.renderer.mark_dirty(i);
                    }
                }
            }

            // --- record (only images whose CB is stale) ---
            let img_idx_u = img_idx as usize;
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
            if self.renderer.is_dirty(img_idx_u) {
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
                self.stats.t_rec += t0.elapsed().as_nanos();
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
                AfterSubmit::None => {}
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

            // screenshot requested this frame: fence already guarantees the copy
            // finished only after submit; wait for it and write the file
            if self.renderer.shot_ready() {
                // same policy as every other frame-path call: a lost device
                // goes to the rebuild, not to a fatal exit
                if let Err(e) = self.ctx.device().device_wait_idle() {
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        crate::elog!("screenshot wait: device lost — full rebuild");
                        frame_try!(self.full_rebuild());
                        continue 'main;
                    }
                    crate::elog!("screenshot wait failed: {e:?}");
                    fatal = Some(anyhow!("wait shot: {e:?}"));
                    break;
                }
                let path = frame_try!(screenshot_path());
                let path_str = path.to_string_lossy().into_owned();
                frame_try!(self.renderer.write_png(&path_str));
                crate::elog!("screenshot saved: {}", path.display());
            }

            self.frames.advance();
            self.stats.end_frame();

            // --- stats every STATS_WINDOW_MS (after warmup) ---
            let now = sdl3_sys::everything::SDL_GetTicks();
            if now - self.stats.window_start >= STATS_WINDOW_MS {
                if now - start_ticks >= WARMUP_MS {
                    let window_ms = now - self.stats.window_start;
                    let (fps, ms) = self.stats.report(window_ms);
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
        let state = match self.ui.selected_test.filter(|&i| i < self.screens.len()) {
            Some(i) => format!("{} {}", i, self.ui.running as u8),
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
    fn poll_input(&mut self) -> Result<bool> {
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("sdl-poll");
        let t_ev0 = Instant::now();
        let ev = self.input.poll();
        self.stats.t_events += t_ev0.elapsed().as_nanos();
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
                    self.stats.t_acq += t0.elapsed().as_nanos();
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
                    self.stats.t_acq += t0.elapsed().as_nanos();
                    return Ok(Acquired::RecreateSwapchain);
                }
                Acquire::DeviceLost => {
                    self.stats.t_acq += t0.elapsed().as_nanos();
                    crate::elog!("acquire: device lost (fullscreen switch) — full rebuild");
                    return Ok(Acquired::RebuildDevice);
                }
            }
        }
    }

    /// The scene currently active: selected, and either started with RUN or
    /// auto-started on selection.
    fn active_scene(&self) -> Option<usize> {
        self.ui.selected_test.filter(|&i| {
            i < self.screens.len() && (self.ui.running || self.screens[i].auto_start())
        })
    }

    /// Click handling: buttons, test rows; empty space clears the selection
    /// and stops the scene.
    fn clicks(&mut self, layout: &Layout, mx: f32, my: f32) {
        if !self.input.mouse_pressed(1) {
            return;
        }
        let has_actions = self
            .ui
            .selected_test
            .map(|i| i < self.screens.len() && !self.screens[i].auto_start())
            .unwrap_or(false);
        let mut handled = false;
        if layout.shot_btn.hit(mx, my) {
            self.renderer.request_screenshot();
            handled = true;
        } else {
            for row in ui::list_rows(&self.screen_items, &self.ui.expanded_folders) {
                if let Some(folder) = row.folder {
                    if row.rect.hit(mx, my) {
                        self.ui.toggle_folder(folder);
                        handled = true;
                        break;
                    }
                } else if row.rect.hit(mx, my) {
                    self.select(row.test);
                    handled = true;
                    break;
                }
            }
        }
        if self.ui.selected_test.is_some() && has_actions {
            if layout.run_btn.hit(mx, my) {
                self.ui.running = true;
                handled = true;
            } else if layout.stop_btn.hit(mx, my) {
                self.ui.running = false;
                handled = true;
            }
        }
        // clicks inside the active scene's area never clear the selection;
        // full-area scenes occupy the whole right side, not just the 16:9 view
        let clear_area = match self
            .ui
            .selected_test
            .filter(|&i| i < self.screens.len() && self.screens[i].full_area())
        {
            Some(_) => Rect::new(
                SIDEBAR_W + ACTIONS_W,
                TOP_BAR_H,
                DESIGN_W - SIDEBAR_W - ACTIONS_W,
                DESIGN_H - TOP_BAR_H,
            ),
            None => Rect::new(layout.game.x, layout.game.y, layout.game.w, layout.game.h),
        };
        if !handled && !clear_area.hit(mx, my) {
            self.select(None);
        }
    }

    /// Change the selected scene, telling the old one it is being left. A scene
    /// that owns audio cuts it here: its next draw may never run.
    fn select(&mut self, next: Option<usize>) {
        if self.ui.selected_test == next {
            return;
        }
        if let Some(i) = self.ui.selected_test.filter(|&i| i < self.screens.len()) {
            self.screens[i].deactivate();
        }
        self.ui.selected_test = next;
        if let Some(i) = next.filter(|&i| i < self.screens.len()) {
            self.screens[i].activate();
        }
        if next.is_none() {
            self.ui.running = false;
        }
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
        let submit = vk::SubmitInfo {
            wait_semaphore_count: 1,
            p_wait_semaphores: self.frames.image_semaphore_ref(slot),
            p_wait_dst_stage_mask: &vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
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
        self.stats.t_submit += t0.elapsed().as_nanos();

        // --- present ---
        let img_idx = img_idx_u as u32;
        #[cfg(feature = "profiling")]
        let _zone = tracy_client::span!("vk-present");
        let t0 = Instant::now();
        let present_result = self.swapchain.present(self.ctx.queue, img_idx, done_sem);
        self.stats.t_present += t0.elapsed().as_nanos();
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
        if self.ctx.device().device_wait_idle().is_err() {
            return self.full_rebuild();
        }
        // same gate as teardown: swapchain objects may only go once the device
        // is confirmed idle or lost
        crate::elog!("rebuild: idle");
        self.ctx.confirm_idle()?;
        // image fences may be recreated with the swapchain objects —
        // stale ring entries would wait on dead handles
        for s in self.slot_last_img.iter_mut() {
            *s = None;
        }
        self.renderer.destroy_swapchain_objects(self.ctx.device());
        crate::elog!("rebuild: swapchain");
        self.swapchain.destroy(self.ctx.device());
        // the old swapchain is gone: leave an inert value behind, so a failed
        // creation below cannot leave a destroyed handle in the field for the
        // later teardown to destroy a second time
        self.swapchain = Swapchain::null();
        let new_swapchain = Swapchain::new(&self.ctx)?;
        self.swapchain = new_swapchain;
        // fresh image fences start unsignaled and no CB is in flight; size
        // must follow the NEW swapchain's image count, not the old one
        self.img_pending = vec![false; self.swapchain.image_count()];
        // capacity follows the ACTUAL returned image count; the device is
        // idle here, so the mapped buffers can be replaced safely
        self.sprites
            .ensure_region_capacity(&self.ctx, self.swapchain.image_count())?;
        self.renderer
            .ensure_region_capacity(&self.ctx, self.swapchain.image_count())?;
        self.renderer
            .create_swapchain_objects(&self.ctx, &self.swapchain)?;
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
        let swapchain = match Swapchain::new(&self.ctx) {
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
