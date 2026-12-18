//! Contract of the test stand.
//!
//! Nothing here is part of the engine: the game does not implement
//! [`Scene`](crate::test_browser::Scene) and does not draw through
//! [`UiLayer`](crate::test_browser::UiLayer). These are the two seams the test browser
//! needs so that `GameHost` can run *any* set of scenes with *any* UI, which is
//! what keeps the library free of application names.

use anyhow::Result;

pub mod host;
#[path = "Ui/mod.rs"]
pub mod ui;
pub use crate::jobs::{Job, Scheduler};

/// What the application wants open before the host reads the saved state.
///
/// The application owns its own switches (`BMSNT_TEST` picks a scene there) and
/// hands the decision over as a value, exactly like [`RendererTarget`]: the host
/// never looks at an application environment key.
#[derive(Clone, Copy, Debug, Default)]
pub struct InitialSelection {
    /// scene to open; `None` restores the one from the last clean exit
    pub scene: Option<usize>,
    /// start that scene immediately instead of leaving it idle
    pub running: bool,
}
pub use host::GameHost;
pub use ui::BrowserUi;

use crate::graphics::primitives::Rect;
use crate::graphics::sprites::SpriteBatcher;
use crate::input::InputCore;
use crate::text::Vertex;

/// One scene of the stand: a test case the host can run, skip and redraw.
pub trait Scene {
    fn name(&self) -> &'static str;

    fn folder(&self) -> &'static str {
        "GRAPHIC TESTS"
    }

    fn auto_start(&self) -> bool {
        false
    }

    /// The picture keeps moving even when nothing changes.
    ///
    /// A scene whose `sig()` is constant but whose picture changes on the GPU
    /// (time in a uniform, scrolling, shader animation) MUST return `true`: the
    /// host skips the submission for a still scene, and a present alone would
    /// show frozen frames forever.
    fn animates(&self) -> bool {
        false
    }

    /// Harness hook: called once when `BMSNT_SEEK_AT` fires. An audio scene
    /// jumps here the way a click on the seek bar would, so a run can measure
    /// the state after a jump instead of waiting for the chart to reach it.
    fn seek_for_test(&mut self) {}

    /// Called every loop pass while the scene is active, including passes that
    /// skip rendering. Anything that must keep running regardless of repaints
    /// — audio above all — belongs here and not in `draw`.
    fn tick(&mut self, _input: &InputCore) {}

    /// Called when the scene becomes the selected one.
    fn activate(&mut self) {}

    /// Called when the scene stops being the selected one, before another
    /// scene takes over.
    fn deactivate(&mut self) {}

    /// The scene draws over the whole area right of the panels (no 16:9 game
    /// view, no caption).
    fn full_area(&self) -> bool {
        false
    }

    /// A transport command from the actions panel (RUN / STOP / …).
    fn transport(&mut self, _action: TransportAction) {}

    /// Change signature: `Some(hash)` means the scene only changes when this
    /// value changes, `None` means it is redrawn every frame.
    fn sig(&self, input: &InputCore) -> Option<u64>;

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        view: Rect,
        s: f32,
        res: (f32, f32),
        t: f32,
        input: &InputCore,
        text: &mut Vec<Vertex>,
    ) -> Result<()>;
}

/// What the cursor is over: the only cursor input the drawn frame depends on,
/// packed small enough to sit in [`UiSig`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Hover {
    pub row: Option<usize>,
    pub shot: bool,
    pub run: bool,
    pub stop: bool,
}

/// Everything the idle UI's geometry depends on, as the host sees it.
pub type UiSig = (
    u64,
    u64,
    i64,
    u64,
    bool,
    usize,
    Option<usize>,
    bool,
    u32,
    u32,
);

/// Sizes the host needs, in design space. The application owns the values; the
/// host only lays out with them.
#[derive(Clone, Copy, Debug)]
pub struct LayoutConfig {
    pub design_w: f32,
    pub design_h: f32,
    pub sidebar_w: f32,
    pub top_bar_h: f32,
    pub actions_w: f32,
}

impl LayoutConfig {
    /// The 16:9 game view fitted right of the panels: a click there never
    /// clears the selection.
    pub fn game_rect(&self) -> Rect {
        let area_x = self.sidebar_w + self.actions_w;
        let area_y = self.top_bar_h;
        let area_w = self.design_w - area_x;
        let area_h = self.design_h - area_y;
        let mut gw = area_w;
        let mut gh = gw * 9.0 / 16.0;
        if gh > area_h {
            gh = area_h;
            gw = gh * 16.0 / 9.0;
        }
        Rect::new(
            area_x + (area_w - gw) / 2.0,
            area_y + (area_h - gh) / 2.0,
            gw,
            gh,
        )
    }
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            design_w: 1920.0,
            design_h: 1080.0,
            sidebar_w: 240.0,
            top_bar_h: 48.0,
            actions_w: 160.0,
        }
    }
}

/// Where the host presents to. The application reads the environment and hands
/// the value over; the host never looks at env flags to learn its target.
///
/// Consumer: `GameHost::new`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RendererTarget {
    Swapchain,
    Offscreen,
}

impl RendererTarget {
    /// `BMSNT_OFFSCREEN=1` selects the offline target.
    ///
    /// The measurement mode is `BMSNT_HEADLESS=1` **with** `BMSNT_OFFSCREEN=1`:
    /// no window, no present, no display-mode switch. `BMSNT_HEADLESS` alone is
    /// only a smoke mode — the hidden window still presents through DWM at about
    /// 1 ms per present, so it measures the flip path, not the loop.
    pub fn from_env() -> Self {
        if std::env::var("BMSNT_OFFSCREEN").is_ok() {
            Self::Offscreen
        } else {
            Self::Swapchain
        }
    }
}

/// One display row of the stand's sidebar: a folder group header or a
/// scene row.
pub struct ListRow {
    pub rect: Rect,
    /// `Some(label)` — folder group header row (a collapse toggle)
    pub folder: Option<&'static str>,
    /// scene index for scene rows
    pub test: Option<usize>,
}

/// Buffers the UI layer builds into, owned by the host and reused every frame:
/// once a frame of a given shape has been drawn, drawing it again allocates
/// nothing.
#[derive(Default)]
pub struct UiBuffers {
    pub verts: Vec<Vertex>,
    pub rows: Vec<ListRow>,
    pub seen: Vec<&'static str>,
    /// caption text, formatted in place instead of into a fresh `String`
    pub caption: String,
}

/// UI state the host mirrors: the selection, the transport and the expanded
/// sidebar groups.
pub struct UiState {
    pub selected_test: Option<usize>,
    pub running: bool,
    /// folder labels whose sidebar groups are expanded
    pub expanded_folders: Vec<&'static str>,
}

impl UiState {
    /// `BMSNT_TEST=<i>` preselects scene `i` and auto-starts it (for automated
    /// runs).
    pub fn from_env() -> Self {
        Self {
            selected_test: std::env::var("BMSNT_TEST")
                .ok()
                .and_then(|s| s.parse::<usize>().ok()),
            running: std::env::var("BMSNT_TEST").is_ok(),
            expanded_folders: Vec::new(),
        }
    }

    /// Expand/collapse a folder group.
    pub fn toggle_folder(&mut self, folder: &'static str) {
        if let Some(p) = self.expanded_folders.iter().position(|&f| f == folder) {
            self.expanded_folders.swap_remove(p);
        } else {
            self.expanded_folders.push(folder);
        }
    }
}

/// What one click asks of the host: it carries only decisions the host owns.
#[derive(Clone, Copy, Debug, Default)]
pub struct UiHit {
    /// a sidebar row was clicked
    pub scene: Option<usize>,
    /// the screenshot button was clicked
    pub screenshot: bool,
    /// a transport button was clicked
    pub transport: Option<TransportAction>,
}

/// A transport command for the active scene.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TransportAction {
    Play,
    Pause,
    Stop,
    Restart,
    SeekForward(u32),
    SeekBack(u32),
}

/// The host's view of the application UI: six methods, no more. `draw`, `sig`,
/// `hover` and `hit_test` are the UI itself; `select` and `set_running` are the
/// two state transitions the host reports back.
pub trait UiLayer {
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        buffers: &mut UiBuffers,
        hover: Hover,
        res: (f32, f32),
        status: &str,
        scene_running: bool,
        scene_full: bool,
        has_actions: bool,
    );

    /// Signature of the UI layer's own state, folded into the frame signature.
    fn sig(&self) -> u64;

    /// What a click at `(mx, my)` means. `None` — empty space (the host then
    /// decides whether the click clears the selection). A click on the game
    /// view or a folder header returns a hit with no action.
    fn hit_test(&mut self, mx: f32, my: f32) -> Option<UiHit>;

    /// What the cursor is over at `(mx, my)`.
    fn hover(&self, mx: f32, my: f32) -> Hover;

    /// The host selected a scene (or cleared the selection).
    fn select(&mut self, scene: Option<usize>);

    /// The host changed the transport state.
    fn set_running(&mut self, running: bool);
}
