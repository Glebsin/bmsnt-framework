//! Test scene infrastructure (the `osu.Framework.Testing.TestScene` analog):
//! the `TestCase` trait every test scene implements.

use bmsnt_framework::graphics::primitives::Rect;
use bmsnt_framework::graphics::sprites::SpriteBatcher;
use bmsnt_framework::input::InputCore;
use bmsnt_framework::text::Vertex;

/// One test case. The game view is scissored by the caller; everything drawn
/// here renders only inside it.
pub trait TestCase {
    /// display name in the sidebar list
    fn name(&self) -> &'static str;

    /// sidebar folder label; rows are grouped in first-appearance order
    fn folder(&self) -> &'static str {
        "GRAPHIC TESTS"
    }

    /// The scene is active immediately on selection (no RUN/STOP actions).
    fn auto_start(&self) -> bool {
        false
    }

    /// TEMP: let the harness click the bar.
    fn seek_for_test(&mut self) {}

    /// Called every loop pass while the scene is active, *including* passes that
    /// skip rendering because the window is minimized, occluded, or because the
    /// scene's [`sig`](Self::sig) has not changed. Anything that must keep
    /// running regardless of repaints — audio above all, and input handling for
    /// scenes that take text — belongs here and not in `draw`.
    fn tick(&mut self, _input: &InputCore) {}

    /// Called when the scene becomes the selected one: a scene that owns a
    /// resource starts it here, so nothing runs before the user sees it.
    fn activate(&mut self) {}

    /// Called when the scene stops being the selected one, before another
    /// scene takes over: a scene owning audio must cut it here, not on the
    /// next draw, which may never come.
    fn deactivate(&mut self) {}

    /// The scene draws over the whole area right of the panels (no 16:9
    /// game view, no caption).
    fn full_area(&self) -> bool {
        false
    }

    /// The picture keeps moving even when nothing changes.
    ///
    /// A scene whose `sig()` is constant but whose picture changes on the GPU
    /// (time in a uniform, scrolling, shader animation) MUST return `true`:
    /// the browser skips the submission for a still scene, and a present alone
    /// would show frozen frames forever.
    fn animates(&self) -> bool {
        false
    }

    /// Change signature for redraw skipping: `Some(hash)` — the scene only
    /// changes when this value changes (the frame pipeline skips redraws
    /// while it stays equal); `None` — dynamic scene, redraw every frame.
    fn sig(&self, _input: &InputCore) -> Option<u64> {
        None
    }

    /// Draw one frame of the scene. `view` — game-view rect in design space,
    /// `s` — design->framebuffer scale, `res` — framebuffer size,
    /// `t` — seconds since app start, `input` — per-frame input state.
    /// Sprite instances go to `sprites`; text (NDC vertices, `ui::text`)
    /// goes to `text`. Errors abort the frame before submit.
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
    ) -> anyhow::Result<()>;
}
