//! Test browser infrastructure (the `osu.Framework.Testing` analog):
//! - `test_browser` — the browser app: window, frame loop, screenshots
//!   (TestBrowser + TestBrowserTestRunner analogs);
//! - `test_scene` — the `TestCase` trait (TestScene analog);
//! - `scenes` — concrete test scenes;
//! - `ui` — browser UI drawables and layout (Drawables analog);
//! - `design_palette` — shared design constants;
//! - `Audio` — headless tests for the audio subsystem (mixer, ring, render,
//!   decoding, PCM cache, BMS parsing).
//!
//! The binary is a thin shell calling [`run`].

#[cfg(test)]
#[path = "Audio/audio_tests.rs"]
pub mod audio_tests;
#[path = "design_palette.rs"]
pub mod design_palette;
#[cfg(test)]
#[path = "Audio/media_tests.rs"]
pub mod media_tests;
#[cfg(test)]
#[path = "Audio/playback_tests.rs"]
pub mod playback_tests;
#[cfg(test)]
#[path = "Scenes/scene_sig_tests.rs"]
pub mod scene_sig_tests;
#[path = "Scenes/mod.rs"]
pub mod scenes;
#[path = "test_browser.rs"]
pub mod test_browser;
#[path = "test_scene.rs"]
pub mod test_scene;
#[cfg(test)]
#[path = "Text/text_tests.rs"]
pub mod text_tests;
#[path = "Ui/mod.rs"]
pub mod ui;
#[cfg(test)]
#[path = "Ui/alloc_tests.rs"]
pub mod ui_alloc_tests;

/// Run the test browser to completion. `Err` = fatal (logged by main).
pub unsafe fn run() -> anyhow::Result<()> {
    test_browser::run()
}
