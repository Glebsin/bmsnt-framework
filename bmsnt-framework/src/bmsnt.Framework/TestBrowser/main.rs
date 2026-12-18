//! Test browser entry point: a thin shell around `test_browser::GameHost`,
//! which owns the window and the frame loop. `--audio-probe` runs the audio
//! measurements instead and never creates a window or a Vulkan object.
#![cfg_attr(not(feature = "hotpath"), windows_subsystem = "windows")]
#![deny(rustdoc::broken_intra_doc_links)]

#[cfg(test)]
mod alloc_counter;
#[path = "Scenes/mod.rs"]
mod scenes;

use anyhow::Result;
use bmsnt_framework::test_browser::{
    BrowserUi, GameHost, InitialSelection, RendererTarget, Scene, UiLayer,
};

#[hotpath::main]
fn main() -> Result<()> {
    // `--audio-probe` runs the audio measurements and exits: no window, no
    // Vulkan, no SDL. The modes come from environment variables, which the
    // harnesses already set, so this stays a single flag on a single binary.
    if std::env::args().skip(1).any(|a| a == "--audio-probe") {
        bmsnt_framework::logging::init_log("bmsnt_audio_probe.log");
        let result = bmsnt_framework::audio::probe::run();
        match &result {
            Ok(()) => bmsnt_framework::elog!("probe: done"),
            Err(e) => bmsnt_framework::elog!("probe: FAILED: {e:?}"),
        }
        bmsnt_framework::logging::shutdown_log();
        return result;
    }
    bmsnt_framework::logging::init_log("bmsnt_test_browser.log");
    std::panic::set_hook(Box::new(|info| {
        bmsnt_framework::elog!("PANIC: {info}");
        bmsnt_framework::logging::flush_log();
    }));
    // 1 ms timer resolution: it is the granularity every timed wait inherits
    // (the audio stream's WaitForSingleObject, the acquire deadline). Kept for
    // that reason — see the `timer_resolution` doc below for why it is not sold
    // as a stutter fix.
    timer_resolution::raise();
    // The frame loop gets a large stack: an exe's main thread only gets 1 MB and
    // the render path's frame locals are deep.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| unsafe {
            if let Err(e) = run() {
                bmsnt_framework::elog!("FATAL: {e:?}");
                bmsnt_framework::logging::flush_log();
                eprintln!("FATAL: {e:?}");
                std::process::exit(1);
            }
        })?
        .join()
        .ok();
    bmsnt_framework::elog!("exit: clean");
    // drain the writer: after this the log file is complete on disk
    bmsnt_framework::logging::shutdown_log();
    timer_resolution::restore();
    Ok(())
}

/// 1 ms system timer resolution for the process lifetime.
///
/// Without it every timed wait rounds up to the 15.6 ms system tick, which is
/// the granularity the audio stream's `WaitForSingleObject(_, 200)` and the
/// swapchain acquire deadline inherit. A `tools/ab_timer.sh` A/B (binary with
/// and without the call, interleaved) did NOT confirm that it removes the rare
/// 16 ms frame intervals — its idle control drifted more than the effect — so it
/// is kept for the audio-latency reason and not as a stutter fix. `winmm` is
/// linked for exactly these two calls.
mod timer_resolution {
    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(period: u32) -> u32;
        fn timeEndPeriod(period: u32) -> u32;
    }

    pub fn raise() {
        unsafe { timeBeginPeriod(1) };
    }

    pub fn restore() {
        unsafe { timeEndPeriod(1) };
    }
}

/// Boot: the application supplies its scenes, its UI and the layout numbers.
unsafe fn run() -> Result<()> {
    #[cfg(feature = "profiling")]
    let _tracy = tracy_client::Client::start();
    let scenes: Vec<Box<dyn Scene>> = vec![
        Box::new(scenes::AudioPlayerScreen::new()),
        Box::new(scenes::SpriteBatchScreen::new()),
        Box::new(scenes::KeyCombinationScreen::new()),
    ];
    let items = scenes.iter().map(|s| (s.name(), s.folder())).collect();
    let actions = scenes.iter().map(|s| !s.auto_start()).collect();
    let ui: Box<dyn UiLayer> = Box::new(BrowserUi::new(
        bmsnt_framework::test_browser::ui::UiState::from_env(),
        items,
        actions,
    ));
    let initial = InitialSelection {
        scene: std::env::var("BMSNT_TEST")
            .ok()
            .and_then(|s| s.parse::<usize>().ok()),
        running: std::env::var("BMSNT_TEST").is_ok(),
    };
    let result = GameHost::new(
        RendererTarget::from_env(),
        bmsnt_framework::test_browser::ui::palette::layout_config(),
        scenes,
        ui,
        initial,
    )?
    .run();
    bmsnt_framework::elog!("exit: run complete");
    result
}
