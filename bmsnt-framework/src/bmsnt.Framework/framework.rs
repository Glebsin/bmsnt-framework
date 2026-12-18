//! bmsnt-framework engine library root.
//!
//! Layout (component style): `Audio` (WASAPI output, mixer, decoding, PCM
//! cache), `Bms` (chart parsing and keysound scheduling), `Graphics` (Vulkan
//! backend, sprites, primitives), `Input`, `Logging`, `Platform` (SDL3 window),
//! `Statistics`, `Text`, `Testbrowser` (the stand, its UI and its scenes),
//! `Testing` (engine regressions) and `Jobs` (off-frame work). The
//! PascalCase folder name needs explicit `#[path]` attributes — Rust module
//! identifiers cannot contain a dot.

#[path = "Audio/audio.rs"]
pub mod audio;
#[path = "Bms/bms.rs"]
pub mod bms;
#[path = "Graphics/graphics.rs"]
pub mod graphics;
#[path = "Input/mod.rs"]
pub mod input;
#[path = "Logging/logging.rs"]
pub mod logging;
#[path = "Platform/platform.rs"]
pub mod platform;
#[path = "Statistics/frame_statistics.rs"]
pub mod statistics;

/// Off-frame work: one worker, a bounded queue, a synchronous fallback.
#[path = "Jobs/scheduler.rs"]
pub mod jobs;
/// The test stand: [`Scene`](test_browser::Scene), [`UiLayer`](test_browser::UiLayer),
/// [`LayoutConfig`](test_browser::LayoutConfig), the frame loop
/// ([`GameHost`](test_browser::GameHost)), the browser's UI and its scenes.
#[cfg(feature = "dev")]
#[path = "Testbrowser/contract.rs"]
pub mod test_browser;
#[path = "Testing/testing.rs"]
pub mod testing;
#[path = "Text/bitmap_font.rs"]
pub mod text;
