//! bmsnt-framework engine library root.
//!
//! Layout (component style): `Audio` (WASAPI output, mixer, decoding, PCM
//! cache), `Bms` (chart parsing and keysound scheduling), `Graphics` (Vulkan
//! backend, sprites, primitives), `Input`, `Logging`, `Platform` (SDL3 window),
//! `Statistics`, `Text`, `Testing` (the test browser lives inside the
//! framework). The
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

/// The dev test stand's contract: [`Scene`], [`UiLayer`], [`LayoutConfig`].
#[cfg(feature = "dev")]
#[path = "Dev/mod.rs"]
pub mod dev;
#[path = "Testing/testing.rs"]
pub mod testing;
#[path = "Text/bitmap_font.rs"]
pub mod text;
