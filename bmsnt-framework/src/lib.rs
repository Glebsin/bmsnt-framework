//! bmsnt-framework engine library: raw Vulkan 1.4 renderer, SDL3 platform,
//! input core. All engine code lives in `bmsnt.Framework/` (PascalCase, osu!
//! style layout); binaries are thin shells on top of this crate.
//!
//! Intra-doc links are checked, not decorative: a doc that names a symbol which
//! no longer exists fails the build here instead of rotting. Prose in plain
//! backticks is not checked, so a symbol named in a doc either gets a real link
//! or gets described instead of named.
#![deny(rustdoc::broken_intra_doc_links)]

#[path = "bmsnt.Framework/framework.rs"]
pub mod bmsnt_framework;

/// Re-export the engine root at the crate root: lib-internal code uses
/// `crate::graphics`, `crate::text`, etc.; external users use
/// `bmsnt_framework::graphics`, ...
pub use bmsnt_framework::*;
