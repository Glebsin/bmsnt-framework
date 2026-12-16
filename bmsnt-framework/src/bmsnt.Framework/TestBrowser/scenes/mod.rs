//! Concrete test scenes (the analog of the per-project TestScene
//! implementations in osu). Registering a new scene: implement `dev::Scene`
//! here, re-export it below and register it in `Game`.

pub(crate) mod audio_player;
mod key_combination;
mod sprite_batch;

pub use audio_player::AudioPlayerScreen;
pub use key_combination::KeyCombinationScreen;
pub use sprite_batch::SpriteBatchScreen;

#[cfg(test)]
#[path = "scene_sig_tests.rs"]
mod scene_sig_tests;

// the scenes implement `bmsnt_framework::test_browser::Scene` directly: the host talks
// only to that contract, never to a trait of the application's own.
