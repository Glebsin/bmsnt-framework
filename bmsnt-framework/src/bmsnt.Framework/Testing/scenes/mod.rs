//! Concrete test scenes (the analog of the per-project TestScene
//! implementations in osu). Registering a new scene: implement `TestCase`
//! here, re-export it below and register it in `Game`.

pub(crate) mod audio_player;
mod key_combination;
mod sprite_batch;

pub use audio_player::AudioPlayerScreen;
pub use key_combination::KeyCombinationScreen;
pub use sprite_batch::SpriteBatchScreen;
