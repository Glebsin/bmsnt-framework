//! Concrete test scenes (the analog of the per-project TestScene
//! implementations in osu). Registering a new scene: implement `TestCase`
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

/// The scenes speak the dev stand's contract as well: the host talks only to
/// `bmsnt_framework::dev::Scene`, never to the application's own `TestCase`.
macro_rules! impl_dev_scene {
    ($t:ty) => {
        impl bmsnt_framework::dev::Scene for $t {
            fn name(&self) -> &'static str {
                <Self as crate::test_scene::TestCase>::name(self)
            }
            fn folder(&self) -> &'static str {
                <Self as crate::test_scene::TestCase>::folder(self)
            }
            fn auto_start(&self) -> bool {
                <Self as crate::test_scene::TestCase>::auto_start(self)
            }
            fn animates(&self) -> bool {
                <Self as crate::test_scene::TestCase>::animates(self)
            }
            fn seek_for_test(&mut self) {
                <Self as crate::test_scene::TestCase>::seek_for_test(self)
            }
            fn tick(&mut self, input: &bmsnt_framework::input::InputCore) {
                <Self as crate::test_scene::TestCase>::tick(self, input)
            }
            fn activate(&mut self) {
                <Self as crate::test_scene::TestCase>::activate(self)
            }
            fn deactivate(&mut self) {
                <Self as crate::test_scene::TestCase>::deactivate(self)
            }
            fn full_area(&self) -> bool {
                <Self as crate::test_scene::TestCase>::full_area(self)
            }
            fn sig(&self, input: &bmsnt_framework::input::InputCore) -> Option<u64> {
                <Self as crate::test_scene::TestCase>::sig(self, input)
            }
            fn draw(
                &mut self,
                sprites: &mut bmsnt_framework::graphics::sprites::SpriteBatcher,
                view: bmsnt_framework::graphics::primitives::Rect,
                s: f32,
                res: (f32, f32),
                t: f32,
                input: &bmsnt_framework::input::InputCore,
                text: &mut Vec<bmsnt_framework::text::Vertex>,
            ) -> anyhow::Result<()> {
                <Self as crate::test_scene::TestCase>::draw(
                    self, sprites, view, s, res, t, input, text,
                )
            }
        }
    };
}

impl_dev_scene!(AudioPlayerScreen);
impl_dev_scene!(KeyCombinationScreen);
impl_dev_scene!(SpriteBatchScreen);
