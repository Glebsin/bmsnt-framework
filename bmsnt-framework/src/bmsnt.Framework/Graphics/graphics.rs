//! Graphics: Vulkan backend, sprite batcher, primitives and shared shaders.

#[path = "primitives.rs"]
pub mod primitives;
#[path = "shapes.rs"]
pub mod shapes;
#[path = "sprites.rs"]
pub mod sprites;
/// Graphics of the test stand (its icon set today): stand UI, not engine.
#[cfg(feature = "dev")]
#[path = "Testbrowser/mod.rs"]
pub mod testbrowser;
#[path = "Vulkan/vulkan.rs"]
pub mod vulkan;
