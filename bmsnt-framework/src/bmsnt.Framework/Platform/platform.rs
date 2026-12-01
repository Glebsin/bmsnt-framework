//! Platform: SDL3 window and NVIDIA driver interop (`osu.Framework.Platform`
//! analogue).

// (the NVML GPU clock-lock module was removed: it required admin rights;
// the boost governor raises clocks under load on its own)
#[path = "sdl_window.rs"]
pub mod window;
