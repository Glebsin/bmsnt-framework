//! Platform: SDL3 window and NVIDIA driver interop (`osu.Framework.Platform`
//! analogue).

// (the NVML GPU clock-lock module was removed: it required admin rights;
// the boost governor raises clocks under load on its own)
#[path = "sdl_window.rs"]
pub mod window;

/// Milliseconds since SDL was initialised. Applications use this instead of
/// touching `sdl3_sys` themselves: with a statically built SDL a second copy in
/// the binary would be a second set of SDL globals.
pub fn ticks_ms() -> u64 {
    unsafe { sdl3_sys::everything::SDL_GetTicks() }
}
