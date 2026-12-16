//! Regression suites that belong to the engine: the audio, media and playback
//! tests. The test browser application lives in `src/bin/bmsnt_test_browser/`.

#[cfg(test)]
#[path = "Audio/audio_tests.rs"]
pub mod audio_tests;

#[cfg(test)]
#[path = "Audio/media_tests.rs"]
pub mod media_tests;

#[cfg(test)]
#[path = "Audio/playback_tests.rs"]
pub mod playback_tests;
