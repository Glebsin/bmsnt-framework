//! Signature tests for the audio scene: the frame loop skips drawing a scene
//! whose `sig` hash holds, so the hash has to be stable when nothing visible
//! changed and to move whenever something does.

use crate::scenes::audio_player::{self, quant_position, AudioPlayerScreen, SIG_STEP};
use bmsnt_framework::input::actions::sdl::*;
use bmsnt_framework::input::InputCore;
use bmsnt_framework::test_browser::Scene;

#[test]
fn the_signature_holds_still_when_nothing_changes() {
    let screen = AudioPlayerScreen::new();
    let input = InputCore::new();
    let first = screen.sig(&input);
    let second = screen.sig(&input);
    assert!(first.is_some(), "an idle scene must be skippable");
    assert_eq!(first, second, "the same state must hash the same");
}

#[test]
fn sub_step_playhead_movement_does_not_rewake_the_scene() {
    // the bar is quantized to 1/120 s: a fraction of a step cannot move a
    // vertex, and treating it as a change would put the scene back to
    // redrawing every frame
    assert_eq!(quant_position(0.0), quant_position(SIG_STEP * 0.9));
    assert_eq!(quant_position(5.0), quant_position(5.0 + SIG_STEP * 0.5));
    assert_ne!(quant_position(5.0), quant_position(5.0 + SIG_STEP * 1.1));
    // and the step is finer than a pixel of the track on this layout: at
    // 1460 px of track a 2-minute chart moves the playhead ~1 px per 82 ms
    const {
        assert!(SIG_STEP * 1000.0 < 82.0);
    }
}

#[test]
fn the_step_is_monotonic_over_a_whole_chart() {
    let mut previous = quant_position(0.0);
    let mut steps = 0u64;
    for i in 1..=600u64 {
        let next = quant_position(i as f64 * 0.1);
        assert!(next >= previous, "quantized time must never go backwards");
        if next != previous {
            steps += 1;
        }
        previous = next;
    }
    assert!(
        steps > 5,
        "a 60 s chart must actually advance the signature"
    );
}

#[test]
fn an_audio_player_scene_exposes_its_name_and_folder() {
    // the skip path keys the cached scene layer on the scene staying selected;
    // these two come from the trait and must not be empty
    let screen = AudioPlayerScreen::new();
    assert_eq!(screen.name(), "AUDIO PLAYER");
    assert_eq!(screen.folder(), "AUDIO");
    assert!(screen.auto_start());
    // `audio_player` re-exports nothing else the gating depends on
    let _ = audio_player::SIG_STEP;
}
