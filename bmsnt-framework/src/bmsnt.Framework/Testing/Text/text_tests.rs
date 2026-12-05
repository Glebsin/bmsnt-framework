//! Allocation tests for the text renderer.
//!
//! The draw path builds every glyph run into a buffer it owns, so after one
//! warm-up pass a frame must not allocate for text at all. These tests count
//! real allocations through the test binary's counting allocator, so a stray
//! `to_string()` or `format!` inside the loop fails the suite instead of only
//! showing up in a profiler.

use crate::testing::audio_tests::{alloc_stats, reset_alloc_stats};
use crate::text::{build_text, build_text_into, Vertex};

const VIEW: (f32, f32) = (1920.0, 1080.0);
const HINT: &str = "Ctrl+V paste path \u{b7} Enter load+play \u{b7} arrows seek 1s";

#[test]
fn build_text_into_does_not_allocate_once_the_buffer_is_warm() {
    let mut out: Vec<Vertex> = Vec::new();
    build_text_into(
        &mut out,
        HINT,
        8.0,
        58.0,
        1.0,
        VIEW.0,
        VIEW.1,
        (0.6, 0.6, 0.6),
    );
    let warm = out.len();
    assert!(warm > 0, "the line must produce vertices");
    out.clear();

    reset_alloc_stats();
    for _ in 0..32 {
        build_text_into(
            &mut out,
            HINT,
            8.0,
            58.0,
            1.0,
            VIEW.0,
            VIEW.1,
            (0.6, 0.6, 0.6),
        );
        assert_eq!(
            out.len(),
            warm,
            "the same line must produce the same vertices"
        );
        out.clear();
    }
    let (allocs, _) = alloc_stats();
    assert_eq!(
        allocs, 0,
        "text building allocated {allocs} times after warm-up"
    );
}

#[test]
fn a_clock_stamp_needs_no_heap_buffer() {
    // the stamps are drawn every frame; `format!` would allocate two strings
    // per frame for a string that changes once a second
    let mut buf = [b'0'; 5];
    assert_eq!(
        crate::testing::scenes::audio_player::stamp(&mut buf, 0.0),
        "00:00"
    );
    assert_eq!(
        crate::testing::scenes::audio_player::stamp(&mut buf, 65.0),
        "01:05"
    );
    assert_eq!(
        crate::testing::scenes::audio_player::stamp(&mut buf, 3_599.9),
        "59:59"
    );

    reset_alloc_stats();
    for i in 0..1_000u64 {
        let _ = crate::testing::scenes::audio_player::stamp(&mut buf, i as f64);
    }
    let (allocs, _) = alloc_stats();
    assert_eq!(allocs, 0, "stamping allocated {allocs} times");
}

#[test]
fn one_shot_build_text_is_sized_for_a_dense_line() {
    // the reserve is a typical glyph, so a full line of the font must build
    // without the vector growing more than once
    reset_alloc_stats();
    let verts = build_text(
        "WWWWWWWWWWWWWWWWWWWW",
        0.0,
        0.0,
        2.0,
        VIEW.0,
        VIEW.1,
        (1.0, 1.0, 1.0),
    );
    let (allocs, _) = alloc_stats();
    assert!(!verts.is_empty());
    assert!(allocs <= 2, "a dense line took {allocs} allocations");
}
