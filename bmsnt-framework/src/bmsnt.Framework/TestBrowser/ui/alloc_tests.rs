//! Allocation tests for the browser UI layer.
//!
//! The frame path builds the interface into buffers the browser owns, so a
//! frame of the same shape must reuse them: the second draw allocates nothing
//! and grows no capacity. These tests count real allocations through the test
//! binary's counting allocator, so a reintroduced `Vec::new()` or `format!`
//! fails here instead of only showing up in a profiler.

use crate::graphics::sprites::SpriteBatcher;
use crate::input::actions::sdl::*;
// The crate has exactly one counting allocator (in the engine's audio tests);
// these panel tests measure allocations through it instead of defining a second
// `#[global_allocator]`, which a single crate cannot have.
use crate::testing::audio_tests::{alloc_stats, reset_alloc_stats};

use super::{Layout, UiBuffers, UiState};

const RES: (f32, f32) = (1920.0, 1080.0);
const ITEMS: &[(&str, &str)] = &[
    ("AUDIO PLAYER", "AUDIO"),
    ("KEY COMBINATION", "INPUT"),
    ("BLANK", "INPUT"),
];

struct Frame {
    verts: usize,
    rows: usize,
    instances: usize,
    sections: usize,
    verts_cap: usize,
    rows_cap: usize,
    seen_cap: usize,
    instances_cap: usize,
    sections_cap: usize,
}

fn draw(
    sprites: &mut SpriteBatcher,
    buffers: &mut UiBuffers,
    ui: &UiState,
    items: &[(&'static str, &'static str)],
    status: &str,
) -> Frame {
    sprites.begin();
    let layout = Layout::new();
    super::list_rows_into(
        &mut buffers.rows,
        &mut buffers.seen,
        items,
        &ui.expanded_folders,
    );
    let hover = super::hover_of(&layout, &buffers.rows, true, true, 640.0, 360.0);
    super::draw(
        sprites, buffers, &layout, ui, items, hover, RES, status, true, false, true,
    );
    Frame {
        verts: buffers.verts.len(),
        rows: buffers.rows.len(),
        instances: sprites.instances().len(),
        sections: sprites.section_count(),
        verts_cap: buffers.verts.capacity(),
        rows_cap: buffers.rows.capacity(),
        seen_cap: buffers.seen.capacity(),
        instances_cap: sprites.instance_capacity(),
        sections_cap: sprites.section_capacity(),
    }
}

fn ui_state() -> UiState {
    UiState {
        selected_test: Some(0),
        running: true,
        expanded_folders: vec!["AUDIO", "INPUT"],
    }
}

/// The vertices a frame produced, as plain numbers, so two passes can be
/// compared element by element instead of only by count.
fn verts_of(buffers: &UiBuffers) -> Vec<(f32, f32, f32, f32, f32)> {
    buffers
        .verts
        .iter()
        .map(|v| (v.x, v.y, v.r, v.g, v.b))
        .collect()
}

#[test]
fn a_repeated_frame_produces_identical_vertices() {
    let mut sprites = SpriteBatcher::empty();
    let mut buffers = UiBuffers::default();
    let ui = ui_state();
    let status = "FPS 165 6.06 MS  FLIP OK";

    draw(&mut sprites, &mut buffers, &ui, ITEMS, status);
    let first = verts_of(&buffers);
    draw(&mut sprites, &mut buffers, &ui, ITEMS, status);
    let second = verts_of(&buffers);

    assert_eq!(first.len(), second.len(), "same vertex count");
    assert!(
        first == second,
        "the second frame rebuilt different vertices"
    );
    // the first vertices belong to the caption at the top left of the layout
    assert!(first[0].0.is_finite() && first[0].1.is_finite());
}

#[test]
fn a_repeated_ui_frame_allocates_nothing() {
    let mut sprites = SpriteBatcher::empty();
    let mut buffers = UiBuffers::default();
    let ui = ui_state();
    let status = "FPS 165 6.06 MS  FLIP OK";

    let first = draw(&mut sprites, &mut buffers, &ui, ITEMS, status);
    assert!(first.verts > 0 && first.rows > 0);

    reset_alloc_stats();
    let second = draw(&mut sprites, &mut buffers, &ui, ITEMS, status);
    let (allocs, _) = alloc_stats();

    assert_eq!(allocs, 0, "the second UI frame allocated {allocs} times");
    assert_eq!(second.verts, first.verts, "same vertex count");
    assert_eq!(second.rows, first.rows, "same row count");
    assert_eq!(second.instances, first.instances, "same instance count");
    assert_eq!(second.sections, first.sections, "same section count");
    assert_eq!(second.verts_cap, first.verts_cap, "vert capacity must hold");
    assert_eq!(second.rows_cap, first.rows_cap, "row capacity must hold");
    assert_eq!(second.seen_cap, first.seen_cap, "seen capacity must hold");
    assert_eq!(
        second.instances_cap, first.instances_cap,
        "instance capacity must hold"
    );
    assert_eq!(
        second.sections_cap, first.sections_cap,
        "section capacity must hold"
    );
    assert_eq!(buffers.caption, "GAME VIEW 16:9  1460x821  RUNNING");
}

/// The cursor term of the UI signature: moving inside a row keeps it, crossing
/// into the next row changes it. This is what lets the browser skip the redraw
/// while the pointer moves and still repaint when the highlight moves.
#[test]
fn hover_changes_only_when_the_cursor_crosses_a_row() {
    let layout = Layout::new();
    let ui = ui_state();
    let mut rows = Vec::new();
    let mut seen = Vec::new();
    super::list_rows_into(&mut rows, &mut seen, ITEMS, &ui.expanded_folders);
    assert!(rows.len() >= 2, "two rows to move between");
    let hit = |x: f32, y: f32| super::hover_of(&layout, &rows, false, false, x, y);

    let first = &rows[0].rect;
    let a = hit(first.x + 2.0, first.y + 2.0);
    let b = hit(first.x + first.w - 2.0, first.y + first.h - 2.0);
    assert_eq!(a.row, Some(0));
    assert_eq!(a, b, "moving inside one row keeps the signature");

    let second = &rows[1].rect;
    let c = hit(second.x + 2.0, second.y + 2.0);
    assert_eq!(c.row, Some(1));
    assert_ne!(a, c, "crossing into the next row changes it");

    let none = hit(layout.game.x + 4.0, layout.game.y + 4.0);
    assert_eq!(none.row, None, "the game view is not a sidebar row");
    assert_ne!(none, a);
}

#[test]
fn a_longer_list_grows_the_buffers_and_then_settles() {
    let mut sprites = SpriteBatcher::empty();
    let mut buffers = UiBuffers::default();
    let ui = ui_state();
    let status = "FPS 165 6.06 MS  FLIP OK";

    let short = draw(&mut sprites, &mut buffers, &ui, ITEMS, status);

    // a list with more entries: the buffers grow on this frame ...
    let long_items: Vec<(&'static str, &'static str)> = (0..12)
        .map(|i| match i % 3 {
            0 => ("AUDIO PLAYER", "AUDIO"),
            1 => ("KEY COMBINATION", "INPUT"),
            _ => ("BLANK", "INPUT"),
        })
        .collect();
    let long = draw(&mut sprites, &mut buffers, &ui, &long_items, status);
    assert!(long.rows > short.rows, "more entries, more rows");
    assert!(long.verts > short.verts, "more rows, more text");

    // ... and nothing allocates once the shape repeats
    reset_alloc_stats();
    let again = draw(&mut sprites, &mut buffers, &ui, &long_items, status);
    let (allocs, _) = alloc_stats();
    assert_eq!(
        allocs, 0,
        "a repeated longer frame allocated {allocs} times"
    );
    assert_eq!(again.rows, long.rows);
    assert_eq!(again.verts, long.verts);

    // and it shrinks back to the short list without allocating either
    reset_alloc_stats();
    let back = draw(&mut sprites, &mut buffers, &ui, ITEMS, status);
    let (allocs, _) = alloc_stats();
    assert_eq!(allocs, 0, "shrinking back allocated {allocs} times");
    assert_eq!(back.rows, short.rows);
    assert_eq!(back.verts, short.verts);
}

#[test]
fn rows_keep_their_order_and_text_lines_keep_their_content() {
    let mut sprites = SpriteBatcher::empty();
    let mut buffers = UiBuffers::default();
    let ui = ui_state();
    let status = "FPS 165 6.06 MS  FLIP OK";
    draw(&mut sprites, &mut buffers, &ui, ITEMS, status);

    // folders come first in appearance order, then the rows of the expanded one
    let folders: Vec<_> = buffers.rows.iter().filter_map(|r| r.folder).collect();
    assert_eq!(folders, vec!["AUDIO", "INPUT"]);
    let tests: Vec<_> = buffers.rows.iter().filter_map(|r| r.test).collect();
    assert_eq!(tests, vec![0, 1, 2], "every test row keeps its item index");
}
