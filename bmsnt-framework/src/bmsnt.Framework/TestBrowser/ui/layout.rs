//! One-frame layout of the browser UI: rects of panels, buttons and the game
//! view, all in design space (the geometry part of `osu.Framework.Testing
//! .Drawables`).

use crate::graphics::primitives::Rect;
use crate::test_browser::{Hover, ListRow};

use crate::test_browser::ui::palette::*;

/// One-frame layout of all UI rects (pure design space, no scaling here).
pub struct Layout {
    pub shot_btn: Rect,
    pub run_btn: Rect,
    pub stop_btn: Rect,
    /// the 16:9 game view fitted right of the panels
    pub game: Rect,
}

impl Layout {
    pub fn new() -> Self {
        // game area: right of the panels, flush to the right and bottom
        // edges; the 16:9 view is maximized inside it and centered
        let area_x = SIDEBAR_W + ACTIONS_W;
        let area_y = TOP_BAR_H;
        let area_w = DESIGN_W - area_x;
        let area_h = DESIGN_H - area_y;
        let mut gw = area_w;
        let mut gh = gw * 9.0 / 16.0;
        if gh > area_h {
            gh = area_h;
            gw = gh * 16.0 / 9.0;
        }
        Self {
            // where the title used to be, with equal margins to the bar's
            // three edges: left = top = bottom = (bar - button) / 2
            shot_btn: Rect::new(SHOT_BTN_MARGIN, SHOT_BTN_MARGIN, SHOT_BTN_W, SHOT_BTN_H),
            run_btn: Rect::new(
                SIDEBAR_W + PANEL_PAD,
                ACTIONS_FIRST_BTN_Y,
                ACTIONS_BTN_W,
                ROW_H,
            ),
            stop_btn: Rect::new(
                SIDEBAR_W + PANEL_PAD,
                ACTIONS_FIRST_BTN_Y + ROW_H + ACTIONS_BTN_GAP,
                ACTIONS_BTN_W,
                ROW_H,
            ),
            game: Rect::new(
                area_x + (area_w - gw) / 2.0,
                area_y + (area_h - gh) / 2.0,
                gw,
                gh,
            ),
        }
    }
}

/// Sidebar display rows: one group header per folder (first-appearance
/// order), and — only for expanded folders — the test rows of that folder.
/// `expanded` — the set of expanded folder labels.
pub fn list_rows(
    items: &[(&'static str, &'static str)],
    expanded: &[&'static str],
) -> Vec<ListRow> {
    let mut rows = Vec::new();
    let mut seen: Vec<&'static str> = Vec::new();
    list_rows_into(&mut rows, &mut seen, items, expanded);
    rows
}

/// Same rows, written into caller-owned buffers: the frame path clears and
/// refills them instead of allocating a new list per frame.
#[hotpath::measure]
/// Hover state for `rows`, computed from the same rects the draw pass uses so
/// the two can never disagree.
pub fn hover_of(
    layout: &Layout,
    rows: &[ListRow],
    has_actions: bool,
    selected: bool,
    mx: f32,
    my: f32,
) -> Hover {
    let buttons = selected && has_actions;
    Hover {
        row: rows.iter().position(|r| r.rect.hit(mx, my)),
        shot: layout.shot_btn.hit(mx, my),
        run: buttons && layout.run_btn.hit(mx, my),
        stop: buttons && layout.stop_btn.hit(mx, my),
    }
}

pub fn list_rows_into(
    rows: &mut Vec<ListRow>,
    seen: &mut Vec<&'static str>,
    items: &[(&'static str, &'static str)],
    expanded: &[&'static str],
) {
    rows.clear();
    seen.clear();
    let mut y = ROW_FIRST_Y;
    for (i, &(_, folder)) in items.iter().enumerate() {
        if !seen.contains(&folder) {
            seen.push(folder);
            rows.push(ListRow {
                rect: Rect::new(ROW_HEADER_X, y, SIDEBAR_W - ROW_HEADER_X * 2.0, ROW_H),
                folder: Some(folder),
                test: None,
            });
            y += ROW_H;
        }
        if !expanded.contains(&folder) {
            continue;
        }
        rows.push(ListRow {
            rect: Rect::new(ROW_ITEM_X, y, SIDEBAR_W - ROW_ITEM_X * 2.0, ROW_H),
            folder: None,
            test: Some(i),
        });
        y += ROW_H;
    }
}
