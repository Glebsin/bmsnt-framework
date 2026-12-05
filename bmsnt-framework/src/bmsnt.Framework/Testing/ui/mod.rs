//! Browser UI drawables (the `osu.Framework.Testing.Drawables` analog):
//! immediate-mode hit-test rects, app state and a one-shot `draw` of all
//! panels, buttons and text, rendered by the sprite batcher. Layout lives
//! in design space (`theme`).

mod layout;

pub use layout::{folders, list_rows, Layout, ListRow};

use crate::graphics::sprites::SpriteBatcher;
use crate::text::{build_text_into, Vertex};

use crate::testing::design_palette::*;
use crate::testing::ui::layout::list_rows_into;

/// Mutable UI state (selection, running test, expanded folder groups).
pub struct UiState {
    pub selected_test: Option<usize>,
    pub running: bool,
    /// folder labels whose sidebar groups are expanded
    pub expanded_folders: Vec<&'static str>,
}

impl UiState {
    /// `BMSNT_TEST=<i>` preselects test `i` and auto-starts it (for
    /// automated runs).
    pub fn from_env() -> Self {
        Self {
            selected_test: std::env::var("BMSNT_TEST")
                .ok()
                .and_then(|s| s.parse::<usize>().ok()),
            running: std::env::var("BMSNT_TEST").is_ok(),
            expanded_folders: Vec::new(),
        }
    }

    /// Expand/collapse a folder group.
    pub fn toggle_folder(&mut self, folder: &'static str) {
        if let Some(p) = self.expanded_folders.iter().position(|&f| f == folder) {
            self.expanded_folders.swap_remove(p);
        } else {
            self.expanded_folders.push(folder);
        }
    }
}

/// Draw the whole UI: background, panels, buttons and text. `mx`/`my` are
/// mouse coords in design space, `res` the framebuffer size, `status` the
/// top-bar status line ("FPS .. FLIP .."), `scene_running` whether a test
/// scene is active (drives the game-view caption and RUN/STOP colors),
/// `items` — (display name, folder) of the tests (sidebar rows grouped by
/// folder).
/// Buffers the UI layer builds into, owned by the browser and reused every
/// frame: once a frame of a given shape has been drawn, drawing it again
/// allocates nothing.
#[derive(Default)]
pub struct UiBuffers {
    pub verts: Vec<Vertex>,
    pub rows: Vec<ListRow>,
    pub seen: Vec<&'static str>,
    /// caption text, formatted in place instead of into a fresh `String`
    pub caption: String,
}

#[hotpath::measure]
#[allow(clippy::too_many_arguments)]
pub fn draw(
    sprites: &mut SpriteBatcher,
    buffers: &mut UiBuffers,
    layout: &Layout,
    ui: &UiState,
    items: &[(&'static str, &'static str)],
    mx: f32,
    my: f32,
    res: (f32, f32),
    status: &str,
    scene_running: bool,
    // active scene draws over the whole area (no game view)
    scene_full: bool,
    // selected scene has RUN/STOP actions
    has_actions: bool,
) {
    let UiBuffers {
        verts,
        rows,
        seen,
        caption,
    } = buffers;
    verts.clear();
    list_rows_into(rows, seen, items, &ui.expanded_folders);

    // --- sprites: background, panels, rows ---
    sprites.begin_section(0.0, 0.0, res.0, res.1);
    sprites.gradient(
        0.0,
        0.0,
        DESIGN_W,
        DESIGN_H,
        COL_GRAD_TOP,
        COL_GRAD_BOTTOM,
        res,
    );

    // top bar + screenshot button
    sprites.solid(0.0, 0.0, DESIGN_W, TOP_BAR_H, COL_TOP_BAR, res);
    let btn_hover = layout.shot_btn.hit(mx, my);
    sprites.solid(
        layout.shot_btn.x,
        layout.shot_btn.y,
        layout.shot_btn.w,
        layout.shot_btn.h,
        if btn_hover { COL_ROW_HOVER } else { COL_ROW },
        res,
    );

    // left panel (test list) + separator
    sprites.solid(
        0.0,
        TOP_BAR_H,
        SIDEBAR_W,
        DESIGN_H - TOP_BAR_H,
        COL_SIDEBAR,
        res,
    );
    sprites.solid(
        SIDEBAR_W,
        TOP_BAR_H,
        1.0,
        DESIGN_H - TOP_BAR_H,
        COL_BORDER,
        res,
    );

    // folder groups: collapsible header rows (styled like the old TESTS
    // header: filled row + white label) + (expanded) test rows
    for row in rows.iter() {
        if let Some(_folder) = row.folder {
            let hovered = row.rect.hit(mx, my);
            sprites.solid(
                row.rect.x,
                row.rect.y,
                row.rect.w,
                row.rect.h,
                if hovered { COL_ROW_HOVER } else { COL_ROW_SEL },
                res,
            );
        } else {
            let r = &row.rect;
            let sel = ui.selected_test == row.test;
            let hovered = r.hit(mx, my);
            if sel || hovered {
                sprites.solid(
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    if sel { COL_ROW_SEL } else { COL_ROW_HOVER },
                    res,
                );
            }
            if sel {
                sprites.solid(r.x, r.y, 3.0, r.h, COL_ACCENT, res);
            }
        }
    }

    // actions panel (no separator on the right: the game view starts flush)
    sprites.solid(
        SIDEBAR_W,
        TOP_BAR_H,
        ACTIONS_W,
        DESIGN_H - TOP_BAR_H,
        COL_ACTIONS,
        res,
    );

    // action buttons: only for scenes with RUN/STOP; auto-start scenes have
    // no actions at all
    if ui.selected_test.is_some() && has_actions {
        let run_hover = layout.run_btn.hit(mx, my);
        let stop_hover = layout.stop_btn.hit(mx, my);
        sprites.solid(
            layout.run_btn.x,
            layout.run_btn.y,
            layout.run_btn.w,
            layout.run_btn.h,
            if ui.running {
                COL_ACCENT
            } else if run_hover {
                COL_ROW_HOVER
            } else {
                COL_ROW
            },
            res,
        );
        sprites.solid(
            layout.stop_btn.x,
            layout.stop_btn.y,
            layout.stop_btn.w,
            layout.stop_btn.h,
            if !ui.running {
                COL_ROW_SEL
            } else if stop_hover {
                COL_ROW_HOVER
            } else {
                COL_ROW
            },
            res,
        );
    }

    // game view backdrop (no border frame; the scene renders inside, scissored);
    // shown only when a scene is selected; full-area scenes cover the whole
    // right side themselves — no backdrop
    let g = &layout.game;
    if !scene_full && ui.selected_test.is_some() {
        sprites.solid(g.x, g.y, g.w, g.h, COL_GAME_BG, res);
    }

    // --- text ---
    build_text_into(
        verts,
        "TEST BROWSER",
        20.0,
        16.0,
        2.0,
        res.0,
        res.1,
        COL_TEXT,
    );
    build_text_into(
        verts,
        "SCREENSHOT",
        layout.shot_btn.x + (layout.shot_btn.w - "SCREENSHOT".len() as f32 * 12.0) / 2.0,
        layout.shot_btn.y + 8.0,
        2.0,
        res.0,
        res.1,
        if btn_hover { COL_TEXT } else { COL_TEXT_DIM },
    );
    let status_w = status.len() as f32 * 12.0;
    build_text_into(
        verts,
        status,
        DESIGN_W - status_w - 24.0,
        16.0,
        2.0,
        res.0,
        res.1,
        COL_TEXT_DIM,
    );

    // sidebar: folder group headers (white on filled row, with -/+ indicator)
    // and test rows (grey, bright when selected)
    for row in rows.iter() {
        let r = &row.rect;
        if let Some(folder) = row.folder {
            build_text_into(
                verts,
                folder,
                r.x + 14.0,
                r.y + 11.0,
                2.0,
                res.0,
                res.1,
                COL_TEXT,
            );
            let expanded = ui.expanded_folders.contains(&folder);
            build_text_into(
                verts,
                if expanded { "-" } else { "+" },
                r.x + r.w - 24.0,
                r.y + 11.0,
                2.0,
                res.0,
                res.1,
                COL_TEXT_DIM,
            );
        } else {
            let i = row.test.unwrap_or(0);
            let sel = ui.selected_test == row.test;
            build_text_into(
                verts,
                items[i].0,
                r.x + 14.0,
                r.y + 11.0,
                2.0,
                res.0,
                res.1,
                if sel { COL_TEXT } else { COL_TEXT_DIM },
            );
        }
    }

    // actions panel
    build_text_into(
        verts,
        "ACTIONS",
        SIDEBAR_W + 16.0,
        TOP_BAR_H + 18.0,
        2.0,
        res.0,
        res.1,
        COL_TEXT_DIM,
    );
    if let Some(test) = ui.selected_test.filter(|&i| i < items.len()) {
        if has_actions {
            build_text_into(
                verts,
                items[test].0,
                SIDEBAR_W + 16.0,
                TOP_BAR_H + 44.0,
                2.0,
                res.0,
                res.1,
                COL_TEXT,
            );
            build_text_into(
                verts,
                "RUN",
                layout.run_btn.x + (layout.run_btn.w - 3.0 * 12.0) / 2.0,
                layout.run_btn.y + 11.0,
                2.0,
                res.0,
                res.1,
                if ui.running { COL_TEXT } else { COL_TEXT_DIM },
            );
            build_text_into(
                verts,
                "STOP",
                layout.stop_btn.x + (layout.stop_btn.w - 4.0 * 12.0) / 2.0,
                layout.stop_btn.y + 11.0,
                2.0,
                res.0,
                res.1,
                if ui.running { COL_TEXT } else { COL_TEXT_DIM },
            );
        }
    } else {
        build_text_into(
            verts,
            "SELECT A TEST",
            SIDEBAR_W + 16.0,
            TOP_BAR_H + 44.0,
            2.0,
            res.0,
            res.1,
            COL_TEXT_DIM,
        );
    }

    // game view caption (only when a scene is selected; full-area scenes
    // have no game view)
    if !scene_full && ui.selected_test.is_some() {
        use std::fmt::Write as _;
        caption.clear();
        let _ = write!(
            caption,
            "GAME VIEW 16:9  {}x{}  {}",
            layout.game.w as u32,
            layout.game.h as u32,
            if scene_running { "RUNNING" } else { "IDLE" }
        );
        build_text_into(
            verts,
            caption,
            g.x + 8.0,
            g.y + 8.0,
            2.0,
            res.0,
            res.1,
            COL_TEXT_DIM,
        );
    }
}
