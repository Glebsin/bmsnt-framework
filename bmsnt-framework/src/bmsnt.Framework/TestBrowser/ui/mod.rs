//! The test browser's UI (the `osu.Framework.Testing.Drawables` analog): the
//! top bar, the sidebar, the actions panel and their text, drawn by the sprite
//! batcher in design space. Immediate mode: hit-test rects come from the same
//! layout the draw pass uses, so the two can never disagree.
//!
//! `BrowserUi` here is the stand's implementation of
//! [`UiLayer`](crate::test_browser::UiLayer); the host only ever sees that
//! trait.

mod layout;
pub mod palette;

pub use crate::test_browser::{Hover, ListRow, UiBuffers, UiState};
pub use layout::{hover_of, list_rows, list_rows_into, Layout};

use crate::graphics::sprites::SpriteBatcher;
use crate::text::build_text_into;

use crate::test_browser::ui::palette::*;

/// Width of a text run in design pixels, from the font's advance at the UI's
/// scale: the label-width arithmetic reads as prose instead of `len() * 12`.
fn label_w(text: &str) -> f32 {
    text.len() as f32 * GLYPH_ADVANCE
}

/// Draw the whole UI: background, panels, buttons and text. The rows must be
/// laid out into `buffers` before the call; `hover` is what the cursor is over,
/// `res` the framebuffer size, `status` the
/// top-bar status line ("FPS .. FLIP .."), `scene_running` whether a test
/// scene is active (drives the game-view caption and RUN/STOP colors),
/// `items` — (display name, folder) of the tests (sidebar rows grouped by
/// folder).
#[hotpath::measure]
#[allow(clippy::too_many_arguments)]
pub fn draw(
    sprites: &mut SpriteBatcher,
    buffers: &mut UiBuffers,
    layout: &Layout,
    ui: &UiState,
    items: &[(&'static str, &'static str)],
    hover: Hover,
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
        caption,
        ..
    } = buffers;
    verts.clear();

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
    let btn_hover = hover.shot;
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
    for (i, row) in rows.iter().enumerate() {
        let hovered = hover.row == Some(i);
        if let Some(_folder) = row.folder {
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
        let run_hover = hover.run;
        let stop_hover = hover.stop;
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
    // no title on the left: the screenshot button takes that space, so the bar
    // carries no words that are not an action
    build_text_into(
        verts,
        "SCREENSHOT",
        layout.shot_btn.x + (layout.shot_btn.w - label_w("SCREENSHOT")) * 0.5 + LABEL_NUDGE,
        layout.shot_btn.y + (layout.shot_btn.h - LABEL_H) * 0.5 + LABEL_NUDGE,
        2.0,
        res.0,
        res.1,
        if btn_hover { COL_TEXT } else { COL_TEXT_DIM },
    );
    let status_w = label_w(status);
    // 3 px lower than the button's label: the digits sit on the bar's visual
    // centre, which the fixed 16 px baseline did not reach
    build_text_into(
        verts,
        status,
        DESIGN_W - status_w - STATUS_RIGHT_PAD,
        19.0,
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
                r.x + ROW_TEXT_DX,
                r.y + ROW_TEXT_DY,
                TEXT_SCALE,
                res.0,
                res.1,
                COL_TEXT,
            );
            let expanded = ui.expanded_folders.contains(&folder);
            build_text_into(
                verts,
                if expanded { "-" } else { "+" },
                r.x + r.w - ROW_MARKER_DX,
                r.y + ROW_TEXT_DY,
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
                r.x + ROW_TEXT_DX,
                r.y + ROW_TEXT_DY,
                TEXT_SCALE,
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
        SIDEBAR_W + PANEL_PAD,
        ACTIONS_TITLE_Y,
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
                SIDEBAR_W + PANEL_PAD,
                ACTIONS_NAME_Y,
                2.0,
                res.0,
                res.1,
                COL_TEXT,
            );
            build_text_into(
                verts,
                "RUN",
                layout.run_btn.x + (layout.run_btn.w - label_w("RUN")) * 0.5,
                layout.run_btn.y + ROW_TEXT_DY,
                2.0,
                res.0,
                res.1,
                if ui.running { COL_TEXT } else { COL_TEXT_DIM },
            );
            build_text_into(
                verts,
                "STOP",
                layout.stop_btn.x + (layout.stop_btn.w - label_w("STOP")) * 0.5,
                layout.stop_btn.y + ROW_TEXT_DY,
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
            SIDEBAR_W + PANEL_PAD,
            ACTIONS_NAME_Y,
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
            g.x + CAPTION_INSET,
            g.y + CAPTION_INSET,
            2.0,
            res.0,
            res.1,
            COL_TEXT_DIM,
        );
    }
}

#[cfg(test)]
#[path = "alloc_tests.rs"]
mod alloc_tests;

/// The browser's UI: state, layout, sidebar labels and the buffers a frame is
/// built into. The host calls these methods and never touches the pieces.
pub struct BrowserUi {
    pub state: UiState,
    pub layout: Layout,
    pub items: Vec<(&'static str, &'static str)>,
    /// per scene: it has RUN/STOP actions (an auto-start scene has none)
    pub actions: Vec<bool>,
}

impl BrowserUi {
    pub fn new(
        state: UiState,
        items: Vec<(&'static str, &'static str)>,
        actions: Vec<bool>,
    ) -> Self {
        Self {
            state,
            layout: Layout::new(),
            items,
            actions,
        }
    }

    /// Does the selected scene have RUN/STOP actions?
    pub fn has_actions(&self) -> bool {
        self.state
            .selected_test
            .and_then(|i| self.actions.get(i).copied())
            .unwrap_or(false)
    }

    /// Sidebar rows for the current expansion state.
    pub fn rows(&self) -> Vec<ListRow> {
        list_rows(&self.items, &self.state.expanded_folders)
    }

    pub fn rebuild_rows(&mut self, buffers: &mut UiBuffers) {
        list_rows_into(
            &mut buffers.rows,
            &mut buffers.seen,
            &self.items,
            &self.state.expanded_folders,
        );
    }

    pub fn hover(&self, mx: f32, my: f32) -> Hover {
        let rows = self.rows();
        hover_of(
            &self.layout,
            &rows,
            self.state
                .selected_test
                .map(|i| i < self.items.len())
                .unwrap_or(false),
            self.state.selected_test.is_some(),
            mx,
            my,
        )
    }

    #[hotpath::measure]
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        buffers: &mut UiBuffers,
        hover: Hover,
        res: (f32, f32),
        status: &str,
        scene_running: bool,
        scene_full: bool,
        has_actions: bool,
    ) {
        self.rebuild_rows(buffers);
        draw(
            sprites,
            buffers,
            &self.layout,
            &self.state,
            &self.items,
            hover,
            res,
            status,
            scene_running,
            scene_full,
            has_actions,
        );
    }

    /// Signature of the drawn UI: every input of the draw pass that the host
    /// does not already carry (selection, expansion, transport).
    pub fn sig(&self) -> u64 {
        (self.state.selected_test.unwrap_or(usize::MAX) as u64) << 32
            | self.state.expanded_folders.len() as u64
            | (self.state.running as u64) << 40
    }
}
impl crate::test_browser::UiLayer for BrowserUi {
    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        buffers: &mut UiBuffers,
        hover: Hover,
        res: (f32, f32),
        status: &str,
        scene_running: bool,
        scene_full: bool,
        has_actions: bool,
    ) {
        BrowserUi::draw(
            self,
            sprites,
            buffers,
            hover,
            res,
            status,
            scene_running,
            scene_full,
            has_actions,
        );
    }

    fn sig(&self) -> u64 {
        BrowserUi::sig(self)
    }

    fn hit_test(&mut self, mx: f32, my: f32) -> Option<crate::test_browser::UiHit> {
        use crate::test_browser::{TransportAction, UiHit};
        if self.layout.shot_btn.hit(mx, my) {
            return Some(UiHit {
                screenshot: true,
                ..UiHit::default()
            });
        }
        // folder headers toggle in place; a test row is the host's call
        let rows = self.rows();
        for row in rows {
            if !row.rect.hit(mx, my) {
                continue;
            }
            return match row.folder {
                Some(folder) => {
                    self.state.toggle_folder(folder);
                    Some(UiHit::default())
                }
                None => Some(UiHit {
                    scene: row.test,
                    ..UiHit::default()
                }),
            };
        }
        if self.state.selected_test.is_some() && self.has_actions() {
            if self.layout.run_btn.hit(mx, my) {
                return Some(UiHit {
                    transport: Some(TransportAction::Play),
                    ..UiHit::default()
                });
            }
            if self.layout.stop_btn.hit(mx, my) {
                return Some(UiHit {
                    transport: Some(TransportAction::Stop),
                    ..UiHit::default()
                });
            }
        }
        // the game view is inert: a click there never clears the selection
        if self.layout.game.hit(mx, my) {
            return Some(UiHit::default());
        }
        None
    }

    fn hover(&self, mx: f32, my: f32) -> Hover {
        BrowserUi::hover(self, mx, my)
    }

    fn select(&mut self, scene: Option<usize>) {
        self.state.selected_test = scene;
        // the selected row must be visible: a restored or clicked scene lives
        // in a folder group, and leaving that group collapsed hides the
        // highlight entirely (the row is simply not drawn)
        if let Some(folder) = scene.and_then(|i| self.items.get(i)).map(|it| it.1) {
            if !self.state.expanded_folders.contains(&folder) {
                self.state.expanded_folders.push(folder);
            }
        }
    }

    fn set_running(&mut self, running: bool) {
        self.state.running = running;
    }
}
