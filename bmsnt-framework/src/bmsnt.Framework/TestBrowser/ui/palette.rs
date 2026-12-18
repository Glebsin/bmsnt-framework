//! Theme: palette and design-space layout constants.
//!
//! The UI is designed at 1920x1080 and uniformly scaled to the real
//! viewport (everything is laid out in a fixed
//! design space, then scaled as one unit).

/// layout is designed at 1920x1080 and scaled to the real viewport
pub const DESIGN_W: f32 = 1920.0;
pub const DESIGN_H: f32 = 1080.0;

pub const TOP_BAR_H: f32 = 52.0;
pub const SIDEBAR_W: f32 = 240.0;
pub const ACTIONS_W: f32 = 220.0;
pub const ROW_H: f32 = 38.0;

// --- geometry, all in design pixels -----------------------------------------
// Every size and offset the UI uses lives here: one place to change a number,
// and a name instead of a literal at the call site.

/// Screenshot plate in the top bar.
pub const SHOT_BTN_W: f32 = 130.0;
pub const SHOT_BTN_H: f32 = 30.0;
/// Its margin to the bar's edges: equal on the left, top and bottom.
pub const SHOT_BTN_MARGIN: f32 = (TOP_BAR_H - SHOT_BTN_H) * 0.5;

/// Text metrics: the font is 6 px per glyph, drawn at this scale.
pub const TEXT_SCALE: f32 = 2.0;
pub const GLYPH_ADVANCE: f32 = 6.0 * TEXT_SCALE;

/// Inset of the actions panel's contents from its own edge.
pub const PANEL_PAD: f32 = 16.0;
/// Where the first transport button starts, measured from the bar.
pub const ACTIONS_FIRST_BTN_Y: f32 = TOP_BAR_H + 76.0;
/// Gap between the two action buttons.
pub const ACTIONS_BTN_GAP: f32 = 6.0;
pub const ACTIONS_BTN_W: f32 = ACTIONS_W - PANEL_PAD * 2.0;

/// Sidebar rows: the group header starts at the panel edge inset by this, a test
/// row is inset by twice as much, so the two levels read as a hierarchy.
pub const ROW_HEADER_X: f32 = 8.0;
pub const ROW_ITEM_X: f32 = 16.0;
/// First row's top, measured from the bar.
pub const ROW_FIRST_Y: f32 = TOP_BAR_H + 10.0;
/// Label inset inside a row, and its baseline offset.
pub const ROW_TEXT_DX: f32 = 14.0;
pub const ROW_TEXT_DY: f32 = 11.0;
/// The status line's distance from the right edge of the bar.
pub const STATUS_RIGHT_PAD: f32 = 24.0;
/// The game view caption's inset from the view's corner.
pub const CAPTION_INSET: f32 = 8.0;
/// One pixel: a centred bitmap label sits a little high in its box.
pub const LABEL_NUDGE: f32 = 1.0;
/// Cap height of a label at [`TEXT_SCALE`].
pub const LABEL_H: f32 = 16.0;
/// Top of the "ACTIONS" caption and of the selected scene's name.
pub const ACTIONS_TITLE_Y: f32 = TOP_BAR_H + 18.0;
pub const ACTIONS_NAME_Y: f32 = TOP_BAR_H + 44.0;

/// The +/- collapse marker, measured back from the row's right edge.
pub const ROW_MARKER_DX: f32 = 24.0;

/// palette (hex values from the spec)
pub type Color = (f32, f32, f32);

pub const COL_TOP_BAR: Color = (
    0x38 as f32 / 255.0,
    0x38 as f32 / 255.0,
    0x38 as f32 / 255.0,
);
pub const COL_SIDEBAR: Color = (
    0x24 as f32 / 255.0,
    0x24 as f32 / 255.0,
    0x24 as f32 / 255.0,
);
pub const COL_ACTIONS: Color = (
    0x1f as f32 / 255.0,
    0x1f as f32 / 255.0,
    0x1f as f32 / 255.0,
);
/// gradient endpoints around #161616: lighter at the top, darker at the bottom
pub const COL_GRAD_TOP: Color = (
    0x1e as f32 / 255.0,
    0x1e as f32 / 255.0,
    0x1e as f32 / 255.0,
);
pub const COL_GRAD_BOTTOM: Color = (
    0x0e as f32 / 255.0,
    0x0e as f32 / 255.0,
    0x0e as f32 / 255.0,
);

pub const COL_ROW: Color = (
    0x2a as f32 / 255.0,
    0x2a as f32 / 255.0,
    0x2a as f32 / 255.0,
);
pub const COL_ROW_HOVER: Color = (
    0x32 as f32 / 255.0,
    0x32 as f32 / 255.0,
    0x32 as f32 / 255.0,
);
pub const COL_ROW_SEL: Color = (
    0x3a as f32 / 255.0,
    0x3a as f32 / 255.0,
    0x3a as f32 / 255.0,
);
pub const COL_ACCENT: Color = (0.15, 0.75, 0.60);
pub const COL_TEXT: Color = (0.92, 0.92, 0.92);
pub const COL_TEXT_DIM: Color = (0.55, 0.55, 0.55);
pub const COL_GAME_BG: Color = (0.0, 0.0, 0.0);
pub const COL_BORDER: Color = (0.13, 0.13, 0.13);

/// The palette's numbers as the host's plain configuration.
pub fn layout_config() -> crate::test_browser::LayoutConfig {
    crate::test_browser::LayoutConfig {
        design_w: DESIGN_W as f32,
        design_h: DESIGN_H as f32,
        sidebar_w: SIDEBAR_W as f32,
        top_bar_h: TOP_BAR_H as f32,
        actions_w: ACTIONS_W as f32,
    }
}
