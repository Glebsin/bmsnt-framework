//! The icon set of the test browser's transport row.
//!
//! Every glyph is its own SVG outline, point for point, filled through
//! [`crate::graphics::shapes`]: axis-aligned edges sit on pixel boundaries,
//! curved ones stay sub-pixel, and coverage blending smooths only the outline.
//! Nothing here is a texture — the atlas carries no icon sprites and the font is
//! a 5x7 bitmap, so a sprite would mean a loader and an atlas for a handful of
//! triangles.
//!
//! This is stand UI, not engine: the game draws its own buttons.

use crate::graphics::shapes::fill_polygon;
use crate::graphics::shapes::fill_triangle;
use crate::graphics::shapes::ShapeSink as _;
use crate::graphics::sprites::SpriteBatcher;

/// One glyph of the row. The scene decides which one a button shows; this module
/// only knows what each looks like.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Icon {
    Play,
    Pause,
    Stop,
    Forward1,
    Back1,
    Forward5,
    Back5,
    Restart,
}

/// One rasterised rectangle of a glyph, in coordinates relative to its centre.
#[derive(Clone, Copy)]
struct Quad {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    alpha: f32,
}

/// Collects what a glyph would draw, without a device.
struct Collector(Vec<Quad>);

/// Height every glyph in the row is drawn at: the plates are 56 px, so the
/// icons sit inside them with a visible margin.
pub const GLYPH_H: f32 = 30.0;
/// Width of each glyph, in its own proportions (the icon's bounding box scaled
/// to [`GLYPH_H`]): the play and forward glyphs are wider than the pause bars.
pub const PLAY_W: f32 = 27.0;
pub const PAUSE_W: f32 = 26.0;
pub const STOP_W: f32 = 30.0;
pub const FORWARD1_W: f32 = 33.0;
pub const FORWARD5_W: f32 = 32.0;
pub const RESTART_W: f32 = 28.0;

impl crate::graphics::shapes::ShapeSink for Collector {
    fn quad(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        alpha: f32,
        _color: (f32, f32, f32),
        _res: (f32, f32),
    ) {
        self.0.push(Quad { x, y, w, h, alpha });
    }
}

/// Glyphs are rasterised **once per size** and then drawn as a quad list.
///
/// Rasterising on every frame is what made the audio scene drop to 30 fps: an
/// outline with two hundred vertices, sampled 8x8 per pixel, is ten million
/// point tests — fine once, hopeless at frame rate. The shapes never change, so
/// the quad list is computed on first use and reused; drawing is then a loop of
/// quads, the same cost as any other sprite.
fn cached(icon: Icon, size: (f32, f32)) -> std::sync::Arc<Vec<Quad>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(u8, u32, u32), Arc<Vec<Quad>>>>> = OnceLock::new();
    let key = (icon as u8, size.0.to_bits(), size.1.to_bits());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = cache.lock().unwrap();
    if let Some(hit) = map.get(&key) {
        return Arc::clone(hit);
    }
    // a throwaway batcher is impossible, so the glyph is built through a
    // collector: the same rasterisers, no device, no instance list
    let mut collector = Collector(Vec::new());
    rasterise(&mut collector, icon, size);
    let quads = Arc::new(collector.0);
    map.insert(key, Arc::clone(&quads));
    quads
}

fn rasterise(sink: &mut Collector, icon: Icon, size: (f32, f32)) {
    let centre = (0.0, 0.0);
    let color = (1.0, 1.0, 1.0);
    let res = (1.0, 1.0);
    let (cx, cy) = centre;
    match icon {
        Icon::Play => play_icon(sink, centre, size, color, res),
        Icon::Pause => {
            const BAR_W: f32 = 10.0;
            const GAP: f32 = 6.0;
            let h = size.1;
            let total = BAR_W * 2.0 + GAP;
            let left = cx - total * 0.5;
            sink.quad(left, cy - h * 0.5, BAR_W, h, 1.0, color, res);
            sink.quad(left + BAR_W + GAP, cy - h * 0.5, BAR_W, h, 1.0, color, res);
        }
        Icon::Stop => sink.quad(
            cx - size.0 * 0.5,
            cy - size.1 * 0.5,
            size.0,
            size.1,
            1.0,
            color,
            res,
        ),
        Icon::Forward1 => forward_icon(sink, centre, size, true, color, res),
        Icon::Back1 => forward_icon(sink, centre, size, false, color, res),
        Icon::Forward5 => forward_fast_icon(sink, centre, size, true, color, res),
        Icon::Back5 => forward_fast_icon(sink, centre, size, false, color, res),
        Icon::Restart => rotate_icon(sink, centre, size, color, res),
    }
}

/// Draw `icon` centred on `centre`; `size` is the glyph box in design pixels.
pub fn draw(
    sprites: &mut SpriteBatcher,
    icon: Icon,
    centre: (f32, f32),
    size: (f32, f32),
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let quads = cached(icon, size);
    for q in quads.iter() {
        if q.alpha >= 0.999 {
            sprites.solid(centre.0 + q.x, centre.1 + q.y, q.w, q.h, color, res);
        } else {
            sprites.solid_alpha(
                centre.0 + q.x,
                centre.1 + q.y,
                q.w,
                q.h,
                color,
                q.alpha,
                res,
            );
        }
    }
}

/// The "play from the beginning" glyph: the icon's own outline — an open ring
/// with a tapering gap and an arrowhead in it.
///
/// The path is `M576 256 L576 56 L497 135 C396.7 39 237.6 40.3 139 139 …` with
/// thirteen cubic segments, all flattened into short lines (16 per curve) and
/// filled as one polygon. Curve points stay sub-pixel so their edges are
/// smoothed by coverage; the box is scaled from the outline's own bounds, so the
/// glyph keeps its proportions instead of being stretched to the plate.
fn rotate_icon(
    sprites: &mut dyn crate::graphics::shapes::ShapeSink,
    centre: (f32, f32),
    size: (f32, f32),
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(256);
    let cubic = |pts: &mut Vec<(f32, f32)>,
                 from: (f32, f32),
                 c1: (f32, f32),
                 c2: (f32, f32),
                 to: (f32, f32)| {
        const N: usize = 16;
        for i in 1..=N {
            let t = i as f32 / N as f32;
            let u = 1.0 - t;
            pts.push((
                u * u * u * from.0
                    + 3.0 * u * u * t * c1.0
                    + 3.0 * u * t * t * c2.0
                    + t * t * t * to.0,
                u * u * u * from.1
                    + 3.0 * u * u * t * c1.1
                    + 3.0 * u * t * t * c2.1
                    + t * t * t * to.1,
            ));
        }
    };

    pts.push((576.0, 256.0));
    pts.push((576.0, 56.0));
    pts.push((497.0, 135.0));
    cubic(
        &mut pts,
        (497.0, 135.0),
        (396.7, 39.0),
        (237.6, 40.3),
        (139.0, 139.0),
    );
    cubic(
        &mut pts,
        (139.0, 139.0),
        (88.8, 189.2),
        (63.8, 255.1),
        (64.0, 320.9),
    );
    cubic(
        &mut pts,
        (64.0, 320.9),
        (64.0, 322.9),
        (64.0, 324.8),
        (64.1, 326.8),
    );
    cubic(
        &mut pts,
        (64.1, 326.8),
        (65.0, 362.2),
        (73.1, 395.7),
        (87.0, 426.1),
    );
    cubic(
        &mut pts,
        (87.0, 426.1),
        (99.4, 453.3),
        (116.7, 478.7),
        (139.0, 501.0),
    );
    cubic(
        &mut pts,
        (139.0, 501.0),
        (185.3, 547.3),
        (249.3, 576.0),
        (320.0, 576.0),
    );
    cubic(
        &mut pts,
        (320.0, 576.0),
        (420.1, 576.0),
        (506.8, 518.5),
        (548.8, 434.9),
    );
    pts.push((491.6, 406.1));
    cubic(
        &mut pts,
        (491.6, 406.1),
        (460.0, 468.9),
        (395.0, 511.9),
        (320.0, 511.9),
    );
    cubic(
        &mut pts,
        (320.0, 511.9),
        (235.7, 511.9),
        (164.0, 457.5),
        (138.2, 381.9),
    );
    cubic(
        &mut pts,
        (138.2, 381.9),
        (132.1, 364.0),
        (128.7, 345.3),
        (128.1, 326.6),
    );
    cubic(
        &mut pts,
        (128.1, 326.6),
        (128.0, 324.4),
        (128.0, 322.1),
        (128.0, 319.8),
    );
    cubic(
        &mut pts,
        (128.0, 319.8),
        (128.0, 270.6),
        (146.7, 221.5),
        (184.2, 184.0),
    );
    cubic(
        &mut pts,
        (184.2, 184.0),
        (257.8, 110.4),
        (376.4, 109.0),
        (451.7, 180.1),
    );
    pts.push((376.0, 256.0));

    // fit the outline's own bounds into the plate
    let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for (x, y) in &pts {
        lo_x = lo_x.min(*x);
        hi_x = hi_x.max(*x);
        lo_y = lo_y.min(*y);
        hi_y = hi_y.max(*y);
    }
    let scale = size.1 / (hi_y - lo_y);
    let cx_icon = (lo_x + hi_x) * 0.5;
    let cy_icon = (lo_y + hi_y) * 0.5;
    let (cx, cy) = centre;
    let mapped: Vec<(f32, f32)> = pts
        .iter()
        .map(|(x, y)| (cx + (x - cx_icon) * scale, cy + (y - cy_icon) * scale))
        .collect();
    fill_polygon(sprites, &mapped, color, res);
}

/// The play glyph in the icon's own proportions (`432 x 480` inside its 640
/// box): a vertical left edge and the apex on the right at mid-height, filled
/// with antialiased coverage so the outline stays smooth at plate size.
fn play_icon(
    sprites: &mut dyn crate::graphics::shapes::ShapeSink,
    centre: (f32, f32),
    size: (f32, f32),
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let (cx, cy) = centre;
    let h = size.1;
    let w = h * (432.0 / 480.0);
    let left = cx - w * 0.5;
    fill_triangle(
        sprites,
        [(left, cy - h * 0.5), (left, cy + h * 0.5), (left + w, cy)],
        color,
        res,
    );
}

/// The "forward / backward" glyph of the icon set: two overlapping triangles
/// sharing a vertical spine, the right one reaching the apex at mid-height.
///
/// Geometry is the icon's own (`M336 360 L336 560 L624 320 L336 80 L336 280
/// L96 80 L96 560 Z` in a 640 box): a left triangle with its apex at (336,360)
/// and a right one with its apex at (624,320). Both are filled with the same
/// antialiased coverage as the rest of the row.
fn forward_icon(
    sprites: &mut dyn crate::graphics::shapes::ShapeSink,
    centre: (f32, f32),
    size: (f32, f32),
    right: bool,
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let cx = centre.0;
    let cy = centre.1;
    // The icon's own outline, point for point, scaled into the plate:
    //   M336 360 L336 560 L624 320 L336 80 L336 280 L96 80 L96 560 Z
    // Both axes snap to whole pixels — a vertical edge at x.5 is the one thing
    // coverage blending cannot make crisp.
    let h = size.1.round().max(4.0);
    let w = (h * (528.0 / 480.0)).round().max(4.0);
    let left = (cx - w * 0.5).round();
    let top = (cy - h * 0.5).round();
    let x_at = |x: f32| (left + (x - 96.0) / 528.0 * w).round();
    let y_at = |y: f32| (top + (y - 80.0) / 480.0 * h).round();
    let mirror = |x: f32| if right { x } else { (2.0 * cx - x).round() };
    let pts = [
        (mirror(x_at(336.0)), y_at(360.0)),
        (mirror(x_at(336.0)), y_at(560.0)),
        (mirror(x_at(624.0)), y_at(320.0)),
        (mirror(x_at(336.0)), y_at(80.0)),
        (mirror(x_at(336.0)), y_at(280.0)),
        (mirror(x_at(96.0)), y_at(80.0)),
        (mirror(x_at(96.0)), y_at(560.0)),
    ];
    fill_polygon(sprites, &pts, color, res);
}

/// The 5 s glyph: the "forward-fast" outline — two arrowheads with rounded
/// outer edges and a thick bar on the end.
///
/// The path has four cubic segments, so they are flattened into short lines and
/// the result is filled as one polygon with the same coverage rasteriser. Points
/// come from the icon verbatim:
/// `M64 558.5 C79.7 544.7 154.4 479.4 288 362.5 L288 558.5 C303.7 544.7 378.4
/// 479.4 512 362.5 L512 544 L576 544 L576 96 L512 96 L512 277.5 C378.4 160.6
/// 303.7 95.3 288 81.5 L288 277.5 C154.4 160.6 79.7 95.3 64 81.5 L64 558.5 Z`
fn forward_fast_icon(
    sprites: &mut dyn crate::graphics::shapes::ShapeSink,
    centre: (f32, f32),
    size: (f32, f32),
    right: bool,
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let cx = centre.0;
    let cy = centre.1;
    let h = size.1.round().max(4.0);
    // the icon spans 512 x 477 inside its 640 box
    let scale = h / 477.0;
    let w = (512.0 * scale).round();
    let left = (cx - w * 0.5).round();
    let top = (cy - h * 0.5).round();
    // straight edges land on pixel boundaries (a vertical edge at x.5 is the one
    // thing coverage blending cannot make crisp); curve points keep their
    // sub-pixel position, because snapping those is exactly what turns a smooth
    // arc into a ragged one
    let px_raw = |x: f32| {
        let v = left + (x - 64.0) * scale;
        if right {
            v
        } else {
            2.0 * cx - v
        }
    };
    let py_raw = |y: f32| top + (y - 81.5) * scale;
    let px = |x: f32| {
        let v = px_raw(x);
        if x <= 64.5 || (x - 288.0).abs() < 0.5 || (x - 512.0).abs() < 0.5 || x >= 575.5 {
            v.round()
        } else {
            v
        }
    };
    let py = |y: f32| {
        let v = py_raw(y);
        if (y - 96.0).abs() < 0.5 || (y - 544.0).abs() < 0.5 || y > 558.0 || y < 82.0 {
            v.round()
        } else {
            v
        }
    };

    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(64);
    let cubic = |pts: &mut Vec<(f32, f32)>,
                 from: (f32, f32),
                 c1: (f32, f32),
                 c2: (f32, f32),
                 to: (f32, f32)| {
        const N: usize = 20;
        for i in 1..=N {
            let t = i as f32 / N as f32;
            let u = 1.0 - t;
            let x = u * u * u * from.0
                + 3.0 * u * u * t * c1.0
                + 3.0 * u * t * t * c2.0
                + t * t * t * to.0;
            let y = u * u * u * from.1
                + 3.0 * u * u * t * c1.1
                + 3.0 * u * t * t * c2.1
                + t * t * t * to.1;
            pts.push((px(x), py(y)));
        }
    };

    pts.push((px(64.0), py(558.5)));
    cubic(
        &mut pts,
        (64.0, 558.5),
        (79.7, 544.7),
        (154.4, 479.4),
        (288.0, 362.5),
    );
    pts.push((px(288.0), py(558.5)));
    cubic(
        &mut pts,
        (288.0, 558.5),
        (303.7, 544.7),
        (378.4, 479.4),
        (512.0, 362.5),
    );
    for (x, y) in [
        (512.0, 544.0),
        (576.0, 544.0),
        (576.0, 96.0),
        (512.0, 96.0),
        (512.0, 277.5),
    ] {
        pts.push((px(x), py(y)));
    }
    cubic(
        &mut pts,
        (512.0, 277.5),
        (378.4, 160.6),
        (303.7, 95.3),
        (288.0, 81.5),
    );
    pts.push((px(288.0), py(277.5)));
    cubic(
        &mut pts,
        (288.0, 277.5),
        (154.4, 160.6),
        (79.7, 95.3),
        (64.0, 81.5),
    );
    fill_polygon(sprites, &pts, color, res);
}
