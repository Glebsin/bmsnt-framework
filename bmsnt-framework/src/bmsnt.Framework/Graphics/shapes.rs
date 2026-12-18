//! Filled shapes for the sprite batcher.
//!
//! The batcher draws quads and gradients, so an outline is turned into quads
//! here: an interior row becomes one solid run, and an edge pixel is emitted
//! once with `alpha = coverage` while the straight-alpha blend does the rest.
//! That is how a triangle or an arbitrary polygon gets a smooth edge without a
//! new shader mode and without an atlas.
//!
//! Coverage is sampled 4x4 per pixel for triangles and 8x8 for polygons (curved
//! outlines need the extra samples to stay smooth at plate size). Nothing is
//! snapped here: the caller decides which edges are axis aligned, because
//! snapping a curve is exactly what turns a smooth arc into a staircase.
//!
//! Both functions write through [`ShapeSink`], which keeps them testable without
//! a Vulkan device — the batcher is one implementation, a recording one is the
//! other.

use crate::graphics::sprites::SpriteBatcher;

/// One rectangle of a filled shape, with the coverage that produced it.
pub trait ShapeSink {
    /// `alpha` is `1.0` for a fully covered run and the coverage fraction on an
    /// edge pixel; the body is opaque, so only the outline ever blends.
    #[allow(clippy::too_many_arguments)]
    fn quad(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        alpha: f32,
        color: (f32, f32, f32),
        res: (f32, f32),
    );
}

impl ShapeSink for SpriteBatcher {
    fn quad(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        alpha: f32,
        color: (f32, f32, f32),
        res: (f32, f32),
    ) {
        if alpha >= 0.999 {
            self.solid(x, y, w, h, color, res);
        } else {
            self.solid_alpha(x, y, w, h, color, alpha, res);
        }
    }
}

/// Fill a triangle with 4x4 supersampled coverage.
pub fn fill_triangle<S: ShapeSink + ?Sized>(
    sink: &mut S,
    pts: [(f32, f32); 3],
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    fill_polygon_samples(sink, &pts, color, res, 4);
}

/// Fill a simple polygon with 8x8 supersampled coverage: one even-odd crossing
/// test per subsample.
pub fn fill_polygon<S: ShapeSink + ?Sized>(
    sink: &mut S,
    pts: &[(f32, f32)],
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    fill_polygon_samples(sink, pts, color, res, 8);
}

fn fill_polygon_samples<S: ShapeSink + ?Sized>(
    sink: &mut S,
    pts: &[(f32, f32)],
    color: (f32, f32, f32),
    res: (f32, f32),
    ss: i32,
) {
    if pts.len() < 3 {
        return;
    }
    let full = (ss * ss) as f32;
    let min_x = pts.iter().map(|p| p.0).fold(f32::MAX, f32::min).floor() as i32;
    let max_x = pts.iter().map(|p| p.0).fold(f32::MIN, f32::max).ceil() as i32;
    let min_y = pts.iter().map(|p| p.1).fold(f32::MAX, f32::min).floor() as i32;
    let max_y = pts.iter().map(|p| p.1).fold(f32::MIN, f32::max).ceil() as i32;

    let inside = |x: f32, y: f32| -> bool {
        let mut inside = false;
        let n = pts.len();
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            if (y0 > y) != (y1 > y) {
                let t = (y - y0) / (y1 - y0);
                if x < x0 + t * (x1 - x0) {
                    inside = !inside;
                }
            }
        }
        inside
    };

    for y in min_y..max_y {
        let mut run: Option<(i32, i32)> = None;
        for x in min_x..max_x {
            let mut hits = 0;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = x as f32 + (sx as f32 + 0.5) / ss as f32;
                    let py = y as f32 + (sy as f32 + 0.5) / ss as f32;
                    if inside(px, py) {
                        hits += 1;
                    }
                }
            }
            if hits == ss * ss {
                run = Some(match run {
                    Some((sx0, len)) => (sx0, len + 1),
                    None => (x, 1),
                });
            } else {
                if let Some((sx0, len)) = run.take() {
                    sink.quad(sx0 as f32, y as f32, len as f32, 1.0, 1.0, color, res);
                }
                if hits > 0 {
                    sink.quad(x as f32, y as f32, 1.0, 1.0, hits as f32 / full, color, res);
                }
            }
        }
        if let Some((sx0, len)) = run {
            sink.quad(sx0 as f32, y as f32, len as f32, 1.0, 1.0, color, res);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records what a fill would draw, so the rasteriser can be tested without
    /// a device.
    struct Recorder {
        quads: Vec<(f32, f32, f32, f32, f32)>,
    }

    impl Recorder {
        fn new() -> Self {
            Self { quads: Vec::new() }
        }

        /// Fully covered area, in pixels: partial quads count their coverage.
        fn covered(&self) -> f32 {
            self.quads.iter().map(|q| q.2 * q.3 * q.4).sum()
        }

        fn bounds(&self) -> (f32, f32, f32, f32) {
            let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for q in &self.quads {
                b.0 = b.0.min(q.0);
                b.1 = b.1.min(q.1);
                b.2 = b.2.max(q.0 + q.2);
                b.3 = b.3.max(q.1 + q.3);
            }
            b
        }
    }

    impl ShapeSink for Recorder {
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
            self.quads.push((x, y, w, h, alpha));
        }
    }

    /// A rectangle through the polygon path covers exactly its own area: this
    /// pins the coverage sampler to the pixel grid.
    #[test]
    fn a_rect_polygon_covers_its_own_area() {
        let mut rec = Recorder::new();
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (0.0, 6.0)];
        fill_polygon(&mut rec, &pts, (1.0, 1.0, 1.0), (100.0, 100.0));
        assert_eq!(rec.quads.len(), 6, "one solid run per row");
        assert!((rec.covered() - 60.0).abs() < 0.01, "10 x 6 pixels");
    }

    /// A triangle never paints outside its own bounding box.
    #[test]
    fn a_triangle_stays_inside_its_bounds() {
        let mut rec = Recorder::new();
        let pts = [(0.0, 0.0), (0.0, 10.0), (10.0, 5.0)];
        fill_triangle(&mut rec, pts, (1.0, 1.0, 1.0), (100.0, 100.0));
        let (x0, y0, x1, y1) = rec.bounds();
        assert!(
            x0 >= 0.0 && y0 >= 0.0 && x1 <= 10.0 && y1 <= 10.0,
            "{:?}",
            rec.bounds()
        );
        // half of the 10 x 10 box, within a pixel of sampling error
        assert!(
            (rec.covered() - 50.0).abs() < 6.0,
            "covered {}",
            rec.covered()
        );
    }

    /// An edge pixel is emitted once with partial coverage, never twice.
    #[test]
    fn an_edge_pixel_is_not_double_painted() {
        let mut rec = Recorder::new();
        let pts = [(0.0, 0.0), (0.0, 10.0), (10.0, 5.0)];
        fill_triangle(&mut rec, pts, (1.0, 1.0, 1.0), (100.0, 100.0));
        let mut seen = std::collections::HashSet::new();
        for q in &rec.quads {
            if q.4 < 0.999 {
                assert!(
                    seen.insert((q.0 as i32, q.1 as i32)),
                    "edge pixel painted twice"
                );
            }
        }
        assert!(
            !seen.is_empty(),
            "the triangle has no partially covered pixels"
        );
    }

    /// A degenerate outline draws nothing at all.
    #[test]
    fn a_degenerate_polygon_draws_nothing() {
        let mut rec = Recorder::new();
        let pts = [(5.0, 5.0), (5.0, 5.0), (5.0, 5.0)];
        fill_polygon(&mut rec, &pts, (1.0, 1.0, 1.0), (100.0, 100.0));
        assert!(rec.quads.is_empty());
    }
}
