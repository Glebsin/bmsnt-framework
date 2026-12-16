/// stress scene: GPU-animated wobble sprites (target 1% low < 1 ms).
/// Instances are built ONCE (base position + seed); the per-frame wobble is
/// computed in the vertex shader from the per-image frame-time uniform, so
/// the CPU does zero per-frame instance work: no 96 KB re-upload, no CB
/// re-record, subpixel (unsnapped) motion for smooth movement.
use bmsnt_framework::graphics::primitives::Rect;
use bmsnt_framework::graphics::sprites::SpriteBatcher;
use bmsnt_framework::input::InputCore;
use bmsnt_framework::test_browser::Scene;
use bmsnt_framework::text::Vertex;

/// 1200 moving rounded sprites (40x30 grid + wobble), covering the FULL game area
const STRESS_SPRITES: usize = 1200;
/// 20 f32 per instance (see SpriteBatcher::sprite)
const STRIDE: usize = 20;

pub struct SpriteBatchScreen {
    /// precomputed ANIMATED instance data (all static fields + seed) for the
    /// current view; per frame nothing is recomputed: the wobble lives in the
    /// vertex shader, driven by the frame-time uniform
    base: Option<(Vec<f32>, Vec<(f32, f32)>, f32, f32)>,
}

impl SpriteBatchScreen {
    pub fn new() -> Self {
        Self { base: None }
    }

    /// Rebuild the static parts of the instance array for a new game view:
    /// grid base positions, sprite size, atlas uv, colors, params.
    fn rebuild_base(&mut self, view: Rect, size: f32, res: (f32, f32)) {
        // atlas rect of the radius-0 rounded sprite (same as batcher's
        // ROUNDED_SPRITES[0])
        const ATLAS: u32 = 512;
        let (ax0, ay0, ax1, ay1) = (16.0f32, 0.0, 80.0, 64.0);
        let uv = [
            ax0 / ATLAS as f32,
            ay0 / ATLAS as f32,
            ax1 / ATLAS as f32,
            ay1 / ATLAS as f32,
        ];

        let cols = 40usize;
        let rows = (STRESS_SPRITES + cols - 1) / cols;
        let mut data = Vec::with_capacity(STRESS_SPRITES * STRIDE);
        let mut base_pos = Vec::with_capacity(STRESS_SPRITES);
        for i in 0..STRESS_SPRITES {
            let fi = i as f32;
            let col = (i % cols) as f32;
            let row = (i / cols) as f32;
            let bx = view.x + 8.0 + (view.w - 24.0) * (col + 0.5) / cols as f32;
            let by = view.y + 8.0 + (view.h - 24.0) * (row + 0.5) / rows as f32;
            base_pos.push((bx, by));
            let color = (
                0.5 + 0.5 * (fi * 0.01).sin(),
                0.5 + 0.5 * (fi * 0.013 + 2.0).sin(),
                0.5 + 0.5 * (fi * 0.017 + 4.0).sin(),
            );
            // animated instance: mode = 2 (params.x, index 16), seed = fi
            // (params.w, index 19); the vertex shader adds the wobble from
            // the frame-time uniform, positions stay at the grid base
            data.extend_from_slice(&[
                bx, by, size, size, uv[0], uv[1], uv[2], uv[3], color.0, color.1, color.2, 1.0,
                0.0, 0.0, 0.0, 0.0, 2.0, res.0, res.1, fi,
            ]);
        }
        self.base = Some((data, base_pos, view.w, view.h));
    }
}

impl Scene for SpriteBatchScreen {
    fn name(&self) -> &'static str {
        "Sprites"
    }

    /// Static scene: the instance content changes only with the view (the
    /// wobble is GPU-side, from the frame-time uniform), so a constant hash
    /// tells the browser to skip redraws and keep the cached CBs.
    fn animates(&self) -> bool {
        // the wobble comes from the frame-time uniform read by the vertex
        // shader: the cached CB has to run every frame for it to move
        true
    }

    fn sig(&self, _input: &InputCore) -> Option<u64> {
        match &self.base {
            Some((_, _, vw, vh)) => Some((vw.to_bits() as u64) << 32 | vh.to_bits() as u64),
            None => Some(0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        view: Rect,
        s: f32,
        res: (f32, f32),
        _t: f32,
        _input: &InputCore,
        _text: &mut Vec<Vertex>,
    ) -> anyhow::Result<()> {
        let fb = (view.x * s, view.y * s, view.w * s, view.h * s);
        sprites.begin_section(fb.0, fb.1, fb.2, fb.3);

        // pixel snapping: round screen-space coords to whole framebuffer
        // pixels, otherwise fractional origins rasterize 14x14 as 14x15/15x14
        // (cubes "breathe" and stop being square frame to frame)
        let snap = |v: f32| (v * s).round() / s;
        let size = snap(14.0);

        let needs_rebuild = match &self.base {
            Some((_, _, vw, vh)) => *vw != view.w || *vh != view.h,
            None => true,
        };
        if needs_rebuild {
            self.rebuild_base(view, size, res);
        }
        let (data, _base_pos) = {
            let b = self.base.as_mut().unwrap();
            (&mut b.0, &b.1)
        };

        // no per-frame CPU work: the instances already carry the grid base
        // and the per-sprite seed; motion is driven by the frame-time
        // uniform in the vertex shader (subpixel, no snapping)
        sprites.push_cached(data, [fb.0, fb.1, fb.2, fb.3])?;
        Ok(())
    }
}

#[cfg(test)]
mod animates_tests {
    use super::*;

    /// The regression guard for the frozen-cubes bug: the wobble lives in the
    /// vertex shader, so this scene must ask for a real submission every frame.
    #[test]
    fn the_sprite_scene_animates_on_the_gpu() {
        assert!(SpriteBatchScreen::new().animates());
    }
}
