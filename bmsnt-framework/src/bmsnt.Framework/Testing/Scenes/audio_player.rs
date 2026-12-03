//! Audio group: load a chart file by path and listen to it through the engine.
//!
//! Typing goes into the path field, `Enter` loads and starts, `←`/`→` seek one
//! second and with `Shift` held five. Everything is drawn with
//! the framework's own panels, text and sprite batcher — this is a listening
//! tool, not a gameplay screen.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use sdl3_sys::everything::*;

use crate::audio::feeder::Feeder;
use crate::audio::pcm::PcmTable;
use crate::bms::BmsSong;
use crate::graphics::primitives::Rect;
use crate::graphics::sprites::SpriteBatcher;
use crate::input::InputCore;
use crate::testing::test_scene::TestCase;
use crate::text::Vertex;

/// Characters the path field accepts, by physical key.
const TYPED: [(SDL_Scancode, char); 44] = [
    (SDL_SCANCODE_A, 'a'),
    (SDL_SCANCODE_B, 'b'),
    (SDL_SCANCODE_C, 'c'),
    (SDL_SCANCODE_D, 'd'),
    (SDL_SCANCODE_E, 'e'),
    (SDL_SCANCODE_F, 'f'),
    (SDL_SCANCODE_G, 'g'),
    (SDL_SCANCODE_H, 'h'),
    (SDL_SCANCODE_I, 'i'),
    (SDL_SCANCODE_J, 'j'),
    (SDL_SCANCODE_K, 'k'),
    (SDL_SCANCODE_L, 'l'),
    (SDL_SCANCODE_M, 'm'),
    (SDL_SCANCODE_N, 'n'),
    (SDL_SCANCODE_O, 'o'),
    (SDL_SCANCODE_P, 'p'),
    (SDL_SCANCODE_Q, 'q'),
    (SDL_SCANCODE_R, 'r'),
    (SDL_SCANCODE_S, 's'),
    (SDL_SCANCODE_T, 't'),
    (SDL_SCANCODE_U, 'u'),
    (SDL_SCANCODE_V, 'v'),
    (SDL_SCANCODE_W, 'w'),
    (SDL_SCANCODE_X, 'x'),
    (SDL_SCANCODE_Y, 'y'),
    (SDL_SCANCODE_Z, 'z'),
    (SDL_SCANCODE_0, '0'),
    (SDL_SCANCODE_1, '1'),
    (SDL_SCANCODE_2, '2'),
    (SDL_SCANCODE_3, '3'),
    (SDL_SCANCODE_4, '4'),
    (SDL_SCANCODE_5, '5'),
    (SDL_SCANCODE_6, '6'),
    (SDL_SCANCODE_7, '7'),
    (SDL_SCANCODE_8, '8'),
    (SDL_SCANCODE_9, '9'),
    (SDL_SCANCODE_PERIOD, '.'),
    (SDL_SCANCODE_COMMA, ','),
    (SDL_SCANCODE_MINUS, '-'),
    (SDL_SCANCODE_SLASH, '/'),
    (SDL_SCANCODE_BACKSLASH, '\\'),
    (SDL_SCANCODE_SEMICOLON, ';'),
    (SDL_SCANCODE_SPACE, ' '),
    (SDL_SCANCODE_APOSTROPHE, '\''),
];

/// One loaded chart, played by the feeder thread.
///
/// Nothing here owns a clock: the feeder advances the transport and publishes
/// the frame it stands on, so a blocked render frame cannot stall the music.
struct Session {
    feeder: Feeder,
    rate: u32,
    /// chart length in seconds, from the last keysound
    duration: f64,
    title: String,
    bpm: f64,
    events: usize,
}

impl Session {
    /// Chart position in seconds, already clamped to the chart's length by the
    /// feeder.
    fn position(&self) -> f64 {
        self.feeder.seconds(self.rate).clamp(0.0, self.duration)
    }
}

pub struct AudioPlayerScreen {
    path: String,
    status: String,
    session: Option<Session>,
    table: Option<Arc<PcmTable>>,
    started: bool,
}

impl Default for AudioPlayerScreen {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioPlayerScreen {
    pub fn new() -> Self {
        // `BMSNT_AUDIO_SCENE=@clipboard` takes the path from the clipboard, which
        // is also how the headless check exercises the paste path
        let default_path = match std::env::var("BMSNT_AUDIO_SCENE") {
            Ok(value) if value.trim() == "@clipboard" => Self::clipboard_path().unwrap_or_default(),
            Ok(value) => value,
            Err(_) => String::new(),
        };
        Self {
            path: default_path,
            status: "type a path to a .bms/.bme/.bml, Enter loads and plays".to_string(),
            session: None,
            table: None,
            started: false,
        }
    }

    /// Clipboard contents with the quotes "Copy as path" adds and any line
    /// breaks removed — the field accepts a path, not a snippet.
    fn clipboard_path() -> Option<String> {
        unsafe {
            let raw = SDL_GetClipboardText();
            if raw.is_null() {
                return None;
            }
            let text = CStr::from_ptr(raw).to_string_lossy().into_owned();
            SDL_free(raw as *mut c_void);
            let cleaned: String = text
                .trim()
                .trim_matches('"')
                .chars()
                .filter(|c| !c.is_control())
                .collect();
            (!cleaned.is_empty()).then_some(cleaned)
        }
    }

    fn load(&mut self) {
        // the device and the chart's clock live on the feeder thread; this side
        // only decodes the chart and hands it over
        let boot = match Feeder::spawn() {
            Ok(boot) => boot,
            Err(e) => {
                self.status = format!("audio engine failed: {e:#}");
                return;
            }
        };
        let path = std::path::Path::new(self.path.trim());
        let song = match BmsSong::load(path, &boot.table) {
            Ok(song) => song,
            Err(e) => {
                println!("audio scene: load failed: {e:#}");
                self.status = format!("load failed: {e:#}");
                return;
            }
        };
        let session = Session {
            rate: boot.info.sample_rate,
            duration: song.chart.last_event_time(),
            title: song.chart.title.clone(),
            bpm: song.chart.bpm,
            events: song.chart.events.len(),
            feeder: boot.feeder,
        };
        self.status = format!(
            "{} · bpm {} · {} events · {} samples",
            session.title,
            session.bpm,
            session.events,
            song.cache.len()
        );
        println!("audio scene: loaded {}", path.display());
        // the feeder starts the chart as soon as it has it
        session.feeder.load(song);
        self.table = Some(boot.table);
        self.session = Some(session);
        self.started = true;
    }

    fn input(&mut self, input: &InputCore) {
        let ctrl = input.key_down(SDL_SCANCODE_LCTRL) || input.key_down(SDL_SCANCODE_RCTRL);
        if ctrl && input.key_pressed(SDL_SCANCODE_V) {
            match Self::clipboard_path() {
                Some(pasted) => {
                    self.path = pasted;
                    self.status = "path pasted · Enter loads and plays".to_string();
                }
                None => self.status = "clipboard is empty".to_string(),
            }
            return;
        }
        if ctrl && input.key_pressed(SDL_SCANCODE_BACKSPACE) {
            self.path.clear();
            self.status = "cleared".to_string();
            return;
        }
        if input.key_pressed(SDL_SCANCODE_BACKSPACE) {
            self.path.pop();
        }
        for (code, ch) in TYPED {
            if input.key_pressed(code) {
                self.path.push(ch);
            }
        }
        if input.key_pressed(SDL_SCANCODE_RETURN) || input.key_pressed(SDL_SCANCODE_KP_ENTER) {
            self.load();
            return;
        }

        let Some(session) = self.session.as_mut() else {
            return;
        };
        let shift = input.key_down(SDL_SCANCODE_LSHIFT) || input.key_down(SDL_SCANCODE_RSHIFT);
        let step = if shift { 5.0 } else { 1.0 };
        let rate = session.rate as f64;
        let position = session.position();
        let duration = session.duration;
        // a bare arrow steps one second, Shift+arrow steps five
        if input.key_pressed(SDL_SCANCODE_LEFT) {
            let target = ((position - step).max(0.0) * rate) as u64;
            session.feeder.seek(target);
        }
        if input.key_pressed(SDL_SCANCODE_RIGHT) {
            let target = ((position + step).min(duration) * rate) as u64;
            session.feeder.seek(target);
        }
    }
}

/// One button of the transport row, in drawing order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Transport {
    Play,
    Pause,
    Stop,
    Forward1,
    Forward5,
    Back1,
    Back5,
    Again,
}

const TRANSPORT: [Transport; 8] = [
    Transport::Play,
    Transport::Pause,
    Transport::Stop,
    Transport::Forward1,
    Transport::Forward5,
    Transport::Back1,
    Transport::Back5,
    Transport::Again,
];

/// 56x56 plates on a 76 px pitch, bottom-left of the game view — the layout
/// the audio player was specified with.
const BUTTON: f32 = 56.0;
const PITCH: f32 = 76.0;
const PLATE: (f32, f32, f32) = (0.36, 0.36, 0.36);
const PLATE_HOVER: (f32, f32, f32) = (0.46, 0.46, 0.46);
const ICON: (f32, f32, f32) = (0.96, 0.96, 0.96);
const TRACK: (f32, f32, f32) = (0.20, 0.20, 0.20);
const PLAYED: (f32, f32, f32) = (
    0xfa as f32 / 255.0,
    0xdd as f32 / 255.0,
    0x72 as f32 / 255.0,
);

/// Right- or left-pointing triangle drawn as a run of vertical bars: the atlas
/// carries no icon sprites and the font is a 5x7 bitmap.
fn triangle(
    sprites: &mut SpriteBatcher,
    centre: (f32, f32),
    size: (f32, f32),
    right: bool,
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    const STEPS: usize = 16;
    let (cx, cy) = centre;
    let (w, h) = size;
    let step = w / STEPS as f32;
    for i in 0..STEPS {
        let t = i as f32 / STEPS as f32;
        let bar = h * (1.0 - t * 0.96);
        let x = if right {
            cx - w * 0.5 + t * w
        } else {
            cx + w * 0.5 - (t + 1.0 / STEPS as f32) * w
        };
        sprites.solid(x, cy - bar * 0.5, step + 0.8, bar, color, res);
    }
}

/// Two stacked chevrons: the "fast forward / rewind" glyph.
fn chevrons(
    sprites: &mut SpriteBatcher,
    centre: (f32, f32),
    size: (f32, f32),
    right: bool,
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    let (cx, cy) = centre;
    let (w, h) = size;
    let half = w * 0.5 - 1.0;
    let dx = w * 0.28;
    triangle(sprites, (cx - dx, cy), (half, h), right, color, res);
    triangle(sprites, (cx + dx, cy), (half, h), right, color, res);
}

fn transport_icon(
    sprites: &mut SpriteBatcher,
    kind: Transport,
    cx: f32,
    cy: f32,
    color: (f32, f32, f32),
    res: (f32, f32),
) {
    match kind {
        Transport::Play => triangle(sprites, (cx + 2.0, cy), (28.0, 30.0), true, color, res),
        Transport::Pause => {
            sprites.solid(cx - 11.0, cy - 12.5, 8.0, 25.0, color, res);
            sprites.solid(cx + 3.0, cy - 12.5, 8.0, 25.0, color, res);
        }
        Transport::Stop => sprites.solid(cx - 15.0, cy - 15.0, 30.0, 30.0, color, res),
        Transport::Forward1 => chevrons(sprites, (cx + 1.0, cy), (27.0, 26.0), true, color, res),
        Transport::Forward5 => {
            chevrons(sprites, (cx - 3.0, cy), (25.0, 26.0), true, color, res);
            sprites.solid(cx + 13.0, cy - 12.0, 5.0, 24.0, color, res);
        }
        Transport::Back1 => chevrons(sprites, (cx - 1.0, cy), (27.0, 26.0), false, color, res),
        Transport::Back5 => {
            sprites.solid(cx - 18.0, cy - 12.0, 5.0, 24.0, color, res);
            chevrons(sprites, (cx + 3.0, cy), (25.0, 26.0), false, color, res);
        }
        Transport::Again => {
            // a ring with a gap at the top right and an arrow head in the gap:
            // "play again from the top"
            let r = 11.5_f32;
            const DOTS: usize = 44;
            for k in 0..DOTS {
                let a = k as f32 / DOTS as f32 * std::f32::consts::TAU;
                // leave room for the head at -45 degrees
                let gap = (a - std::f32::consts::FRAC_PI_4 * 7.0).abs();
                let gap = gap.min(std::f32::consts::TAU - gap);
                if gap < 0.45 {
                    continue;
                }
                sprites.solid(
                    cx + r * a.cos() - 2.2,
                    cy + r * a.sin() - 2.2,
                    4.4,
                    4.4,
                    color,
                    res,
                );
            }
            triangle(sprites, (cx + 5.6, cy - 5.6), (8.0, 9.0), true, color, res);
        }
    }
}

fn inside(r: &Rect, x: f32, y: f32) -> bool {
    x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h
}

impl TestCase for AudioPlayerScreen {
    fn name(&self) -> &'static str {
        "AUDIO PLAYER"
    }

    fn folder(&self) -> &'static str {
        "AUDIO"
    }

    /// no RUN/STOP buttons: the scene is live as soon as it is selected
    fn auto_start(&self) -> bool {
        true
    }

    /// The chart loads when the scene is opened, not when it is constructed: a
    /// scene that nobody is looking at must not make a sound.
    fn activate(&mut self) {
        if self.session.is_none() && !self.path.trim().is_empty() {
            self.load();
        }
    }

    /// Nothing to advance: the feeder owns the transport, so a minimized or
    /// occluded window keeps the chart running without this scene's help.
    fn tick(&mut self) {}

    /// Leaving the scene cuts the sound at once and parks the transport on the
    /// frame the switch happened on — coming back must not resume by itself.
    fn seek_for_test(&mut self) {
        if let Some(session) = self.session.as_mut() {
            // the user's own point: 68 s
            session.feeder.seek((68.0 * session.rate as f64) as u64);
        }
    }

    fn deactivate(&mut self) {
        if let Some(session) = self.session.as_mut() {
            session.feeder.cut();
        }
    }

    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        view: Rect,
        s: f32,
        res: (f32, f32),
        _t: f32,
        input: &InputCore,
        text: &mut Vec<Vertex>,
    ) -> anyhow::Result<()> {
        self.input(input);

        // mouse coordinates arrive in framebuffer pixels; the layout lives in
        // the same design space as `view`
        let (mx, my) = (input.mouse_pos().0 / s, input.mouse_pos().1 / s);
        let clicked = input.mouse_pressed(1);

        let x = view.x + 8.0;
        text.extend(crate::text::build_text(
            "AUDIO PLAYER",
            x,
            view.y + 34.0,
            2.0,
            res.0,
            res.1,
            (0.92, 0.92, 0.92),
        ));
        text.extend(crate::text::build_text(
            "Ctrl+V paste path \u{b7} Enter load+play \u{b7} arrows seek 1s \u{b7} Shift+arrows seek 5s",
            x,
            view.y + 58.0,
            1.0,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        ));

        // button row sits 173 px above the bottom edge, 20 px in from the left
        let row_y = view.y + view.h - 145.6;
        let btns_x = view.x + 20.0;
        let bar_y = view.y + view.h - 69.6;
        let track_w = (view.w - 40.0).max(32.0);

        let (position, duration) = match self.session.as_ref() {
            Some(session) => (session.position(), session.duration.max(0.001)),
            None => (0.0, 1.0),
        };

        let mut action: Option<Transport> = None;
        for (i, kind) in TRANSPORT.iter().enumerate() {
            let bx = btns_x + i as f32 * PITCH;
            let plate = Rect {
                x: bx,
                y: row_y,
                w: BUTTON,
                h: BUTTON,
            };
            let hovered = inside(&plate, mx, my);
            sprites.solid(
                bx,
                row_y,
                BUTTON,
                BUTTON,
                if hovered { PLATE_HOVER } else { PLATE },
                res,
            );
            transport_icon(
                sprites,
                *kind,
                bx + BUTTON * 0.5,
                row_y + BUTTON * 0.5,
                ICON,
                res,
            );
            if clicked && hovered {
                action = Some(*kind);
            }
        }

        // seek track under the row: one flat #333333 slab, 30 px tall, the
        // whole width between the 20 px margins — the playhead is the time
        // stamp below, the slab itself only answers clicks
        sprites.solid(btns_x, bar_y, track_w, 30.0, TRACK, res);
        // the elapsed part is the accent: it reaches the far edge when the chart
        // has played out, and the transport parks there instead of running on
        let progress = ((position / duration).clamp(0.0, 1.0) as f32) * track_w;
        if progress > 0.0 {
            sprites.solid(btns_x, bar_y, progress, 30.0, PLAYED, res);
        }
        if clicked
            && inside(
                &Rect {
                    x: btns_x,
                    y: bar_y,
                    w: track_w,
                    h: 30.0,
                },
                mx,
                my,
            )
        {
            if let Some(session) = self.session.as_mut() {
                let t = ((mx - btns_x) / track_w).clamp(0.0, 1.0) as f64 * session.duration;
                session.feeder.seek((t * session.rate as f64) as u64);
            }
        }

        let stamp = |seconds: f64| {
            let whole = seconds.max(0.0) as u64;
            format!("{:02}:{:02}", whole / 60, whole % 60)
        };
        // the stamps sit one bar height under the track, at the caption's own
        // integer scale: a fractional scale leaves stems of 1 and 2 px inside
        // the same digit, which is exactly the unevenness this fixes
        const STAMP_SCALE: f32 = 2.0;
        text.extend(crate::text::build_text(
            &stamp(position),
            btns_x,
            bar_y + 38.0,
            STAMP_SCALE,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        ));
        let total = stamp(duration);
        // 6 px is the font's advance at scale 1
        let w_total = 6.0 * STAMP_SCALE * total.chars().count() as f32;
        text.extend(crate::text::build_text(
            &total,
            btns_x + track_w - w_total,
            bar_y + 38.0,
            STAMP_SCALE,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        ));

        if let Some(kind) = action {
            if self.session.is_none() {
                // PLAY on an empty field loads the pasted chart and starts it,
                // so Ctrl+V followed by PLAY behaves like Enter
                if kind == Transport::Play {
                    self.load();
                }
            } else if let Some(session) = self.session.as_mut() {
                let rate = session.rate as f64;
                let here = session.position();
                let duration = session.duration;
                match kind {
                    // PLAY continues the track; it never restarts it and does
                    // nothing at all while the track is already running
                    Transport::Play => session.feeder.play(),
                    Transport::Pause => session.feeder.pause(),
                    Transport::Stop => session.feeder.stop(),
                    // PLAY AGAIN is the one action that really rewinds to 0
                    Transport::Again => session.feeder.restart(),
                    Transport::Forward1
                    | Transport::Forward5
                    | Transport::Back1
                    | Transport::Back5 => {
                        let step = match kind {
                            Transport::Forward1 | Transport::Back1 => 1.0,
                            _ => 5.0,
                        };
                        let sign = match kind {
                            Transport::Forward1 | Transport::Forward5 => 1.0,
                            _ => -1.0,
                        };
                        let target = (here + sign * step).clamp(0.0, duration);
                        session.feeder.seek((target * rate) as u64);
                    }
                }
            }
        }
        Ok(())
    }
}
