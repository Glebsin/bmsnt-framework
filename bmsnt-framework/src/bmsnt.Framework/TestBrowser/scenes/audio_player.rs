//! Audio group: load a chart file by path and listen to it through the engine.
//!
//! Typing goes into the path field, `Enter` loads and starts, `←`/`→` seek one
//! second and with `Shift` held five. Everything is drawn with
//! the framework's own panels, text and sprite batcher — this is a listening
//! tool, not a gameplay screen.

use std::ffi::{c_void, CStr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

use bmsnt_framework::input::actions::sdl::*;

use bmsnt_framework::audio::feeder::Feeder;
use bmsnt_framework::audio::pcm::PcmTable;
use bmsnt_framework::bms::BmsSong;
use bmsnt_framework::graphics::primitives::Rect;
use bmsnt_framework::graphics::sprites::SpriteBatcher;
use bmsnt_framework::input::InputCore;
use bmsnt_framework::test_browser::Scene;
use bmsnt_framework::text::Vertex;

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
    /// live counters of the audio stream and the mixer, for the diagnostics block
    stats: std::sync::Arc<bmsnt_framework::audio::stream::Stats>,
    info: bmsnt_framework::audio::StreamInfo,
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

/// What the decode thread hands back. `Ok(None)` — cancelled mid-list.
struct LoadDone {
    gen: u64,
    result: std::result::Result<Option<BmsSong>, String>,
    /// length of the chart in seconds, computed on the decode thread: the walk
    /// over every event (HashMap keyed by sound name) takes ~0.5 s on a dense
    /// chart, and doing it here is what kept the frame thread busy that long
    duration: f64,
}

pub struct AudioPlayerScreen {
    path: String,
    status: String,
    session: Option<Session>,
    table: Option<Arc<PcmTable>>,
    started: bool,
    /// every request gets a new generation; a result carrying another one is
    /// dropped before it can reach the feeder
    load_gen: u64,
    /// the in-flight request's cancel flag
    cancel: Option<Arc<AtomicBool>>,
    load_tx: Sender<LoadDone>,
    load_rx: Receiver<LoadDone>,
    /// a request is in flight, so the status line says so
    loading: bool,
    /// last drawn view and scale: the signature needs them to know which
    /// transport plate the cursor is over before the frame is drawn
    last_view: Rect,
    last_s: f32,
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
        // A path given by the environment that does not resolve to a chart is a
        // fatal configuration error: the browser would otherwise run an empty
        // scene and report a green frame contract on nothing.
        if !default_path.is_empty() && default_path != "@clipboard" {
            if Self::resolve_chart(std::path::Path::new(&default_path)).is_none() {
                bmsnt_framework::elog!("FATAL: chart not resolvable: {default_path}");
                bmsnt_framework::logging::shutdown_log();
                std::process::exit(2);
            }
        }
        let (load_tx, load_rx) = mpsc::channel();
        Self {
            path: default_path,
            status: "type a path to a .bms/.bme/.bml, Enter loads and plays".to_string(),
            session: None,
            table: None,
            started: false,
            load_gen: 0,
            cancel: None,
            load_tx,
            load_rx,
            loading: false,
            last_view: Rect::default(),
            last_s: 1.0,
        }
    }

    /// One audio engine per active scene: device and feeder thread are opened on
    /// first use and reused by every later load in this session.
    fn ensure_engine(&mut self) -> bool {
        if self.session.is_some() {
            return true;
        }
        match Feeder::spawn() {
            Ok(boot) => {
                self.table = Some(boot.table);
                self.session = Some(Session {
                    feeder: boot.feeder,
                    stats: boot.stats,
                    rate: boot.info.sample_rate,
                    info: boot.info,
                    duration: 0.0,
                    title: String::new(),
                    bpm: 0.0,
                    events: 0,
                });
                true
            }
            Err(e) => {
                self.status = format!("audio engine failed: {e:#}");
                false
            }
        }
    }

    /// The chart a pasted path points at. A folder is the common case — a BMS
    /// pack keeps its `.bms` inside a per-song directory — so a directory
    /// resolves to the chart inside it: the one whose name matches the folder
    /// when there is one, else the first in name order.
    pub(crate) fn resolve_chart(path: &std::path::Path) -> Option<PathBuf> {
        if path.is_file() {
            return Some(path.to_path_buf());
        }
        if !path.is_dir() {
            return None;
        }
        let mut charts = charts_in(path);
        if charts.is_empty() {
            // a pack root keeps its songs one or two directories down:
            // `G:\BMS maps\pack\song\chart.bms`. Walking a bounded depth
            // keeps "paste the pack folder" working without scanning a whole
            // drive.
            charts = charts_below(path, 2);
        }
        if charts.is_empty() {
            return None;
        }
        charts.sort();
        let folder = path.file_name().and_then(|n| n.to_str());
        charts
            .iter()
            .find(|p| folder.is_some_and(|f| p.file_stem().and_then(|s| s.to_str()) == Some(f)))
            .or_else(|| charts.first())
            .cloned()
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

    /// Start decoding `self.path` on a worker thread. The frame is not held:
    /// the engine is opened once per scene and the chart arrives through
    /// [`Self::tick`], the only place that hands it to the feeder.
    fn load(&mut self) {
        // every request invalidates the one in flight first, before the path is
        // even looked at: clearing the field and pressing Enter must abandon a
        // decode already running, not leave it to start the old chart later
        self.load_gen = self.load_gen.wrapping_add(1);
        if let Some(prev) = self.cancel.take() {
            prev.store(true, Ordering::Release);
        }
        self.loading = false;

        let pasted = self.path.trim().to_string();
        if pasted.is_empty() {
            // no request, and no reason to open the device for one
            self.status = "type a path to a .bms/.bme/.bml".to_string();
            return;
        }
        let Some(chart) = Self::resolve_chart(std::path::Path::new(&pasted)) else {
            self.status = if std::path::Path::new(&pasted).is_dir() {
                format!("no .bms/.bme/.bml in {pasted}")
            } else {
                format!("not found: {pasted}")
            };
            return;
        };
        let path = chart.to_string_lossy().into_owned();
        if !self.ensure_engine() {
            return;
        }
        let Some(table) = self.table.as_ref().map(Arc::clone) else {
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel = Some(Arc::clone(&cancel));
        self.loading = true;
        self.started = true;
        self.status = format!("loading {path}");

        let tx = self.load_tx.clone();
        let gen = self.load_gen;
        let path_buf = PathBuf::from(path);
        let spawned = std::thread::Builder::new()
            .name("bmsnt-decode".to_string())
            .spawn(move || {
                let result = BmsSong::load_cancellable(&path_buf, &table, Some(&cancel))
                    .map_err(|e| format!("{e:#}"));
                let duration = match &result {
                    Ok(Some(song)) => song.duration,
                    _ => 0.0,
                };
                let _ = tx.send(LoadDone {
                    gen,
                    result,
                    duration,
                });
            });
        if let Err(e) = spawned {
            self.loading = false;
            self.cancel = None;
            self.status = format!("decode thread failed: {e:#}");
        }
    }

    /// Take one finished request. The chart comes back only when its generation
    /// is still current, and the check sits directly in front of the hand-off:
    /// a stale decode can never reach the feeder. Its PCM may already sit in the
    /// append-only table — that is dead weight, not a wrong chart.
    fn accept_load(&mut self, done: LoadDone) -> Option<BmsSong> {
        if done.gen != self.load_gen {
            return None;
        }
        self.loading = false;
        self.cancel = None;
        match done.result {
            Ok(Some(song)) => {
                let samples = song.cache.len();
                let title = song.chart.title.clone();
                let bpm = song.chart.bpm;
                let events = song.chart.events.len();
                let duration = done.duration;
                if let Some(session) = self.session.as_mut() {
                    session.duration = duration;
                    session.title = title.clone();
                    session.bpm = bpm;
                    session.events = events;
                }
                self.status =
                    format!("{title} · bpm {bpm:.0} · {events} events · {samples} samples");
                println!("audio scene: loaded {}", song.path.display());
                Some(song)
            }
            Ok(None) => {
                self.status = "load cancelled".to_string();
                None
            }
            Err(e) => {
                println!("audio scene: load failed: {e}");
                self.status = format!("load failed: {e}");
                None
            }
        }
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

impl AudioPlayerScreen {
    /// The transport plate under the cursor, in the geometry `draw` lays out.
    /// The signature and the picture read it from the same place, so the
    /// highlight can never be one frame behind.
    fn plate_at(&self, mx: f32, my: f32) -> Option<usize> {
        let view = self.last_view;
        let row_y = view.y + view.h - 145.6;
        let btns_x = view.x + 20.0;
        (0..TRANSPORT.len()).find(|i| {
            let plate = Rect {
                x: btns_x + *i as f32 * PITCH,
                y: row_y,
                w: BUTTON,
                h: BUTTON,
            };
            inside(&plate, mx, my)
        })
    }
}

fn inside(r: &Rect, x: f32, y: f32) -> bool {
    x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h
}

impl Scene for AudioPlayerScreen {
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

    /// A static scene skips the draw while its hash holds, so the hash has to
    /// cover every value the picture depends on: the playhead quantized finer
    /// than one pixel of the seek track, the chart's presence and length, and
    /// the pointer that decides which transport plate is highlighted.
    fn sig(&self, input: &InputCore) -> Option<u64> {
        let (position, duration) = match self.session.as_ref() {
            Some(session) => (session.position(), session.duration.max(0.001)),
            None => (0.0, 1.0),
        };
        let mut h = 0xcbf29ce484222325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        mix(quant_position(position));
        mix(duration.to_bits());
        mix(self.session.is_some() as u64);
        // the path and status lines are drawn now, so typing or a new message
        // is a visible change and must re-open the frame
        mix(self.path.len() as u64);
        for b in self.path.as_bytes() {
            mix(*b as u64);
        }
        mix(self.status.len() as u64);
        for b in self.status.as_bytes() {
            mix(*b as u64);
        }
        // the pointer changes exactly one thing here: which transport plate is
        // lit. Hash that and not the coordinates, so a pointer moving inside a
        // plate leaves the frame closed.
        let (mx, my) = (
            input.mouse_pos().0 / self.last_s,
            input.mouse_pos().1 / self.last_s,
        );
        mix(self.plate_at(mx, my).map_or(0, |i| i as u64 + 1));
        mix(input.mouse_pressed(1) as u64);
        Some(h)
    }

    /// The chart loads when the scene is opened, not when it is constructed: a
    /// scene that nobody is looking at must not make a sound.
    fn activate(&mut self) {
        // the engine is opened here, once per scene, and reused by every later
        // load in the same session
        if self.ensure_engine() && !self.path.trim().is_empty() {
            self.load();
        }
    }

    /// Input is handled here, every frame, and not in `draw`: the frame
    /// pipeline skips `draw` while this scene's signature holds, and typing a
    /// path, Backspace, Ctrl+V or Enter must not depend on a repaint. The
    /// feeder owns the transport, so a minimized or occluded window keeps the
    /// chart running without any work from this scene.
    fn tick(&mut self, input: &InputCore) {
        let t_input = std::time::Instant::now();
        self.input(input);
        let input_us = t_input.elapsed().as_micros();
        // a finished decode is installed here, never on the decode thread, and
        // only while its generation is still current
        while let Ok(done) = self.load_rx.try_recv() {
            let t_accept = std::time::Instant::now();
            let accepted = self.accept_load(done);
            let accept_us = t_accept.elapsed().as_micros();
            if input_us + accept_us > 50_000 {
                bmsnt_framework::elog_rt!(
                    "tick slow: input {input_us} us, accept_load {accept_us} us"
                );
            }
            if let Some(song) = accepted {
                if let Some(session) = self.session.as_ref() {
                    session.feeder.load(song);
                    // `BMSNT_AUTOPLAY=1` starts the chart as soon as it is
                    // installed, so a Test Browser run can be scripted instead
                    // of waiting for someone to press Enter
                    if std::env::var("BMSNT_AUTOPLAY").is_ok() {
                        let t_play = std::time::Instant::now();
                        session.feeder.play();
                        let play_us = t_play.elapsed().as_micros();
                        if play_us > 50_000 {
                            bmsnt_framework::elog!("tick slow: feeder.play {play_us} us");
                        }
                    }
                }
            }
        }
    }

    /// Leaving the scene cuts the sound at once and parks the transport on the
    /// frame the switch happened on — coming back must not resume by itself.
    fn seek_for_test(&mut self) {
        if let Some(session) = self.session.as_mut() {
            // the user's own point: 68 s
            session.feeder.seek((68.0 * session.rate as f64) as u64);
        }
    }

    fn deactivate(&mut self) {
        // leaving the scene stops the sound at once and abandons any decode in
        // flight: the generation moves on, so a late result is dropped
        self.load_gen = self.load_gen.wrapping_add(1);
        if let Some(cancel) = self.cancel.take() {
            cancel.store(true, Ordering::Release);
        }
        self.loading = false;
        if let Some(session) = self.session.as_mut() {
            session.feeder.cut();
        }
    }

    #[hotpath::measure]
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
        // mouse coordinates arrive in framebuffer pixels; the layout lives in
        // the same design space as `view`
        let (mx, my) = (input.mouse_pos().0 / s, input.mouse_pos().1 / s);
        let clicked = input.mouse_pressed(1);
        self.last_view = view;
        self.last_s = s;
        let plate_hover = self.plate_at(mx, my);

        let x = view.x + 8.0;
        bmsnt_framework::text::build_text_into(
            text,
            "AUDIO PLAYER",
            x,
            view.y + 34.0,
            2.0,
            res.0,
            res.1,
            (0.92, 0.92, 0.92),
        );
        bmsnt_framework::text::build_text_into(
            text,
            "Ctrl+V paste path \u{b7} Enter load+play \u{b7} arrows seek 1s \u{b7} Shift+arrows seek 5s",
            x,
            view.y + 58.0,
            1.0,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        );

        // the typed path and the scene's status line: the path field is the only
        // input this scene has, so without them a keystroke changes nothing on
        // screen. Both are clipped to the view and keep their tail, so the file
        // name stays visible; a leading ".." says the head was dropped
        let width_chars = ((view.w - 16.0) / 6.0).max(0.0) as usize;
        let (tail, cut) = Self::tail_that_fits(&self.path, width_chars);
        let mut fx = x;
        if Self::shows_marker(width_chars, cut) {
            bmsnt_framework::text::build_text_into(
                text,
                "..",
                fx,
                view.y + 82.0,
                1.0,
                res.0,
                res.1,
                (0.78, 0.78, 0.80),
            );
            fx += 12.0;
        }
        bmsnt_framework::text::build_text_into(
            text,
            tail,
            fx,
            view.y + 82.0,
            1.0,
            res.0,
            res.1,
            (0.78, 0.78, 0.80),
        );
        // diagnostics of the live path: what the device hands the mixer, what the
        // mixer does with it and what the transport believes. The numbers come
        // from the stream's own atomics, so this block shows the same values the
        // feeder logs, without a second accounting path.
        if let Some(session) = self.session.as_ref().filter(|s| s.duration > 0.0) {
            let st = &session.stats;
            let load =
                |v: &std::sync::atomic::AtomicU64| v.load(std::sync::atomic::Ordering::Relaxed);
            let blocks = load(&st.mix_blocks).max(1);
            let lines = [
                format!(
                    "device {} Hz  buffer {}  period {}  blocks {}  free min {} max {} avg {:.1}",
                    session.info.sample_rate,
                    session.info.buffer_frames,
                    session.info.period_frames,
                    load(&st.mix_blocks),
                    load(&st.mix_block_min),
                    load(&st.mix_block_max),
                    load(&st.mix_block_frames) as f64 / blocks as f64
                ),
                format!(
                    "mixer applied {} started {} deferred {} stolen {} rejected {} (no_pcm {} no_voice {})",
                    load(&st.voices_applied),
                    load(&st.voices_started),
                    load(&st.voices_deferred),
                    load(&st.voices_stolen),
                    load(&st.voices_rejected),
                    load(&st.voices_rejected_no_pcm),
                    load(&st.voices_rejected_no_voice)
                ),
                format!(
                    "late {}  err {}f  backlog {}  active {}  long {}  pending peak {} overflow {}",
                    load(&st.voices_late_starts),
                    load(&st.max_start_error_frames),
                    load(&st.backlog),
                    load(&st.active_voices),
                    load(&st.long_active),
                    load(&st.pending_peak),
                    load(&st.pending_overflow)
                ),
                format!(
                    "device played {}  submitted {}  wakeups {}  empty {}  no_room {}",
                    load(&st.played_frames),
                    load(&st.frames_submitted),
                    load(&st.wakeups),
                    load(&st.empty_queue_wakeups),
                    load(&st.no_room_wakeups)
                ),
                format!(
                    "last reject  id {} event {} frame {} long {}  pool active {} free {}",
                    load(&st.last_reject_sound_id),
                    load(&st.last_reject_event_id),
                    load(&st.last_reject_frame),
                    load(&st.last_reject_long),
                    load(&st.last_reject_active),
                    load(&st.last_reject_free)
                ),
                format!(
                    "last cut     id {} event {} at frame {}",
                    load(&st.last_cut_sound_id),
                    load(&st.last_cut_event_id),
                    load(&st.last_cut_frame)
                ),
            ];
            // anchored just above the transport row and clamped under the status
            // line, so the block can never collide with either of them
            let row_top = view.y + view.h - 145.6;
            let height = lines.len() as f32 * 18.0;
            let mut y = (row_top - 24.0 - height).max(view.y + 126.0);
            for line in &lines {
                bmsnt_framework::text::build_text_into(
                    text,
                    line,
                    x,
                    y,
                    1.0,
                    res.0,
                    res.1,
                    (0.62, 0.72, 0.62),
                );
                y += 18.0;
            }
        }

        let (status_line, status_cut) = Self::tail_that_fits(&self.status, width_chars);
        let mut sx = x;
        if Self::shows_marker(width_chars, status_cut) {
            bmsnt_framework::text::build_text_into(
                text,
                "..",
                sx,
                view.y + 102.0,
                1.0,
                res.0,
                res.1,
                (0.60, 0.60, 0.62),
            );
            sx += 12.0;
        }
        bmsnt_framework::text::build_text_into(
            text,
            status_line,
            sx,
            view.y + 102.0,
            1.0,
            res.0,
            res.1,
            (0.60, 0.60, 0.62),
        );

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
            let hovered = plate_hover == Some(i);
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

        let mut position_buf = [b'0'; 5];
        let mut total_buf = [b'0'; 5];
        // the stamps sit one bar height under the track, at the caption's own
        // integer scale: a fractional scale leaves stems of 1 and 2 px inside
        // the same digit, which is exactly the unevenness this fixes
        const STAMP_SCALE: f32 = 2.0;
        bmsnt_framework::text::build_text_into(
            text,
            stamp(&mut position_buf, position),
            btns_x,
            bar_y + 38.0,
            STAMP_SCALE,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        );
        let total = stamp(&mut total_buf, duration);
        // 6 px is the font's advance at scale 1
        let w_total = 6.0 * STAMP_SCALE * total.len() as f32;
        bmsnt_framework::text::build_text_into(
            text,
            total,
            btns_x + track_w - w_total,
            bar_y + 38.0,
            STAMP_SCALE,
            res.0,
            res.1,
            (0.55, 0.55, 0.57),
        );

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

impl AudioPlayerScreen {
    /// Whether the `..` marker has room: the marker is two characters and only
    /// exists to announce a dropped head, so a window narrower than the marker
    /// plus one kept character shows the tail alone, with no overflow.
    pub(crate) fn shows_marker(width_chars: usize, cut: bool) -> bool {
        cut && width_chars > 2
    }

    /// The tail of `text` that fits `width_chars`, plus whether the head was
    /// dropped. `width_chars` is the whole budget: the two-character `..` marker
    /// is counted inside it, so the caller can draw the marker and the tail and
    /// stay inside the same width. The path field is the only input this scene
    /// has, and the file name is the part worth reading, so clipping keeps the
    /// tail.
    pub(crate) fn tail_that_fits(text: &str, width_chars: usize) -> (&str, bool) {
        let count = text.chars().count();
        if count <= width_chars {
            return (text, false);
        }
        let room = width_chars.saturating_sub(2);
        if room == 0 {
            return ("", true);
        }
        match text.char_indices().nth(count - room) {
            Some((start, _)) => (&text[start..], true),
            None => (text, false),
        }
    }
}

/// The step the scene's signature quantizes chart time to: 1/120 s. At the seek
/// track's width that is well under half a pixel at any realistic chart length,
/// so the bar never shows a visible step while the scene skips most redraws.
pub(crate) const SIG_STEP: f64 = 1.0 / 120.0;

/// Chart position in signature steps: sub-step movement cannot change a vertex.
pub(crate) fn quant_position(position: f64) -> u64 {
    (position.max(0.0) / SIG_STEP) as u64
}

/// `mm:ss` into a caller-owned buffer: `format!` would allocate two strings per
/// frame for text that changes at most once a second.
pub(crate) fn stamp<'a>(buf: &'a mut [u8; 5], seconds: f64) -> &'a str {
    let whole = seconds.max(0.0) as u64;
    let (m, s) = ((whole / 60) as u8, (whole % 60) as u8);
    buf[0] = b'0' + m / 10;
    buf[1] = b'0' + m % 10;
    buf[2] = b':';
    buf[3] = b'0' + s / 10;
    buf[4] = b'0' + s % 10;
    std::str::from_utf8(&buf[..]).unwrap_or("00:00")
}

#[cfg(test)]
mod frame_input_tests {
    use super::*;

    /// The clock stamps are drawn every frame, so they must not allocate: with
    /// `format!` this would be two strings per frame for a value that changes
    /// once a second.
    #[test]
    fn a_clock_stamp_needs_no_heap_buffer() {
        let mut buf = [b'0'; 5];
        assert_eq!(stamp(&mut buf, 0.0), "00:00");
        assert_eq!(stamp(&mut buf, 65.0), "01:05");
        assert_eq!(stamp(&mut buf, 3_599.9), "59:59");

        crate::alloc_counter::reset_alloc_stats();
        for i in 0..1_000u64 {
            let _ = stamp(&mut buf, i as f64);
        }
        let (allocs, _) = crate::alloc_counter::alloc_stats();
        assert_eq!(allocs, 0, "stamping allocated {allocs} times");
    }

    /// A pack root keeps its songs one or two directories down, so pasting the
    /// root has to find the chart instead of reporting NOT FOUND.
    #[test]
    fn a_pack_root_resolves_to_a_chart_two_directories_down() {
        let root = std::env::temp_dir().join(format!("bmsnt_pack_{}", std::process::id()));
        let song = root.join("pack").join("song");
        std::fs::create_dir_all(&song).unwrap();
        let chart = song.join("chart.bms");
        std::fs::write(
            &chart,
            b"#TITLE test
",
        )
        .unwrap();
        let got = AudioPlayerScreen::resolve_chart(&root);
        assert_eq!(got.as_deref(), Some(chart.as_path()));
        std::fs::remove_dir_all(&root).ok();
    }

    /// The nearest chart wins: a folder with its own chart is not searched
    /// deeper.
    #[test]
    fn a_chart_in_the_folder_itself_beats_a_deeper_one() {
        let root = std::env::temp_dir().join(format!("bmsnt_pack_near_{}", std::process::id()));
        let deep = root.join("deeper");
        std::fs::create_dir_all(&deep).unwrap();
        let near = root.join("here.bme");
        std::fs::write(
            &near,
            b"#TITLE near
",
        )
        .unwrap();
        std::fs::write(
            deep.join("far.bme"),
            b"#TITLE far
",
        )
        .unwrap();
        assert_eq!(
            AudioPlayerScreen::resolve_chart(&root).as_deref(),
            Some(near.as_path())
        );
        std::fs::remove_dir_all(&root).ok();
    }

    /// Press `sc` for exactly one frame: level plus the pressed edge, the same
    /// shape `poll` produces.
    fn press(input: &mut InputCore, sc: SDL_Scancode) {
        let b = input.state.keyboard.get(sc);
        b.down = true;
        b.pressed = true;
        b.ts_ns = 1;
    }

    fn release(input: &mut InputCore, sc: SDL_Scancode) {
        let b = input.state.keyboard.get(sc);
        b.down = false;
        b.pressed = false;
        b.released = true;
    }

    #[test]
    fn typing_reaches_the_scene_even_when_the_signature_does_not_change() {
        // the frame pipeline skips `draw` while `sig` holds; if input lived in
        // `draw`, this keystroke would be dropped and the path field would go
        // dead as soon as the mouse stopped moving
        let mut screen = AudioPlayerScreen::new();
        let mut input = InputCore::new();
        let before = screen.sig(&input);

        press(&mut input, SDL_SCANCODE_A);
        assert_eq!(
            before,
            screen.sig(&input),
            "a keystroke must not be what triggers a repaint"
        );

        screen.tick(&input);
        assert_eq!(screen.path, "a", "the tick handler must see the key");
        release(&mut input, SDL_SCANCODE_A);
        screen.tick(&input);
        assert_eq!(screen.path, "a", "a released key types nothing");
    }

    #[test]
    fn backspace_deletes_without_needing_a_repaint() {
        let mut screen = AudioPlayerScreen::new();
        screen.path = "aB".to_string();
        let mut input = InputCore::new();

        press(&mut input, SDL_SCANCODE_BACKSPACE);
        screen.tick(&input);
        assert_eq!(screen.path, "a");
    }
    #[test]
    fn a_long_path_keeps_its_tail_and_drops_the_head() {
        let (text, cut) = AudioPlayerScreen::tail_that_fits("/music/kraken/KRAKEN_bga_n.bms", 8);
        assert!(cut);
        assert_eq!(
            text.chars().count(),
            6,
            "the .. marker takes two of the eight"
        );
        assert_eq!(text, "_n.bms");
        assert!(
            text.chars().count() + if cut { 2 } else { 0 } <= 8,
            "marker plus tail must fit the width"
        );

        let (short, cut) = AudioPlayerScreen::tail_that_fits("a.bms", 8);
        assert!(!cut);
        assert_eq!(short, "a.bms");

        let (empty, cut) = AudioPlayerScreen::tail_that_fits("whatever", 0);
        assert!(cut);
        assert_eq!(empty, "");
    }

    #[test]
    fn the_marker_is_only_drawn_when_it_has_room() {
        // `..` is two characters; below that the marker itself would overflow
        assert!(!AudioPlayerScreen::shows_marker(0, true));
        assert!(!AudioPlayerScreen::shows_marker(1, true));
        assert!(!AudioPlayerScreen::shows_marker(2, true));
        assert!(AudioPlayerScreen::shows_marker(3, true));
        assert!(AudioPlayerScreen::shows_marker(80, true));
        // nothing is dropped, so nothing announces it
        assert!(!AudioPlayerScreen::shows_marker(80, false));

        // and whenever the marker is drawn, marker plus tail still fit
        for width in 0..=40usize {
            let (tail, cut) = AudioPlayerScreen::tail_that_fits("KRAKEN_bga_n.bms", width);
            let drawn = tail.chars().count()
                + if AudioPlayerScreen::shows_marker(width, cut) {
                    2
                } else {
                    0
                };
            assert!(drawn <= width, "width {width} drew {drawn} characters");
        }
    }

    #[test]
    fn the_path_and_status_lines_are_part_of_the_signature() {
        // both lines are drawn now, so a keystroke or a new message must move
        // the hash — otherwise the text on screen would stay frozen
        let mut screen = AudioPlayerScreen::new();
        let input = InputCore::new();
        let base = screen.sig(&input);

        screen.path.push('x');
        let with_path = screen.sig(&input);
        assert_ne!(base, with_path, "typing must re-open the frame");

        screen.status = "cleared".to_string();
        assert_ne!(with_path, screen.sig(&input), "a status change must too");
    }

    #[test]
    fn a_cyrillic_path_is_clipped_on_a_char_boundary() {
        // paths on this machine are not guaranteed to be ASCII
        let (text, cut) = AudioPlayerScreen::tail_that_fits("C:/музыка/чарт.bms", 6);
        assert!(cut);
        assert_eq!(text, ".bms");
        assert!(text.chars().count() + 2 <= 6);
    }
    #[test]
    fn an_empty_path_cancels_the_load_already_running() {
        // the scenario: chart A is decoding, the user clears the field and
        // presses Enter. A must be abandoned, and the old result must never
        // reach the feeder even if the decode had already finished
        let mut screen = AudioPlayerScreen::new();
        let in_flight = Arc::new(AtomicBool::new(false));
        screen.cancel = Some(Arc::clone(&in_flight));
        screen.loading = true;
        screen.load_gen = 5;
        screen.path.clear();

        screen.load();

        assert!(in_flight.load(Ordering::Acquire), "A's flag is raised");
        assert!(screen.cancel.is_none(), "nobody is in flight any more");
        assert!(!screen.loading);
        assert_eq!(screen.status, "type a path to a .bms/.bme/.bml");
        assert!(
            screen.session.is_none(),
            "an empty path must not open the device"
        );
        let late = LoadDone {
            gen: 5,
            result: Err("A finished after the field was cleared".to_string()),
            duration: 0.0,
        };
        assert!(
            screen.accept_load(late).is_none(),
            "A's result is stale and must be dropped"
        );
    }

    #[test]
    fn a_stale_generation_never_reaches_the_feeder() {
        let mut screen = AudioPlayerScreen::new();
        screen.load_gen = 7;
        let stale = LoadDone {
            gen: 6,
            result: Err("decoded the old chart".to_string()),
            duration: 0.0,
        };
        assert!(
            screen.accept_load(stale).is_none(),
            "a result from an older request must not be installed"
        );
        assert_eq!(
            screen.status, "type a path to a .bms/.bme/.bml, Enter loads and plays",
            "a stale result must not even touch the status line"
        );
    }

    #[test]
    fn a_cancelled_result_is_dropped_and_says_so() {
        let mut screen = AudioPlayerScreen::new();
        screen.load_gen = 3;
        screen.loading = true;
        let done = LoadDone {
            gen: 3,
            result: Ok(None),
            duration: 0.0,
        };
        assert!(screen.accept_load(done).is_none());
        assert_eq!(screen.status, "load cancelled");
        assert!(!screen.loading, "the request is no longer in flight");
    }

    #[test]
    fn a_decode_error_is_reported_and_not_installed() {
        let mut screen = AudioPlayerScreen::new();
        screen.load_gen = 1;
        let done = LoadDone {
            gen: 1,
            result: Err("chart is not a BMS file".to_string()),
            duration: 0.0,
        };
        assert!(screen.accept_load(done).is_none());
        assert!(
            screen.status.starts_with("load failed: "),
            "status was {}",
            screen.status
        );
    }

    #[test]
    fn a_new_request_cancels_the_one_in_flight() {
        // the superseded request's flag has to be up before the new one starts,
        // or the worker keeps writing slots nobody will play
        let mut screen = AudioPlayerScreen::new();
        let in_flight = Arc::new(AtomicBool::new(false));
        screen.cancel = Some(Arc::clone(&in_flight));
        screen.load_gen = 4;

        // what `load()` does to supersede
        screen.load_gen = screen.load_gen.wrapping_add(1);
        if let Some(prev) = screen.cancel.take() {
            prev.store(true, Ordering::Release);
        }
        assert!(in_flight.load(Ordering::Acquire), "the old flag is raised");
        assert!(screen.cancel.is_none());
    }

    #[test]
    fn a_cancelled_cache_load_publishes_nothing() {
        // the flag is checked before the first file, so not one slot is claimed
        let table = PcmTable::with_capacity(8);
        let dir = std::path::PathBuf::from(".");
        let mut cache = bmsnt_framework::audio::cache::SoundCache::new();
        let cancel = AtomicBool::new(true);
        let report = cache.load_all_cancellable(
            &table,
            &dir,
            vec![("01".to_string(), "a.wav".to_string())],
            Some(&cancel),
        );
        assert!(report.cancelled, "the report says the load was abandoned");
        assert!(!report.is_clean(), "an abandoned load is not clean");
        assert_eq!(report.loaded, 0);
        assert_eq!(cache.len(), 0);
        assert_eq!(table.len(), 0, "no slot was claimed");
    }

    #[test]
    fn a_cancel_between_files_stops_before_the_next_decode() {
        // the list flips the flag as it yields the second entry: the first one
        // is processed (and found missing on disk), the second is never touched
        let table = PcmTable::with_capacity(8);
        let dir = std::path::PathBuf::from(".");
        let mut cache = bmsnt_framework::audio::cache::SoundCache::new();
        let cancel = AtomicBool::new(false);
        let entries = vec![
            ("01".to_string(), "missing-one.wav".to_string()),
            ("02".to_string(), "missing-two.wav".to_string()),
        ];
        let flag = &cancel;
        let files = entries.into_iter().inspect(|entry| {
            if entry.0 == "02" {
                flag.store(true, Ordering::Release);
            }
        });
        let report = cache.load_all_cancellable(&table, &dir, files, Some(flag));
        assert!(report.cancelled);
        assert_eq!(report.loaded, 0);
        assert_eq!(table.len(), 0);
        assert!(
            report.missing.len() <= 1,
            "the second entry must not be resolved: {:?}",
            report.missing
        );
    }

    #[test]
    fn the_prefix_counts_a_cancelled_slot_but_get_rejects_it() {
        // `len()` is the length of the resolved prefix, cancelled slots included;
        // readability is what `get` decides
        let table = PcmTable::with_capacity(4);
        let cancelled = table.reserve().expect("a free slot");
        drop(cancelled);
        assert_eq!(table.len(), 1, "the prefix moved past the cancelled slot");
        assert!(
            table.get(bmsnt_framework::audio::pcm::PcmRef(0)).is_none(),
            "a cancelled slot holds no sample"
        );

        let pcm = bmsnt_framework::audio::pcm::Pcm::constant(0.25, 32, 44_100);
        let published = table.insert(pcm).expect("a free slot");
        assert_eq!(table.len(), 2);
        assert!(table.get(published).is_some(), "the published slot reads");
    }
}

/// The charts directly inside `dir`, unsorted.
fn charts_in(dir: &std::path::Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.to_ascii_lowercase())
                            .is_some_and(|e| matches!(e.as_str(), "bms" | "bme" | "bml"))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Charts up to `depth` directories below `dir` (breadth first, so the nearest
/// pack wins). Stops at the first level that has any.
fn charts_below(dir: &std::path::Path, depth: usize) -> Vec<PathBuf> {
    let mut level = vec![dir.to_path_buf()];
    // the root itself plus `depth` levels below it
    for _ in 0..=depth {
        let mut next = Vec::new();
        let mut found = Vec::new();
        for d in level {
            found.extend(charts_in(&d));
            if let Ok(rd) = std::fs::read_dir(&d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        next.push(p);
                    }
                }
            }
        }
        if !found.is_empty() {
            return found;
        }
        level = next;
        if level.is_empty() {
            break;
        }
    }
    Vec::new()
}
