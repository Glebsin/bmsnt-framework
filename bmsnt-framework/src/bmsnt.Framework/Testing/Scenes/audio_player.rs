//! Audio group: load a chart file by path and listen to it through the engine.
//!
//! Typing goes into the path field, `Enter` loads and starts, `F5` toggles
//! play/pause, `F6` stops, `←`/`→` seek five seconds. Everything is drawn with
//! the framework's own panels, text and sprite batcher — this is a listening
//! tool, not a gameplay screen.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use sdl3_sys::everything::*;

use crate::audio::playback::{Now, Playback, Silence, State};
use crate::audio::stream::Stats;
use crate::audio::Engine;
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

/// One loaded chart and the transport that plays it.
struct Session {
    engine: Engine,
    playback: Playback,
    stats: Arc<Stats>,
    rate: u32,
    title: String,
    bpm: f64,
    events: usize,
    /// chart length in seconds, from the last keysound
    duration: f64,
}

impl Session {
    fn now(&self) -> Now {
        let snap = self.stats.snapshot();
        Now {
            played: snap.played,
            head: snap.head,
            silence: Silence {
                count: snap.silence_count,
                from_head: snap.silence_from,
            },
        }
    }

    /// Chart position in seconds, negative during the preroll.
    fn position(&self) -> f64 {
        self.playback.chart_seconds(self.now().played)
    }

    fn tick(&mut self) {
        let now = self.now();
        self.playback.advance(now);
        self.playback.pump(&mut self.engine, now);
        // the chart is over: park the transport so the position stops running
        // past the end and seek has something to be relative to
        if self.playback.state() == State::Playing && self.position() > self.duration + 0.5 {
            self.playback.stop(&mut self.engine, now);
        }
    }
}

pub struct AudioPlayerScreen {
    path: String,
    status: String,
    session: Option<Session>,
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
        let mut screen = Self {
            path: default_path,
            status: "type a path to a .bms/.bme/.bml, Enter loads and plays".to_string(),
            session: None,
            started: false,
        };
        // `BMSNT_AUDIO_SCENE=<path>` loads and plays immediately, for headless
        // checks and screenshots
        if !screen.path.trim().is_empty() {
            screen.load();
        }
        screen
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
        // no COM apartment here: the audio thread initialises its own, and the
        // process already has COM set up for the renderer
        let engine = match Engine::start() {
            Ok(engine) => engine,
            Err(e) => {
                self.status = format!("audio engine failed: {e:#}");
                return;
            }
        };
        let rate = engine.info.sample_rate;
        let stats = match engine.stats() {
            Some(stats) => stats,
            None => {
                self.status = "audio stream is not running".to_string();
                return;
            }
        };

        let path = std::path::Path::new(self.path.trim());
        let song = match BmsSong::load(path, engine.table()) {
            Ok(song) => song,
            Err(e) => {
                println!("audio scene: load failed: {e:#}");
                self.status = format!("load failed: {e:#}");
                return;
            }
        };

        let mut playback = Playback::new(rate);
        playback.set_period(engine.info.period_frames as u64);
        playback.load(&song);
        playback.start(Now {
            played: stats.snapshot().played,
            head: stats.snapshot().head,
            silence: Silence::default(),
        });

        self.status = format!(
            "{} · bpm {} · {} events · {} samples",
            song.chart.title,
            song.chart.bpm,
            song.chart.events.len(),
            song.cache.len()
        );
        println!("audio scene: loaded {}", path.display());
        self.session = Some(Session {
            engine,
            playback,
            stats,
            rate,
            title: song.chart.title.clone(),
            bpm: song.chart.bpm,
            events: song.chart.events.len(),
            duration: song.chart.last_event_time(),
        });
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
        let now = session.now();
        if input.key_pressed(SDL_SCANCODE_F5) {
            match session.playback.state() {
                State::Playing => {
                    session.playback.pause(&mut session.engine, now);
                }
                State::Paused => session.playback.resume(now),
                _ => session.playback.start(now),
            }
        }
        if input.key_pressed(SDL_SCANCODE_F6) {
            session.playback.stop(&mut session.engine, now);
        }
        // seek only exists while the chart runs, and never past its end
        let can_seek = matches!(session.playback.state(), State::Playing | State::Paused);
        let rate = session.rate as f64;
        let position = session.position();
        let duration = session.duration;
        if can_seek && input.key_pressed(SDL_SCANCODE_LEFT) {
            let target = ((position - 5.0).max(0.0) * rate) as u64;
            session.playback.seek(&mut session.engine, now, target);
        }
        if can_seek && input.key_pressed(SDL_SCANCODE_RIGHT) {
            let target = ((position + 5.0).min(duration) * rate) as u64;
            session.playback.seek(&mut session.engine, now, target);
        }
    }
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

    fn draw(
        &mut self,
        sprites: &mut SpriteBatcher,
        view: Rect,
        _s: f32,
        res: (f32, f32),
        _t: f32,
        input: &InputCore,
        text: &mut Vec<Vertex>,
    ) -> anyhow::Result<()> {
        self.input(input);
        if let Some(session) = self.session.as_mut() {
            session.tick();
        }

        let x = view.x + 24.0;
        let mut y = view.y + 28.0;
        // a free function keeps `y` out of a closure borrow
        fn line(
            text_out: &mut Vec<Vertex>,
            y: &mut f32,
            x: f32,
            res: (f32, f32),
            s: &str,
            scale: f32,
            color: (f32, f32, f32),
        ) {
            text_out.extend(crate::text::build_text(
                s, x, *y, scale, res.0, res.1, color,
            ));
            *y += 10.0 * scale;
        }

        line(
            text,
            &mut y,
            x,
            res,
            "AUDIO PLAYER",
            2.0,
            (0.92, 0.92, 0.92),
        );
        y += 10.0;
        line(
            text,
            &mut y,
            x,
            res,
            "Ctrl+V paste path · Enter load+play · F5 play/pause · F6 stop · arrows seek 5s",
            1.0,
            (0.62, 0.62, 0.66),
        );
        y += 14.0;
        let path_line = format!("path: {}", self.path);
        line(text, &mut y, x, res, &path_line, 1.0, (0.78, 0.86, 1.0));
        line(text, &mut y, x, res, &self.status, 1.0, (0.68, 0.72, 0.76));

        if let Some(session) = self.session.as_ref() {
            let now = session.now();
            let position = session.position();
            let chart_seconds = position.max(0.0);
            let state = session.playback.state();
            y += 10.0;
            line(
                text,
                &mut y,
                x,
                res,
                &format!(
                    "{} · bpm {} · {} events",
                    session.title, session.bpm, session.events
                ),
                1.0,
                (0.88, 0.88, 0.9),
            );
            line(
                text,
                &mut y,
                x,
                res,
                &format!(
                    "{:02}:{:06.3} / {:02}:{:06.3} · state {:?} · played {} · submitted {}",
                    (chart_seconds as u64) / 60,
                    chart_seconds % 60.0,
                    (session.duration as u64) / 60,
                    session.duration % 60.0,
                    state,
                    now.played,
                    now.head
                ),
                1.0,
                (0.8, 0.8, 0.84),
            );

            // progress bar over the chart's real length
            let bar_y = view.y + view.h - 48.0;
            let bar_w = (view.w - 48.0).max(32.0);
            sprites.solid(x, bar_y, bar_w, 10.0, (0.16, 0.17, 0.2), res);
            let total = session.duration.max(1.0);
            let filled = ((chart_seconds / total).clamp(0.0, 1.0) as f32) * bar_w;
            sprites.solid(x, bar_y, filled.max(1.0), 10.0, (0.36, 0.62, 0.95), res);
        }

        if !self.started {
            sprites.solid(x, view.y + view.h - 48.0, 2.0, 10.0, (0.2, 0.2, 0.2), res);
        }
        Ok(())
    }
}
