//! Dedicated feeder thread: the chart's schedule runs here, not in the frame
//! loop.
//!
//! The mixer already lives on its own (audio) thread, but *deciding what to
//! queue* used to happen in the render frame. Anything that blocks the frame —
//! an alt-tab that drops the swapchain, a screenshot that waits for the device,
//! a window drag — starved the ring, and the music died until the frame loop
//! came back. The feeder owns the [`Playback`] and the [`Engine`], so those
//! stalls cannot touch the audio path: the game thread only sends intents and
//! reads a published frame/state pair from atomics.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;

use crate::audio::pcm::PcmTable;
use crate::audio::playback::{Now, Playback, Silence, State};
use crate::audio::stream::Stats;
use crate::audio::{Engine, StreamInfo};
use crate::bms::BmsSong;

/// How often the feeder samples the device clock. Well under the mixer's
/// lookahead, so commands always arrive ahead of their frame.
const TICK: Duration = Duration::from_millis(2);

/// One request from the game thread.
pub enum Cmd {
    Load(Box<BmsSong>),
    /// continue from the parked frame (no-op while already playing)
    Play,
    /// ordered pause: the transport parks where the sound stops
    Pause,
    /// ordered stop at the parked frame
    Stop,
    /// cut at once and park here — leaving the scene
    Cut,
    /// jump to a chart frame
    Seek(u64),
    /// replay from chart time 0
    Restart,
    Quit,
}

/// What the game thread may see. `Busy` covers the ordered pause/seek barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeederState {
    Stopped,
    Playing,
    Paused,
    Busy,
}

impl FeederState {
    fn code(self) -> u8 {
        match self {
            Self::Stopped => 0,
            Self::Playing => 1,
            Self::Paused => 2,
            Self::Busy => 3,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Playing,
            2 => Self::Paused,
            3 => Self::Busy,
            _ => Self::Stopped,
        }
    }
}

#[derive(Default)]
struct Shared {
    /// chart frame the transport stands on
    frame: AtomicU64,
    /// chart length in frames
    length: AtomicU64,
    state: AtomicU8,
}

/// Game-thread handle: sends intents, reads the published frame and state.
pub struct Feeder {
    tx: Sender<Cmd>,
    shared: Arc<Shared>,
    join: Option<std::thread::JoinHandle<()>>,
}

/// What the game thread needs besides the handle.
pub struct FeederBoot {
    pub feeder: Feeder,
    pub table: Arc<PcmTable>,
    pub stats: Arc<Stats>,
    pub info: StreamInfo,
}

impl Feeder {
    /// Start the audio device and the feeder on one thread. The device is
    /// created there, so its ring producer never leaves the thread it belongs to.
    #[hotpath::measure]
    pub fn spawn() -> Result<FeederBoot> {
        let (tx, rx) = mpsc::channel();
        let (boot_tx, boot_rx) = mpsc::channel();
        let shared = Arc::new(Shared::default());
        let thread_shared = Arc::clone(&shared);

        let join = std::thread::Builder::new()
            .name("bmsnt-feeder".to_string())
            .spawn(move || match Engine::start() {
                Err(e) => {
                    let _ = boot_tx.send(Err(e));
                }
                Ok(engine) => {
                    let table = engine.table_arc();
                    let stats = engine.stats();
                    let info = engine.info.clone();
                    let _ = boot_tx.send(Ok((Arc::clone(&table), stats, info)));
                    run(engine, rx, thread_shared);
                }
            })?;

        let (table, stats, info) = match boot_rx.recv() {
            Ok(Ok(boot)) => boot,
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(anyhow::anyhow!("feeder did not start: {e}")),
        };
        let stats = stats.ok_or_else(|| anyhow::anyhow!("audio stream is not running"))?;

        Ok(FeederBoot {
            feeder: Self {
                tx,
                shared,
                join: Some(join),
            },
            table,
            stats,
            info,
        })
    }

    fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn load(&self, song: BmsSong) {
        self.send(Cmd::Load(Box::new(song)));
    }

    /// Continue the track from where it stands; does nothing while it plays.
    pub fn play(&self) {
        self.send(Cmd::Play);
    }

    pub fn pause(&self) {
        self.send(Cmd::Pause);
    }

    pub fn stop(&self) {
        self.send(Cmd::Stop);
    }

    /// Cut the sound now and keep the position — used when the scene is left.
    pub fn cut(&self) {
        self.send(Cmd::Cut);
    }

    pub fn seek(&self, chart_frame: u64) {
        self.send(Cmd::Seek(chart_frame));
    }

    /// Start the chart over from chart time 0.
    pub fn restart(&self) {
        self.send(Cmd::Restart);
    }

    /// Chart position in frames.
    pub fn frame(&self) -> u64 {
        self.shared.frame.load(Ordering::Relaxed)
    }

    /// Chart length in frames.
    pub fn length(&self) -> u64 {
        self.shared.length.load(Ordering::Relaxed)
    }

    pub fn state(&self) -> FeederState {
        FeederState::from_code(self.shared.state.load(Ordering::Relaxed))
    }

    pub fn seconds(&self, rate: u32) -> f64 {
        self.frame() as f64 / rate.max(1) as f64
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        self.send(Cmd::Quit);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn run(mut engine: Engine, rx: Receiver<Cmd>, shared: Arc<Shared>) {
    let rate = engine.info.sample_rate;
    let mut playback = Playback::new(rate);
    playback.set_period(engine.info.period_frames as u64);
    let mut length_frames = 0u64;
    let trace = std::env::var_os("BMSNT_FEEDER_LOG").is_some();
    let mut loads = 0u64;
    if trace {
        crate::elog!("feeder: playback at {:p}", &playback);
    }
    let mut log_at = std::time::Instant::now();
    // the chart ran out and the transport is parked on its last frame
    let mut ended = false;

    loop {
        let mut quit = false;
        loop {
            match rx.try_recv() {
                Ok(cmd) => {
                    let now = clock(&engine);
                    match cmd {
                        Cmd::Quit => {
                            quit = true;
                            break;
                        }
                        Cmd::Load(song) => {
                            // a new chart must not be layered over the old one's
                            // tails: cut whatever is still sounding first
                            playback.stop_now(&mut engine, now);
                            ended = false;
                            playback.load(&song);
                            // the last sample's tail counts: a backing track
                            // that runs past the final note must not park early
                            // precomputed at decode time: repeating the walk
                            // here would stall the feeder for the same ~0.5 s
                            length_frames = (song.duration * rate as f64) as u64;
                            loads += 1;
                            if trace {
                                crate::elog!(
                                    "feeder load #{loads}: playback at {:p} duration={:.3}s length={} events={} rate={}",
                                    &playback,
                                    song.duration,
                                    length_frames,
                                    playback.event_count(),
                                    rate
                                );
                            }
                            shared.length.store(length_frames, Ordering::Relaxed);
                            playback.start(now);
                        }
                        Cmd::Play => {
                            if ended || playback.state() == State::Stopped {
                                // PLAY on a stopped or finished chart starts the
                                // song over instead of resuming a parked frame
                                ended = false;
                                playback.start(now);
                            } else if playback.state() != State::Playing {
                                playback.play_from_here(now);
                            }
                        }
                        Cmd::Pause => {
                            if trace {
                                crate::elog!(
                                    "cmd Pause: playback at {:p} events={} state={:?}",
                                    &playback,
                                    playback.event_count(),
                                    playback.state()
                                );
                            }
                            playback.pause(&mut engine, now);
                        }
                        Cmd::Stop => {
                            if trace {
                                crate::elog!(
                                    "cmd Stop: playback at {:p} events={} state={:?}",
                                    &playback,
                                    playback.event_count(),
                                    playback.state()
                                );
                            }
                            ended = false;
                            playback.stop(&mut engine, now);
                        }
                        Cmd::Cut => {
                            if trace {
                                crate::elog!(
                                    "cmd Cut: playback at {:p} events={} state={:?}",
                                    &playback,
                                    playback.event_count(),
                                    playback.state()
                                );
                            }
                            playback.stop_now(&mut engine, now);
                        }
                        Cmd::Seek(frame) => {
                            // a seek only moves the playhead: what is already
                            // running keeps running, and a paused transport
                            // stays paused and silent on the new frame, the
                            // parked end of a chart included
                            let target = frame.min(length_frames);
                            ended = false;
                            playback.seek(&mut engine, now, target);
                        }
                        Cmd::Restart => {
                            if trace {
                                crate::elog!(
                                    "cmd Restart: playback at {:p} events={} state={:?}",
                                    &playback,
                                    playback.event_count(),
                                    playback.state()
                                );
                            }
                            // replay starts from silence: the samples that were
                            // still sounding are cut, not left to run out over
                            // the first bars
                            ended = false;
                            playback.stop_now(&mut engine, now);
                            playback.start(now);
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        if quit {
            return;
        }

        let now = clock(&engine);
        playback.advance(now);
        playback.pump(&mut engine, now);

        // the chart is over: park the transport on its last frame instead of
        // running the playhead past the end. Chart time is *negative* through
        // the preroll, so it must stay signed here — casting it to `u64` wraps
        // and would stop the chart on its very first block.
        let chart_frame = playback.chart_frame(now.played);
        if playback.state() == State::Playing
            && length_frames > 0
            && chart_frame >= 0
            && chart_frame as u64 >= length_frames
        {
            // `park` holds the transport on the last frame (`Paused`) and leaves
            // the mixer alone: the last notes' tails must ring out. `stop_now`
            // would cut them, and the STOP button's `stop` rewinds — neither is
            // what "the chart ran out" means.
            playback.park(length_frames);
            ended = true;
        }
        let frame = playback
            .chart_frame(now.played)
            .clamp(0, length_frames as i64) as u64;
        shared.frame.store(frame, Ordering::Relaxed);
        shared
            .state
            .store(state_code(playback.state()), Ordering::Relaxed);

        if std::env::var_os("BMSNT_FEEDER_LOG").is_some()
            && log_at.elapsed() >= Duration::from_millis(250)
        {
            log_at = std::time::Instant::now();
            if let Some(stats) = engine.stats() {
                let snap = stats.snapshot();
                crate::elog_rt!(
                    "live[p={:p} loads={loads}] t {:.2}s origin {} state {:?} len {} played {} events {} | mixer applied {} started {} deferred {} stolen {} rejected {} (no_pcm {} no_voice {}) late {} err {}f backlog {} active {} long {} pending peak {} overflow {} | playback queued {} deferred {} late {} lost {} remaining {} carried {} | blocks {} free min {} max {} avg {:.1}",
                    &playback,
                    playback.chart_seconds(snap.played),
                    playback.origin(),
                    state_code(playback.state()),
                    length_frames,
                    snap.played,
                    playback.event_count(),
                    stats.voices_applied.load(Ordering::Relaxed),
                    stats.voices_started.load(Ordering::Relaxed),
                    stats.voices_deferred.load(Ordering::Relaxed),
                    stats.voices_stolen.load(Ordering::Relaxed),
                    stats.voices_rejected.load(Ordering::Relaxed),
                    stats.voices_rejected_no_pcm.load(Ordering::Relaxed),
                    stats.voices_rejected_no_voice.load(Ordering::Relaxed),
                    stats.voices_late_starts.load(Ordering::Relaxed),
                    stats.max_start_error_frames.load(Ordering::Relaxed),
                    stats.backlog.load(Ordering::Relaxed),
                    stats.active_voices.load(Ordering::Relaxed),
                    stats.long_active.load(Ordering::Relaxed),
                    stats.pending_peak.load(Ordering::Relaxed),
                    stats.pending_overflow.load(Ordering::Relaxed),
                    playback.stats().queued,
                    playback.stats().deferred,
                    playback.stats().late,
                    playback.stats().lost,
                    playback.stats().remaining,
                    playback.stats().carried,
                    stats.mix_blocks.load(Ordering::Relaxed),
                    stats.mix_block_min.load(Ordering::Relaxed),
                    stats.mix_block_max.load(Ordering::Relaxed),
                    stats.mix_block_frames.load(Ordering::Relaxed) as f64
                        / stats.mix_blocks.load(Ordering::Relaxed).max(1) as f64
                );
            }
        }

        std::thread::sleep(TICK);
    }
}

fn clock(engine: &Engine) -> Now {
    let snap = engine.stats().map(|s| s.snapshot());
    match snap {
        Some(snap) => Now {
            played: snap.played,
            head: snap.head,
            silence: Silence {
                count: snap.silence_count,
                from_head: snap.silence_from,
            },
        },
        None => Now {
            played: 0,
            head: 0,
            silence: Silence::default(),
        },
    }
}

fn state_code(state: State) -> u8 {
    match state {
        State::Playing => FeederState::Playing.code(),
        State::Paused => FeederState::Paused.code(),
        State::Stopped => FeederState::Stopped.code(),
        State::Pausing { .. }
        | State::Stopping { .. }
        | State::Seeking { .. }
        | State::SeekingPaused { .. } => FeederState::Busy.code(),
    }
}
