//! Live playback of a chart: turns a `BmsSong` schedule into `Start` commands at
//! the right device frame, driven by the playback clock rather than by our own
//! write head.
//!
//! # Two counters, two scales
//!
//! * `played` — frames the device has actually played, from `IAudioClock`.
//! * `head` — frames the mixer has already written into the buffer
//!   (`frames_submitted`).
//!
//! They are both device frames but *not* the same clock, so they are never added
//! to each other: the transport keeps `chart_origin`, the *played* frame where
//! chart time is 0, and every target is computed from one coherent
//! [`Stats::snapshot`](crate::audio::stream::Stats::snapshot) pair:
//!
//! ```text
//! X(chart_frame) = head + (chart_origin + chart_frame - played)
//! ```
//!
//! There is no lead term: `LOOKAHEAD` is what gets commands into the queue early
//! (up to 100 ms before their frame), so adding a lead to the target would only
//! delay every sound relative to the chart clock and hide late events.
//!
//! # Preroll
//!
//! `head` always runs ahead of `played` by the audio already in the buffer, so a
//! chart started at "now" would place its first event on the current write head
//! — a position the device has not played yet and may already have written past.
//! Instead, `start` and `resume` put chart time 0 at a future *played* position,
//! far enough ahead to cover the buffered audio, one device period and one
//! lookahead window. Chart time is negative during that preparation, which is
//! what a countdown shows.
//!
//! A frame written at `X` is heard when `played` reaches `X`, so the value comes
//! from the clock while the position lives in the write scale. The audio thread
//! schedules nothing itself: it honours the absolute `at_frame` the mixer already
//! supports.

use super::pcm::PcmRef;
use super::queue::{Class, Cmd, PlayError, SOURCE_ORDER_NONE};
use crate::bms::BmsSong;

/// How far ahead of the write head events are queued. 100 ms is ~10 audio
/// periods: enough that a late game frame cannot starve the mixer, short enough
/// that a pause or a seek only discards a fraction of a second of queued audio.
pub const LOOKAHEAD_FRAMES_MS: u32 = 100;

/// Where silence starts after an ordered `StopAll`, in the write scale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Silence {
    /// ordered `StopAll` commands the mixer has applied
    pub count: u64,
    /// first frame of the block that applied the last one
    pub from_head: Option<u64>,
}

/// The counters of one tick, sampled together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Now {
    /// frames played, from `IAudioClock`
    pub played: u64,
    /// frames written by the mixer
    pub head: u64,
    pub silence: Silence,
}

impl Now {
    pub fn new(played: u64, head: u64) -> Self {
        Self {
            played,
            head,
            silence: Silence::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Stopped,
    Playing,
    /// an ordered silence was requested; waiting for its frame to be played out
    Pausing {
        barrier: u64,
    },
    Paused,
    Seeking {
        barrier: u64,
        target: u64,
    },
    /// like `Seeking`, but the transport settles back into `Paused` instead of
    /// starting to play
    SeekingPaused {
        barrier: u64,
        target: u64,
    },
    Stopping {
        barrier: u64,
    },
}

/// The mixer's stable sort key for a start: the chart event's own index, or
/// [`SOURCE_ORDER_NONE`] for a voice carried across a seek, which has no event
/// left to point at.
pub fn source_order_of(index: usize) -> u64 {
    if index == usize::MAX {
        SOURCE_ORDER_NONE
    } else {
        index as u64
    }
}

/// One event that is due to be queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Due {
    pub sound_id: u64,
    pub class: Class,
    pub pcm: PcmRef,
    /// absolute frame in the mixer's write scale
    pub at_frame: u64,
    /// the event's frame is already behind the write head
    pub late: bool,
    /// source frame to begin at inside the sample (the start command's
    /// `from_frame` field)
    pub from_frame: u64,
    /// device frame the voice must be cut at, for a long note's tail
    pub until_frame: Option<u64>,
    /// index of the event, for [`Playback::commit`]; `usize::MAX` for a voice
    /// carried across a seek
    index: usize,
}

impl Due {
    /// The event index this start was built from, for tests and for the mixer's
    /// stable order key. [`usize::MAX`] means "no event".
    pub fn event_index(&self) -> usize {
        self.index
    }
}

/// Where queued commands go. `Engine` in production; a test double can refuse a
/// push or a silence request to exercise those paths.
pub trait Sink {
    fn send(&mut self, due: Due) -> Result<(), PlayError>;
    /// Clear every voice, ordered *with respect to the command stream*: commands
    /// queued before it are silenced, commands queued after it survive. This is
    /// what makes a pause unable to resurrect stale events.
    fn silence(&mut self) -> Result<(), PlayError>;

    /// Length and native rate of a sample, when the sink can tell. A seek needs
    /// it to know which voices are still sounding across the target frame.
    fn sample_info(&self, _pcm: PcmRef) -> Option<(u64, u32)> {
        None
    }
}

impl Sink for super::Engine {
    fn send(&mut self, due: Due) -> Result<(), PlayError> {
        let source_order = source_order_of(due.index);
        self.play_ref(
            due.sound_id,
            0,
            due.class,
            1.0,
            due.pcm,
            Some(due.at_frame),
            due.from_frame,
            due.until_frame,
            source_order,
        )
    }

    fn silence(&mut self) -> Result<(), PlayError> {
        self.silence_ordered()
    }

    fn sample_info(&self, pcm: PcmRef) -> Option<(u64, u32)> {
        let sample = self.table().get(pcm)?;
        Some((sample.frames() as u64, sample.sample_rate))
    }
}

/// Counters for the report.
#[derive(Debug, Default, Clone, Copy)]
pub struct PlaybackStats {
    pub queued: u64,
    pub late: u64,
    /// events whose PCM slot could not be published (should stay 0)
    pub lost: u64,
    pub remaining: usize,
    /// ticks where the queue was full and the event had to wait
    pub deferred: u64,
    /// voices re-queued mid-sample by a seek, so the mix at the target matches
    /// a continuous play
    pub carried: u64,
}

/// # Transition table
///
/// At most one barrier is ever in flight. A command issued while a transition is
/// pending (`Pausing`, `Seeking`, `SeekingPaused`, `Stopping`) never pushes a
/// second `StopAll`: `stop` reuses the pending barrier and retargets it, every
/// other command is refused.
///
/// | from \ command | pause | resume | stop | seek |
/// |---|---|---|---|---|
/// | `Stopped`       | no-op | no-op | no-op | refused |
/// | `Playing`       | → `Pausing` | no-op | → `Stopping` | → `Seeking` |
/// | `Pausing`       | no-op | no-op | → `Stopping`, same barrier | refused |
/// | `Paused`        | no-op | → `Playing` | → `Stopping` | → `SeekingPaused` |
/// | `Seeking`       | no-op | no-op | → `Stopping`, same barrier | refused |
/// | `SeekingPaused` | no-op | no-op | → `Stopping`, same barrier | refused |
/// | `Stopping`      | no-op | no-op | no-op | refused |
///
/// `seek` from `Stopped` is refused on purpose: a stopped transport has no
/// position to jump from, `start` always begins at chart time 0.
pub struct Playback {
    events: Vec<Event>,
    next: usize,
    state: State,
    /// played frame where chart time is 0
    chart_origin: i64,
    /// One cold-start re-anchor is allowed per start: the first pump can arrive
    /// after the audio thread already played the pre-roll out. It must NOT keep
    /// firing while the cursor has not moved yet — a chart whose first event is
    /// still in the future re-anchored on every tick, which pushed that event
    /// forward forever: the transport read as playing, chart time stayed at
    /// `-preroll` and not one note was ever queued.
    cold_reanchor: bool,
    /// chart frame playback resumes from after a pause
    paused_frame: u64,
    /// lowest frame this transport may report: a continuation is anchored with
    /// a preroll lead-in, so the clock is briefly behind the parked frame and
    /// the playhead must not step back over it
    floor: Option<u64>,
    sample_rate: u32,
    /// one device period, used to size the preroll
    period_frames: u64,
    /// chart frame a settled seek has to carry sounding voices across from,
    /// consumed by the next [`Playback::pump`]
    carry: Option<u64>,
    stats: PlaybackStats,
}

#[derive(Debug, Clone, Copy)]
struct Event {
    chart_frame: u64,
    sound_id: u64,
    class: Class,
    pcm: PcmRef,
    /// how long the voice may sound, in output frames (0 = the whole sample);
    /// a long note is cut at its tail
    len_frames: u64,
}

impl Playback {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            events: Vec::new(),
            next: 0,
            state: State::Stopped,
            chart_origin: 0,
            cold_reanchor: false,
            paused_frame: 0,
            floor: None,
            sample_rate,
            period_frames: 480,
            carry: None,
            stats: PlaybackStats::default(),
        }
    }

    /// Take the chart's schedule. `BmsSong::schedule_at` already drops events
    /// whose sample is missing, so everything here can be played.
    pub fn load(&mut self, song: &BmsSong) {
        self.events.clear();
        self.events
            .extend(song.schedule_at(self.sample_rate).into_iter().map(|s| {
                let Cmd::Start(start) = s.cmd else {
                    unreachable!("schedule_at only produces starts")
                };
                Event {
                    chart_frame: s.at_frame,
                    sound_id: start.sound_id,
                    class: start.class,
                    pcm: start.pcm,
                    len_frames: s.until.map(|u| u.saturating_sub(s.at_frame)).unwrap_or(0),
                }
            }));
        self.events.sort_by_key(|e| e.chart_frame);
        self.next = 0;
        self.stats = PlaybackStats {
            remaining: self.events.len(),
            ..Default::default()
        };
        self.state = State::Stopped;
    }

    /// Test-only: load plain chart frames, no chart file needed.
    #[cfg(test)]
    pub(crate) fn load_frames(&mut self, frames: &[u64]) {
        self.events = frames
            .iter()
            .map(|f| Event {
                chart_frame: *f,
                sound_id: *f,
                class: Class::Keysound,
                pcm: PcmRef(0),
                len_frames: 0,
            })
            .collect();
        self.events.sort_by_key(|e| e.chart_frame);
        self.next = 0;
        self.stats = PlaybackStats {
            remaining: self.events.len(),
            ..Default::default()
        };
        self.state = State::Stopped;
    }

    /// Tell the transport how long one device period is, so the preroll covers
    /// at least one block of scheduling jitter.
    pub fn set_period(&mut self, period_frames: u64) {
        self.period_frames = period_frames.max(1);
    }

    /// How far ahead of the current playback position chart time 0 has to sit:
    /// the audio already buffered, one device period and one lookahead window.
    pub fn preroll_frames(&self, now: Now) -> u64 {
        now.head
            .saturating_sub(now.played)
            .saturating_add(self.period_frames)
            .saturating_add(self.lookahead_frames())
    }

    /// Lead-in for a *continuation* (resume, play-from-here, seek): the buffer
    /// already in flight plus one period. That is the earliest frame the mixer
    /// can still write, so the hole a jump punches in the audio is one period
    /// instead of the cold-start preroll's period plus the whole lookahead.
    fn continue_lead_frames(&self, now: Now) -> u64 {
        now.head
            .saturating_sub(now.played)
            .saturating_add(self.period_frames)
    }

    /// Chart position in frames; negative before chart time 0. A transport that
    /// is not playing reports the frame it was parked on: the device clock keeps
    /// running, the chart does not.
    /// Where chart time 0 sits on the device clock, for diagnostics.
    pub fn origin(&self) -> i64 {
        self.chart_origin
    }

    pub fn chart_frame(&self, played: u64) -> i64 {
        match self.state {
            // `stop` rewinds: the transport stands on chart time 0 until it is
            // started again. A chart that merely *ended* stays `Paused` on its
            // last frame instead, so the bar holds its full width there.
            State::Stopped => 0,
            State::Paused | State::Stopping { .. } => self.paused_frame as i64,
            // a seek reports its destination at once: the playhead moves to the
            // frame the user asked for instead of falling back to the old anchor
            // while the tail drains
            State::Seeking { target, .. } | State::SeekingPaused { target, .. } => target as i64,
            _ => {
                let frame = played as i64 - self.chart_origin;
                match self.floor {
                    // inside the preroll the clock still reads behind the frame
                    // the transport stood on: report that frame, never an earlier
                    Some(floor) => frame.max(floor as i64),
                    None => frame,
                }
            }
        }
    }

    /// Where the transport stands.
    pub fn state(&self) -> State {
        self.state
    }

    /// The counters of the last tick, plus how many events are still to come.
    pub fn stats(&self) -> PlaybackStats {
        PlaybackStats {
            remaining: self.events.len().saturating_sub(self.next),
            ..self.stats
        }
    }

    /// How many events the loaded chart carries.
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// Chart frame of the next event that has not been queued yet.
    pub fn next_event_frame(&self) -> Option<u64> {
        self.events.get(self.next).map(|e| e.chart_frame)
    }

    /// Played frame where chart time is 0.
    pub fn chart_origin(&self) -> i64 {
        self.chart_origin
    }

    pub fn chart_seconds(&self, played: u64) -> f64 {
        self.chart_frame(played) as f64 / self.sample_rate as f64
    }

    fn lookahead_frames(&self) -> u64 {
        (self.sample_rate as u64 * LOOKAHEAD_FRAMES_MS as u64) / 1000
    }

    /// Start from chart time 0 at a *future* playback position, so the first
    /// events are queued in time and land on their exact frame. Chart time is
    /// negative until chart time 0 arrives.
    pub fn start(&mut self, now: Now) {
        self.next = 0;
        self.paused_frame = 0;
        self.stats = PlaybackStats::default();
        self.chart_origin = now.played as i64 + self.preroll_frames(now) as i64;
        self.cold_reanchor = true;
        self.floor = None;
        self.state = State::Playing;
    }

    /// Ask for silence and enter `Pausing`. The pause is only *complete* when
    /// [`advance`](Self::advance) sees the silence frame played out: what is
    /// already inside the WASAPI buffer cannot be recalled, so the chart
    /// position has to be taken where the sound actually stops, not where the
    /// request was sent.
    ///
    /// Returns `false` when the ordered silence could not be queued; nothing is
    /// half-applied in that case. Outside `Playing` this is a no-op.
    pub fn pause(&mut self, sink: &mut impl Sink, now: Now) -> bool {
        if self.state != State::Playing {
            return true;
        }
        if sink.silence().is_err() {
            return false;
        }
        self.state = State::Pausing {
            barrier: now.silence.count,
        };
        true
    }

    /// Cut the sound *now* and park the transport where it is: no ordered
    /// pause barrier and no waiting for the buffer to drain, which is what
    /// leaving a scene needs — the sound must not outlive the scene by a
    /// pause length. The position freezes at the frame the cut happens on, so
    /// [`resume`](Self::resume) later continues from there.
    pub fn stop_now(&mut self, sink: &mut impl Sink, now: Now) -> bool {
        let frame = self.chart_frame(now.played).max(0) as u64;
        if sink.silence().is_err() {
            return false;
        }
        self.paused_frame = frame;
        self.next = self.first_event_at(frame);
        self.state = State::Paused;
        true
    }

    /// Continue from the parked frame: unlike [`start`](Self::start) this keeps
    /// the position, so a transport that was stopped or paused carries on from
    /// where it stood. The schedule is re-anchored around that frame.
    pub fn play_from_here(&mut self, now: Now) {
        let frame = self.paused_frame;
        self.chart_origin =
            now.played as i64 + self.continue_lead_frames(now) as i64 - frame as i64;
        self.next = self.first_event_at(frame);
        self.carry = Some(frame);
        self.floor = Some(frame);
        self.state = State::Playing;
    }

    /// Continue from the frame the pause settled on.
    pub fn resume(&mut self, now: Now) {
        if self.state == State::Paused {
            // same preparation as `start`, anchored on the paused position, so
            // no chart time is lost
            self.chart_origin = now.played as i64 + self.continue_lead_frames(now) as i64
                - self.paused_frame as i64;
            self.carry = Some(self.paused_frame);
            self.floor = Some(self.paused_frame);
            self.state = State::Playing;
        }
    }

    /// Stop and silence. A stop during `Pausing`/`Seeking` keeps the barrier
    /// that is already in flight and only retargets the outcome.
    pub fn stop(&mut self, sink: &mut impl Sink, now: Now) -> bool {
        match self.state {
            State::Stopped | State::Stopping { .. } => true,
            State::Pausing { barrier }
            | State::Seeking { barrier, .. }
            | State::SeekingPaused { barrier, .. } => {
                self.rewind();
                self.state = State::Stopping { barrier };
                true
            }
            State::Playing | State::Paused => {
                // a stop rewinds right away, not when the silence settles: a
                // PLAY that arrives while the buffer is still draining must
                // already see chart time 0 instead of the frame it was on
                if sink.silence().is_err() {
                    return false;
                }
                self.rewind();
                self.state = State::Stopping {
                    barrier: now.silence.count,
                };
                true
            }
        }
    }

    /// Park the transport on chart time 0: the position, the schedule cursor
    /// and the tail that is still sounding all go back to the start.
    fn rewind(&mut self) {
        self.paused_frame = 0;
        self.next = 0;
        self.carry = None;
        self.floor = None;
    }

    /// Park the transport on `chart_frame` without cutting what is still
    /// sounding. The chart is over, but the tails of its last notes have to ring
    /// out — `stop_now` silences them at once, which is right for leaving a
    /// scene and wrong at the end of the last measure.
    pub fn park(&mut self, chart_frame: u64) {
        self.paused_frame = chart_frame;
        self.next = self.first_event_at(chart_frame);
        self.carry = None;
        self.floor = Some(chart_frame);
        self.state = State::Paused;
    }

    /// Jump to a chart position. Only a running transport keeps running: from
    /// `Playing` playback continues at the target, from `Paused` or `Stopped` it
    /// stays silent on the new position and waits for PLAY. A seek never starts
    /// or reopens a single voice on its own.
    pub fn seek(&mut self, sink: &mut impl Sink, now: Now, chart_frame: u64) -> bool {
        match self.state {
            State::Playing => {
                if sink.silence().is_err() {
                    return false;
                }
                self.state = State::Seeking {
                    barrier: now.silence.count,
                    target: chart_frame,
                };
                true
            }
            State::Paused | State::Stopped => {
                if sink.silence().is_err() {
                    return false;
                }
                self.state = State::SeekingPaused {
                    barrier: now.silence.count,
                    target: chart_frame,
                };
                true
            }
            _ => false,
        }
    }

    /// Where the last ordered silence becomes audible, converted from the write
    /// scale into the playback scale through the buffer currently in flight.
    /// Both counters count device frames, but their origins need not coincide,
    /// so the conversion uses their difference instead of assuming one origin.
    fn silence_played(&self, now: Now, silence_head: u64) -> u64 {
        silence_head.saturating_sub(now.head.saturating_sub(now.played))
    }

    /// The frame of the ordered silence this state waits for, if the mixer has
    /// already reported it.
    fn awaited_silence(&self, now: Now, barrier: u64) -> Option<u64> {
        if now.silence.count > barrier {
            now.silence.from_head
        } else {
            None
        }
    }

    /// Finish whatever transition is waiting for its silence frame. Call once
    /// per tick, before [`pump`](Self::pump).
    #[hotpath::measure]
    pub fn advance(&mut self, now: Now) {
        let settled = |playback: &Self, now: Now, barrier: u64| -> Option<u64> {
            let from_head = playback.awaited_silence(now, barrier)?;
            let silence_played = playback.silence_played(now, from_head);
            (now.played >= silence_played).then_some(silence_played)
        };

        match self.state {
            State::Pausing { barrier } => {
                let Some(silence_played) = settled(self, now, barrier) else {
                    return;
                };
                // the chart stopped at the frame where the sound stopped
                self.paused_frame = (silence_played as i64 - self.chart_origin).max(0) as u64;
                self.next = self.first_event_at(self.paused_frame);
                self.state = State::Paused;
            }
            State::Seeking { barrier, target } => {
                let Some(_) = settled(self, now, barrier) else {
                    return;
                };
                self.paused_frame = target;
                self.chart_origin =
                    now.played as i64 + self.continue_lead_frames(now) as i64 - target as i64;
                self.next = self.first_event_at(target);
                self.floor = Some(target);
                self.carry = Some(target);
                self.state = State::Playing;
            }
            State::SeekingPaused { barrier, target } => {
                let Some(_) = settled(self, now, barrier) else {
                    return;
                };
                self.paused_frame = target;
                self.chart_origin =
                    now.played as i64 + self.continue_lead_frames(now) as i64 - target as i64;
                self.next = self.first_event_at(target);
                // a paused seek opens nothing: no tails are carried across, so
                // the transport stays silent on the new frame until PLAY
                self.carry = None;
                self.state = State::Paused;
            }
            State::Stopping { barrier } => {
                let Some(_) = settled(self, now, barrier) else {
                    return;
                };
                self.rewind();
                self.state = State::Stopped;
            }
            State::Stopped | State::Playing | State::Paused => {}
        }
    }

    fn first_event_at(&self, chart_frame: u64) -> usize {
        self.events.partition_point(|e| e.chart_frame < chart_frame)
    }

    /// The next event that should be queued right now, if any. Does not advance
    /// the cursor: [`commit`](Self::commit) does, so a refused push loses
    /// nothing.
    pub fn poll(&mut self, now: Now) -> Option<Due> {
        if self.state != State::Playing {
            return None;
        }
        let event = *self.events.get(self.next)?;
        // where this event has to sit in the write scale, from one snapshot:
        // the chart frame mapped into the write scale with no offset of its own
        let target =
            now.head as i64 + (self.chart_origin + event.chart_frame as i64 - now.played as i64);
        let at_frame = target.max(0) as u64;
        let late = at_frame < now.head;
        if !late && at_frame > now.head + self.lookahead_frames() {
            return None;
        }
        Some(Due {
            sound_id: event.sound_id,
            class: event.class,
            pcm: event.pcm,
            // a late event plays as soon as possible instead of being dropped
            at_frame: at_frame.max(now.head),
            late,
            from_frame: 0,
            until_frame: (event.len_frames > 0).then(|| at_frame.max(now.head) + event.len_frames),
            index: self.next,
        })
    }

    /// Re-open the voices that a continuous play would still be sounding on
    /// `target`: for every `#WAV` id, the newest event at or before the target
    /// whose sample has not finished yet, started at the source frame the
    /// target lands on. Without this a seek drops every tail that began
    /// earlier, and the mix after the jump is thinner than the real track.
    #[hotpath::measure]
    fn carry_across(&mut self, sink: &mut impl Sink, now: Now, target: u64) {
        let rate = self.sample_rate.max(1);
        let at = now.played + self.continue_lead_frames(now);
        let mut newest: Vec<Event> = Vec::new();
        for event in &self.events {
            if event.chart_frame > target {
                break;
            }
            match newest.iter_mut().find(|e| e.sound_id == event.sound_id) {
                Some(slot) => *slot = *event,
                None => newest.push(*event),
            }
        }
        for event in newest {
            let Some((frames, src_rate)) = sink.sample_info(event.pcm) else {
                continue;
            };
            let ratio = if src_rate == 0 || src_rate == rate {
                1.0
            } else {
                src_rate as f64 / rate as f64
            };
            // how far into the sample the target lies, in source frames
            let consumed = ((target - event.chart_frame) as f64 * ratio).round() as u64;
            if consumed >= frames {
                continue;
            }
            let due = Due {
                sound_id: event.sound_id,
                class: event.class,
                pcm: event.pcm,
                at_frame: at,
                late: false,
                from_frame: consumed,
                until_frame: (event.len_frames > consumed)
                    .then(|| at + (event.len_frames - consumed)),
                index: usize::MAX,
            };
            if sink.send(due).is_ok() {
                self.stats.carried += 1;
            }
        }
    }

    /// The event was queued.
    pub fn commit(&mut self, due: Due) {
        debug_assert_eq!(due.index, self.next);
        self.next += 1;
        self.stats.queued += 1;
        if due.late {
            self.stats.late += 1;
        }
    }

    /// The event's sample could not be published: count it and move on so the
    /// queue cannot stall behind it.
    pub fn skip(&mut self, due: Due) {
        debug_assert_eq!(due.index, self.next);
        self.next += 1;
        self.stats.lost += 1;
    }

    /// Queue everything that is due. A full ring leaves the cursor where it is,
    /// so the next tick retries the same event.
    #[hotpath::measure]
    pub fn pump(&mut self, sink: &mut impl Sink, now: Now) {
        // A cold start can be pumped late: the audio thread plays the pre-roll out
        // before the first tick arrives, and then chart time 0 already sits behind
        // the write head, so the opening events land a lead-in late. While not a
        // single command has been queued, re-anchor chart time 0 on the current
        // clock — only forward, so nothing already placed moves.
        if self.cold_reanchor {
            self.cold_reanchor = false;
            if self.state == State::Playing && self.stats.queued == 0 {
                let desired = now.played as i64 + self.continue_lead_frames(now) as i64;
                if desired > self.chart_origin {
                    self.chart_origin = desired;
                }
            }
        }
        if let Some(target) = self.carry.take() {
            self.carry_across(sink, now, target);
        }
        while let Some(due) = self.poll(now) {
            match sink.send(due) {
                Ok(()) => self.commit(due),
                Err(PlayError::QueueFull) => {
                    self.stats.deferred += 1;
                    break;
                }
                Err(PlayError::NoPcmSlot) => self.skip(due),
            }
        }
    }
}
