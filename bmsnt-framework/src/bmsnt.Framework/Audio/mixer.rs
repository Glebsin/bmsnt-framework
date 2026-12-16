//! Fixed-pool software mixer. Runs inside the audio thread: `mix` allocates
//! nothing, frees nothing, takes no locks and never blocks. Sample buffers are
//! borrowed from [`PcmTable`] through an index, so the mixer never holds or
//! drops an `Arc<Pcm>`.

use super::pcm::{Pcm, PcmRef, PcmTable};
use super::queue::{Class, Cmd, Consumer, StartCmd};

/// Master bus attenuation: exactly the `0.5f` beatoraja's `BMSRenderer` applies
/// before it writes int16 (`sample *= 0.5f`), so the same score and the same
/// sources produce the same integer samples here and there. This is a fixed
/// attenuation, **not** a guarantee that any mix fits: ten loud voices can
/// still exceed the range and be clipped.
pub const MASTER_GAIN: f32 = 0.5;

/// Starts that have not come due yet. A held start owns no slot: the block whose
/// frame it falls into chooses one in its resolution phase, before it mixes a
/// single sample, so nothing sounds before its own replacement is due and the
/// order commands arrive in cannot decide who gives way.
///
/// Every start passes through this array, but the capacity question is answered
/// by backpressure rather than by size: `drain_commands_budget` takes no more
/// commands than there is room for, and the rest stay in the ring for the next
/// block. `pending_overflow` therefore counts "backpressure happened", never a
/// lost note.
pub const PENDING_SLOTS: usize = 4096;

/// Marks a slot that holds no voice of any class.

/// The key a chain of repeats shares: one voice at a time, in time order.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ChainKey {
    sound_id: u64,
    /// `Class` has no `Ord`; the raw discriminant is enough to compare keys
    class: u8,
    long: bool,
}

impl ChainKey {
    fn of(v: &Voice) -> Self {
        Self {
            sound_id: v.sound_id,
            class: v.class as u8,
            long: v.long,
        }
    }
}

/// A start that has not come due yet. It holds no slot: the slot is chosen in
/// the resolution phase of the block its frame falls in, before any mixing, so
/// accepting a start never reserves a voice.
struct Pending {
    /// device frame it starts at
    at: u64,
    voice: Voice,
}

/// One resolved start of the current block.
#[derive(Clone, Copy)]
struct DueSlot {
    pending: u16,
    slot: u16,
    /// frame the next start of the same slot begins at, i.e. the end of this one
    end: u64,
    stolen: bool,
}

/// Voice pool. A real BMS chart puts its whole backing track on channel `01`:
/// the charts measured here carry ~38 BGM events per second with a median
/// sample of 1.2 s, i.e. ~46 voices sounding at once, so a two-voice BGM budget
/// simply cut the music to shreds.
///
/// 256 is measured, not guessed: MESMERA peaks at 252 of them, and doubling the
/// pool doubles the per-block cost in both directions (74.8 µs → 152.8 µs with
/// no voice sounding, 4.05 ms → 8.07 ms on the dense path) while `Mixer` grows
/// past its 200 000-byte stack gate (219 048 bytes). Raise it only on the signal
/// that matters — `rejected_no_voice > 0` on a real chart — and in this order:
/// a dense list of active slots first so the floor stops scanning idle voices,
/// then boxing `voices`, and only then this number.
pub const MAX_VOICES: usize = 256;

pub const LONG_SOUND_SECONDS: u32 = 2;

const DEDUP_SLOTS: usize = 64;
/// Upper bound of commands processed per audio block, so a backlog can never
/// stall the mixer for longer than one block.
pub const MAX_CMDS_PER_BLOCK: usize = 128;

#[derive(Debug, Default, Clone, Copy)]
pub struct MixStats {
    pub active: usize,
    pub stolen: u64,
    pub rejected: u64,
    /// rejected because the PCM slot was not in the table
    pub rejected_no_pcm: u64,
    /// rejected because no voice of the class could be freed
    pub rejected_no_voice: u64,
    /// commands actually taken out of the ring
    pub applied: u64,
    /// loudest sample summed in the last block, before the master bus
    pub last_block_peak_in: f32,
    /// loudest sample the master bus produced in the last block, after gain and
    /// clipping
    pub last_block_peak_out: f32,
    /// samples the master bus had to clip, cumulative
    pub clipped_samples: u64,
    pub deduped: u64,
    pub late_starts: u64,
    pub started: u64,
    /// starts that had to wait at least one whole block for their frame: the
    /// old meaning of "deferred", kept apart from `pending_total`
    pub deferred: u64,
    /// every start that was accepted into the holding array, immediate ones
    /// included: the array is now the single entry point for all starts
    pub pending_total: u64,
    /// held starts dropped before they ever sounded: an ordered stop cancelled
    /// them. Without this they disappear from the counters entirely.
    pub cancelled_held: u64,
    /// evictions per class of the **victim**, indexed by `Class::index()`: whose
    /// music was cut, which is what a policy change has to be read by. (Who did
    /// the cutting is the incoming start's class, a different question.)
    pub stolen_victim_by_class: [u64; 4],
    /// voices that started sounding, per class: the other half of every before /
    /// after table, read straight from the statistics instead of inferred.
    pub started_by_class: [u64; 4],
    /// largest number of starts held at once
    pub pending_peak: usize,
    /// starts refused because the holding queue was full
    pub pending_overflow: u64,
    /// commands still waiting in the queue after the last drain
    pub backlog: usize,
    /// long keysounds currently sounding (the reserved 16-slot sub-pool)
    pub long_active: usize,
    /// the last start refused for want of a voice, and the pool state at that
    /// moment: this is the evidence a "note disappeared" report needs
    pub last_reject_sound_id: u64,
    pub last_reject_event_id: u64,
    pub last_reject_frame: u64,
    pub last_reject_long: bool,
    pub last_reject_active: usize,
    pub last_reject_free: usize,
    /// the last voice a held start actually displaced (a sample that was still
    /// sounding when its slot was handed over)
    pub last_cut_sound_id: u64,
    pub last_cut_event_id: u64,
    pub last_cut_frame: u64,
    /// worst |actual start frame - requested at_frame| seen so far, in mixer
    /// frames. This is scheduling error inside the mixer, not the physical
    /// latency from the buffer to the speaker — that needs a loopback to measure.
    pub max_start_error_frames: u64,
    /// first frame of the block that applied an ordered `StopAll`, i.e. the
    /// frame from which the mixer writes silence. `None` until one arrives.
    pub silence_from_frame: Option<u64>,
    /// how many ordered `StopAll` commands have been applied
    pub silence_count: u64,
}

#[derive(Debug, Clone, Copy)]
struct Voice {
    /// index into the PCM table; the table owns the buffer
    pcm: Option<PcmRef>,
    /// fractional frame position in the source, for rate conversion
    pos: f64,
    /// source frames advanced per output frame
    ratio: f64,
    gain: f32,
    class: Class,
    sound_id: u64,
    event_id: u64,
    /// stable order key of the chart event behind this voice: the phase that
    /// resolves ties inside one block sorts by it, so two events that share a
    /// frame always resolve in chart order. `SOURCE_ORDER_NONE` when there is no
    /// event (a direct command, or a voice carried across a seek).
    source_order: u64,
    long: bool,
    /// start frame is inside or after the current block
    pending_start: Option<u64>,
    /// frame the voice must be cut at (a long note's tail), if any
    until: Option<u64>,
    /// true once this voice has actually sounded and been counted in `started`
    counted: bool,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            pcm: None,
            pos: 0.0,
            ratio: 1.0,
            gain: 1.0,
            class: Class::Keysound,
            sound_id: 0,
            event_id: 0,
            source_order: crate::audio::queue::SOURCE_ORDER_NONE,
            long: false,
            pending_start: None,
            until: None,
            counted: false,
        }
    }
}

impl Voice {
    fn is_active(&self) -> bool {
        self.pcm.is_some() || self.pending_start.is_some()
    }
}

pub struct Mixer {
    voices: [Voice; MAX_VOICES],
    /// starts waiting for a slot that is freed inside the current block; each
    /// one already owns a slot, so it can never mix before knowing where it goes
    store: PendingStore,
    device_rate: u32,
    device_channels: usize,
    dedup: [u64; DEDUP_SLOTS],
    dedup_head: usize,
    stats: MixStats,
    long_active: usize,
    /// chains of repeats of one `(sound_id, class, long)` inside this block
    chain_keys: [ChainKey; PENDING_SLOTS],
    chain_slot: [u16; PENDING_SLOTS],
    chain_last: [u16; PENDING_SLOTS],
    chain_len: usize,
    /// slot -> chain that owns it for the rest of the block, `u16::MAX` = none
    slot_owner: [u16; MAX_VOICES],
    /// slot -> `(class, long)` scope it will hold once this block is resolved, so
    /// the class budgets count physical slots instead of commands: a repeat of a
    /// sounding voice reuses its slot and must not be counted twice
    /// starts resolved for this block, in `at` order
    due: [DueSlot; PENDING_SLOTS],
    /// indices into the held starts, in the order the block resolves them; kept
    /// in the mixer (boxed) so neither the hot function nor `Mixer` itself
    /// carries the array
    due_order: Box<[u16]>,
    due_len: usize,
    /// how far the install pass has walked `due`
    due_cursor: usize,
    /// earliest frame any held start is waiting for: a block with nothing due
    /// skips the resolution phase entirely, which is the common case in a chart
    pending_earliest: u64,
    master_gain: f32,
}

impl Mixer {
    pub fn new(device_rate: u32, device_channels: usize) -> Self {
        Self {
            voices: std::array::from_fn(|_| Voice::default()),
            store: PendingStore::new(),
            device_rate,
            device_channels: device_channels.max(1),
            dedup: [0; DEDUP_SLOTS],
            dedup_head: 0,
            stats: MixStats::default(),
            long_active: 0,
            chain_keys: [ChainKey::default(); PENDING_SLOTS],
            chain_slot: [0; PENDING_SLOTS],
            chain_last: [u16::MAX; PENDING_SLOTS],
            chain_len: 0,
            slot_owner: [u16::MAX; MAX_VOICES],
            due: [DueSlot {
                pending: 0,
                slot: 0,
                end: 0,
                stolen: false,
            }; PENDING_SLOTS],
            due_order: {
                let mut v = Vec::with_capacity(PENDING_SLOTS);
                v.resize(PENDING_SLOTS, u16::MAX);
                v.into_boxed_slice()
            },
            due_len: 0,
            due_cursor: 0,
            pending_earliest: u64::MAX,
            master_gain: MASTER_GAIN,
        }
    }

    /// Override the master attenuation. Tests that check the mixing arithmetic
    /// set this to 1.0 so the master bus does not interfere; the production
    /// value is [`MASTER_GAIN`].
    pub fn set_master_gain(&mut self, gain: f32) {
        self.master_gain = gain;
    }

    /// What is sounding right now, as `(sound_id, source frame)`. Diagnostics
    /// only: the transport uses it to name a voice, never to mix.
    pub fn sounding(&self) -> Vec<(u64, f64)> {
        self.voices
            .iter()
            .filter(|v| v.is_active())
            .map(|v| (v.sound_id, v.pos))
            .collect()
    }

    /// Earliest frame a held start waits for. Test hook: the fast path in
    /// `resolve_due` depends on it and nothing else reports it.
    #[cfg(feature = "dev")]
    pub fn pending_earliest_for_test(&self) -> u64 {
        self.pending_earliest
    }

    /// How many starts are still held. Test hook: a burst that leaves anything
    /// here has lost a start somewhere the counters cannot see.
    #[cfg(feature = "dev")]
    pub fn pending_len_for_test(&self) -> usize {
        self.store.len()
    }

    pub fn stats(&self) -> MixStats {
        MixStats {
            active: self.voices.iter().filter(|v| v.is_active()).count(),
            long_active: self.long_active,
            ..self.stats
        }
    }

    /// Apply at most `MAX_CMDS_PER_BLOCK` commands. Leftovers stay queued in
    /// order — the queue is never drained past the budget.
    pub fn drain_commands(
        &mut self,
        queue: &Consumer,
        table: &PcmTable,
        block_start: u64,
        block_frames: usize,
    ) {
        self.drain_commands_budget(queue, table, block_start, block_frames, MAX_CMDS_PER_BLOCK);
    }

    /// Same, with an explicit budget. The offline renderer passes `usize::MAX`
    /// so a frame carrying more commands than the audio budget is applied in
    /// full, at that frame.
    #[hotpath::measure]
    pub fn drain_commands_budget(
        &mut self,
        queue: &Consumer,
        table: &PcmTable,
        block_start: u64,
        block_frames: usize,
        budget: usize,
    ) {
        // Backpressure applies to starts only: a start that cannot be held stays
        // at the head of the ring for the next block, but a stop behind it must
        // not wait for the pool — `StopAll` frees the pool, so blocking it on the
        // pool would delay a pause by as long as the queue is deep.
        let mut taken = 0usize;
        while taken < budget {
            let blocked = queue.peek_is_start() && self.store.free_room() == 0;
            if blocked {
                break;
            }
            let Some(cmd) = queue.pop() else {
                break;
            };
            self.apply(cmd, table, block_start, block_frames);
            taken += 1;
        }
        self.stats.applied += taken as u64;
        self.stats.backlog = queue.pending();
    }

    /// Stop every voice with this `sound_id` (idempotent, used by `Control`).
    /// Touches voice slots only: no allocation, no temporary table.
    pub fn stop(&mut self, sound_id: u64) {
        self.stop_sound(sound_id);
    }

    /// Stop every voice (idempotent, used by `Control`). No allocation.
    pub fn stop_all(&mut self) {
        self.stop_everything();
    }

    fn apply(&mut self, cmd: Cmd, table: &PcmTable, block_start: u64, block_frames: usize) {
        match cmd {
            Cmd::Start(start) => self.start(start, table, block_start, block_frames),
            Cmd::Stop { sound_id } => self.stop_sound(sound_id),
            Cmd::StopAll => {
                // everything written from this frame on is silence: this is the
                // only frame a pause can honestly call its end
                self.stats.silence_from_frame = Some(block_start);
                self.stats.silence_count += 1;
                self.stop_everything();
            }
        }
    }

    fn stop_sound(&mut self, sound_id: u64) {
        // no slot is reserved before the resolution phase, so a held start has
        // nothing to give back: dropping it is enough
        let mut k = 0;
        while k < self.store.len() {
            let index = self.store.used()[k];
            let drop_it = self
                .store
                .get(index)
                .is_some_and(|p| p.voice.sound_id == sound_id);
            if drop_it {
                self.stats.cancelled_held += 1;
                self.store.take(index);
            } else {
                k += 1;
            }
        }
        self.recompute_earliest();
        let mut freed_long = 0usize;
        for v in self.voices.iter_mut() {
            if v.is_active() && v.sound_id == sound_id {
                freed_long += usize::from(v.long && v.pcm.is_some());
                v.pcm = None;
                v.pending_start = None;
            }
        }
        self.long_active = self.long_active.saturating_sub(freed_long);
    }

    /// Cut every live voice of `sound_id` at `frame` instead of now. Set as the
    /// voice's `until`, which the block loop honours sample by sample, so a
    fn stop_everything(&mut self) {
        // StopAll covers what has not started yet as well
        self.stats.cancelled_held += self.store.len() as u64;
        self.store.release_all();
        // the array is empty now: the hint has to say so, or the resolution
        // phase loses its fast path for good
        self.pending_earliest = u64::MAX;
        let mut freed_long = 0usize;
        for v in self.voices.iter_mut() {
            freed_long += usize::from(v.long && v.pcm.is_some());
            v.pcm = None;
            v.pending_start = None;
        }
        self.long_active = self.long_active.saturating_sub(freed_long);
    }

    fn seen_event(&mut self, event_id: u64) -> bool {
        if event_id == 0 {
            return false;
        }
        if self.dedup.contains(&event_id) {
            return true;
        }
        self.dedup[self.dedup_head] = event_id;
        self.dedup_head = (self.dedup_head + 1) % DEDUP_SLOTS;
        false
    }

    fn start(&mut self, cmd: StartCmd, table: &PcmTable, block_start: u64, _block_frames: usize) {
        if self.seen_event(cmd.event_id) {
            self.stats.deduped += 1;
            return;
        }

        // One instance per `#WAVxx` id, exactly like beatoraja's `play0`: it
        // calls `stop(wav, channel)` before `play(...)` on every note, and its
        // channel is derived from the wav id (`id * 256 + pitch + 128`), so a
        // new note with the same id cuts the one still sounding. Two ids that
        // name the same file are different channels there and must not cut
        // each other, which is why this keys on the id and not on the decoded
        // sample: this chart aliases 19 file names across ids.
        // the new sample is resolved *before* the old voice is cut: a repeat
        // whose PCM is gone must not silence what is already playing
        let Some(pcm) = table.get(cmd.pcm) else {
            self.stats.rejected += 1;
            self.stats.rejected_no_pcm += 1;
            return;
        };

        // play0 cuts the previous instance of this chain key. A start that is due
        // now is cut here; a later one has its victim cut at its own frame by the
        // resolution phase of the block it falls into.

        let long = cmd.class == Class::Keysound
            && pcm.frames() as u32 > LONG_SOUND_SECONDS * pcm.sample_rate;
        // the long sub-pool limit is enforced by `free_slot`, which steals
        // inside the matching subset instead of refusing the sound

        let ratio = if pcm.sample_rate == self.device_rate || pcm.sample_rate == 0 {
            1.0
        } else {
            pcm.sample_rate as f64 / self.device_rate as f64
        };

        // A voice asked to start at `f` inside this block starts exactly at
        // `f`; one whose frame has already been written starts at the block
        // start instead, and that gap is the scheduling error.
        if let Some(f) = cmd.at_frame {
            if f < block_start {
                self.stats.max_start_error_frames =
                    self.stats.max_start_error_frames.max(block_start - f);
            }
        }

        // Every start waits for the resolution phase of the block its frame falls
        // into: the slot is chosen there, before anything is mixed, so the order
        // commands arrive in cannot change which voice a start takes.
        let at = cmd.at_frame.unwrap_or(block_start).max(block_start);
        if cmd.at_frame.is_some_and(|f| f < block_start) {
            self.stats.late_starts += 1;
        }
        let voice = Voice {
            pcm: Some(cmd.pcm),
            pos: cmd.from_frame as f64,
            ratio,
            gain: cmd.gain,
            class: cmd.class,
            sound_id: cmd.sound_id,
            event_id: cmd.event_id,
            source_order: cmd.source_order,
            long,
            pending_start: Some(at),
            until: cmd.until_frame,
            counted: false,
        };

        // a start whose frame is beyond this block really waits for the next one
        let waits_a_block = at >= block_start + _block_frames as u64;
        if self.store.push(Pending { at, voice }).is_some() {
            self.pending_earliest = self.pending_earliest.min(at);
            self.accepted_pending();
            if waits_a_block {
                self.stats.deferred += 1;
            }
        } else {
            {
                self.stats.pending_overflow += 1;
                self.stats.rejected += 1;
                self.stats.rejected_no_voice += 1;
                self.stats.last_reject_sound_id = cmd.sound_id;
                self.stats.last_reject_event_id = cmd.event_id;
                self.stats.last_reject_frame = at;
                self.stats.last_reject_long = long;
                self.stats.last_reject_active =
                    self.voices.iter().filter(|v| v.is_active()).count();
                self.stats.last_reject_free = self.voices.iter().filter(|v| !v.is_active()).count();
            }
        }
    }

    /// Advance one voice over the frames of this block, adding its output to `out`.
    /// Returns `true` when the voice is finished and its slot may be reused.
    #[hotpath::measure]
    fn advance_voice(
        v: &mut Voice,
        out: &mut [f32],
        ch: usize,
        frames: usize,
        block_start: u64,
        table: &PcmTable,
    ) -> bool {
        let Some(pcm_ref) = v.pcm else {
            return false;
        };

        let mut offset = 0usize;
        if let Some(at) = v.pending_start {
            if at >= block_start + frames as u64 {
                return false; // wholly in the future
            }
            offset = at.saturating_sub(block_start) as usize;
            v.pending_start = None;
        }

        let Some(pcm) = table.get(pcm_ref) else {
            v.pcm = None;
            return false;
        };
        let src_ch = pcm.channels.max(1) as usize;
        // the voice plays the sample to its physical end unless `until` cuts it
        let src_frames = pcm.frames();
        if src_frames == 0 {
            v.pcm = None;
            return false;
        }
        // At the same source and device rate the position stays integral, so the
        // stretch a voice can mix before it meets a boundary — the block, its
        // sample, or `until` — is known up front and mixed without a check per
        // frame. That path reaches every frame it may sound, so the checked loop
        // below only ever runs for a resampled voice.
        let next = if v.ratio == 1.0 {
            Self::mix_exact_run(
                v,
                out,
                ch,
                frames,
                block_start,
                offset,
                pcm,
                src_ch,
                src_frames,
            )
        } else {
            // the resampled path gets the same treatment: mix the stretch that
            // cannot cross the end of the block, the end of the source or
            // `until` without a check per frame, then let the checked loop below
            // take whatever is left from where this run stopped
            Self::mix_interp_run(
                v,
                out,
                ch,
                frames,
                block_start,
                offset,
                pcm,
                src_ch,
                src_frames,
            )
        };

        for i in next..frames {
            // a long note's tail cuts its sample even if the sample is longer
            if let Some(until) = v.until {
                if block_start + i as u64 >= until {
                    break;
                }
            }
            let frame_pos = v.pos;
            if frame_pos >= src_frames as f64 {
                break;
            }
            // a resampled voice: the position is fractional, so the sample is
            // read at the two neighbouring frames and interpolated
            let (l, r) = {
                let i0 = frame_pos as usize;
                let frac = (frame_pos - i0 as f64) as f32;
                let i1 = (i0 + 1).min(src_frames - 1);
                let sample_at = |frame: usize, ch_i: usize| -> f32 {
                    let idx = frame * src_ch + ch_i.min(src_ch - 1);
                    pcm.samples.get(idx).copied().unwrap_or(0.0)
                };
                let l = sample_at(i0, 0) * (1.0 - frac) + sample_at(i1, 0) * frac;
                let r = if src_ch > 1 {
                    sample_at(i0, 1) * (1.0 - frac) + sample_at(i1, 1) * frac
                } else {
                    l
                };
                (l, r)
            };

            let out_base = i * ch;
            if ch == 1 {
                out[out_base] += (l + r) * 0.5 * v.gain;
            } else {
                out[out_base] += l * v.gain;
                out[out_base + 1] += r * v.gain;
                for extra in 2..ch {
                    out[out_base + extra] += l * v.gain;
                }
            }
            v.pos += v.ratio;
        }

        // a voice is done when its sample ends or when its cut frame has been
        // passed; without the second case a cut voice would hold its slot forever,
        // silent and unplayable
        let cut_passed = v
            .until
            .is_some_and(|until| block_start + frames as u64 >= until);
        if v.pos >= src_frames as f64 || cut_passed {
            v.pcm = None;
            return true;
        }
        false
    }

    /// Mix the frames a resampled voice can take before it meets the end of the
    /// block, the end of the source or `until`: no `.get()`, no boundary test
    /// and no `until` test per frame. Returns the first frame left unchecked.
    ///
    /// The stretch is deliberately one frame short of the algebraic limit: the
    /// source position is accumulated frame by frame in `f64`, so the limit is
    /// computed once and rounded down, and the checked loop keeps the exact
    /// behaviour at the boundary.
    #[allow(clippy::too_many_arguments)]
    fn mix_interp_run(
        v: &mut Voice,
        out: &mut [f32],
        ch: usize,
        frames: usize,
        block_start: u64,
        offset: usize,
        pcm: &Pcm,
        src_ch: usize,
        src_frames: usize,
    ) -> usize {
        let mut end = frames;
        if let Some(until) = v.until {
            end = end.min(until.saturating_sub(block_start) as usize);
        }
        // The unchecked loop reads frame `i0` and its neighbour `i0 + 1`, so the
        // run must stop while the *next* frame still exists: `pos < src_frames - 1`,
        // not `pos < src_frames`. Without the neighbour bound a 24 kHz sample on a
        // 48 kHz device (ratio 0.5) reads one frame past the end on its last step.
        let last = src_frames.saturating_sub(1) as f64;
        if v.pos >= last {
            return offset;
        }
        let steps = ((last - v.pos) / v.ratio).floor();
        if !steps.is_finite() || steps < 2.0 {
            return offset;
        }
        // one frame of margin: the position is accumulated step by step, so the
        // algebraic limit and the accumulated one can differ by rounding
        let run = (steps as usize) - 1;
        end = end.min(offset.saturating_add(run));
        if end <= offset {
            return offset;
        }

        let gain = v.gain;
        let ratio = v.ratio;
        let samples = &pcm.samples[..];
        let mut pos = v.pos;
        let mut i = offset;
        if ch == 1 {
            while i < end {
                let i0 = pos as usize;
                let frac = (pos - i0 as f64) as f32;
                let base = i0 * src_ch;
                let base1 = base + src_ch;
                let l = samples[base] * (1.0 - frac) + samples[base1] * frac;
                let r = if src_ch > 1 {
                    samples[base + 1] * (1.0 - frac) + samples[base1 + 1] * frac
                } else {
                    l
                };
                out[i] += (l + r) * 0.5 * gain;
                i += 1;
                pos += ratio;
            }
        } else if ch == 2 {
            while i < end {
                let i0 = pos as usize;
                let frac = (pos - i0 as f64) as f32;
                let base = i0 * src_ch;
                let base1 = base + src_ch;
                let l = samples[base] * (1.0 - frac) + samples[base1] * frac;
                let r = if src_ch > 1 {
                    samples[base + 1] * (1.0 - frac) + samples[base1 + 1] * frac
                } else {
                    l
                };
                let out_base = i * 2;
                out[out_base] += l * gain;
                out[out_base + 1] += r * gain;
                i += 1;
                pos += ratio;
            }
        } else {
            while i < end {
                let i0 = pos as usize;
                let frac = (pos - i0 as f64) as f32;
                let base = i0 * src_ch;
                let base1 = base + src_ch;
                let l = samples[base] * (1.0 - frac) + samples[base1] * frac;
                let r = if src_ch > 1 {
                    samples[base + 1] * (1.0 - frac) + samples[base1 + 1] * frac
                } else {
                    l
                };
                let out_base = i * ch;
                out[out_base] += l * gain;
                out[out_base + 1] += r * gain;
                for extra in 2..ch {
                    out[out_base + extra] += l * gain;
                }
                i += 1;
                pos += ratio;
            }
        }
        v.pos = pos;
        i
    }

    /// Mix the frames of this block a voice at `ratio == 1.0` can take without
    /// meeting a boundary: no check per frame for the block end, the end of the
    /// source PCM or `until`. Returns the first frame left for the checked loop.
    #[allow(clippy::too_many_arguments)]
    fn mix_exact_run(
        v: &mut Voice,
        out: &mut [f32],
        ch: usize,
        frames: usize,
        block_start: u64,
        offset: usize,
        pcm: &Pcm,
        src_ch: usize,
        src_frames: usize,
    ) -> usize {
        let mut pos = v.pos as usize;
        let mut end = frames;
        if let Some(until) = v.until {
            end = end.min(until.saturating_sub(block_start) as usize);
        }
        if pos >= src_frames {
            end = offset;
        } else {
            end = end.min(offset + (src_frames - pos));
        }

        let gain = v.gain;
        let samples = &pcm.samples[..];
        let mut i = offset;
        if ch == 1 {
            while i < end {
                let base = pos * src_ch;
                let l = samples[base];
                let r = if src_ch > 1 { samples[base + 1] } else { l };
                out[i] += (l + r) * 0.5 * gain;
                i += 1;
                pos += 1;
            }
        } else if ch == 2 {
            while i < end {
                let base = pos * src_ch;
                let out_base = i * 2;
                out[out_base] += samples[base] * gain;
                out[out_base + 1] += if src_ch > 1 {
                    samples[base + 1] * gain
                } else {
                    samples[base] * gain
                };
                i += 1;
                pos += 1;
            }
        } else {
            while i < end {
                let base = pos * src_ch;
                let l = samples[base];
                let r = if src_ch > 1 { samples[base + 1] } else { l };
                let out_base = i * ch;
                out[out_base] += l * gain;
                out[out_base + 1] += r * gain;
                for extra in 2..ch {
                    out[out_base + extra] += l * gain;
                }
                i += 1;
                pos += 1;
            }
        }
        v.pos = pos as f64;
        i
    }

    /// The voice a start may cut, in three steps and never upwards:
    ///
    /// 1. the quietest voice of its own class and its own sub-pool, so a long
    ///    keysound replaces a long keysound and a short one a short one;
    /// 2. a long keysound may also take a short keysound voice, which is the one
    ///    way the sub-pool is crossed: a short sound never takes a long one;
    /// 3. the quietest voice of a class with strictly lower `Class::priority()`,
    ///    so a keysound may cut music and a critical sound may cut a keysound.
    ///    A long keysound voice is never the victim of this step: only another
    ///    long keysound reaches it, through step 1.
    fn pick_victim(&self, class: Class, long: bool) -> Option<usize> {
        let keysound = class == Class::Keysound;
        let quietest = |keep: &dyn Fn(&Voice) -> bool| {
            self.voices
                .iter()
                .enumerate()
                .filter(|(i, v)| v.is_active() && self.slot_owner[*i] == u16::MAX && keep(v))
                .min_by(|(_, a), (_, b)| {
                    a.gain
                        .partial_cmp(&b.gain)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(b.event_id.cmp(&a.event_id))
                })
                .map(|(i, _)| i)
        };

        let own = quietest(&|v| v.class == class && (!keysound || v.long == long));
        if own.is_some() {
            return own;
        }
        if keysound && long {
            let short = quietest(&|v| v.class == Class::Keysound && !v.long);
            if short.is_some() {
                return short;
            }
        }
        let priority = class.priority();
        quietest(&|v| v.class.priority() < priority && !(v.class == Class::Keysound && v.long))
    }

    /// A slot nobody is using, whatever the class of the caller. Never steals: a
    /// caller that can afford to wait uses this first.
    fn idle_slot(&self, _class: Class, _long: bool) -> Option<usize> {
        // a slot already promised to a chain of this block is not free
        self.voices
            .iter()
            .enumerate()
            .position(|(i, v)| !v.is_active() && self.slot_owner[i] == u16::MAX)
    }

    /// Account for an accepted holding entry: `pending_total` counts every start
    /// that went through the array. `deferred` is incremented by the caller and
    /// only for a start that has to wait for a later block.
    fn accepted_pending(&mut self) {
        self.stats.pending_total += 1;
        self.stats.pending_peak = self.stats.pending_peak.max(self.store.len());
    }

    /// Rebuild the earliest held frame from the dense list.
    fn recompute_earliest(&mut self) {
        let mut earliest = u64::MAX;
        for &index in self.store.used() {
            if let Some(p) = self.store.get(index) {
                earliest = earliest.min(p.at);
            }
        }
        self.pending_earliest = earliest;
    }

    /// Is `a` earlier in the block than `b`? Ties on the frame break by class
    /// priority (higher first), then by the chart event's own order.
    /// Order of two held starts: frame, then the class that wins first, then the
    /// chart's own order, then everything that makes the two distinguishable.
    fn due_cmp(store: &PendingStore, a: u16, b: u16) -> std::cmp::Ordering {
        let pa = store.get(a).expect("due entry");
        let pb = store.get(b).expect("due entry");
        (
            pa.at,
            std::cmp::Reverse(pa.voice.class.priority()),
            pa.voice.source_order,
            pa.voice.sound_id,
            pa.voice.long,
            pa.voice.pos as u64,
            pa.voice.until.unwrap_or(u64::MAX),
        )
            .cmp(&(
                pb.at,
                std::cmp::Reverse(pb.voice.class.priority()),
                pb.voice.source_order,
                pb.voice.sound_id,
                pb.voice.long,
                pb.voice.pos as u64,
                pb.voice.until.unwrap_or(u64::MAX),
            ))
    }

    /// A slot for one start, under the current policy: a free slot the class
    /// budget allows, then the previous instance of the same wav, then the
    /// quietest voice of its own class. The priority model replaces this next.
    fn choose_slot_for(&mut self, voice: &Voice, at: u64) -> Option<(usize, bool)> {
        let (class, long) = (voice.class, voice.long);
        // a repeat of a key that is still sounding replaces it at `at`: that is
        // play0, and it must not open a second slot while the first one rings.
        // A slot already promised to another chain of this block is not its own.
        let key = ChainKey::of(voice);
        if let Some(slot) = self.voices.iter().enumerate().position(|(i, v)| {
            v.is_active() && ChainKey::of(v) == key && self.slot_owner[i] == u16::MAX
        }) {
            self.voices[slot].until = Some(self.voices[slot].until.map_or(at, |u| u.min(at)));
            return Some((slot, false));
        }
        if let Some(slot) = self.idle_slot(class, long) {
            return Some((slot, false));
        }
        let slot = self.pick_victim(class, long)?;
        self.voices[slot].until = Some(self.voices[slot].until.map_or(at, |u| u.min(at)));
        Some((slot, true))
    }

    /// End whatever was sounding in `slot` at `at` and keep the counters right.
    /// End whatever was sounding in `slot` at `at`. Returns whether a voice was
    /// actually cut: a slot whose voice already finished is handed over silently,
    /// and neither `last_cut` nor `stolen` records it.
    fn cut_holder(&mut self, slot: usize, at: u64) -> bool {
        let sounding = self.voices[slot].is_active();
        if sounding {
            if self.voices[slot].long && self.voices[slot].pcm.is_some() {
                self.long_active = self.long_active.saturating_sub(1);
            }
            self.stats.last_cut_sound_id = self.voices[slot].sound_id;
            self.stats.last_cut_event_id = self.voices[slot].event_id;
            self.stats.last_cut_frame = at;
            self.voices[slot].pcm = None;
        }
        sounding
    }

    /// Install every start whose frame is `at`, the boundary between two
    /// segments of the block.
    fn install_at(&mut self, _ch: usize, at: usize, block_start: u64, _mixed_before: bool) {
        let frame = block_start + at as u64;
        while self.due_cursor < self.due_len {
            let due = self.due[self.due_cursor];
            let Some(p) = self.store.get(due.pending) else {
                self.due_cursor += 1;
                continue;
            };
            if p.at.saturating_sub(block_start) as usize != at {
                // `due` is sorted by frame: the rest is later
                break;
            }
            self.due_cursor += 1;
            let slot = due.slot as usize;
            let Some(pending) = self.store.take(due.pending) else {
                continue;
            };

            // a victim that finished on its own by this frame was not evicted;
            // its class is still readable before the slot is overwritten
            let was_sounding = self.cut_holder(slot, pending.at);
            let victim_class = self.voices[slot].class;
            let mut voice = pending.voice;
            voice.pending_start = None;
            let sounds = due.end > frame;
            voice.counted = sounds;
            let class = voice.class;
            self.voices[slot] = voice;
            if sounds {
                self.stats.started += 1;
                self.stats.started_by_class[class.index()] += 1;
            }
            // a victim that finished on its own by this frame was not evicted
            if due.stolen && was_sounding {
                self.stats.stolen += 1;
                self.stats.stolen_victim_by_class[victim_class.index()] += 1;
            }
            if self.voices[slot].long && self.voices[slot].pcm.is_some() {
                self.long_active += 1;
            }
        }
        // the hint is refreshed once at the end of the block, never per install
    }

    /// Pick the slot of every start this block will hear, before a single frame
    /// is mixed: the victim of a start is cut at exactly its frame, so nothing
    /// of it can leak past the handover.
    fn resolve_due(&mut self, block_start: u64, frames: usize, _table: &PcmTable) {
        let block_end = block_start + frames as u64;
        if self.pending_earliest >= block_end {
            // nothing is due in this block: no slots to choose, no maps to build
            self.chain_len = 0;
            self.due_len = 0;
            self.due_cursor = 0;
            return;
        }
        let mut removed = false;
        self.chain_len = 0;
        self.due_len = 0;
        self.due_cursor = 0;
        for owner in self.slot_owner.iter_mut() {
            *owner = u16::MAX;
        }
        let mut len = 0usize;
        for &index in self.store.used() {
            if self.store.get(index).is_some_and(|p| p.at < block_end) {
                self.due_order[len] = index;
                len += 1;
            }
        }
        self.due_order[..len].sort_unstable_by(|a, b| Self::due_cmp(&self.store, *a, *b));

        for k in 0..len {
            let idx = self.due_order[k];
            let (at, key, voice) = {
                let p = self.store.get(idx).expect("due entry");
                (p.at, ChainKey::of(&p.voice), p.voice)
            };
            let chain = (0..self.chain_len).find(|c| self.chain_keys[*c] == key);
            let (slot, stolen) = match chain {
                Some(c) => {
                    // the previous instance of this chain ends exactly where the
                    // next one starts
                    let prev = self.chain_last[c];
                    if let Some(pv) = self.store.get_mut(prev) {
                        pv.voice.until = Some(pv.voice.until.map_or(at, |u| u.min(at)));
                    }
                    self.chain_last[c] = idx;
                    (self.chain_slot[c], false)
                }
                None => match self.choose_slot_for(&voice, at) {
                    Some((slot, stolen)) => {
                        if self.chain_len < PENDING_SLOTS {
                            let c = self.chain_len;
                            self.chain_keys[c] = key;
                            self.chain_slot[c] = slot as u16;
                            self.chain_last[c] = idx;
                            self.chain_len += 1;
                            self.slot_owner[slot] = c as u16;
                        }
                        (slot as u16, stolen)
                    }
                    None => {
                        self.store.take(idx);
                        removed = true;
                        self.stats.rejected += 1;
                        self.stats.rejected_no_voice += 1;
                        continue;
                    }
                },
            };
            self.due[self.due_len] = DueSlot {
                pending: idx,
                slot,
                end: block_end,
                stolen,
            };
            self.due_len += 1;
        }

        if removed {
            // a rejected start leaves the array: the earliest frame of what is
            // left has to be recomputed, or the next blocks lose the fast path
            self.recompute_earliest();
        }

        // Each start's segment ends where the next start of the same slot begins.
        // `due` is ordered by frame, so one reverse pass replaces the nested
        // search: walking backwards, `next_by_slot` already holds the frame of the
        // next start in that slot, and `block_end` is the sentinel for "none".
        let mut next_by_slot = [block_end; MAX_VOICES];
        for k in (0..self.due_len).rev() {
            let slot = self.due[k].slot as usize;
            self.due[k].end = next_by_slot[slot];
            if let Some(p) = self.store.get(self.due[k].pending) {
                next_by_slot[slot] = p.at;
            }
        }
    }

    /// Mix one block starting at absolute frame `block_start`. Linear
    /// interpolation between source frames when the rates differ.
    #[hotpath::measure]
    pub fn mix(&mut self, out: &mut [f32], block_start: u64, table: &PcmTable) {
        for s in out.iter_mut() {
            *s = 0.0;
        }
        // filled in at the end of the block
        self.stats.last_block_peak_in = 0.0;
        self.stats.last_block_peak_out = 0.0;
        let frames = out.len() / self.device_channels;
        let ch = self.device_channels;

        // a voice is counted in `started` the first block it actually sounds
        for v in self.voices.iter_mut() {
            if v.counted || v.pcm.is_none() {
                continue;
            }
            let sounds_now = match v.pending_start {
                Some(at) => at < block_start + frames as u64,
                None => true,
            };
            if sounds_now {
                v.counted = true;
                self.stats.started += 1;
                self.stats.started_by_class[v.class.index()] += 1;
            }
        }

        let mut ended_long = 0usize;
        self.resolve_due(block_start, frames, table);
        // The block is mixed in segments delimited by the frames where a start
        // begins: within a segment every voice is summed in slot order, which is
        // the order the mixer has always used. A start is installed on its own
        // frame, between two segments, so it can never overwrite frames that
        // were already written for the voice it replaces.
        let mut cursor = 0usize;
        if self.due_len > 0 {
            self.install_at(ch, 0, block_start, false);
        }
        loop {
            while self.due_cursor < self.due_len
                && self.store.get(self.due[self.due_cursor].pending).is_none()
            {
                self.due_cursor += 1;
            }
            let next = (self.due_cursor < self.due_len)
                .then(|| {
                    self.store
                        .get(self.due[self.due_cursor].pending)
                        .map(|p| p.at.saturating_sub(block_start) as usize)
                })
                .flatten()
                .filter(|a| *a > cursor && *a < frames);
            let end = next.unwrap_or(frames);
            if end > cursor {
                let segment = &mut out[cursor * ch..end * ch];
                for v in self.voices.iter_mut() {
                    if v.pcm.is_none() {
                        continue;
                    }
                    if Self::advance_voice(
                        v,
                        segment,
                        ch,
                        end - cursor,
                        block_start + cursor as u64,
                        table,
                    ) {
                        ended_long += usize::from(v.long);
                    }
                }
            }
            match next {
                Some(a) => {
                    self.install_at(ch, a, block_start, true);
                    cursor = a;
                }
                None => break,
            }
        }
        self.long_active = self.long_active.saturating_sub(ended_long);
        debug_assert_eq!(
            self.due_cursor, self.due_len,
            "the install pass did not drain the block"
        );
        if self.due_len > 0 {
            // the block took starts: refresh the hint once, not per install
            self.recompute_earliest();
        }
        debug_assert_eq!(
            self.pending_earliest,
            self.store
                .used()
                .iter()
                .filter_map(|&index| self.store.get(index))
                .map(|p| p.at)
                .min()
                .unwrap_or(u64::MAX),
            "pending_earliest diverged from the held set at frame {}",
            block_start
        );
        // Master bus: one pass over the summed block. `-6 dB`, then a hard
        // range limit. Non-finite samples are dropped to silence — `clamp`
        // alone would pass NaN straight to the device.
        self.stats.last_block_peak_in = Self::block_peak_in(out);
        let (peak_out, clipped) = Self::master_bus(out, self.master_gain);
        self.stats.last_block_peak_out = peak_out;
        self.stats.clipped_samples += clipped;
    }

    /// Peak of the summed block, before the master bus.
    #[inline]
    #[hotpath::measure]
    fn block_peak_in(out: &[f32]) -> f32 {
        out.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    }

    /// Master bus: gain, non-finite guard, hard limit; returns the peak after
    /// the bus and how many samples were clipped.
    #[inline]
    #[hotpath::measure]
    fn master_bus(out: &mut [f32], gain: f32) -> (f32, u64) {
        let mut peak_out = 0.0f32;
        let mut clipped = 0u64;
        for s in out.iter_mut() {
            let scaled = *s * gain;
            let finite = if scaled.is_finite() { scaled } else { 0.0 };
            let limited = finite.clamp(-1.0, 1.0);
            if limited != finite {
                clipped += 1;
            }
            peak_out = peak_out.max(limited.abs());
            *s = limited;
        }
        (peak_out, clipped)
    }
}

/// Dense storage for held starts: a fixed array plus a dense list of the
/// occupied indices, so adding and removing a start is O(1) and every pass over
/// what is held walks only what exists.
///
/// `Mixer` reaches it through `store`, and the dense list is what every pass over
/// the held starts walks.
struct PendingStore {
    /// boxed: `Mixer` is a stack local in the engine, and four thousand held
    /// starts inline would blow the stack long before the pool is full
    entries: Box<[Option<Pending>]>,
    /// occupied indices, dense
    used: [u16; PENDING_SLOTS],
    /// where an index sits inside `used`
    pos: [u16; PENDING_SLOTS],
    /// free indices, stacked
    free: [u16; PENDING_SLOTS],
    free_len: usize,
    len: usize,
}

impl PendingStore {
    fn new() -> Self {
        Self {
            // `Box::new([None; N])` builds the array on the stack first, which a
            // debug build does not elide: fill the box in place instead
            entries: {
                let mut v = Vec::with_capacity(PENDING_SLOTS);
                v.resize_with(PENDING_SLOTS, || None);
                v.into_boxed_slice()
            },
            used: [0; PENDING_SLOTS],
            pos: [0; PENDING_SLOTS],
            free: std::array::from_fn(|i| i as u16),
            free_len: PENDING_SLOTS,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    /// How many starts can still be held.
    fn free_room(&self) -> usize {
        self.free_len
    }

    #[cfg(test)]
    fn is_full(&self) -> bool {
        self.free_len == 0
    }

    fn used(&self) -> &[u16] {
        &self.used[..self.len]
    }

    fn get(&self, index: u16) -> Option<&Pending> {
        self.entries[index as usize].as_ref()
    }

    fn get_mut(&mut self, index: u16) -> Option<&mut Pending> {
        self.entries[index as usize].as_mut()
    }

    /// Hold a start, returning the index it took.
    fn push(&mut self, pending: Pending) -> Option<u16> {
        if self.free_len == 0 {
            return None;
        }
        self.free_len -= 1;
        let index = self.free[self.free_len];
        self.entries[index as usize] = Some(pending);
        self.pos[index as usize] = self.len as u16;
        self.used[self.len] = index;
        self.len += 1;
        Some(index)
    }

    /// Take the held start out and free its index. This is the only place that
    /// frees one: a second one would put an index on the stack twice.
    fn take(&mut self, index: u16) -> Option<Pending> {
        let pending = self.entries[index as usize].take()?;
        let last = self.len - 1;
        let at = self.pos[index as usize] as usize;
        let moved = self.used[last];
        self.used[at] = moved;
        self.pos[moved as usize] = at as u16;
        self.len = last;
        self.free[self.free_len] = index;
        self.free_len += 1;
        Some(pending)
    }

    fn release_all(&mut self) {
        for k in 0..self.len {
            let index = self.used[k] as usize;
            self.entries[index] = None;
        }
        self.len = 0;
        self.free_len = PENDING_SLOTS;
        for (i, slot) in self.free.iter_mut().enumerate() {
            *slot = i as u16;
        }
    }

    /// The three views must agree completely: every index belongs either to
    /// `used` or to `free`, exactly once, and `pos` points back at the right slot
    /// of `used`. A duplicated index in `free` would otherwise pass unnoticed.
    #[cfg(test)]
    fn is_consistent(&self) -> bool {
        if self.len + self.free_len != PENDING_SLOTS {
            return false;
        }
        let mut seen = [false; PENDING_SLOTS];
        for k in 0..self.len {
            let index = self.used[k] as usize;
            if index >= PENDING_SLOTS || seen[index] {
                return false; // out of range or listed twice
            }
            seen[index] = true;
            if self.entries[index].is_none() || self.pos[index] as usize != k {
                return false;
            }
        }
        for k in 0..self.free_len {
            let index = self.free[k] as usize;
            if index >= PENDING_SLOTS || seen[index] {
                return false;
            }
            seen[index] = true;
            if self.entries[index].is_some() {
                return false;
            }
        }
        // every cell is accounted for, and nothing is both held and free
        seen.iter().all(|s| *s)
    }
}

#[cfg(test)]
mod mixer_size_tests {
    use super::Mixer;

    /// The real check: a `Mixer` must be constructible and usable on a small
    /// stack, which is what a debug build of the engine actually does.
    #[test]
    fn a_mixer_fits_on_a_two_megabyte_stack() {
        let handle = std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let table = crate::audio::pcm::PcmTable::with_capacity(4);
                let mut mixer = Mixer::new(48_000, 2);
                let mut out = vec![0.0f32; 512];
                mixer.mix(&mut out, 0, &table);
                mixer.stats().active
            })
            .expect("thread");
        assert_eq!(handle.join().expect("no stack overflow"), 0);
    }

    /// The mixer is a stack local in the engine: the held starts are boxed so
    /// this stays well under a thread's default stack.
    #[test]
    fn the_mixer_stays_small_enough_for_the_stack() {
        let size = std::mem::size_of::<Mixer>();
        assert!(
            size <= 200_000,
            "Mixer is {size} bytes; box more of it before raising PENDING_SLOTS"
        );
    }
}

#[cfg(test)]
mod pending_store_tests {
    use super::{Pending, PendingStore, PENDING_SLOTS};

    fn entry(at: u64) -> Pending {
        Pending {
            at,
            voice: Default::default(),
        }
    }

    #[test]
    fn filling_every_cell_leaves_no_room() {
        let mut store = PendingStore::new();
        for i in 0..PENDING_SLOTS {
            assert!(store.push(entry(i as u64)).is_some(), "cell {i} is free");
            assert!(store.is_consistent(), "after pushing {i}");
        }
        assert_eq!(store.len(), PENDING_SLOTS);
        assert!(store.is_full());
        assert_eq!(
            store.push(entry(1)),
            None,
            "a full store holds nothing more"
        );
    }

    #[test]
    fn removing_the_first_the_middle_and_the_last_agrees() {
        // the first, the middle and the last entry of the dense list
        for position in [0usize, PENDING_SLOTS / 2, PENDING_SLOTS - 1] {
            let mut store = PendingStore::new();
            for i in 0..PENDING_SLOTS {
                store.push(entry(i as u64));
            }
            let victim = store.used()[position];
            let taken = store.take(victim).expect("occupied");
            assert_eq!(taken.at, position as u64, "the entry at {position}");
            assert!(store.get(victim).is_none());
            assert_eq!(store.len(), PENDING_SLOTS - 1);
            assert!(store.is_consistent());
            let reused = store.push(entry(9_999)).expect("room again");
            assert_eq!(reused, victim, "the freed index is handed out again");
            assert!(store.is_consistent());
        }
    }

    #[test]
    fn removing_the_only_entry_is_clean() {
        let mut store = PendingStore::new();
        let index = store.push(entry(7)).expect("room");
        assert_eq!(store.take(index).map(|p| p.at), Some(7));
        assert_eq!(store.len(), 0);
        assert!(store.used().is_empty());
        assert!(store.is_consistent());
        assert_eq!(store.push(entry(8)), Some(index));
    }

    #[test]
    fn taking_a_free_index_twice_does_nothing_the_second_time() {
        let mut store = PendingStore::new();
        let index = store.push(entry(1)).expect("room");
        assert!(store.take(index).is_some());
        assert!(
            store.take(index).is_none(),
            "an empty cell has nothing to take"
        );
        assert!(store.is_consistent());
        for i in 0..PENDING_SLOTS {
            store.push(entry(i as u64));
        }
        assert!(store.is_full());
        assert!(store.is_consistent());
    }

    #[test]
    fn removing_in_an_arbitrary_order_keeps_used_and_pos_in_step() {
        let mut store = PendingStore::new();
        let mut indices = [0u16; 64];
        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = store.push(entry(i as u64)).expect("room");
        }
        // remove six of them, in an order that keeps moving the last element
        for position in [63usize, 0, 31, 1, 32, 2] {
            let victim = indices[position];
            assert!(store.take(victim).is_some(), "index {victim} was occupied");
            assert!(store.is_consistent(), "after taking {victim}");
        }
        assert_eq!(store.len(), 64 - 6);
        for &index in store.used() {
            assert!(store.get(index).is_some());
        }
    }

    #[test]
    fn release_all_empties_the_store_and_it_fills_again() {
        let mut store = PendingStore::new();
        for i in 0..PENDING_SLOTS {
            store.push(entry(i as u64));
        }
        store.release_all();
        assert_eq!(store.len(), 0);
        assert!(!store.is_full());
        assert!(store.used().is_empty());
        assert!(store.is_consistent());
        for i in 0..PENDING_SLOTS {
            assert!(store.push(entry(i as u64)).is_some());
        }
        assert!(store.is_full());
        assert!(store.is_consistent());
    }
}
