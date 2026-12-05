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

/// Starts that have not come due yet, each with the slot it will sound in.
///
/// The slot is chosen when the start is accepted, never later: it is either the
/// voice this start replaces (cut exactly at the new frame) or the quietest
/// victim the class policy picks, which keeps playing up to the same frame. A
/// start is therefore never mixed into the block before a slot is guaranteed for
/// it, and no voice is silenced before its own replacement is due.
///
/// The scheduler hands starts about `LOOKAHEAD_FRAMES_MS` (100 ms) early, i.e.
/// a few blocks ahead, and a block takes at most `MAX_CMDS_PER_BLOCK` commands,
/// so 4x that is comfortably above the number of starts that can be waiting at
/// once. `pending_overflow` counts the rare case where it is not; such a start
/// is refused rather than mixed.
pub const PENDING_SLOTS: usize = 4 * MAX_CMDS_PER_BLOCK;

/// A start that has not come due yet, holding the slot it will take.
struct Pending {
    /// device frame it starts at
    at: u64,
    /// slot reserved for it; freed by `until` on the voice living there now
    slot: usize,
    voice: Voice,
    /// the reserved voice's cut frame before this start took it over, restored
    /// when the start is cancelled
    prev_until: Option<u64>,
    /// true when the slot came from the eviction policy rather than from the
    /// voice of the same sound this start replaces
    stolen_slot: bool,
    /// `event_id` of the voice living in the slot when it was reserved, so a
    /// cancel only restores a slot that still holds that very voice
    reserved_event: u64,
    /// true for the first start of a chain of repeats: only it carries the
    /// original cut frame, the ones behind it just hand their frame down
    chain_head: bool,
}

/// Voice pool. A real BMS chart puts its whole backing track on channel `01`:
/// the charts measured here carry ~38 BGM events per second with a median
/// sample of 1.2 s, i.e. ~46 voices sounding at once, so a two-voice BGM budget
/// simply cut the music to shreds.
pub const MAX_VOICES: usize = 256;
pub const LONG_SOUND_SECONDS: u32 = 2;
/// keysounds at or below 2 s use this budget; the other 16 slots are reserved
pub const SHORT_KEYSOUND_BUDGET: usize = 120;
/// reserved slots for keysounds longer than 2 s — short sounds never take them
pub const LONG_KEYSOUND_BUDGET: usize = 24;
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
    /// starts held for a slot that frees later; they are counted in `started`
    /// only when they actually sound
    pub deferred: u64,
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
    long: bool,
    /// start frame is inside or after the current block
    pending_start: Option<u64>,
    /// frame the voice must be cut at (a long note's tail), if any
    until: Option<u64>,
    /// true once this voice has actually sounded and been counted in `started`
    counted: bool,
    /// source frame where the sample stops being audible; the voice ends there
    /// instead of holding its slot to the end of a long silent tail
    end_frame: usize,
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
            long: false,
            pending_start: None,
            until: None,
            counted: false,
            end_frame: 0,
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
    pending: [Option<Pending>; PENDING_SLOTS],
    device_rate: u32,
    device_channels: usize,
    dedup: [u64; DEDUP_SLOTS],
    dedup_head: usize,
    stats: MixStats,
    long_active: usize,
    master_gain: f32,
}

impl Mixer {
    pub fn new(device_rate: u32, device_channels: usize) -> Self {
        Self {
            voices: std::array::from_fn(|_| Voice::default()),
            pending: std::array::from_fn(|_| None),
            device_rate,
            device_channels: device_channels.max(1),
            dedup: [0; DEDUP_SLOTS],
            dedup_head: 0,
            stats: MixStats::default(),
            long_active: 0,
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
        let taken = queue.drain(budget, |cmd| {
            self.apply(cmd, table, block_start, block_frames);
        });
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
        // a held start for this sound must never sound after a stop
        for held in self.pending.iter_mut() {
            match held.take() {
                Some(pending) if pending.voice.sound_id == sound_id => {
                    // only the head of a chain carries the original cut frame:
                    // restoring it from a leg would erase it with `None`
                    let slot = pending.slot;
                    if pending.chain_head
                        && self.voices[slot].is_active()
                        && self.voices[slot].event_id == pending.reserved_event
                    {
                        self.voices[slot].until = pending.prev_until;
                    }
                }
                other => *held = other,
            }
        }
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
    /// repeat inside one block keeps the old voice until its own start.
    fn cut_at(&mut self, sound_id: u64, frame: u64) {
        for v in self.voices.iter_mut() {
            if v.is_active() && v.sound_id == sound_id {
                v.until = Some(v.until.map_or(frame, |until| until.min(frame)));
            }
        }
    }

    fn stop_everything(&mut self) {
        // StopAll covers what has not started yet as well
        for held in self.pending.iter_mut() {
            *held = None;
        }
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

    fn start(&mut self, cmd: StartCmd, table: &PcmTable, block_start: u64, block_frames: usize) {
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

        // play0 cuts the previous instance of this wav. A start that is due now
        // cuts now; a later one is cut at its own frame by `hold_until`, which
        // only touches anything once it has accepted the start.
        let future = cmd.at_frame.filter(|at| *at > block_start);
        if future.is_none() {
            self.stop_sound(cmd.sound_id);
        }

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

        let pending_start = match cmd.at_frame {
            // inside this block or later: the exact frame is honoured
            Some(f) if f >= block_start => Some(f),
            // already behind us: those samples are gone, start now and count it
            Some(_) => {
                self.stats.late_starts += 1;
                None
            }
            None => None,
        };

        let voice = Voice {
            pcm: Some(cmd.pcm),
            // a carried voice resumes mid-sample: its source position is where
            // the seek landed, not the head of the buffer
            pos: cmd.from_frame as f64,
            ratio,
            gain: cmd.gain,
            class: cmd.class,
            sound_id: cmd.sound_id,
            event_id: cmd.event_id,
            long,
            pending_start,
            until: cmd.until_frame,
            counted: false,
            end_frame: Self::audible_frames(pcm),
        };

        // 1. an idle slot the class budget allows, 2. a slot that is reserved
        // for this start and frees at its frame, 3. a steal.
        if let Some(slot) = self.idle_slot(cmd.class, long) {
            if long {
                self.long_active += 1;
            }
            // a start placed in a free slot is accepted: the previous instance
            // of this wav is cut at the new frame, exactly as play0 does
            if let Some(at) = future {
                self.cut_at(cmd.sound_id, at);
            }
            self.voices[slot] = voice;
            // `started` is counted when the voice first sounds, in `mix`
            return;
        }
        if let Some(at) = cmd.at_frame.filter(|at| *at > block_start) {
            // A start whose frame is in a later block must not reserve a victim
            // now: at that moment the pool will look different. It waits with no
            // slot and takes one when it is due, exactly like the player that
            // hands it over only then.
            if at >= block_start + block_frames as u64 {
                if let Some(slot) = self.pending.iter().position(|p| p.is_none()) {
                    self.pending[slot] = Some(Pending {
                        at,
                        slot: usize::MAX,
                        voice,
                        prev_until: None,
                        stolen_slot: false,
                        reserved_event: 0,
                        chain_head: false,
                    });
                    self.accepted_pending();
                } else {
                    self.stats.pending_overflow += 1;
                    self.stats.rejected += 1;
                    self.stats.rejected_no_voice += 1;
                }
                return;
            }
            self.hold_until(cmd.class, long, cmd.sound_id, at, voice);
            return;
        }
        match self.free_slot(cmd.class, long) {
            Some(slot) => {
                if long {
                    self.long_active += 1;
                }
                self.voices[slot] = voice;
            }
            None => {
                self.stats.rejected += 1;
                self.stats.rejected_no_voice += 1;
                self.stats.last_reject_sound_id = cmd.sound_id;
                self.stats.last_reject_event_id = cmd.event_id;
                self.stats.last_reject_frame = cmd.at_frame.unwrap_or(block_start);
                self.stats.last_reject_long = long;
                self.stats.last_reject_active =
                    self.voices.iter().filter(|v| v.is_active()).count();
                self.stats.last_reject_free = self.voices.iter().filter(|v| !v.is_active()).count();
            }
        }
    }

    /// Source frame where the sample stops being audible: the last frame whose
    /// 50 ms window carries at least -60 dBFS RMS. A long sample with a silent or
    /// dithered tail would otherwise hold a voice slot for seconds after it stopped
    /// being heard, and a dense chart runs out of slots because of it.
    fn audible_frames(pcm: &Pcm) -> usize {
        const FLOOR: f32 = 1.0 / 1024.0;
        let channels = pcm.channels.max(1) as usize;
        let frames = pcm.frames();
        if frames == 0 {
            return 0;
        }
        let window = (pcm.sample_rate as usize / 20).max(1);
        let needed = FLOOR * FLOOR * window as f32;
        let mut ring = vec![0.0f32; window];
        let mut sum = 0.0f32;
        for frame in (0..frames).rev() {
            let base = frame * channels;
            let peak = pcm.samples[base..base + channels]
                .iter()
                .fold(0.0f32, |m, s| m.max(s.abs()));
            let slot = frame % window;
            sum -= ring[slot];
            ring[slot] = peak * peak;
            sum += ring[slot];
            if frames - frame >= window && sum >= needed {
                return frame + window;
            }
        }
        0
    }

    /// Advance one voice over the frames of this block, adding its output to `out`.
    /// Returns `true` when the voice is finished and its slot may be reused.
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
        // the voice stops where the sample stops being audible, not where its
        // buffer ends: a long tail of near-silence must not hold a slot
        let src_frames = match v.end_frame {
            0 => pcm.frames(),
            end => end.min(pcm.frames()),
        };
        if src_frames == 0 {
            v.pcm = None;
            return false;
        }

        for i in offset..frames {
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

    /// Pick a slot for a new voice. Keysounds are split into two disjoint
    /// budgets: short sounds cannot take the 16 slots reserved for long ones.
    /// Hold a start that has not come due yet, with the slot it will sound in.
    ///
    /// The slot is the voice this start replaces when the sound is already
    /// playing (exactly play0's cut at the new frame), otherwise the quietest
    /// victim the class policy allows. Either way that voice keeps sounding up
    /// to `at` and is cut there, so nothing is silenced early and the new start
    /// never mixes before its slot is guaranteed.
    fn hold_until(&mut self, class: Class, long: bool, sound_id: u64, at: u64, voice: Voice) {
        // nothing may change unless the start is accepted: check for room first
        let Some(free_slot) = self.pending.iter().position(|p| p.is_none()) else {
            self.stats.pending_overflow += 1;
            self.stats.rejected += 1;
            self.stats.rejected_no_voice += 1;
            return;
        };

        // a start already held for this sound will itself be the voice to take
        // over, so chain onto its slot instead of reserving another one
        if let Some(index) = self
            .pending
            .iter()
            .enumerate()
            .filter(|(_, p)| p.as_ref().is_some_and(|p| p.voice.sound_id == sound_id))
            .max_by_key(|(_, p)| p.as_ref().map(|p| p.at).unwrap_or(0))
            .map(|(i, _)| i)
        {
            let (slot, reserved_event) = {
                let held = self.pending[index].as_ref().expect("checked");
                (held.slot, held.reserved_event)
            };
            if let Some(held) = self.pending[index].as_mut() {
                held.voice.until = Some(held.voice.until.map_or(at, |until| until.min(at)));
            }
            self.pending[free_slot] = Some(Pending {
                at,
                slot,
                voice,
                prev_until: None,
                stolen_slot: false,
                reserved_event,
                chain_head: false,
            });
            self.accepted_pending();
            return;
        }

        let own_slot = self
            .voices
            .iter()
            .position(|v| v.is_active() && v.sound_id == sound_id);
        let slot = match own_slot {
            Some(slot) => slot,
            // a victim must not already be promised to another held start
            None => match self.pick_victim(class, long) {
                Some(slot) => slot,
                None => match self.steal_any(class, long) {
                    Some(slot) => slot,
                    None => {
                        self.stats.rejected += 1;
                        self.stats.rejected_no_voice += 1;
                        self.stats.last_reject_sound_id = sound_id;
                        self.stats.last_reject_frame = at;
                        self.stats.last_reject_long = long;
                        self.stats.last_reject_active =
                            self.voices.iter().filter(|v| v.is_active()).count();
                        self.stats.last_reject_free =
                            self.voices.iter().filter(|v| !v.is_active()).count();
                        return;
                    }
                },
            },
        };
        let prev_until = self.voices[slot].until;
        let reserved_event = self.voices[slot].event_id;
        self.voices[slot].until = Some(prev_until.map_or(at, |until| until.min(at)));
        self.pending[free_slot] = Some(Pending {
            at,
            slot,
            voice,
            prev_until,
            stolen_slot: own_slot.is_none(),
            reserved_event,
            chain_head: true,
        });
        self.accepted_pending();
    }

    fn accepted_pending(&mut self) {
        self.stats.deferred += 1;
        let held = self.pending.iter().flatten().count();
        self.stats.pending_peak = self.stats.pending_peak.max(held);
    }

    /// Pick the slot a start that waited without one will use: a free slot if
    /// there is one, otherwise the quietest voice of its own subset, cut at `at`.
    fn resolve_slot(&mut self, at: u64, sound_id: u64, long: bool) -> Option<(usize, bool)> {
        if let Some(slot) = self.voices.iter().position(|v| !v.is_active()) {
            return Some((slot, false));
        }
        let slot = self
            .voices
            .iter()
            .position(|v| v.is_active() && v.sound_id == sound_id)
            .or_else(|| self.steal_any(Class::Keysound, long))?;
        self.voices[slot].until = Some(self.voices[slot].until.map_or(at, |u| u.min(at)));
        Some((slot, true))
    }

    /// The quietest voice of the class's own subset even if another start has
    /// already reserved it. Two starts then share one slot in sequence, which is
    /// what a dense chart needs: LR2 has no voice cap at all, so refusing is
    /// worse than sharing.
    fn steal_any(&self, class: Class, long: bool) -> Option<usize> {
        let in_subset = match class {
            Class::Keysound => long,
            _ => false,
        };
        let keysound = class == Class::Keysound;
        self.voices
            .iter()
            .enumerate()
            .filter(|(_, v)| {
                v.is_active() && v.class == class && (!keysound || v.long == in_subset)
            })
            .min_by(|(_, a), (_, b)| {
                a.gain
                    .partial_cmp(&b.gain)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.event_id.cmp(&a.event_id))
            })
            .map(|(i, _)| i)
    }

    /// The quietest voice of the class's own subset, without freeing it: the
    /// caller cuts it at a later frame so it can sound until then.
    fn pick_victim(&self, class: Class, long: bool) -> Option<usize> {
        let in_subset = match class {
            Class::Keysound => long,
            _ => false,
        };
        let keysound = class == Class::Keysound;
        let in_scope =
            |v: &Voice| v.is_active() && v.class == class && (!keysound || v.long == in_subset);
        self.voices
            .iter()
            .enumerate()
            .filter(|(i, v)| in_scope(v) && !self.pending.iter().flatten().any(|p| p.slot == *i))
            .min_by(|(_, a), (_, b)| {
                a.gain
                    .partial_cmp(&b.gain)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.event_id.cmp(&a.event_id))
            })
            .map(|(i, _)| i)
    }

    /// A slot nobody is using, if the class budget allows taking one. Never
    /// steals: a caller that can afford to wait uses this first.
    fn idle_slot(&self, class: Class, long: bool) -> Option<usize> {
        let (budget, in_subset) = match class {
            Class::Keysound if long => (LONG_KEYSOUND_BUDGET, true),
            Class::Keysound => (SHORT_KEYSOUND_BUDGET, false),
            other => (other.budget(), false),
        };
        let keysound = class == Class::Keysound;
        let in_scope =
            |v: &Voice| v.is_active() && v.class == class && (!keysound || v.long == in_subset);
        let used = self.voices.iter().filter(|v| in_scope(v)).count();

        if used < budget || long {
            if let Some(i) = self.voices.iter().position(|v| !v.is_active()) {
                return Some(i);
            }
        }
        None
    }

    /// Steal a slot for a new voice, inside the class's own subset only.
    fn free_slot(&mut self, class: Class, long: bool) -> Option<usize> {
        let in_subset = match class {
            Class::Keysound => long,
            _ => false,
        };
        let keysound = class == Class::Keysound;
        let in_scope =
            |v: &Voice| v.is_active() && v.class == class && (!keysound || v.long == in_subset);

        if let Some(i) = self.idle_slot(class, long) {
            return Some(i);
        }

        // budget or pool exhausted: steal the quietest voice of the same
        // subset only — Critical/Ui/Bgm are never taken by Keysound
        let victim = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, v)| in_scope(v))
            .min_by(|(_, a), (_, b)| {
                a.gain
                    .partial_cmp(&b.gain)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(b.event_id.cmp(&a.event_id))
            })
            .map(|(i, _)| i);

        if let Some(i) = victim {
            if self.voices[i].long && self.voices[i].pcm.is_some() {
                self.long_active = self.long_active.saturating_sub(1);
            }
            self.voices[i] = Voice::default();
            self.stats.stolen += 1;
            Some(i)
        } else {
            None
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
            }
        }

        let mut ended_long = 0usize;
        for v in self.voices.iter_mut() {
            if Self::advance_voice(v, out, ch, frames, block_start, table) {
                ended_long += usize::from(v.long);
            }
        }
        self.long_active = self.long_active.saturating_sub(ended_long);

        // held starts whose frame is inside this block, in frame order: each one
        // already owns a slot, whose previous voice was cut at exactly this frame
        loop {
            let next = self
                .pending
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    p.as_ref()
                        .is_some_and(|p| p.at < block_start + frames as u64)
                })
                .min_by_key(|(_, p)| p.as_ref().map(|p| p.at).unwrap_or(u64::MAX))
                .map(|(i, _)| i);
            let Some(index) = next else { break };
            let pending = self.pending[index].take().expect("checked above");
            let pending = if pending.slot == usize::MAX {
                // it waited without a slot: take one now, cutting the quietest
                // voice of its own class at this very frame
                match self.resolve_slot(pending.at, pending.voice.sound_id, pending.voice.long) {
                    Some((slot, stolen)) => Pending {
                        slot,
                        stolen_slot: stolen,
                        ..pending
                    },
                    None => {
                        self.stats.rejected += 1;
                        self.stats.rejected_no_voice += 1;
                        continue;
                    }
                }
            } else {
                pending
            };
            if self.voices[pending.slot].is_active() {
                // the voice that held this slot is done at this frame: end it
                // here rather than refusing the start that was promised the slot
                if self.voices[pending.slot].long {
                    self.long_active = self.long_active.saturating_sub(1);
                }
                self.voices[pending.slot].pcm = None;
            }
            self.stats.last_cut_sound_id = self.voices[pending.slot].sound_id;
            self.stats.last_cut_event_id = self.voices[pending.slot].event_id;
            self.stats.last_cut_frame = pending.at;
            let mut voice = pending.voice;
            voice.pending_start = Some(pending.at);
            // it sounds in this block, so it is counted here and only here
            voice.counted = true;
            Self::advance_voice(&mut voice, out, ch, frames, block_start, table);
            if voice.long && voice.pcm.is_some() {
                self.long_active += 1;
            }
            self.voices[pending.slot] = voice;
            self.stats.started += 1;
            if pending.stolen_slot {
                self.stats.stolen += 1;
            }
        }
        // Master bus: one pass over the summed block. `-6 dB`, then a hard
        // range limit. Non-finite samples are dropped to silence — `clamp`
        // alone would pass NaN straight to the device.
        self.stats.last_block_peak_in = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let mut peak_out = 0.0f32;
        let mut clipped = 0u64;
        for s in out.iter_mut() {
            let scaled = *s * self.master_gain;
            let finite = if scaled.is_finite() { scaled } else { 0.0 };
            let limited = finite.clamp(-1.0, 1.0);
            if limited != finite {
                clipped += 1;
            }
            peak_out = peak_out.max(limited.abs());
            *s = limited;
        }
        self.stats.last_block_peak_out = peak_out;
        self.stats.clipped_samples += clipped;
    }
}
