//! Fixed-pool software mixer. Runs inside the audio thread: `mix` allocates
//! nothing, frees nothing, takes no locks and never blocks. Sample buffers are
//! borrowed from [`PcmTable`] through an index, so the mixer never holds or
//! drops an `Arc<Pcm>`.

use super::pcm::{PcmRef, PcmTable};
use super::queue::{Class, Cmd, Consumer, StartCmd};

/// Master bus attenuation: -6 dB, the same headroom `BMSRenderer` uses when it
/// writes int16. This is a fixed attenuation, **not** a guarantee that any
/// mix fits: ten loud voices can still exceed the range and be clipped.
pub const MASTER_GAIN: f32 = 0.501_187_2;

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
    /// commands still waiting in the queue after the last drain
    pub backlog: usize,
    /// long keysounds currently sounding (the reserved 16-slot sub-pool)
    pub long_active: usize,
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

    fn stop_everything(&mut self) {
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
        self.stop_sound(cmd.sound_id);
        let Some(pcm) = table.get(cmd.pcm) else {
            self.stats.rejected += 1;
            self.stats.rejected_no_pcm += 1;
            return;
        };

        let long = cmd.class == Class::Keysound
            && pcm.frames() as u32 > LONG_SOUND_SECONDS * pcm.sample_rate;
        // the long sub-pool limit is enforced by `free_slot`, which steals
        // inside the matching subset instead of refusing the sound

        let ratio = if pcm.sample_rate == self.device_rate || pcm.sample_rate == 0 {
            1.0
        } else {
            pcm.sample_rate as f64 / self.device_rate as f64
        };

        let Some(slot) = self.free_slot(cmd.class, long) else {
            self.stats.rejected += 1;
            self.stats.rejected_no_voice += 1;
            return;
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

        let block_end = block_start + block_frames as u64;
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
        debug_assert!(pending_start.is_none_or(|f| f < block_end || f >= block_end));

        if long {
            self.long_active += 1;
        }
        self.voices[slot] = Voice {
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
        };
        self.stats.started += 1;
    }

    /// Pick a slot for a new voice. Keysounds are split into two disjoint
    /// budgets: short sounds cannot take the 16 slots reserved for long ones.
    fn free_slot(&mut self, class: Class, long: bool) -> Option<usize> {
        let (budget, in_subset) = match class {
            Class::Keysound if long => (LONG_KEYSOUND_BUDGET, true),
            Class::Keysound => (SHORT_KEYSOUND_BUDGET, false),
            other => (other.budget(), false),
        };
        let keysound = class == Class::Keysound;
        let in_scope =
            |v: &Voice| v.is_active() && v.class == class && (!keysound || v.long == in_subset);
        let used = self.voices.iter().filter(|v| in_scope(v)).count();

        if used < budget {
            if let Some(i) = self.voices.iter().position(|v| !v.is_active()) {
                return Some(i);
            }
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
    pub fn mix(&mut self, out: &mut [f32], block_start: u64, table: &PcmTable) {
        for s in out.iter_mut() {
            *s = 0.0;
        }
        // filled in at the end of the block
        self.stats.last_block_peak_in = 0.0;
        self.stats.last_block_peak_out = 0.0;
        let frames = out.len() / self.device_channels;
        let ch = self.device_channels;

        for v in self.voices.iter_mut() {
            let Some(pcm_ref) = v.pcm else { continue };

            let mut offset = 0usize;
            if let Some(at) = v.pending_start {
                if at >= block_start + frames as u64 {
                    continue; // wholly in the future
                }
                offset = at.saturating_sub(block_start) as usize;
                v.pending_start = None;
            }

            let Some(pcm) = table.get(pcm_ref) else {
                v.pcm = None;
                continue;
            };
            let src_ch = pcm.channels.max(1) as usize;
            let src_frames = pcm.frames();
            if src_frames == 0 {
                v.pcm = None;
                continue;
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

            if v.pos >= src_frames as f64 {
                if v.long {
                    self.long_active = self.long_active.saturating_sub(1);
                }
                v.pcm = None;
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
