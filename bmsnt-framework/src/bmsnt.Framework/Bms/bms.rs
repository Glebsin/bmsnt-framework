//! BMS chart reading and keysound scheduling.
//!
//! Scope of this slice: header metadata, `#WAVxx` definitions, measure lengths
//! (`#xxx02`), tempo changes (inline `03` and referenced `08` via `#BPMxx`),
//! scroll stops (`09` via `#STOPxx`), and the channels that play an independent
//! keysound (`01`, `11`–`19`, `21`–`29`), the hidden lanes (`31`–`39`,
//! `41`–`49`, parsed but never scheduled) and the long-note channels
//! (`51`–`59`, `61`–`69`, two starts per pair).
//!
//! **A long-note pair has two entries, and how many of them sound depends on
//! the wav each end names.** LR2ORaja's `JudgeManager` plays the head's keysound
//! and then calls `keysound.play` for the paired tail, and
//! `AbstractAudioDriver.play0` stops the previous voice of that wav and restarts
//! it from the beginning. That restart is why beatoraja stores a tail naming the
//! head's own wav as `-2`, which its driver treats as silence, and why BMZ's
//! importer gives such a tail no sound at all. Both ends of a pair are
//! scheduled as keysounds, but the pair only carries a sound on the end that
//! names its own wav. [`HeldNote::end_sound`] holds that decision —
//! `None` when both ends name the same wav, `Some(id)` when the tail names its
//! own wav and earns a second `Cmd::Start`, and the schedule skips an end whose
//! `#WAVxx` resolves to no PCM.
//!
//! **The hidden lanes are parsed but never scheduled.** `31`–`39`/`41`–`49`
//! reach `TimeLine.getHiddenNote` in beatoraja, which feeds them to the audio
//! driver for preloading only; the play loop schedules `TimeLine.getNote` and
//! never sounds a hidden note. Charts routinely mirror their visible notes into
//! the hidden lanes, so scheduling them here would double every note.
//!
//! # Compatibility with LR2ORaja Endless Dream
//!
//! The reference for chart behaviour is LR2ORaja ED
//! (`seraxis/lr2oraja-endlessdream`, the `beatoraja` engine and its `bms`
//! model). It is the *behavioural* reference, not an architecture to copy: the
//! Rust side keeps its own design, WASAPI output and mixer. The rules taken from
//! it:
//!
//! | aspect | rule | here |
//! |---|---|---|
//! | BGM | channel `01`, background notes (`TimeLine.getBackGroundNotes`) | `#xxx01`, class `Bgm` |
//! | lanes | `11`–`19` / `21`–`29` visible notes | keysounds |
//! | hidden notes | `31`–`39` / `41`–`49` go to `TimeLine.getHiddenNote`: preloaded, never scheduled by the play loop | parsed into [`BmsChart::hidden`], never scheduled |
//! | mines | `D1`–`E9` (`MineNote`), may carry a sound | not parsed |
//! | tempo | `03` = hex BPM, `08` = id from `#BPMxx` | both applied |
//! | stops | `09` = id from `#STOPxx`, unit 1/192 of a 4-beat measure, pauses the scroll | applied |
//! | measure length | `#xxx02`, multiplier of a 4-beat measure | applied |
//! | output headroom | `BMSRenderer` scales by 0.5 (-6 dB) when writing int16 | [`crate::audio::mixer::MASTER_GAIN`] = 0.5 on the master bus |
//! | long notes | `LongNote` start/end pair; the head sounds, the tail sounds only when it names its own wav | parsed into [`BmsChart::held`], `end_sound: None` when the tail repeats the head's wav |
//! | time base | microseconds: `TimeLine.getMicroTime`, which is what the live engine schedules by (`JudgeManager`) | integer µs per event, from exact rational ticks |
//!
//! **The time base is microseconds, and that is deliberate.** BMS times are
//! rational positions under a tempo map, so this parser keeps them exact and
//! converts once, to integer microseconds, in the same unit BMZ uses — the two
//! agree on all 2566 `(time_us, wav)` tuples of the six charts measured so far.
//! beatoraja's live engine also schedules by microseconds (`Note.getMicroTime`);
//! only its *offline* `BMSRenderer` quantises to milliseconds, calling
//! `TimeLine.getMilliTime()` and `start_ms * rate / 1000`, which moves every
//! note up to 1 ms (45 frames at 44.1 kHz) earlier than the same chart plays
//! live. A byte-exact comparison against that renderer therefore needs its own
//! millisecond grid, which the `--audio-probe` path's `BMSNT_LR2_TIMES`
//! provides; the engine never uses it.
//!
//! Documented differences, none of them silent:
//!
//! * `#RANDOM`/`#IF` branch selection, `#LNOBJ` and note micro slices
//!   (`Note.getMicroStarttime`) are not implemented;
//! * mine channels are ignored entirely, so a chart whose mines carry a sound
//!   plays without it (beatoraja falls back to `defaultsound/landmine.wav`);
//! * a chained audio file whose second half changes sample rate is rejected
//!   instead of resampled;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};

use crate::audio::cache::{LoadReport, SoundCache};
use crate::audio::pcm::Pcm;
use crate::audio::pcm::PcmTable;
use crate::audio::queue::{Class, Cmd, StartCmd};
use crate::audio::render::Scheduled;

/// One keysound hit on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct KeysoundEvent {
    /// integer microseconds, the reference importer's time base
    pub time_us: i64,
    /// seconds from the start of the chart
    pub time: f64,
    /// measure the event sits in
    pub measure: u32,
    /// BMS channel it came from (`01` is BGM, `11`–`29` are playable lanes)
    pub channel: u8,
    /// `#WAVxx` id
    pub sound: u32,
    /// position inside the measure, `0.0..1.0`
    pub position: f64,
}

/// One held note: the head sounds from its `#WAVxx`, and the tail sounds as a
/// second start only when it names a different wav.
///
/// LR2ORaja plays a long note as two starts, not one sliced voice: `JudgeManager`
/// fires the head's keysound and then calls `keysound.play` again for the paired
/// tail, and `AbstractAudioDriver.play0` stops the previous voice of that wav and
/// restarts it from the beginning. A tail naming the head's wav is therefore
/// stored as `-2` by beatoraja (silent in its audio driver) and as "no end sound"
/// by BMZ, so restarting the head's voice is exactly what neither reference does.
/// Cutting one voice at `end` is equally wrong: a tail with its own wav must
/// start. Both cases live in [`HeldNote::end_sound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldNote {
    /// seconds from the start of the chart
    pub start: f64,
    /// seconds from the start of the chart, where the tail sounds
    pub end: f64,
    /// BMS channel of the head
    pub channel: u8,
    /// `#WAVxx` id at the head
    pub start_sound: u32,
    /// `#WAVxx` id at the tail, when the tail has its own sound. `None` — the
    /// tail is silent: either the chart names no wav for it, or both ends name
    /// the same wav, which beatoraja stores as -2 (silent in its audio driver)
    /// and BMZ normalizes to "no end sound" (`normalize/long_note.rs`).
    pub end_sound: Option<u32>,
}

/// A parsed chart.
#[derive(Debug, Default)]
pub struct BmsChart {
    pub title: String,
    pub artist: String,
    pub genre: String,
    /// header `#BPM`
    pub bpm: f64,
    /// `#WAVxx` → file name
    pub sounds: BTreeMap<u32, String>,
    /// `#BPMxx` definitions by id; channel `08` references them and the
    /// timeline applies every reference it can resolve
    pub bpm_table: BTreeMap<u32, f64>,
    /// keysound events, sorted by time
    pub events: Vec<KeysoundEvent>,
    /// highest measure with any data
    pub measures: u32,
    /// `#STOPxx` definitions by id, in 1/192 of a 4-beat measure; channel `09`
    /// references them and the timeline applies every reference it can resolve
    pub stop_table: BTreeMap<u32, u32>,
    /// `#BASE 62`: every two-character id in the chart — `#WAVxx`, `#BPMxx`,
    /// `#STOPxx` and the objects inside data lines — is base 62
    /// (`0-9A-Za-z`), not the base 36 (`0-9A-Z`) of an ordinary chart
    pub base62: bool,
    /// Microseconds of the last timeline entry, whether or not its `#WAVxx`
    /// resolves. A chart can end with a note naming a missing wav (`#46001:ZZ`
    /// with no `#WAVZZ`); that note starts nothing, but its moment still marks
    /// the end of the chart and the transport must not stop before it.
    pub timeline_end_us: i64,
    /// Hits on long-note channels, in chart order. Parsed but deliberately not
    /// scheduled: their entries bracket a held note, they are not one-shots.
    pub long_notes: Vec<KeysoundEvent>,
    /// Hits on the hidden lanes. Parsed and kept, never scheduled: beatoraja
    /// preloads these samples but schedules only visible notes, so mirroring a
    /// chart into the hidden lanes must not double the sound.
    pub hidden: Vec<KeysoundEvent>,
    /// Held notes with their spans, in chart order. Both ends are scheduled as
    /// their own `Cmd::Start` with their own `#WAVxx` (see [`HeldNote`]), never
    /// as one voice cut at the tail.
    pub held: Vec<HeldNote>,
    /// inline BPM changes (channel `03`) found in the chart — the count is what
    /// was *parsed*; `applied_bpm_refs` counts the `#BPMxx` references from
    /// channel `08` that the timeline resolved
    pub bpm_changes: usize,
    /// `#BPMxx` references (channel `08`) resolved and applied
    pub applied_bpm_refs: usize,
    /// `#STOPxx` references (channel 09) resolved and applied
    pub applied_stops: usize,
}

impl BmsChart {
    /// Parse a whole chart from text. Never fails on odd lines: unrecognised
    /// commands are ignored, malformed data lines are skipped.
    pub fn parse(text: &str) -> Self {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut chart = BmsChart {
            bpm: 130.0,
            ..Default::default()
        };

        // `#BASE 62` changes how every id in the file is read, so it is taken
        // from the header before any line is parsed
        let base62 = text.lines().any(|line| {
            let line = line.trim();
            line.strip_prefix("#BASE")
                .is_some_and(|rest| rest.trim() == "62")
        });
        chart.base62 = base62;

        let mut measure_len: HashMap<u32, f64> = HashMap::new();
        // measure -> (position, bpm)
        let mut tempo: HashMap<u32, Vec<(Pos, f64)>> = HashMap::new();
        // measure -> channel -> [(position, sound id)]
        let mut notes: HashMap<u32, HashMap<u8, Vec<(Pos, u32)>>> = HashMap::new();
        let mut long_notes: HashMap<u32, HashMap<u8, Vec<(Pos, u32)>>> = HashMap::new();
        let mut hidden_notes: HashMap<u32, HashMap<u8, Vec<(Pos, u32)>>> = HashMap::new();
        // measure -> [(position, BPM id)]
        let mut referenced_bpm: HashMap<u32, Vec<(Pos, u32)>> = HashMap::new();
        // measure -> [(position, STOP id)]
        let mut stops: HashMap<u32, Vec<(Pos, u32)>> = HashMap::new();

        for raw in text.lines() {
            let line = raw.trim_end_matches('\r').trim();
            if !line.starts_with('#') {
                continue;
            }
            if let Some((measure, channel, data)) = parse_data_line(line) {
                if data.trim().is_empty() {
                    continue;
                }
                match channel {
                    // measure length multiplier
                    0x02 => {
                        if let Ok(v) = data.trim().parse::<f64>() {
                            if v > 0.0 {
                                measure_len.insert(measure, v);
                            }
                        }
                    }
                    // inline BPM change: the payload is a hex BPM, not an id
                    0x03 => {
                        for (pos, text) in raw_pairs(&data) {
                            if let Ok(bpm) = u8::from_str_radix(&text, 16) {
                                if bpm > 0 {
                                    tempo.entry(measure).or_default().push((pos, bpm as f64));
                                }
                            }
                        }
                    }
                    // BPM referenced from `#BPMxx`
                    0x08 => {
                        for (pos, id) in pairs(&data, base62) {
                            if id != 0 {
                                referenced_bpm.entry(measure).or_default().push((pos, id));
                            }
                        }
                    }
                    // scroll stops referenced from `#STOPxx`
                    0x09 => {
                        for (pos, id) in pairs(&data, base62) {
                            if id != 0 {
                                stops.entry(measure).or_default().push((pos, id));
                            }
                        }
                    }
                    // Keysound-bearing channels, one independent hit each.
                    // `31`–`39`/`41`–`49` are hidden lanes and are NOT among
                    // them: beatoraja preloads their samples
                    // (`AbstractAudioDriver` walks `getHiddenNote`) but its play
                    // loop only schedules `TimeLine.getNote` (`BMSPlayer`), so
                    // a chart that mirrors its visible notes into the hidden
                    // lanes must not sound them twice here either.
                    0x01 | 0x11..=0x19 | 0x21..=0x29 => {
                        for (pos, id) in pairs(&data, base62) {
                            if id == 0 {
                                continue;
                            }
                            notes
                                .entry(measure)
                                .or_default()
                                .entry(channel)
                                .or_default()
                                .push((pos, id));
                        }
                    }
                    0x31..=0x39 | 0x41..=0x49 => {
                        for (pos, id) in pairs(&data, base62) {
                            if id == 0 {
                                continue;
                            }
                            hidden_notes
                                .entry(measure)
                                .or_default()
                                .entry(channel)
                                .or_default()
                                .push((pos, id));
                        }
                    }
                    // long-note channels: their entries bracket a held note, so
                    // they are kept aside and never turned into `Start`s
                    0x51..=0x59 | 0x61..=0x69 => {
                        for (pos, id) in pairs(&data, base62) {
                            if id == 0 {
                                continue;
                            }
                            long_notes
                                .entry(measure)
                                .or_default()
                                .entry(channel)
                                .or_default()
                                .push((pos, id));
                        }
                    }
                    _ => {}
                }
                continue;
            }

            let Some((key, value)) = split_command(line) else {
                continue;
            };
            let value = value.trim();
            let command = key.to_ascii_uppercase();
            match command.as_str() {
                "TITLE" => chart.title = value.to_string(),
                "ARTIST" => chart.artist = value.to_string(),
                "GENRE" => chart.genre = value.to_string(),
                "BPM" => {
                    if let Ok(bpm) = value.parse::<f64>() {
                        chart.bpm = bpm;
                    }
                }
                _ => {
                    if let Some(id) = strip_prefix_ci(key, "WAV") {
                        if let Some(id) = parse_id(id, base62) {
                            chart.sounds.insert(id, value.to_string());
                        }
                    } else if let Some(id) = strip_prefix_ci(key, "BPM") {
                        if let Some(id) = parse_id(id, base62) {
                            if let Ok(bpm) = value.parse::<f64>() {
                                chart.bpm_table.insert(id, bpm);
                            }
                        }
                    } else if let Some(id) = strip_prefix_ci(key, "STOP") {
                        if let Some(id) = parse_id(id, base62) {
                            if let Ok(units) = value.parse::<u32>() {
                                chart.stop_table.insert(id, units);
                            }
                        }
                    }
                }
            }
        }

        let measures = notes
            .keys()
            .chain(long_notes.keys())
            .chain(hidden_notes.keys())
            .chain(tempo.keys())
            .chain(referenced_bpm.keys())
            .chain(stops.keys())
            .chain(measure_len.keys())
            .copied()
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        chart.measures = measures;
        chart.bpm_changes = tempo.values().map(|v| v.len()).sum();

        // Walk the measures in order. Within a measure the tempo can change
        // (channels 03 and 08) and a STOP (channel 09) suspends the scroll, so
        // the time of a position is an integral over tempo segments plus the
        // accumulated stop durations. A note exactly on a STOP sounds before
        // the chart pauses, which is why the time map is recorded before the
        // stop of that position is applied.
        let mut current_bpm = if chart.bpm > 0.0 { chart.bpm } else { 130.0 };
        // Absolute tick of the measure start, and the (tick, microsecond) anchor
        // of the current tempo/stop segment. The reference rounds a note's time
        // once, measured from that anchor — not once per measure — so a chart
        // with no tempo change has one anchor at tick 0 for the whole song.
        let mut measure_start_tick = 0i64;
        let mut anchor_tick = 0i64;
        let mut anchor_us = 0i64;
        let mut anchor_bpm = if chart.bpm > 0.0 { chart.bpm } else { 130.0 };
        let mut events = Vec::new();
        let mut held: Vec<KeysoundEvent> = Vec::new();
        // every long-note hit with its absolute time, paired per channel after
        // the walk: consecutive heads/tails in one lane bracket a held note
        let mut ln_hits: Vec<(i64, u8, u32)> = Vec::new();
        let mut hidden: Vec<KeysoundEvent> = Vec::new();
        let mut applied_stops = 0usize;
        let mut applied_bpm_refs = 0usize;

        for measure in 0..measures {
            let beats = 4.0 * measure_len.get(&measure).copied().unwrap_or(1.0);

            // every timeline marker of this measure, in position order
            let mut marks: Vec<(Pos, Marker)> = Vec::new();
            for (pos, bpm) in tempo.remove(&measure).unwrap_or_default() {
                if bpm > 0.0 {
                    marks.push((pos, Marker::Bpm(bpm)));
                }
            }
            for (pos, id) in referenced_bpm.remove(&measure).unwrap_or_default() {
                if let Some(bpm) = chart.bpm_table.get(&id).copied() {
                    applied_bpm_refs += 1;
                    marks.push((pos, Marker::Bpm(bpm)));
                }
            }
            for (pos, id) in stops.remove(&measure).unwrap_or_default() {
                if let Some(units) = chart.stop_table.get(&id).copied() {
                    applied_stops += 1;
                    marks.push((pos, Marker::Stop(units as f64)));
                }
            }
            // the tick grid the whole timeline lives on: 960 ticks per beat and a
            // measure length kept at 1e-6 resolution, exactly the reference
            // importer's numbers (`bmz-chart::timing`)
            let measure_len_ratio = beats / 4.0;
            let segment_ticks = (measure_len_ratio * TICKS_PER_MEASURE * IMPORT_TICK_SCALE)
                .round()
                .max(1.0) as i64;

            // at the same tick tempo changes apply before stops
            marks.sort_by(|a, b| {
                a.0.tick(segment_ticks)
                    .cmp(&b.0.tick(segment_ticks))
                    .then_with(|| marker_order(&a.1).cmp(&marker_order(&b.1)))
            });

            // Segment map for this measure: each segment carries the *anchor* it is
            // measured from — the tick and microsecond of the last tempo or STOP —
            // so a note's time is one rounding from that anchor, exactly like the
            // reference's `tick_to_time(tick) = seg.start_time + round(tick - seg.start_tick)`.
            // Rounding the measure start and the note's offset separately is what
            // moved notes by 1 us, so nothing here stores a rounded measure start.
            let measure_end_tick = measure_start_tick + segment_ticks;
            let mut segments: Vec<(i64, i64, i64, f64)> = Vec::new();
            let mut bpm = current_bpm;

            let mut i = 0usize;
            while i < marks.len() {
                let pos_tick =
                    measure_start_tick + marks[i].0.tick(segment_ticks).clamp(0, segment_ticks);
                segments.push((anchor_tick, anchor_us, pos_tick, anchor_bpm));
                // tempo first: it applies to the segment that follows
                let mut changed = false;
                while i < marks.len()
                    && measure_start_tick + marks[i].0.tick(segment_ticks).clamp(0, segment_ticks)
                        == pos_tick
                {
                    if let Marker::Bpm(next) = marks[i].1 {
                        bpm = next;
                        changed = true;
                    }
                    i += 1;
                }
                let at_us = anchor_us + ticks_to_us(pos_tick - anchor_tick, anchor_bpm);
                let mut paused = 0i64;
                for (mpos, marker) in marks.iter() {
                    if let Marker::Stop(units) = marker {
                        if measure_start_tick + mpos.tick(segment_ticks).clamp(0, segment_ticks)
                            == pos_tick
                        {
                            // `#STOPxx` is 1/192 of a measure: the reference turns
                            // it into ticks on the unscaled grid
                            let stop_ticks = (units * (TICKS_PER_MEASURE / 192.0)) as i64;
                            paused += ((stop_ticks as f64 / TICKS_PER_BEAT) * 60.0 * 1_000_000.0
                                / bpm)
                                .round() as i64;
                        }
                    }
                }
                // a tempo change and a pause both re-anchor here: everything after
                // is measured from this tick with one rounding
                if changed || paused != 0 {
                    anchor_tick = pos_tick;
                    anchor_us = at_us + paused;
                    anchor_bpm = bpm;
                }
            }
            segments.push((anchor_tick, anchor_us, measure_end_tick, anchor_bpm));
            let measure_end_us =
                anchor_us + ticks_to_us(measure_end_tick - anchor_tick, anchor_bpm);

            // a note at a stop position sounds before the pause, so the segment
            // that *ends* at a boundary owns that boundary
            let time_at = |position: Pos| -> i64 {
                let tick = (measure_start_tick + position.tick(segment_ticks))
                    .clamp(measure_start_tick, measure_end_tick);
                let mut chosen = segments[0];
                for segment in segments.iter() {
                    if segment.0 < tick && tick <= segment.2 {
                        chosen = *segment;
                        break;
                    }
                }
                chosen.1 + ticks_to_us(tick - chosen.0, chosen.3)
            };

            if let Some(channels) = notes.remove(&measure) {
                for (channel, hits) in channels {
                    for (position, sound) in hits {
                        let time_us = time_at(position);
                        chart.timeline_end_us = chart.timeline_end_us.max(time_us);
                        // a note whose `#WAVxx` is never defined has no sample to
                        // start, and beatoraja drops it from the timeline too, but
                        // its moment still marks the end of the chart
                        if !chart.sounds.contains_key(&sound) {
                            continue;
                        }
                        events.push(KeysoundEvent {
                            time_us,
                            time: time_us as f64 / 1_000_000.0,
                            measure,
                            channel,
                            sound,
                            position: position.as_f64(),
                        });
                    }
                }
            }

            if let Some(channels) = long_notes.remove(&measure) {
                for (channel, hits) in channels {
                    for (position, sound) in hits {
                        let time_us = time_at(position);
                        chart.timeline_end_us = chart.timeline_end_us.max(time_us);
                        ln_hits.push((time_us, channel, sound));
                        held.push(KeysoundEvent {
                            time_us,
                            time: time_us as f64 / 1_000_000.0,
                            measure,
                            channel,
                            sound,
                            position: position.as_f64(),
                        });
                    }
                }
            }

            if let Some(channels) = hidden_notes.remove(&measure) {
                for (channel, hits) in channels {
                    for (position, sound) in hits {
                        let time_us = time_at(position);
                        chart.timeline_end_us = chart.timeline_end_us.max(time_us);
                        hidden.push(KeysoundEvent {
                            time_us,
                            time: time_us as f64 / 1_000_000.0,
                            measure,
                            channel,
                            sound,
                            position: position.as_f64(),
                        });
                    }
                }
            }

            // the next measure starts after every pause of this one, including
            // a stop on its last position
            measure_start_tick = measure_end_tick;
            let _ = measure_end_us;
            current_bpm = bpm;
        }

        chart.applied_stops = applied_stops;
        chart.applied_bpm_refs = applied_bpm_refs;

        // pair consecutive hits inside each lane: (head, tail), (head, tail)…
        ln_hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut lanes: HashMap<u8, Vec<(i64, u32)>> = HashMap::new();
        for (time_us, channel, sound) in ln_hits {
            lanes.entry(channel).or_default().push((time_us, sound));
        }
        let mut spans: Vec<HeldNote> = Vec::new();
        for (channel, hits) in lanes {
            let mut i = 0;
            while i + 1 < hits.len() {
                let (start, start_sound) = hits[i];
                let (end, end_sound) = hits[i + 1];
                // same wav on both ends: beatoraja stores that end as -2, which
                // its driver treats as silence, and BMZ drops the end sound the
                // same way — a second Start would stop the head's voice
                let end_sound = (end_sound != start_sound).then_some(end_sound);
                if end > start {
                    spans.push(HeldNote {
                        start: start as f64 / 1_000_000.0,
                        end: end as f64 / 1_000_000.0,
                        channel,
                        start_sound,
                        end_sound,
                    });
                }
                i += 2;
            }
        }
        spans.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        chart.held = spans;

        events.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| lane_order(a.channel).cmp(&lane_order(b.channel)))
        });
        events.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        held.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        chart.events = events;
        chart.long_notes = held;
        hidden.sort_by(|a, b| {
            a.time
                .partial_cmp(&b.time)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        chart.hidden = hidden;

        chart
    }

    /// Read and parse a chart file. Non-UTF-8 bytes are replaced rather than
    /// rejected: charts in the wild are often Shift_JIS and the metadata is not
    /// load-bearing for playback.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("read chart {}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(Self::parse(&text))
    }

    /// Time of the last keysound, in seconds.
    /// Time of the last sound in the chart, long-note tails included. A held
    /// note is scheduled as two starts, and its tail can land after the last
    /// ordinary event — the feeder parks the transport on this time, so looking
    /// only at `events` would park before the tail was ever handed to the mixer.
    pub fn last_event_time(&self) -> f64 {
        let last_event = self.events.last().map(|e| e.time).unwrap_or(0.0);
        let last_held = self.held.iter().map(|span| span.end).fold(0.0f64, f64::max);
        last_event.max(last_held)
    }

    pub fn sound_files(&self) -> impl Iterator<Item = (String, String)> + '_ {
        self.sounds
            .iter()
            .map(|(id, name)| (sound_key(*id, self.base62), name.clone()))
    }
}

/// A chart together with its decoded keysounds.
pub struct BmsSong {
    pub chart: BmsChart,
    pub cache: SoundCache,
    pub report: LoadReport,
    pub path: PathBuf,
    /// length in seconds, computed once when the chart is decoded: the walk
    /// over every event (a HashMap keyed by sound name) takes ~0.5 s on a dense
    /// chart, so neither the frame thread nor the feeder may repeat it
    pub duration: f64,
}

impl BmsSong {
    /// Frames of `pcm` up to its last audible sample.
    ///
    /// A sample rarely ends where its buffer does: encoders leave trailing
    /// silence, and an Ogg Vorbis file keeps a dither floor for as long as its
    /// granules say. Counting any non-zero sample as sound would add seconds of
    /// inaudible noise to the chart's length, so a frame counts only when the
    /// 50 ms window ending there carries at least −60 dBFS RMS — a level nobody
    /// can hear, and well under the noise floor of a quiet recording. The scan
    /// runs from the end and stops at the first qualifying window, so it costs a
    /// few thousand frames in practice.
    fn audible_frames(pcm: &Pcm) -> usize {
        /// −60 dBFS, squared below; below this a fixed-point sample is noise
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
            // only a full window is judged: a partial one at the very end would
            // compare a short burst against a full window's worth of silence
            if frames - frame >= window && sum >= needed {
                return frame + window;
            }
        }
        0
    }

    /// Time at which the last start of the chart stops sounding, in seconds:
    /// [`last_event_time`](BmsChart::last_event_time) extended by the duration of
    /// every sample that starts at or after the last note position. The progress
    /// bar and the transport park on this, so a backing track that runs past the
    /// last note is not cut short.
    pub fn audio_end_time(&self) -> f64 {
        let mut end = self
            .chart
            .last_event_time()
            .max(self.chart.timeline_end_us as f64 / 1_000_000.0);
        let mut audible: HashMap<String, f64> = HashMap::new();
        let mut consider = |start: f64, sound: u32| {
            let key = sound_key(sound, self.chart.base62);
            if let Some(entry) = self.cache.get(&key) {
                let seconds = *audible.entry(key).or_insert_with(|| {
                    let rate = entry.pcm.sample_rate.max(1) as f64;
                    Self::audible_frames(&entry.pcm) as f64 / rate
                });
                end = end.max(start + seconds);
            }
        };
        for event in &self.chart.events {
            consider(event.time, event.sound);
        }
        for span in &self.chart.held {
            consider(span.start, span.start_sound);
            if let Some(end_sound) = span.end_sound {
                consider(span.end, end_sound);
            }
        }
        end
    }

    /// Parse `path` and decode every `#WAV` entry next to it.
    #[hotpath::measure]
    pub fn load(path: &Path, table: &PcmTable) -> Result<Self> {
        Self::load_cancellable(path, table, None)?
            .ok_or_else(|| anyhow!("load of {} was cancelled", path.display()))
    }

    /// [`load`](Self::load) that can be abandoned: `Ok(None)` means the cancel
    /// flag went up mid-list, so the chart was not fully decoded and the caller
    /// must not use it. Samples decoded before the flag stay in the table — it
    /// is append-only and cannot take them back — but the caller never installs
    /// a partial chart.
    pub fn load_cancellable(
        path: &Path,
        table: &PcmTable,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Option<Self>> {
        let chart = BmsChart::load(path)?;
        let dir = path
            .parent()
            .ok_or_else(|| anyhow!("chart {} has no directory", path.display()))?;
        let mut cache = SoundCache::new();
        let report = cache.load_all_cancellable(table, dir, chart.sound_files(), cancel);
        if report.cancelled {
            return Ok(None);
        }
        let mut song = Self {
            chart,
            cache,
            report,
            path: path.to_path_buf(),
            duration: 0.0,
        };
        song.duration = song.audio_end_time();
        Ok(Some(song))
    }

    /// Keysound events whose sample decoded successfully, as offline-render
    /// commands at `sample_rate`. BGM (`01`) uses the BGM voice class, playable
    /// lanes use the keysound pool. Events whose sample is missing or failed to
    /// decode are skipped rather than faked.
    pub fn schedule_at(&self, sample_rate: u32) -> Vec<Scheduled> {
        let rate = sample_rate as f64;
        let mut out = Vec::with_capacity(self.chart.events.len());
        // the schedule is built once, in chart order, so the position in `out` is
        // the stable order the mixer will sort by
        let mut source_order = 0u64;
        // diagnostic: when a chart parses but schedules nothing, the cause is
        // always this key lookup — print what it compares
        let trace = std::env::var_os("BMSNT_SCHEDULE_LOG").is_some();
        if trace {
            crate::elog!(
                "schedule: base62={} events={} cache={}",
                self.chart.base62,
                self.chart.events.len(),
                self.cache.len()
            );
            for event in self.chart.events.iter().take(5) {
                let key = sound_key(event.sound, self.chart.base62);
                crate::elog!(
                    "schedule: event sound={} key={:?} in_cache={}",
                    event.sound,
                    key,
                    self.cache.get(&key).is_some()
                );
            }
        }
        for event in &self.chart.events {
            let Some(sound) = self.cache.get(&sound_key(event.sound, self.chart.base62)) else {
                continue;
            };
            out.push(Scheduled {
                at_frame: frames_at_us(event.time_us, rate),
                until: None,
                cmd: Cmd::Start(StartCmd {
                    sound_id: event.sound as u64,
                    event_id: 0,
                    class: if event.channel == 0x01 {
                        Class::Bgm
                    } else {
                        Class::Keysound
                    },
                    gain: 1.0,
                    pcm: sound.slot,
                    at_frame: None,
                    from_frame: 0,
                    until_frame: None,
                    source_order,
                }),
            });
            source_order += 1;
        }
        // held notes: two starts, one per end, each with the wav that end names.
        // play0 restarts a wav from the top when it is fired again, which is what
        // stops the head's sample at the tail — no `until_frame` slice is involved
        for span in &self.chart.held {
            let mut ends: Vec<(u64, u32)> = vec![(
                frames_at_us((span.start * 1_000_000.0).round() as i64, rate),
                span.start_sound,
            )];
            if let Some(end_sound) = span.end_sound {
                ends.push((
                    frames_at_us((span.end * 1_000_000.0).round() as i64, rate),
                    end_sound,
                ));
            }
            for (at, sound_id) in ends {
                let Some(sound) = self.cache.get(&sound_key(sound_id, self.chart.base62)) else {
                    continue;
                };
                out.push(Scheduled {
                    at_frame: at,
                    until: None,
                    cmd: Cmd::Start(StartCmd {
                        sound_id: sound_id as u64,
                        event_id: 0,
                        class: Class::Keysound,
                        gain: 1.0,
                        pcm: sound.slot,
                        at_frame: None,
                        from_frame: 0,
                        until_frame: None,
                        source_order,
                    }),
                });
                source_order += 1;
            }
        }
        out.sort_by_key(|s| s.at_frame);
        out
    }
}

// --- parsing helpers ---------------------------------------------------------

/// Tick grid of the timeline, the same numbers bmz-player's importer uses:
/// 960 ticks per beat, and a measure length kept at 1e-6 resolution so a short
/// `#xxx02` measure does not collapse to zero.
pub const TICKS_PER_BEAT: f64 = 960.0;
pub const TICKS_PER_MEASURE: f64 = TICKS_PER_BEAT * 4.0;
pub const IMPORT_TICK_SCALE: f64 = 1_000_000.0;

/// Play order of lanes inside one tick, matching beatoraja: the background
/// channel first, then `Lane::ALL` — scratch, key 1..7, scratch 2, key 8..14 —
/// which is NOT channel numeric order (channel `16` is scratch and is played
/// before `11`).
pub fn lane_order(channel: u8) -> u8 {
    match channel {
        0x01 => 0,
        0x16 => 1,
        0x11..=0x15 => 2 + (channel - 0x11),
        0x18 => 7,
        0x19 => 8,
        0x26 => 9,
        0x21..=0x25 => 10 + (channel - 0x21),
        0x28 => 15,
        0x29 => 16,
        _ => 32 + channel,
    }
}

/// Rounded microseconds for a delta measured in scaled ticks at `bpm`.
fn ticks_to_us(delta_ticks: i64, bpm: f64) -> i64 {
    let bpm = if bpm.is_finite() && bpm > 0.0 {
        bpm
    } else {
        1.0
    };
    let beats = delta_ticks as f64 / (TICKS_PER_BEAT * IMPORT_TICK_SCALE);
    (beats * 60.0 * 1_000_000.0 / bpm).round() as i64
}

/// A tempo change or a scroll stop inside one measure.
#[derive(Debug, Clone, Copy)]
enum Marker {
    Bpm(f64),
    Stop(f64),
}

/// Tempo changes sort before stops at the same position.
fn marker_order(marker: &Marker) -> u8 {
    match marker {
        Marker::Bpm(_) => 0,
        Marker::Stop(_) => 1,
    }
}

/// `#00111:0A0B…` → (measure, channel, data)
fn parse_data_line(line: &str) -> Option<(u32, u8, String)> {
    let body = line.strip_prefix('#')?;
    if body.len() < 7 || body.as_bytes()[5] != b':' {
        return None;
    }
    let measure = &body[..3];
    let channel = &body[3..5];
    if !measure.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let measure: u32 = measure.parse().ok()?;
    let channel = u8::from_str_radix(channel, 16).ok()?;
    Some((measure, channel, body[6..].to_string()))
}

/// `#TITLE foo` → ("TITLE", " foo"). The key keeps its own case: in a
/// `#BASE 62` chart `0a` and `0A` are different ids, so uppercasing it here
/// would silently merge them.
fn split_command(line: &str) -> Option<(&str, &str)> {
    let body = line.strip_prefix('#')?;
    let split = body.find(char::is_whitespace)?;
    Some((&body[..split], &body[split..]))
}

/// `key` starts with `prefix`, ignoring ASCII case, and the rest keeps its case.
fn strip_prefix_ci<'a>(key: &'a str, prefix: &str) -> Option<&'a str> {
    key.get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .map(|_| &key[prefix.len()..])
}

/// Position of an object inside its measure, kept as the exact fraction the
/// file wrote: `index / count`. Converting to a float first loses the last
/// microsecond on thirds and other non-binary fractions, which is exactly where
/// the reference importer and this one used to disagree by 1 ms.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Pos {
    pub num: u32,
    pub den: u32,
}

impl Pos {
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den.max(1) as f64
    }

    /// Position in scaled ticks of a measure that spans `span` ticks. Truncated,
    /// not rounded: BMZ turns the rational position into a tick with integer
    /// division (`note.offset * measure_ticks / den`), and every later time is
    /// measured from that tick.
    pub fn tick(self, span: i64) -> i64 {
        let den = self.den.max(1) as i64;
        self.num as i64 * span / den
    }

    pub fn cmp(self, other: Pos) -> std::cmp::Ordering {
        (self.num as u64 * other.den.max(1) as u64)
            .cmp(&(other.num as u64 * self.den.max(1) as u64))
    }
}

/// Split a data payload into (position, two-character text) pairs.
fn raw_pairs(data: &str) -> Vec<(Pos, String)> {
    let chars: Vec<char> = data.chars().filter(|c| !c.is_whitespace()).collect();
    let count = chars.len() / 2;
    if count == 0 {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let text: String = chars[i * 2..i * 2 + 2].iter().collect();
            (
                Pos {
                    num: i as u32,
                    den: count as u32,
                },
                text,
            )
        })
        .collect()
}

/// Split a data payload into (position, base36 value) pairs, dropping malformed
/// ones.
fn pairs(data: &str, base62: bool) -> Vec<(Pos, u32)> {
    raw_pairs(data)
        .into_iter()
        .filter_map(|(pos, text)| Some((pos, parse_id(&text, base62)?)))
        .collect()
}

/// Two-character id → number, in the base the chart declares.
fn parse_id(text: &str, base62: bool) -> Option<u32> {
    if base62 {
        let mut value = 0u32;
        for c in text.chars() {
            let digit = match c {
                '0'..='9' => c as u32 - '0' as u32,
                'A'..='Z' => c as u32 - 'A' as u32 + 10,
                'a'..='z' => c as u32 - 'a' as u32 + 36,
                _ => return None,
            };
            value = value.checked_mul(62)?.checked_add(digit)?;
        }
        Some(value)
    } else {
        parse_base36(text)
    }
}

/// Chart time in device frames, computed the way beatoraja does it: the
/// timeline carries whole milliseconds and the frame is `ms * rate / 1000` in
/// integer arithmetic, truncated. Rounding here instead would place every note
/// one frame late whenever the fractional part is at or above a half, which is
/// most notes — the mix then never lines up with the reference.
pub fn frames_at(seconds: f64, rate: f64) -> u64 {
    frames_at_us((seconds * 1_000_000.0).round() as i64, rate)
}

/// Microseconds to device frames, the reference audio clock's conversion:
/// `frame = us * rate / 1_000_000` in integer arithmetic, truncated.
pub fn frames_at_us(us: i64, rate: f64) -> u64 {
    if us <= 0 {
        return 0;
    }
    (us as f64 * rate / 1_000_000.0) as u64
}

/// Number → the two-character key the chart itself uses, so a `#WAVxx`
/// definition and the object that plays it always agree on the text.
pub fn sound_key(id: u32, base62: bool) -> String {
    let base: u32 = if base62 { 62 } else { 36 };
    let digit = |v: u32| -> char {
        match v {
            0..=9 => (b'0' + v as u8) as char,
            10..=35 => (b'A' + (v - 10) as u8) as char,
            _ => (b'a' + (v - 36) as u8) as char,
        }
    };
    let hi = (id / base) % base;
    let lo = id % base;
    format!("{}{}", digit(hi), digit(lo))
}

/// Base-36 → number, as BMS ids and payloads use `0-9A-Z`.
fn parse_base36(text: &str) -> Option<u32> {
    if text.is_empty() {
        return None;
    }
    let mut value = 0u32;
    for c in text.chars() {
        let digit = c.to_digit(36)?;
        value = value.checked_mul(36)?.checked_add(digit)?;
    }
    Some(value)
}
