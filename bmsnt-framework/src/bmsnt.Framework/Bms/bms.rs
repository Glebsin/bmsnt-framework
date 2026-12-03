//! BMS chart reading and keysound scheduling.
//!
//! Scope of this slice: header metadata, `#WAVxx` definitions, measure lengths
//! (`#xxx02`), tempo changes (inline `03` and referenced `08` via `#BPMxx`),
//! scroll stops (`09` via `#STOPxx`), and the channels that play an independent
//! keysound (`01`, `11`–`19`, `21`–`29`, `31`–`39`, `41`–`49`).
//!
//! **Long-note channels (`51`–`59`, `61`–`69`) are not scheduled.** Their
//! payload is not a set of independent hits: two entries bracket one note, the
//! sample holds for the span between them, and a note may cross a measure
//! boundary. Emitting ordinary `Start`s for them would play a release-and-hold
//! sample as a one-shot at the wrong length, so the raw hits are parsed into
//! [`BmsChart::long_notes`] (and nothing else) until note spans are
//! implemented.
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
//! | hidden notes | `31`–`39` / `41`–`49` are invisible but still sound (`TimeLine.getHiddenNote` is fed to the audio driver) | keysounds, no lane drawing yet |
//! | mines | `D1`–`E9` (`MineNote`), may carry a sound | not parsed |
//! | tempo | `03` = hex BPM, `08` = id from `#BPMxx` | both applied |
//! | stops | `09` = id from `#STOPxx`, unit 1/192 of a 4-beat measure, pauses the scroll | applied |
//! | measure length | `#xxx02`, multiplier of a 4-beat measure | applied |
//! | output headroom | `BMSRenderer` scales by 0.5 (-6 dB) when writing int16 | not yet — master bus is M4 |
//! | long notes | `LongNote` start/end pair, sample starts at the head | parsed into [`BmsChart::long_notes`], not scheduled (M4) |
//!
//! Documented differences, none of them silent:
//!
//! * long-note channels are parsed but not scheduled (see above);
//! * `#RANDOM`/`#IF` branch selection, `#LNOBJ` and note micro slices
//!   (`Note.getMicroStarttime`) are not implemented;
//! * mine channels are ignored entirely, so a chart whose mines carry a sound
//!   plays without it (beatoraja falls back to `defaultsound/landmine.wav`);
//! * a chained audio file whose second half changes sample rate is rejected
//!   instead of resampled;
//! * no -6 dB output headroom yet, so dense charts exceed full scale (M4).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};

use crate::audio::cache::{LoadReport, SoundCache};
use crate::audio::pcm::PcmTable;
use crate::audio::queue::{Class, Cmd, StartCmd};
use crate::audio::render::Scheduled;

/// One keysound hit on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct KeysoundEvent {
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

/// One held note: the head sounds at `start` and is cut at `end`, which is how
/// beatoraja plays a long note — the head's sample is sliced to the note.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldNote {
    /// seconds from the start of the chart
    pub start: f64,
    /// seconds from the start of the chart, where the sample is cut
    pub end: f64,
    /// BMS channel of the head
    pub channel: u8,
    /// `#WAVxx` id at the head
    pub sound: u32,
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
    /// Hits on long-note channels, in chart order. Parsed but deliberately not
    /// scheduled: their entries bracket a held note, they are not one-shots.
    pub long_notes: Vec<KeysoundEvent>,
    /// Held notes with their spans, in chart order — scheduled as one voice per
    /// head, cut at the tail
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

        let mut measure_len: HashMap<u32, f64> = HashMap::new();
        // measure -> (position, bpm)
        let mut tempo: HashMap<u32, Vec<(f64, f64)>> = HashMap::new();
        // measure -> channel -> [(position, sound id)]
        let mut notes: HashMap<u32, HashMap<u8, Vec<(f64, u32)>>> = HashMap::new();
        let mut long_notes: HashMap<u32, HashMap<u8, Vec<(f64, u32)>>> = HashMap::new();
        // measure -> [(position, BPM id)]
        let mut referenced_bpm: HashMap<u32, Vec<(f64, u32)>> = HashMap::new();
        // measure -> [(position, STOP id)]
        let mut stops: HashMap<u32, Vec<(f64, u32)>> = HashMap::new();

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
                        for (pos, id) in pairs(&data) {
                            if id != 0 {
                                referenced_bpm.entry(measure).or_default().push((pos, id));
                            }
                        }
                    }
                    // scroll stops referenced from `#STOPxx`
                    0x09 => {
                        for (pos, id) in pairs(&data) {
                            if id != 0 {
                                stops.entry(measure).or_default().push((pos, id));
                            }
                        }
                    }
                    // Keysound-bearing channels, one independent hit each.
                    // `31`–`39`/`41`–`49` are hidden (invisible) lanes: they
                    // never show on screen but their notes still sound, which
                    // is what beatoraja does with `TimeLine.getHiddenNote`.
                    0x01 | 0x11..=0x19 | 0x21..=0x29 | 0x31..=0x39 | 0x41..=0x49 => {
                        for (pos, id) in pairs(&data) {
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
                    // long-note channels: their entries bracket a held note, so
                    // they are kept aside and never turned into `Start`s
                    0x51..=0x59 | 0x61..=0x69 => {
                        for (pos, id) in pairs(&data) {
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
            match key.as_str() {
                "TITLE" => chart.title = value.to_string(),
                "ARTIST" => chart.artist = value.to_string(),
                "GENRE" => chart.genre = value.to_string(),
                "BPM" => {
                    if let Ok(bpm) = value.parse::<f64>() {
                        chart.bpm = bpm;
                    }
                }
                _ => {
                    if let Some(id) = key.strip_prefix("WAV") {
                        if let Some(id) = parse_base36(id) {
                            chart.sounds.insert(id, value.to_string());
                        }
                    } else if let Some(id) = key.strip_prefix("BPM") {
                        if let Some(id) = parse_base36(id) {
                            if let Ok(bpm) = value.parse::<f64>() {
                                chart.bpm_table.insert(id, bpm);
                            }
                        }
                    } else if let Some(id) = key.strip_prefix("STOP") {
                        if let Some(id) = parse_base36(id) {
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
        let mut measure_start = 0.0f64;
        let mut events = Vec::new();
        let mut held: Vec<KeysoundEvent> = Vec::new();
        // every long-note hit with its absolute time, paired per channel after
        // the walk: consecutive heads/tails in one lane bracket a held note
        let mut ln_hits: Vec<(f64, u8, u32)> = Vec::new();
        let mut applied_stops = 0usize;
        let mut applied_bpm_refs = 0usize;

        // A STOP value is 1/192 of a measure, and a measure is four beats,
        // so one beat is 48 units and the pause is `units / 48` beats long.
        const STOP_UNITS_PER_BEAT: f64 = 48.0;

        for measure in 0..measures {
            let beats = 4.0 * measure_len.get(&measure).copied().unwrap_or(1.0);

            // every timeline marker of this measure, in position order
            let mut marks: Vec<(f64, Marker)> = Vec::new();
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
            // at the same position tempo changes apply before stops
            marks.sort_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| marker_order(&a.1).cmp(&marker_order(&b.1)))
            });

            // Segment map for this measure: (start position, time at that
            // position, end position, tempo over the segment). A STOP closes
            // the segment at its position and shifts the time that every later
            // segment starts from, so a note after the pause — in this measure
            // or any later one — lands on the shifted time.
            let mut segments: Vec<(f64, f64, f64, f64)> = Vec::new();
            let mut cursor = 0.0f64;
            let mut t = measure_start;
            let mut bpm = current_bpm;

            let mut i = 0usize;
            while i < marks.len() {
                let pos = marks[i].0.clamp(0.0, 1.0);
                segments.push((cursor, t, pos, bpm));
                t += (pos - cursor).max(0.0) * beats * 60.0 / bpm;
                cursor = pos;
                // tempo first: it applies to the segment that follows
                while i < marks.len() && (marks[i].0 - pos).abs() < f64::EPSILON {
                    if let Marker::Bpm(next) = marks[i].1 {
                        bpm = next;
                    }
                    i += 1;
                }
                // then the pauses at this position, which do not move notes
                // sitting exactly here but do move everything after
                for (mpos, marker) in marks.iter() {
                    if let Marker::Stop(units) = marker {
                        if (*mpos - pos).abs() < f64::EPSILON {
                            t += units / STOP_UNITS_PER_BEAT * 60.0 / bpm;
                        }
                    }
                }
            }
            segments.push((cursor, t, 1.0, bpm));
            let measure_end = t + (1.0 - cursor).max(0.0) * beats * 60.0 / bpm;

            // a note at a stop position sounds before the pause, so the segment
            // that *ends* at a boundary owns that boundary
            let time_at = |position: f64| -> f64 {
                let position = position.clamp(0.0, 1.0);
                if position <= 0.0 {
                    return measure_start;
                }
                let mut chosen = segments[0];
                for segment in segments.iter() {
                    if segment.0 < position && position <= segment.2 + f64::EPSILON {
                        chosen = *segment;
                        break;
                    }
                }
                chosen.1 + (position - chosen.0).max(0.0) * beats * 60.0 / chosen.3
            };

            if let Some(channels) = notes.remove(&measure) {
                for (channel, hits) in channels {
                    for (position, sound) in hits {
                        // a note whose `#WAVxx` is never defined has no sample to
                        // start, and beatoraja drops it from the timeline too
                        if !chart.sounds.contains_key(&sound) {
                            continue;
                        }
                        events.push(KeysoundEvent {
                            time: time_at(position),
                            measure,
                            channel,
                            sound,
                            position,
                        });
                    }
                }
            }

            if let Some(channels) = long_notes.remove(&measure) {
                for (channel, hits) in channels {
                    for (position, sound) in hits {
                        let time = time_at(position);
                        ln_hits.push((time, channel, sound));
                        held.push(KeysoundEvent {
                            time,
                            measure,
                            channel,
                            sound,
                            position,
                        });
                    }
                }
            }

            // the next measure starts after every pause of this one, including
            // a stop on its last position
            measure_start = measure_end;
            current_bpm = bpm;
        }

        chart.applied_stops = applied_stops;
        chart.applied_bpm_refs = applied_bpm_refs;

        // pair consecutive hits inside each lane: (head, tail), (head, tail)…
        ln_hits.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut lanes: HashMap<u8, Vec<(f64, u32)>> = HashMap::new();
        for (time, channel, sound) in ln_hits {
            lanes.entry(channel).or_default().push((time, sound));
        }
        let mut spans: Vec<HeldNote> = Vec::new();
        for (channel, hits) in lanes {
            let mut i = 0;
            while i + 1 < hits.len() {
                let (start, sound) = hits[i];
                let (end, _) = hits[i + 1];
                if end > start {
                    spans.push(HeldNote {
                        start,
                        end,
                        channel,
                        sound,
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
                .then(a.channel.cmp(&b.channel))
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
    pub fn last_event_time(&self) -> f64 {
        self.events.last().map(|e| e.time).unwrap_or(0.0)
    }

    pub fn sound_files(&self) -> impl Iterator<Item = (String, String)> + '_ {
        self.sounds
            .iter()
            .map(|(id, name)| (format!("{id:02X}"), name.clone()))
    }
}

/// A chart together with its decoded keysounds.
pub struct BmsSong {
    pub chart: BmsChart,
    pub cache: SoundCache,
    pub report: LoadReport,
    pub path: PathBuf,
}

impl BmsSong {
    /// Parse `path` and decode every `#WAV` entry next to it.
    pub fn load(path: &Path, table: &PcmTable) -> Result<Self> {
        let chart = BmsChart::load(path)?;
        let dir = path
            .parent()
            .ok_or_else(|| anyhow!("chart {} has no directory", path.display()))?;
        let mut cache = SoundCache::new();
        let report = cache.load_all(table, dir, chart.sound_files());
        Ok(Self {
            chart,
            cache,
            report,
            path: path.to_path_buf(),
        })
    }

    /// Keysound events whose sample decoded successfully, as offline-render
    /// commands at `sample_rate`. BGM (`01`) uses the BGM voice class, playable
    /// lanes use the keysound pool. Events whose sample is missing or failed to
    /// decode are skipped rather than faked.
    pub fn schedule_at(&self, sample_rate: u32) -> Vec<Scheduled> {
        let rate = sample_rate as f64;
        let mut out = Vec::with_capacity(self.chart.events.len());
        for event in &self.chart.events {
            let Some(sound) = self.cache.get(&format!("{:02X}", event.sound)) else {
                continue;
            };
            out.push(Scheduled {
                at_frame: (event.time * rate).round() as u64,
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
                }),
            });
        }
        // held notes: one voice per head, cut at the tail
        for span in &self.chart.held {
            let Some(sound) = self.cache.get(&format!("{:02X}", span.sound)) else {
                continue;
            };
            let at_frame = (span.start * rate).round() as u64;
            out.push(Scheduled {
                at_frame,
                until: Some((span.end * rate).round() as u64),
                cmd: Cmd::Start(StartCmd {
                    sound_id: span.sound as u64,
                    event_id: 0,
                    class: Class::Keysound,
                    gain: 1.0,
                    pcm: sound.slot,
                    at_frame: None,
                    from_frame: 0,
                    until_frame: Some((span.end * rate).round() as u64),
                }),
            });
        }
        out.sort_by_key(|s| s.at_frame);
        out
    }
}

// --- parsing helpers ---------------------------------------------------------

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

/// `#TITLE foo` → ("TITLE", "foo")
fn split_command(line: &str) -> Option<(String, &str)> {
    let body = line.strip_prefix('#')?;
    let split = body.find(char::is_whitespace)?;
    Some((body[..split].to_uppercase(), &body[split..]))
}

/// Split a data payload into (position, two-character text) pairs.
fn raw_pairs(data: &str) -> Vec<(f64, String)> {
    let chars: Vec<char> = data.chars().filter(|c| !c.is_whitespace()).collect();
    let count = chars.len() / 2;
    if count == 0 {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let text: String = chars[i * 2..i * 2 + 2].iter().collect();
            (i as f64 / count as f64, text)
        })
        .collect()
}

/// Split a data payload into (position, base36 value) pairs, dropping malformed
/// ones.
fn pairs(data: &str) -> Vec<(f64, u32)> {
    raw_pairs(data)
        .into_iter()
        .filter_map(|(pos, text)| Some((pos, parse_base36(&text)?)))
        .collect()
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
