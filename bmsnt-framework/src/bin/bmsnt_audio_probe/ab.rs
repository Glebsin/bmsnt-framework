//! A/B: does a seek land on exactly the mix a continuous play would have?
//!
//! Two runs of the real [`Playback`] + [`Mixer`] pair over the same chart:
//! `A` plays straight through, `B` plays from 0 and jumps forward a few seconds
//! early. The frames after the target are compared sample by sample, aligned by
//! the chart time the jump skipped. A perfect seek makes them identical, because
//! the transport re-opens every voice that was still sounding with the source
//! offset the target lands on — no part of the chart is pre-rendered, so any
//! error shows up as numbers.

use anyhow::Result;
use std::path::Path;

use bmsnt_framework::audio::mixer::Mixer;
use bmsnt_framework::audio::pcm::{PcmRef, PcmTable};
use bmsnt_framework::audio::playback::{Due, Now, Playback, Silence, Sink, State};
use bmsnt_framework::audio::queue::{self, PlayError, StartCmd};
use bmsnt_framework::bms::BmsSong;

const RATE: u32 = 44_100;
const BLOCK: u64 = 480;

/// Pushes what the transport asks for into the ring the mixer drains, with the
/// offline clock: `played` and `head` both sit on the frame being mixed, so a
/// `Due` applies exactly where it says.
struct OfflineSink<'a> {
    producer: &'a mut queue::Producer,
    table: &'a PcmTable,
    frame: u64,
    silence: &'a mut Silence,
}

impl Sink for OfflineSink<'_> {
    fn send(&mut self, due: Due) -> Result<(), PlayError> {
        self.producer.push_start_ref(StartCmd {
            sound_id: due.sound_id,
            event_id: 0,
            class: due.class,
            gain: 1.0,
            pcm: due.pcm,
            at_frame: Some(due.at_frame),
            from_frame: due.from_frame,
            until_frame: due.until_frame,
            // the offline sink sits where `Engine` sits: the order key is the
            // event index the transport handed over
            source_order: bmsnt_framework::audio::playback::source_order_of(due.event_index()),
        })
    }

    fn silence(&mut self) -> Result<(), PlayError> {
        self.silence.count += 1;
        self.silence.from_head = Some(self.frame);
        self.producer.push_silence(0)
    }

    fn sample_info(&self, pcm: PcmRef) -> Option<(u64, u32)> {
        let sample = self.table.get(pcm)?;
        Some((sample.frames() as u64, sample.sample_rate))
    }
}

/// Render `frames` of the chart; `jump` = (request frame, target chart frame).
/// Returns the mix and the chart frame the transport stood on at the end.
fn render_run(
    song: &BmsSong,
    table: &PcmTable,
    frames: u64,
    jump: Option<(u64, u64)>,
    dump_at: Option<u64>,
) -> (Vec<f32>, i64, Vec<(u64, f64)>, i64) {
    let (mut producer, consumer) = queue::channel();
    let mut mixer = Mixer::new(RATE, 2);
    mixer.set_master_gain(1.0);
    let mut playback = Playback::new(RATE);
    playback.set_period(BLOCK);
    playback.load(song);

    let mut silence = Silence::default();
    let mut out = vec![0.0f32; (frames as usize) * 2];
    playback.start(Now {
        played: 0,
        head: 0,
        silence,
    });

    let mut frame = 0u64;
    let mut jumped = false;
    let mut dumped: Vec<(u64, f64)> = Vec::new();
    let mut dump_position = -1i64;
    while frame < frames {
        if let Some((from, target)) = jump {
            if !jumped && frame >= from {
                let now = Now {
                    played: frame,
                    head: frame,
                    silence,
                };
                let mut sink = OfflineSink {
                    producer: &mut producer,
                    table,
                    frame,
                    silence: &mut silence,
                };
                playback.seek(&mut sink, now, target);
                jumped = true;
            }
        }

        let now = Now {
            played: frame,
            head: frame,
            silence,
        };
        playback.advance(now);
        {
            let mut sink = OfflineSink {
                producer: &mut producer,
                table,
                frame,
                silence: &mut silence,
            };
            playback.pump(&mut sink, now);
        }

        let end = (frame + BLOCK).min(frames);
        mixer.drain_commands_budget(&consumer, table, frame, (end - frame) as usize, usize::MAX);
        let slice = &mut out[(frame as usize) * 2..(end as usize) * 2];
        mixer.mix(slice, frame, table);
        if let Some(at) = dump_at {
            if frame <= at && at < end {
                dumped = mixer.sounding();
                dump_position = playback.chart_frame(at);
            }
        }
        frame = end;
    }

    (out, playback.chart_frame(frames), dumped, dump_position)
}

fn rms(values: &[f32]) -> f64 {
    let sum: f64 = values.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    (sum / values.len().max(1) as f64).sqrt()
}

/// `path` — chart, `at` — seek target in seconds, `window` — compared length.
pub fn run(path: &Path, at: f64, window: f64) -> Result<()> {
    let table = PcmTable::with_capacity(bmsnt_framework::audio::PCM_TABLE_CAPACITY);
    let song = BmsSong::load(path, &table)?;
    let target = (at * RATE as f64) as u64;
    let window_frames = (window * RATE as f64) as u64;
    let jump_from = target.saturating_sub(3 * RATE as u64);
    let frames = target + window_frames + 4 * RATE as u64;

    let (continuous, end_a, _, _) = render_run(&song, &table, frames, None, None);
    let (seeked, end_b, _, _) = render_run(&song, &table, frames, Some((jump_from, target)), None);

    // both runs report the chart frame they stand on at the same buffer index;
    // the difference is exactly the chart span the seek skipped, so the seeked
    // buffer for one *chart* time sits that many frames earlier
    let skip_frames = (end_b - end_a) as i64;
    let from = (target as usize) * 2;
    let span = (window_frames as usize) * 2;
    let centre = skip_frames;

    let mut best = (usize::MAX, 0i64);
    for delta in (centre - 2 * BLOCK as i64)..=(centre + 2 * BLOCK as i64) {
        let start_b = from as i64 - delta * 2;
        if start_b < 0 || start_b as usize + span > seeked.len() {
            continue;
        }
        let a = &continuous[from..from + span];
        let b = &seeked[start_b as usize..start_b as usize + span];
        let mismatches = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        if mismatches < best.0 {
            best = (mismatches, delta);
            if mismatches == 0 {
                break;
            }
        }
    }

    let start_b = from as i64 - best.1 * 2;
    let a = &continuous[from..from + span];
    let b = &seeked[start_b as usize..start_b as usize + span];
    let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();

    println!("A/B seek at {at:.3} s, window {window:.1} s");
    println!(
        "  skipped chart    {:.4} s",
        skip_frames as f64 / RATE as f64
    );
    println!(
        "  best align       {} samples, {:.4} s",
        best.1,
        -best.1 as f64 / RATE as f64
    );
    println!("  mismatching      {} of {} samples", best.0, span);
    println!("  rms A / B        {:.5} / {:.5}", rms(a), rms(b));
    println!(
        "  diff   rms dBFS  {:.2}",
        20.0 * rms(&diff).max(1e-12).log10()
    );
    println!(
        "  diff   peak      {:.6}",
        diff.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    );
    let mism: Vec<usize> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x.to_bits() != y.to_bits())
        .map(|(i, _)| i / 2)
        .collect();
    if let (Some(first_bad), Some(last_bad)) = (mism.first(), mism.last()) {
        println!("  mismatch span    {first_bad}..{last_bad} frames after the target");
        let head = mism.iter().filter(|&&f| f < 4_800).count();
        println!("  within first 100 ms: {head} of {}", mism.len());
    }
    println!("  identical        {}", best.0 == 0);

    // name the voices at the first sample that differs, in both runs: the
    // buffer index maps to the same chart time in each
    if best.0 > 0 {
        let first = a
            .iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits())
            .unwrap();
        let a_frame = (from + first) / 2;
        let b_frame = a_frame as i64 - skip_frames;
        if b_frame >= 0 {
            let (_, _, voices_a, pos_a) = render_run(
                &song,
                &table,
                a_frame as u64 + 1,
                None,
                Some(a_frame as u64),
            );
            let (_, _, voices_b, pos_b) = render_run(
                &song,
                &table,
                b_frame as u64 + 1,
                Some((jump_from, target)),
                Some(b_frame as u64),
            );
            let set = |v: &Vec<(u64, f64)>| {
                let mut v: Vec<(u64, i64)> = v
                    .iter()
                    .map(|(id, pos)| (*id, pos.round() as i64))
                    .collect();
                v.sort_unstable();
                v
            };
            println!("  first differing sample {first} (chart frame {a_frame})");
            println!("    A at chart {pos_a}: {set:?}", set = set(&voices_a));
            println!("    B at chart {pos_b}: {set:?}", set = set(&voices_b));
        }
    }
    Ok(())
}

/// Does a seek while paused make any sound? Play to `pause_at`, pause, let the
/// silence settle, seek to `target`, then mix a second and report the peak.
pub fn pause_seek(path: &Path, pause_at: f64, target: f64) -> Result<()> {
    let table = PcmTable::with_capacity(bmsnt_framework::audio::PCM_TABLE_CAPACITY);
    let song = BmsSong::load(path, &table)?;
    let (mut producer, consumer) = queue::channel();
    let mut mixer = Mixer::new(RATE, 2);
    let mut playback = Playback::new(RATE);
    playback.set_period(BLOCK);
    playback.load(&song);

    let mut silence = Silence::default();
    playback.start(Now {
        played: 0,
        head: 0,
        silence,
    });
    let pause_frame = (pause_at * RATE as f64) as u64;
    let seek_target = (target * RATE as f64) as u64;
    let mut requested = false;
    let mut out: Vec<f32> = Vec::new();
    let mut frame = 0u64;
    let mut window_start = 0u64;

    while frame < (pause_at + 4.0) as u64 * RATE as u64 {
        let now = Now {
            played: frame,
            head: frame,
            silence,
        };
        playback.advance(now);
        if !requested && playback.state() == State::Playing && frame >= pause_frame {
            let mut sink = OfflineSink {
                producer: &mut producer,
                table: &table,
                frame,
                silence: &mut silence,
            };
            requested = playback.pause(&mut sink, now);
            println!("  pause requested at {:.3} s", frame as f64 / RATE as f64);
        }
        if requested && playback.state() == State::Paused && window_start == 0 {
            println!("  paused at {:.3} s", frame as f64 / RATE as f64);
            let mut sink = OfflineSink {
                producer: &mut producer,
                table: &table,
                frame,
                silence: &mut silence,
            };
            playback.seek(&mut sink, now, seek_target);
            window_start = frame;
        }
        {
            let mut sink = OfflineSink {
                producer: &mut producer,
                table: &table,
                frame,
                silence: &mut silence,
            };
            playback.advance(now);
            playback.pump(&mut sink, now);
        }
        let end = frame + BLOCK;
        mixer.drain_commands_budget(&consumer, &table, frame, BLOCK as usize, usize::MAX);
        let mut block = vec![0.0f32; BLOCK as usize * 2];
        mixer.mix(&mut block, frame, &table);
        if window_start > 0 && frame >= window_start && frame < window_start + 20 * BLOCK {
            let peak = block.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            println!(
                "    block {:.3} s peak {peak:.5} voices {:?}",
                frame as f64 / RATE as f64,
                mixer.sounding()
            );
        }
        if window_start > 0 && frame >= window_start + 2 * BLOCK {
            out.extend_from_slice(&block);
        }
        if frame % (RATE as u64) < BLOCK {
            println!(
                "  t {:.1} s state {:?} chart {:.3}",
                frame as f64 / RATE as f64,
                playback.state(),
                playback.chart_frame(frame) as f64 / RATE as f64
            );
        }
        frame = end;
    }

    let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    println!("pause + seek at {target:.2} s");
    println!("  state            {:?}", playback.state());
    println!(
        "  chart frame      {:.3} s",
        playback.chart_frame(frame) as f64 / RATE as f64
    );
    println!("  mixed peak       {peak:.8}");
    println!("  sounding voices  {}", mixer.sounding().len());
    println!("  silent           {}", peak == 0.0);
    Ok(())
}
