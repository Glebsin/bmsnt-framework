//! Probe: list render endpoints, open the default one through `IAudioClient3`
//! shared mode, print what the engine actually gave us, run silence for a few
//! seconds and dump the telemetry.
//!
//! Modes, all optional:
//! - `BMSNT_AUDIO_TONE=1` queues a 440 Hz tone through the live mixer;
//! - `BMSNT_BMS=<chart>` loads a BMS chart, decodes every `#WAV`, renders the
//!   first `BMSNT_BMS_SECS` seconds offline and writes a WAV next to the chart;
//! - `BMSNT_BMS_PLAY=<chart>` plays that chart live through WASAPI, driven by
//!   `IAudioClock` (`BMSNT_PLAY_SECS`, `BMSNT_PLAY_PAUSE_AT`).

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

mod ab;
mod measure;

use bmsnt_framework::audio::device::{self, ComApartment};
use bmsnt_framework::audio::pcm::PcmTable;
use bmsnt_framework::audio::playback::{Now, Playback, Silence, State};
use bmsnt_framework::audio::render::{render_offline_stats, write_wav_i16};
use bmsnt_framework::audio::stream::StreamEnd;
use bmsnt_framework::audio::Engine;
use bmsnt_framework::bms::BmsSong;

fn main() -> anyhow::Result<()> {
    // `BMSNT_DECODE_SCAN=<dir>` decodes every audio file in a folder and prints
    // its format plus two checksums, so the whole sample set can be compared
    // against another decoder in one pass
    if let Ok(dir) = std::env::var("BMSNT_DECODE_SCAN") {
        let mut entries: Vec<_> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                matches!(
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_ascii_lowercase)
                        .as_deref(),
                    Some("wav" | "ogg" | "mp3" | "flac")
                )
            })
            .collect();
        entries.sort();
        for path in entries {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?")
                .to_string();
            match bmsnt_framework::audio::decode::decode_file(&path) {
                Ok(pcm) => {
                    let sum: f64 = pcm.samples.iter().map(|s| *s as f64).sum();
                    let peak = pcm.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                    println!(
                        "{}	{}	{}	{}	{:.6}	{:.6}	{:.9}",
                        name,
                        pcm.sample_rate,
                        pcm.channels,
                        pcm.frames(),
                        peak,
                        pcm.samples.iter().map(|s| s.abs() as f64).sum::<f64>(),
                        sum
                    );
                }
                Err(e) => println!("{}	ERR	{e}", name),
            }
        }
        return Ok(());
    }

    // `BMSNT_BMS_AB=<chart>` proves a seek lands on the continuous mix
    if let Ok(chart) = std::env::var("BMSNT_BMS_AB") {
        let at = std::env::var("BMSNT_AB_AT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(60.0);
        let window = std::env::var("BMSNT_AB_WINDOW")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(3.0);
        return ab::run(std::path::Path::new(&chart), at, window);
    }

    // `BMSNT_BMS_PAUSE_SEEK=<chart>`: pause, seek while paused, demand silence
    if let Ok(chart) = std::env::var("BMSNT_BMS_PAUSE_SEEK") {
        let at = std::env::var("BMSNT_PS_PAUSE_AT")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(5.0);
        let target = std::env::var("BMSNT_PS_TARGET")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(20.0);
        return ab::pause_seek(std::path::Path::new(&chart), at, target);
    }

    if let Ok(sample) = std::env::var("BMSNT_DECODE") {
        let pcm = bmsnt_framework::audio::decode::decode_file(std::path::Path::new(&sample))?;
        let peak = pcm.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        println!(
            "{}: {} Hz, {} ch, {} frames = {:.3} s, peak {:.4}",
            sample,
            pcm.sample_rate,
            pcm.channels,
            pcm.frames(),
            pcm.frames() as f64 / pcm.sample_rate as f64,
            peak
        );
        return Ok(());
    }

    if let Ok(endpoint) = std::env::var("BMSNT_LOOPBACK_MATRIX") {
        return run_voice_matrix(&endpoint);
    }

    if let Ok(endpoint) = std::env::var("BMSNT_LOOPBACK_TONE") {
        return run_loopback_tone(&endpoint);
    }

    if let Ok(chart) = std::env::var("BMSNT_BMS_PLAY") {
        return run_bms_playback(std::path::Path::new(&chart));
    }

    // `BMSNT_BMS_DUMP=<chart>` prints every keysound event our parser produces,
    // for a line-by-line comparison with a reference player
    if let Ok(chart) = std::env::var("BMSNT_BMS_DUMP") {
        let table = PcmTable::with_capacity(8);
        let song = BmsSong::load(std::path::Path::new(&chart), &table)?;
        println!(
            "events {} last {} ms",
            song.chart.events.len(),
            (song.chart.last_event_time() * 1000.0).round() as u64
        );
        // the played timeline: ordinary hits plus long-note heads, which is what
        // the reference's note list carries too
        let mut rows: Vec<(f64, String, u32, u64)> = song
            .chart
            .events
            .iter()
            .map(|event| {
                let name = song
                    .chart
                    .sounds
                    .get(&event.sound)
                    .cloned()
                    .unwrap_or_else(|| format!("id{}", event.sound));
                (event.time, name, event.measure, u64::MAX)
            })
            .chain(song.chart.held.iter().map(|span| {
                let name = song
                    .chart
                    .sounds
                    .get(&span.sound)
                    .cloned()
                    .unwrap_or_else(|| format!("id{}", span.sound));
                (span.start, name, 0, (span.end * 1_000_000.0).round() as u64)
            }))
            .collect();
        rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (time, name, measure, until) in rows {
            println!(
                "{} {} {} {} {}",
                (time * 1000.0).round() as u64,
                name,
                measure,
                (time * 1_000_000.0).round() as u64,
                until
            );
        }
        return Ok(());
    }

    if let Ok(chart) = std::env::var("BMSNT_BMS") {
        return run_bms_probe(std::path::Path::new(&chart));
    }

    let apartment = ComApartment::init()?;

    println!("render endpoints:");
    for (id, is_default) in device::render_endpoints()? {
        println!("  {}{}", if is_default { "* " } else { "  " }, id);
    }
    drop(apartment);

    let mut engine = Engine::start()?;
    let info = engine.info.clone();
    println!("\nopened stream:");
    println!("  endpoint          {}", info.endpoint_id);
    println!(
        "  mix format        {} Hz, {} ch, {} bit, {}{}",
        info.sample_rate,
        info.channels,
        info.bits_per_sample,
        if info.is_float { "float" } else { "int" },
        if info.is_pcm { " (pcm subformat)" } else { "" }
    );
    println!(
        "  engine periods    default {} / fundamental {} / min {} / max {} frames",
        info.default_period_frames,
        info.fundamental_period_frames,
        info.min_period_frames,
        info.max_period_frames
    );
    if info.period_frames == 0 {
        println!("  chosen period     engine-chosen (IAudioClient3 periods unavailable)");
    } else {
        println!(
            "  chosen period     {} frames = {:.2} ms",
            info.period_frames,
            info.period_frames as f64 * 1000.0 / info.sample_rate as f64
        );
    }
    println!("  buffer size       {} frames", info.buffer_frames);
    println!(
        "  stream latency    {} hns (as returned)",
        info.stream_latency_hns
    );

    let stats = engine.stats().expect("stream alive");

    // BMSNT_AUDIO_TONE=1 plays a 440 Hz tone for a second, so the whole chain
    // (queue -> mixer -> WASAPI) can be checked by ear
    if std::env::var("BMSNT_AUDIO_TONE").is_ok() {
        let rate = info.sample_rate;
        let frames = rate as usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.15;
            samples.push(v);
            samples.push(v);
        }
        let pcm = std::sync::Arc::new(bmsnt_framework::audio::pcm::Pcm {
            samples,
            channels: 2,
            sample_rate: rate,
        });
        let ok = engine.play(
            1,
            1,
            bmsnt_framework::audio::queue::Class::Ui,
            1.0,
            pcm,
            None,
            0,
            None,
        );
        println!("  tone queued       {ok:?}");
        std::thread::sleep(Duration::from_millis(700));
        println!(
            "  tone voices       {}",
            stats.active_voices.load(Ordering::Relaxed)
        );
        std::thread::sleep(Duration::from_millis(300));
    }
    let secs = std::env::var("BMSNT_AUDIO_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(3);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(secs) {
        std::thread::sleep(Duration::from_millis(500));
    }

    let wakeups = stats.wakeups.load(Ordering::Relaxed);
    let frames = stats.frames_submitted.load(Ordering::Relaxed);
    let max_gap = stats.max_gap_us.load(Ordering::Relaxed);
    let no_room = stats.no_room_wakeups.load(Ordering::Relaxed);
    let empty_queue = stats.empty_queue_wakeups.load(Ordering::Relaxed);
    let padding = stats.last_padding.load(Ordering::Relaxed);
    let busy = stats.busy_us.load(Ordering::Relaxed);
    let period_us = info.period_frames as f64 * 1_000_000.0 / info.sample_rate as f64;

    println!("\n{secs} s of silence:");
    println!(
        "  wakeups            {wakeups} ({:.1} Hz)",
        wakeups as f64 / secs as f64
    );
    println!(
        "  frames submitted   {frames} ({:.1} ms of audio)",
        frames as f64 * 1000.0 / info.sample_rate as f64
    );
    println!("  last padding       {padding} frames queued at the last wakeup");
    if period_us > 0.0 {
        println!("  max wakeup gap     {max_gap} us (engine period is {period_us:.0} us)");
    } else {
        println!("  max wakeup gap     {max_gap} us");
    }
    println!("  no-room wakeups    {no_room}");
    println!("  empty-queue wakes  {empty_queue}");
    println!(
        "  fill time          {:.1} us/wakeup",
        busy as f64 / wakeups.max(1) as f64
    );

    match engine.shutdown() {
        StreamEnd::Stopped => println!("\nstream stopped cleanly"),
        StreamEnd::Failed(msg) => println!("\nstream FAILED: {msg}"),
        StreamEnd::Crashed => println!("\nstream thread panicked"),
    }
    Ok(())
}

/// Offline check of the whole media path: parse a chart, decode every `#WAV`
/// through symphonia into one PCM table, then render the first seconds of
/// keysounds with the real mixer and write the result as a WAV.
fn run_bms_probe(path: &std::path::Path) -> anyhow::Result<()> {
    let table = PcmTable::with_capacity(bmsnt_framework::audio::PCM_TABLE_CAPACITY);
    let started = Instant::now();
    let song = BmsSong::load(path, &table)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;

    println!("chart: {}", song.path.display());
    println!("  title             {}", song.chart.title);
    println!("  artist            {}", song.chart.artist);
    println!("  bpm               {}", song.chart.bpm);
    println!("  measures          {}", song.chart.measures);
    println!("  keysounds         {}", song.chart.events.len());
    println!("  inline bpm change {}", song.chart.bpm_changes);
    println!("  last event        {:.2} s", song.chart.last_event_time());
    println!(
        "  samples           {} decoded, {} slots, {:.1} ms",
        song.cache.len(),
        table.len(),
        load_ms
    );
    if !song.report.missing.is_empty() {
        println!("  missing files     {:?}", song.report.missing);
    }
    for (name, err) in &song.report.failed {
        println!("  failed            {name}: {err}");
    }

    // the reference renderers work at 44.1 kHz, so the rate is selectable
    let rate: u32 = std::env::var("BMSNT_BMS_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(48_000);
    let seconds: f64 = std::env::var("BMSNT_BMS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    let total = (seconds * rate as f64) as usize;
    let schedule = song.schedule_at(rate);
    let scheduled = schedule.len();

    let render_started = Instant::now();
    let (out, mix) = render_offline_stats(&table, rate, 2, total, 480, &schedule);
    let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;

    let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let non_silent = out
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|f| f[0] != 0.0 || f[1] != 0.0)
        .count();
    println!(
        "  voices            started {}, stolen {}, rejected {} (no pcm {}, no voice {}), clipped {}",
        mix.started, mix.stolen, mix.rejected, mix.rejected_no_pcm, mix.rejected_no_voice, mix.clipped_samples
    );
    println!(
        "  rendered          {:.1} s, {} commands, peak {:.3}, {:.1}% non-silent, {:.1} ms",
        seconds,
        scheduled,
        peak,
        non_silent as f64 * 100.0 / total as f64,
        render_ms
    );

    // `BMSNT_BMS_F32=1` writes the mix exactly as the master bus produced it
    // (gain and limit applied, no normalisation), so a reference sum computed
    // elsewhere can be compared sample by sample
    if std::env::var("BMSNT_BMS_F32").is_ok() {
        let mut bytes = Vec::with_capacity(out.len() * 4);
        for s in &out {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        let raw_path = path.with_extension("mix.f32");
        std::fs::write(&raw_path, &bytes)?;
        println!(
            "  wrote             {} ({} frames, f32le {} ch)",
            raw_path.display(),
            total,
            2
        );
        return Ok(());
    }

    // the mixer has no master bus yet (M4), so a dense chart sums dozens of
    // keysounds at gain 1.0: normalise for the written file, keep the real peak
    let mut out = out;
    if peak > 1.0 {
        let scale = 1.0 / peak;
        for s in out.iter_mut() {
            *s *= scale;
        }
    }

    let out_path = path.with_extension("render.wav");
    write_wav_i16(&out_path, rate, 2, &out)?;
    println!("  wrote             {}", out_path.display());
    Ok(())
}

/// Live playback: decode the chart into the engine's own table, then feed the
/// mixer from the game thread while `IAudioClock` says what is really playing.
fn run_bms_playback(path: &std::path::Path) -> anyhow::Result<()> {
    let mut engine = Engine::start()?;
    let info = engine.info.clone();
    let rate = info.sample_rate;

    let load_started = Instant::now();
    let song = BmsSong::load(path, engine.table())?;
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;

    println!("live playback: {}", song.path.display());
    println!(
        "  {} keysounds, {} samples decoded in {:.1} ms",
        song.chart.events.len(),
        song.cache.len(),
        load_ms
    );

    // the decoded chart samples themselves: non-finite values would poison the
    // whole mix (and a driver may mute a stream carrying NaN)
    let mut bad = 0usize;
    let mut peak = 0.0f32;
    for (id, name) in song.chart.sound_files() {
        if let Some(entry) = song.cache.get(&id) {
            for value in &entry.pcm.samples {
                if !value.is_finite() {
                    bad += 1;
                } else {
                    peak = peak.max(value.abs());
                }
            }
            let _ = name;
        }
    }
    println!("  chart samples     non-finite {bad}, peak {peak:.1}");

    let mut playback = Playback::new(rate);
    playback.set_period(info.period_frames as u64);
    playback.load(&song);
    println!("  scheduled events  {}", playback.event_count());

    let stats = engine.stats().expect("stream alive");
    // one coherent snapshot per tick: the pair is published under a seqlock, so
    // the two scales cannot be one audio block apart
    let read_now = || {
        let snap = stats.snapshot();
        Now {
            played: snap.played,
            head: snap.head,
            silence: playback_silence(&snap),
        }
    };

    let seconds: f64 = std::env::var("BMSNT_PLAY_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    let pause_at: Option<f64> = std::env::var("BMSNT_PLAY_PAUSE_AT")
        .ok()
        .and_then(|s| s.parse().ok());
    let pause_for = Duration::from_millis(500);

    // a loopback capture on its own thread, independent of this loop and its
    // pauses; it only listens to what the device plays
    let mut pause_snapshot: Option<bmsnt_framework::audio::stream::Snapshot> = None;
    let mut transitions: Vec<(&'static str, bmsnt_framework::audio::stream::Snapshot)> = Vec::new();
    let stop_at: Option<f64> = std::env::var("BMSNT_PLAY_STOP_AT")
        .ok()
        .and_then(|s| s.parse().ok());
    // pause at this chart second, then seek while paused: the transport must
    // stay paused, silent and on the target
    let pause_seek_at: Option<f64> = std::env::var("BMSNT_PLAY_PAUSE_SEEK_AT")
        .ok()
        .and_then(|s| s.parse().ok());
    let mut pause_seek: Option<(u64, u64)> = None;
    let seek_at: Option<f64> = std::env::var("BMSNT_PLAY_SEEK_AT")
        .ok()
        .and_then(|s| s.parse().ok());
    let mut stopped = false;
    let mut sought = false;
    // One capture client: it is calibrated, and the chart plays on the same
    // session, so the offset always belongs to the client that measures.
    let mut device_offset: Option<i64> = None;
    let mut capture: Option<measure::Capture> = None;
    let mut capture_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut capture_thread: Option<std::thread::JoinHandle<()>> = None;

    if std::env::var("BMSNT_LOOPBACK").is_ok() {
        // ONE client: it is calibrated, and the chart is played on the same
        // session, so the offset always belongs to the client that measures.
        for attempt in 1..=3u32 {
            let buffer: measure::Capture =
                std::sync::Arc::new(std::sync::Mutex::new(measure::CaptureData::default()));
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let thread = measure::spawn_capture(
                info.endpoint_id.clone(),
                std::sync::Arc::clone(&buffer),
                std::sync::Arc::clone(&stop),
            );

            let label = format!("capture #{attempt}");
            match calibrate(&mut engine, &stats, &info, rate, &buffer, &label) {
                Some(offset) => {
                    device_offset = Some(offset);
                    capture = Some(buffer);
                    capture_stop = stop;
                    capture_thread = Some(thread);
                    break;
                }
                None => {
                    stop.store(true, Ordering::Release);
                    let _ = thread.join();
                    println!("  {label}      calibration failed, reopening");
                }
            }
        }
        if device_offset.is_none() {
            println!("  measurement       invalid: no calibrated capture session");
        }
    }

    // the chart starts only now: calibration ran with the transport Stopped
    playback.start(read_now());
    let started = Instant::now();
    let start_now = read_now();
    let preroll_frames = playback.preroll_frames(start_now);
    // where the first event is written, relative to playback at start
    let first_target_ahead = playback
        .next_event_frame()
        .map(|c| playback.chart_origin() as u64 + c - start_now.played);
    let mut paused = false;
    let mut resumed = false;
    let mut ticks = 0u64;
    let mut max_head_ahead = 0u64;
    let mut error_after_first_second = None;
    let mut chart_start = None;
    let mut last_report = Instant::now();
    let mut last_queued = 0u64;
    let mut cursor = 0usize;
    let mut last_started = 0u64;
    let mut last_rejected = 0u64;
    let mut last_applied = 0u64;
    let mut last_deduped = 0u64;
    let mut last_stolen = 0u64;
    let mut last_late_starts = 0u64;
    let mut pause_requested_at: Option<u64> = None;
    let mut pause_tail_frames: Option<u64> = None;

    while started.elapsed().as_secs_f64() < seconds {
        let now = read_now();
        // finish pending transports first, then queue what is due
        playback.advance(now);
        playback.pump(&mut engine, now);
        ticks += 1;

        // the head must stay a small, bounded distance ahead of playback
        max_head_ahead = max_head_ahead.max(now.head.saturating_sub(now.played));

        if let Some(at) = pause_at {
            match playback.state() {
                State::Playing if !paused && playback.chart_seconds(now.played) >= at => {
                    if playback.pause(&mut engine, now) {
                        paused = true;
                        pause_requested_at = Some(now.played);
                    }
                }
                State::Paused if !resumed => {
                    // the tail of the WASAPI buffer has played out by now
                    let now = read_now();
                    if let Some(requested) = pause_requested_at {
                        pause_tail_frames = Some(now.played.saturating_sub(requested));
                    }
                    if capture.is_some() {
                        // the capture delivers its tail with a delay of its own,
                        // so the measurement is taken at the end of the run with
                        // every packet present; only the snapshot is kept here
                        pause_snapshot = Some(stats.snapshot());
                    }
                    std::thread::sleep(pause_for);
                    let now = read_now();
                    playback.resume(now);
                    resumed = true;
                }
                _ => {}
            }
        }

        if let Some(at) = stop_at {
            if !stopped
                && playback.state() == State::Playing
                && playback.chart_seconds(now.played) >= at
            {
                if playback.stop(&mut engine, now) {
                    stopped = true;
                }
            }
        }
        if let Some(at) = pause_seek_at {
            match playback.state() {
                State::Playing
                    if pause_seek.is_none() && playback.chart_seconds(now.played) >= at =>
                {
                    if playback.pause(&mut engine, now) {
                        pause_seek = Some((0, 0));
                    }
                }
                State::Paused if pause_seek == Some((0, 0)) => {
                    let target = ((at + 5.0) * rate as f64) as u64;
                    let submitted = stats.frames_submitted.load(Ordering::Relaxed);
                    let ok = playback.seek(&mut engine, now, target);
                    println!(
                        "pause+seek: seek accepted {ok}, target {:.2} s, submitted before {submitted}",
                        target as f64 / rate as f64
                    );
                    pause_seek = Some((1, target));
                }
                State::Paused if pause_seek.map(|(stage, _)| stage) == Some(1) => {
                    let target = pause_seek.unwrap().1;
                    let submitted = stats.frames_submitted.load(Ordering::Relaxed);
                    let frame = playback.chart_frame(now.played).max(0) as u64;
                    println!(
                        "pause+seek: state {:?}, chart {:.3} s, target {:.3} s, submitted {submitted}",
                        playback.state(),
                        frame as f64 / rate as f64,
                        target as f64 / rate as f64
                    );
                    pause_seek = Some((2, target));
                }
                _ => {}
            }
        }
        if let Some(at) = seek_at {
            if !sought
                && playback.state() == State::Playing
                && playback.chart_seconds(now.played) >= at
            {
                let target = ((at + 2.0) * rate as f64) as u64;
                if playback.seek(&mut engine, now, target) {
                    sought = true;
                }
            }
        }
        // record the silence point of every transition once it settles
        if stopped && playback.state() == State::Stopped {
            if let Some(last) = transitions.last() {
                if last.0 != "stop" {
                    transitions.push(("stop", stats.snapshot()));
                }
            } else {
                transitions.push(("stop", stats.snapshot()));
            }
        }
        if sought && playback.state() == State::Playing {
            if let Some(last) = transitions.last() {
                if last.0 != "seek" {
                    transitions.push(("seek", stats.snapshot()));
                }
            } else {
                transitions.push(("seek", stats.snapshot()));
            }
        }

        // once a second: what the capture sees while the chart plays, and what
        // the transport queued in that second
        if let Some(buffer) = capture.as_ref() {
            if last_report.elapsed() >= Duration::from_secs(1) {
                last_report = Instant::now();
                let s = playback.stats();
                if let Ok(guard) = buffer.lock() {
                    let packets = guard.packets.len();
                    let mut flagged = 0usize;
                    let mut zeros = 0usize;
                    let mut quiet = 0usize;
                    let mut peak = 0.0f32;
                    let mut last_loud = None;
                    for packet in &guard.packets[cursor..] {
                        if packet.flagged_silent {
                            flagged += 1;
                        }
                        let packet_peak = packet.samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        if packet_peak == 0.0 {
                            zeros += 1;
                        } else if packet_peak <= 0.01 {
                            quiet += 1;
                        } else {
                            last_loud = Some(packet.arrived);
                        }
                        peak = peak.max(packet_peak);
                    }
                    let new_packets = packets - cursor;
                    cursor = packets;
                    println!(
                        "  sec {:>4.1}          loopback +{new_packets} pkts: flagged {flagged}, all-zero {zeros}, quiet {quiet}, peak {peak:.2}, last loud {:?}",
                        playback.chart_seconds(now.played),
                        last_loud.map(|at| format!("{:.1}s", at.duration_since(started).as_secs_f64())),
                    );
                }
                let applied = stats.voices_applied.load(Ordering::Relaxed);
                let started = stats.voices_started.load(Ordering::Relaxed);
                let rejected = stats.voices_rejected.load(Ordering::Relaxed);
                let mix_peak = f32::from_bits(stats.mix_block_peak.load(Ordering::Relaxed) as u32);
                let mix_peak_out =
                    f32::from_bits(stats.mix_block_peak_out.load(Ordering::Relaxed) as u32);
                let clipped = stats.clipped_samples.load(Ordering::Relaxed);
                let deduped = stats.voices_deduped.load(Ordering::Relaxed);
                let stolen = stats.voices_stolen.load(Ordering::Relaxed);
                let late_starts = stats.voices_late_starts.load(Ordering::Relaxed);
                println!(
                    "                       queued +{} applied +{} started +{} rejected +{}(pcm {}, voice {}) deduped +{} stolen +{} late +{} | active {} backlog {} | mix in {:.1} out {:.3} clipped {} |",
                    s.queued - last_queued,
                    applied - last_applied,
                    started - last_started,
                    rejected - last_rejected,
                    stats.voices_rejected_no_pcm.load(Ordering::Relaxed),
                    stats.voices_rejected_no_voice.load(Ordering::Relaxed),
                    deduped - last_deduped,
                    stolen - last_stolen,
                    late_starts - last_late_starts,
                    stats.active_voices.load(Ordering::Relaxed),
                    stats.backlog.load(Ordering::Relaxed),
                    mix_peak,
                    mix_peak_out,
                    clipped,
                );
                last_applied = applied;
                last_started = started;
                last_rejected = rejected;
                last_deduped = deduped;
                last_stolen = stolen;
                last_late_starts = late_starts;
                last_queued = s.queued;
            }
        }

        if chart_start.is_none() && playback.chart_seconds(read_now().played) >= 0.0 {
            chart_start = Some(started.elapsed().as_secs_f64());
        }
        if error_after_first_second.is_none() && started.elapsed().as_secs_f64() >= 1.0 {
            error_after_first_second = Some(stats.max_start_error_frames.load(Ordering::Relaxed));
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    if let Some(buffer) = capture.as_ref() {
        // let the capture deliver what the device already played
        std::thread::sleep(Duration::from_millis(250));
        let data = match buffer.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(_) => measure::CaptureData::default(),
        };
        let channels = info.channels as usize;
        let frames_captured: u64 = data
            .packets
            .iter()
            .map(|p| (p.samples.len() / channels.max(1)) as u64)
            .sum();
        println!(
            "  capture           {} packets ({} silent), {} frames, gaps {}, overlaps {}, max jump {}, format {:?}",
            data.packets.len(),
            data.silent_packets,
            frames_captured,
            data.gaps,
            data.overlaps,
            data.max_jump,
            data.format
        );

        let (mono, first, present) = measure::timeline(&data, channels);
        let mut loud = 0usize;
        for sample in &mono {
            if sample.abs() > 0.02 {
                loud += 1;
            }
        }
        println!(
            "  capture timeline  {} frames from {}, {} above threshold",
            mono.len(),
            first,
            loud
        );

        // Pause: the last audible frame must coincide with S.
        //
        // The frame index is shared by both counters: a frame written at index X
        // is heard when `played` reaches X, so S needs no buffer correction —
        // only the loopback calibration offset, which maps a render frame to a
        // position in the endpoint's own timeline.
        let mut zero_packets = 0usize;
        let mut max_packet_peak = 0.0f32;
        for packet in &data.packets {
            let peak = packet.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            if peak == 0.0 {
                zero_packets += 1;
            }
            max_packet_peak = max_packet_peak.max(peak);
        }
        let first_pos = data.packets.first().map(|p| p.device_position).unwrap_or(0);
        let last_pos = data
            .packets
            .iter()
            .map(|p| p.device_position + (p.samples.len() / channels.max(1)) as u64)
            .max()
            .unwrap_or(0);
        println!(
            "  coverage          first {first_pos}, last {last_pos}, mono {} from {first}",
            mono.len()
        );
        println!(
            "  packets           silent {}, all-zero {}, loudest packet peak {:.1}",
            data.silent_packets, zero_packets, max_packet_peak
        );

        let capture_alive = max_packet_peak > 0.01 && zero_packets < data.packets.len();
        if !capture_alive {
            println!("  measurement       invalid: the capture stopped delivering audio");
        }

        let measure_one = |label: &str, snap: &bmsnt_framework::audio::stream::Snapshot| {
            let Some(offset) = device_offset else {
                println!("  {label} measurement skipped: calibration invalid");
                return;
            };
            let s_head = snap.silence_from.unwrap_or(0);
            let buffered = snap.head.saturating_sub(snap.played);
            let s_capture = s_head as i64 + offset;
            let hold = (rate as usize / 100).max(1); // 10 ms
            let profile = measure::edge_profile(&mono, &present, first, s_capture, 0.02, hold);
            // exactly S .. S+10 ms
            let (peak_after, _) = measure::window_profile(
                &mono,
                first,
                s_capture + rate as i64 / 200,
                rate as i64 / 200,
                0.02,
            );
            let (have, missing) = measure::coverage(
                &present,
                first,
                s_capture - rate as i64 / 100,
                s_capture + rate as i64 / 50,
            );
            println!(
                "  {label:<6} S_head {s_head}, buffered {buffered}, S_capture {s_capture} | last-before {:?} | at S {} | peak S..S+10ms {peak_after:.4} | first-stable-silence {:?} | loud before {} after {} | coverage {} present / {} missing",
                profile.last_before.map(|f| f - s_capture),
                profile
                    .at_s
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "missing".into()),
                profile.first_stable.map(|f| (f - s_capture, (f - s_capture) as f64 * 1000.0 / rate as f64)),
                profile.loud_before,
                profile.loud_after,
                have,
                missing,
            );
        };
        if let Some(snap) = pause_snapshot {
            measure_one("pause", &snap);
        }
        for (label, snap) in &transitions {
            measure_one(label, snap);
        }
    }

    let final_now = read_now();
    let s = playback.stats();
    println!(
        "  ran {:.1} s, {} ticks, chart position {:.2} s",
        seconds,
        ticks,
        playback.chart_seconds(final_now.played)
    );
    println!(
        "  queued {} events ({} late, {} lost, {} deferred, {} left)",
        s.queued, s.late, s.lost, s.deferred, s.remaining
    );
    println!(
        "  preroll           {:.1} ms, chart started at +{:.3} s, first target {} frames ahead",
        preroll_frames as f64 * 1000.0 / rate as f64,
        chart_start.unwrap_or(-1.0),
        first_target_ahead
            .map(|f| f.to_string())
            .unwrap_or_else(|| "-".into())
    );
    println!(
        "  played {} / submitted {} frames (max lead {} = {:.1} ms)",
        final_now.played,
        final_now.head,
        max_head_ahead,
        max_head_ahead as f64 * 1000.0 / rate as f64
    );
    println!(
        "  start error       {} frames after 1 s, {} at the end (mixer scale)",
        error_after_first_second.unwrap_or(0),
        stats.max_start_error_frames.load(Ordering::Relaxed)
    );

    if paused {
        println!(
            "  pause/resume      requested at {:.2} s chart, buffer tail played out in {:.1} ms",
            pause_at.unwrap_or(0.0),
            pause_tail_frames.unwrap_or(0) as f64 * 1000.0 / rate as f64
        );
        assert_eq!(playback.state(), State::Playing, "playback must be running");
    }

    capture_stop.store(true, Ordering::Release);
    if let Some(thread) = capture_thread.take() {
        let _ = thread.join();
    }

    engine.stop_all();
    std::thread::sleep(Duration::from_millis(120));
    match engine.shutdown() {
        StreamEnd::Stopped => println!("\nstream stopped cleanly"),
        StreamEnd::Failed(msg) => println!("\nstream FAILED: {msg}"),
        StreamEnd::Crashed => println!("\nstream thread panicked"),
    }
    Ok(())
}

/// Adapter: the stream publishes the silence report, the transport speaks
/// `Silence`.
fn playback_silence(snap: &bmsnt_framework::audio::stream::Snapshot) -> Silence {
    Silence {
        count: snap.silence_count,
        from_head: snap.silence_from,
    }
}

/// Queue four markers 0.5 s apart in the silence before the chart, correlate them
/// out of the capture and return the device offset (loopback position minus
/// render frame) if the spacing and spread check out.
fn calibrate(
    engine: &mut Engine,
    stats: &std::sync::Arc<bmsnt_framework::audio::stream::Stats>,
    info: &bmsnt_framework::audio::StreamInfo,
    rate: u32,
    buffer: &measure::Capture,
    label: &str,
) -> Option<i64> {
    let marker = measure::marker_pcm(rate);
    let slot = engine.table().insert(std::sync::Arc::clone(&marker))?;
    let step = rate as u64 / 2;
    let head = stats.frames_submitted.load(Ordering::Relaxed);
    let first_frame = head + rate as u64 / 2;
    let mut expected = Vec::new();
    for index in 0..4u64 {
        let frame = first_frame + index * step;
        if engine
            .play_ref(
                u64::MAX,
                0,
                bmsnt_framework::audio::queue::Class::Ui,
                1.0,
                slot,
                Some(frame),
                0,
                None,
            )
            .is_ok()
        {
            expected.push(frame);
        }
    }

    let last = *expected.last()?;
    while stats.played_frames.load(Ordering::Relaxed) < last + rate as u64 / 5 {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(150));

    let data = match buffer.lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(_) => measure::CaptureData::default(),
    };
    let channels = info.channels as usize;
    let (mono, first, _present) = measure::timeline(&data, channels);
    let template: Vec<f32> = measure::marker_pcm(rate)
        .samples
        .iter()
        .step_by(2)
        .copied()
        .collect();
    let peaks = measure::find_peaks(&mono, first, &template, 4);
    let loudest = data
        .packets
        .iter()
        .flat_map(|p| p.samples.iter())
        .fold(0.0f32, |m, s| m.max(s.abs()));
    println!(
        "  {label}         {} packets ({} silent), peak {loudest:.2}, {} frames",
        data.packets.len(),
        data.silent_packets,
        mono.len()
    );

    let mut positions: Vec<i64> = peaks.iter().map(|(_, at)| *at).collect();
    positions.sort_unstable();
    if positions.len() != 4 {
        println!(
            "  {label}         calibration INVALID: {} of 4 markers",
            positions.len()
        );
        return None;
    }
    let gaps: Vec<i64> = positions.windows(2).map(|w| w[1] - w[0]).collect();
    let offsets: Vec<i64> = positions
        .iter()
        .zip(expected.iter())
        .map(|(at, frame)| at - *frame as i64)
        .collect();
    let mean = offsets.iter().sum::<i64>() / offsets.len() as i64;
    let max = offsets.iter().copied().max().unwrap_or(0);
    let min = offsets.iter().copied().min().unwrap_or(0);
    let spacing_ok = gaps.iter().all(|g| (*g - step as i64).abs() < 64);
    println!(
        "  {label}         gaps {gaps:?}, offset {mean:+} frames, spread {} frames = {:.2} ms",
        max - min,
        (max - min) as f64 * 1000.0 / rate as f64
    );
    if spacing_ok && (max - min) < rate as i64 / 200 {
        println!("  {label}         calibration valid");
        Some(mean)
    } else {
        println!("  {label}         calibration INVALID");
        None
    }
}

/// Feed a long, loud, unmistakable tone through the engine and watch the capture
/// for as long as the tone plays. This answers one question with no chart
/// involved: does the loopback client keep delivering audio that the engine is
/// definitely producing? Prints, per sample point, how long after the client
/// opened the last non-zero packet arrived and when the first SILENT one did.
fn run_loopback_tone(endpoint_id: &str) -> anyhow::Result<()> {
    let mut engine = Engine::start()?;
    let rate = engine.info.sample_rate;
    let stats = engine.stats().expect("stream alive");

    let amp: f32 = std::env::var("BMSNT_TONE_AMP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.5);
    let tone_seconds = 6u32;
    let frames = (rate as u64 * tone_seconds as u64) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let v = (i as f32 * 1000.0 * std::f32::consts::TAU / rate as f32).sin() * amp;
        samples.push(v);
        samples.push(v);
    }
    let tone = std::sync::Arc::new(bmsnt_framework::audio::pcm::Pcm {
        samples,
        channels: 2,
        sample_rate: rate,
    });

    let buffer: measure::Capture =
        std::sync::Arc::new(std::sync::Mutex::new(measure::CaptureData::default()));
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opened = Instant::now();
    let thread = measure::spawn_capture(
        endpoint_id.to_string(),
        std::sync::Arc::clone(&buffer),
        std::sync::Arc::clone(&stop),
    );

    let slot = engine.table().insert(tone).expect("tone slot");
    let head = stats.frames_submitted.load(Ordering::Relaxed);
    let queued = engine.play_ref(
        1,
        0,
        bmsnt_framework::audio::queue::Class::Ui,
        1.0,
        slot,
        Some(head + rate as u64 / 10),
        0,
        None,
    );
    println!("tone queued: {queued:?}");
    println!("tone: {tone_seconds} s at 1 kHz, amplitude {amp}, capture opened at {opened:?}");

    for step in 0..(tone_seconds + 2) {
        std::thread::sleep(Duration::from_millis(1000));
        let (packets, peak, silent, last_loud, first_silent) = {
            let Ok(guard) = buffer.lock() else {
                continue;
            };
            let mut peak = 0.0f32;
            let mut silent = 0u64;
            let mut last_loud = None;
            let mut first_silent = None;
            for packet in &guard.packets {
                let packet_peak = packet.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                peak = peak.max(packet_peak);
                if packet_peak > 0.01 {
                    last_loud = Some(packet.arrived);
                } else {
                    if first_silent.is_none() {
                        first_silent = Some(packet.arrived);
                    }
                    silent += 1;
                }
            }
            (guard.packets.len(), peak, silent, last_loud, first_silent)
        };
        let loud_age = last_loud.map(|at| at.duration_since(opened).as_secs_f64());
        let silent_age = first_silent.map(|at| at.duration_since(opened).as_secs_f64());
        println!(
            "  t={step}s packets {packets}, peak {peak:.2}, silent {silent}, last loud {:?}, first silent {:?}",
            loud_age.map(|a| format!("{a:.2}s")),
            silent_age.map(|a| format!("{a:.2}s"))
        );
    }

    // the chart's own material: 44.1 kHz (so the mixer resamples) and the
    // amplitude the decoded fixtures actually carry
    for amp in [0.3f32, 3.0, 30.0, 300.0, 3000.0] {
        let frames = 44_100usize / 20;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (i as f32 * 1000.0 * std::f32::consts::TAU / 44_100.0).sin() * amp;
            samples.push(v);
            samples.push(v);
        }
        let pcm = std::sync::Arc::new(bmsnt_framework::audio::pcm::Pcm {
            samples,
            channels: 2,
            sample_rate: 44_100,
        });
        let slot = engine.table().insert(pcm).expect("slot");
        std::thread::sleep(Duration::from_millis(150));
        let cursor = buffer.lock().map(|g| g.packets.len()).unwrap_or(0);
        let head = stats.frames_submitted.load(Ordering::Relaxed);
        for index in 0..8u64 {
            let _ = engine.play_ref(
                index,
                0,
                bmsnt_framework::audio::queue::Class::Keysound,
                1.0,
                slot,
                Some(head + rate as u64 / 50),
                0,
                None,
            );
        }
        let mut mix_peak = 0.0f32;
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(20));
            let bits = stats.mix_block_peak.load(Ordering::Relaxed) as u32;
            mix_peak = mix_peak.max(f32::from_bits(bits));
        }
        let (packets, lp_peak, flagged) = {
            let Ok(guard) = buffer.lock() else {
                continue;
            };
            let slice = &guard.packets[cursor.min(guard.packets.len())..];
            let peak = slice
                .iter()
                .flat_map(|p| p.samples.iter())
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let flagged = slice.iter().filter(|p| p.flagged_silent).count();
            (slice.len(), peak, flagged)
        };
        println!(
            "  44.1 kHz amplitude {amp:>6}: mix peak {mix_peak:.1}, loopback peak {lp_peak:.3} ({flagged}/{packets} flagged)"
        );
    }

    stop.store(true, Ordering::Release);
    let _ = thread.join();
    match engine.shutdown() {
        StreamEnd::Stopped => println!("stream stopped cleanly"),
        StreamEnd::Failed(msg) => println!("stream FAILED: {msg}"),
        StreamEnd::Crashed => println!("stream thread panicked"),
    }
    Ok(())
}

/// One Engine, one capture client, many small trials: how many simultaneous
/// voices of which class, scheduled how, actually reach the device.
fn run_voice_matrix(endpoint_id: &str) -> anyhow::Result<()> {
    use bmsnt_framework::audio::queue::Class;

    let mut engine = Engine::start()?;
    let rate = engine.info.sample_rate;
    let stats = engine.stats().expect("stream alive");
    println!(
        "matrix: {} Hz, {} ch, {}{}",
        rate,
        engine.info.channels,
        if engine.info.is_float { "float" } else { "int" },
        engine.info.bits_per_sample
    );

    let buffer: measure::Capture =
        std::sync::Arc::new(std::sync::Mutex::new(measure::CaptureData::default()));
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let thread = measure::spawn_capture(
        endpoint_id.to_string(),
        std::sync::Arc::clone(&buffer),
        std::sync::Arc::clone(&stop),
    );

    // one shared sample for every trial: 50 ms of 1 kHz at 0.3
    let frames = (rate as u64 / 20) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let v = (i as f32 * 1000.0 * std::f32::consts::TAU / rate as f32).sin() * 0.3;
        samples.push(v);
        samples.push(v);
    }
    let pcm = std::sync::Arc::new(bmsnt_framework::audio::pcm::Pcm {
        samples,
        channels: 2,
        sample_rate: rate,
    });
    let slot = engine
        .table()
        .insert(std::sync::Arc::clone(&pcm))
        .expect("slot");

    for class in [Class::Ui, Class::Bgm, Class::Keysound] {
        for count in [1u64, 2, 4, 8, 16, 23, 36] {
            for scheduled in [false, true] {
                std::thread::sleep(Duration::from_millis(150));
                let cursor = buffer.lock().map(|g| g.packets.len()).unwrap_or(0);
                let started_before = stats.voices_started.load(Ordering::Relaxed);
                let head = stats.frames_submitted.load(Ordering::Relaxed);
                // immediate: as soon as the mixer can write it; scheduled: half a
                // second ahead, the way the transport queues chart events
                let frame = head
                    + if scheduled {
                        rate as u64 / 2
                    } else {
                        rate as u64 / 50
                    };
                let mut queued = 0;
                for index in 0..count {
                    if engine
                        .play_ref(index, 0, class, 1.0, slot, Some(frame), 0, None)
                        .is_ok()
                    {
                        queued += 1;
                    }
                }

                // watch the mixer output and the capture long enough to include
                // a scheduled frame half a second ahead
                let mut mix_peak = 0.0f32;
                let window = if scheduled { 45 } else { 20 };
                for _ in 0..window {
                    std::thread::sleep(Duration::from_millis(20));
                    let bits = stats.mix_block_peak.load(Ordering::Relaxed) as u32;
                    mix_peak = mix_peak.max(f32::from_bits(bits));
                }
                let started = stats.voices_started.load(Ordering::Relaxed) - started_before;
                let (packets, lp_peak, flagged) = {
                    let Ok(guard) = buffer.lock() else {
                        continue;
                    };
                    let slice = &guard.packets[cursor.min(guard.packets.len())..];
                    let peak = slice
                        .iter()
                        .flat_map(|p| p.samples.iter())
                        .fold(0.0f32, |m, v| m.max(v.abs()));
                    let flagged = slice.iter().filter(|p| p.flagged_silent).count();
                    (slice.len(), peak, flagged)
                };
                println!(
                    "  {class:?} count {count:>2} scheduled {scheduled}: queued {queued}, started +{started}, mix peak {mix_peak:.3}, loopback peak {lp_peak:.3} ({flagged}/{packets} flagged)",
                );
            }
        }
    }

    // the chart's own material: 44.1 kHz (so the mixer resamples) and the
    // amplitude the decoded fixtures actually carry
    for amp in [0.3f32, 3.0, 30.0, 300.0, 3000.0] {
        let frames = 44_100usize / 20;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (i as f32 * 1000.0 * std::f32::consts::TAU / 44_100.0).sin() * amp;
            samples.push(v);
            samples.push(v);
        }
        let pcm = std::sync::Arc::new(bmsnt_framework::audio::pcm::Pcm {
            samples,
            channels: 2,
            sample_rate: 44_100,
        });
        let slot = engine.table().insert(pcm).expect("slot");
        std::thread::sleep(Duration::from_millis(150));
        let cursor = buffer.lock().map(|g| g.packets.len()).unwrap_or(0);
        let head = stats.frames_submitted.load(Ordering::Relaxed);
        for index in 0..8u64 {
            let _ = engine.play_ref(
                index,
                0,
                bmsnt_framework::audio::queue::Class::Keysound,
                1.0,
                slot,
                Some(head + rate as u64 / 50),
                0,
                None,
            );
        }
        let mut mix_peak = 0.0f32;
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(20));
            let bits = stats.mix_block_peak.load(Ordering::Relaxed) as u32;
            mix_peak = mix_peak.max(f32::from_bits(bits));
        }
        let (packets, lp_peak, flagged) = {
            let Ok(guard) = buffer.lock() else {
                continue;
            };
            let slice = &guard.packets[cursor.min(guard.packets.len())..];
            let peak = slice
                .iter()
                .flat_map(|p| p.samples.iter())
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let flagged = slice.iter().filter(|p| p.flagged_silent).count();
            (slice.len(), peak, flagged)
        };
        println!(
            "  44.1 kHz amplitude {amp:>6}: mix peak {mix_peak:.1}, loopback peak {lp_peak:.3} ({flagged}/{packets} flagged)"
        );
    }

    stop.store(true, Ordering::Release);
    let _ = thread.join();
    match engine.shutdown() {
        StreamEnd::Stopped => println!("stream stopped cleanly"),
        StreamEnd::Failed(msg) => println!("stream FAILED: {msg}"),
        StreamEnd::Crashed => println!("stream thread panicked"),
    }
    Ok(())
}
