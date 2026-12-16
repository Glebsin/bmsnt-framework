//  Audio measurements: endpoint telemetry, offline chart render, live playback
//  A/B, decode scan.
//
//  This is library code, not a separate binary: `bmsnt_test_browser
//  --audio-probe` calls [`run`], which returns before any window or Vulkan
//  object exists. The modes are selected by environment variables, because the
//  harnesses that drive them (`tools/check_pcm.sh`, `tools/ab_sync.sh`) already
//  speak in variables.

pub mod ab;
pub mod measure;

//  Probe entry point: the audio measurement modes, driven by environment
//  variables. Reached through `bmsnt_test_browser --audio-probe`, so the whole
//  project is one binary: no window is created on this path.
//
//  Probe: list render endpoints, open the default one through `IAudioClient3`
//  shared mode, print what the engine actually gave us, run silence for a few
//  seconds and dump the telemetry.
//
//  Modes, all optional:
//  - `BMSNT_AUDIO_TONE=1` queues a 440 Hz tone through the live mixer;
//  - `BMSNT_BMS=<chart>` loads a BMS chart, decodes every `#WAV`, renders the
//    first `BMSNT_BMS_SECS` seconds offline and writes a WAV next to the chart;
//  - `BMSNT_BMS_PLAY=<chart>` plays that chart live through WASAPI, driven by
//    `IAudioClock` (`BMSNT_PLAY_SECS`, `BMSNT_PLAY_PAUSE_AT`).

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::audio::device::{self, ComApartment};
use crate::audio::pcm::PcmTable;
use crate::audio::playback::{Now, Playback, Silence, State};
use crate::audio::render::{render_offline_stats, write_wav_i16};
use crate::audio::stream::StreamEnd;
use crate::audio::Engine;
use crate::bms::BmsSong;

pub fn run() -> anyhow::Result<()> {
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
            match crate::audio::decode::decode_file(&path) {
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
        let pcm = crate::audio::decode::decode_file(std::path::Path::new(&sample))?;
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
        let mut rows: Vec<(i64, &str, String, u32, u32, u64)> = song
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
                // channel `01` is BGM; everything else is a playable lane
                let kind = if event.channel == 1 { "bgm" } else { "note" };
                (
                    event.time_us,
                    kind,
                    name,
                    event.sound,
                    event.measure,
                    u64::MAX,
                )
            })
            .chain(song.chart.held.iter().flat_map(|span| {
                let head = song
                    .chart
                    .sounds
                    .get(&span.start_sound)
                    .cloned()
                    .unwrap_or_else(|| format!("id{}", span.start_sound));
                let mut ends = vec![(
                    (span.start * 1_000_000.0).round() as i64,
                    "ln_head",
                    head,
                    span.start_sound,
                    0u32,
                    0u64,
                )];
                // a silent tail — same wav on both ends, or no wav named — has
                // no start in the schedule either
                if let Some(end_sound) = span.end_sound {
                    let tail = song
                        .chart
                        .sounds
                        .get(&end_sound)
                        .cloned()
                        .unwrap_or_else(|| format!("id{end_sound}"));
                    ends.push((
                        (span.end * 1_000_000.0).round() as i64,
                        "ln_tail",
                        tail,
                        end_sound,
                        0u32,
                        0u64,
                    ));
                }
                ends.into_iter()
            }))
            .collect();
        rows.sort_by_key(|r| r.0);
        for (time, kind, name, sound, measure, until) in rows {
            println!(
                "{} {} {} {} {} {} {} {}",
                time / 1000,
                time,
                kind,
                sound,
                name,
                measure,
                time,
                until
            );
        }
        return Ok(());
    }

    // `BMSNT_LR2_COMPAT=<chart>` reproduces beatoraja's offline `BMSRenderer`
    // byte for byte: millisecond note grid, every start summed (no play0 stop),
    // channel 0 copied to every output channel, its integer resampler, one
    // master multiply of 0.5 at the very end. This is the compatibility path
    // the live mixer is measured against; it never runs in the engine.
    // `BMSNT_DECODE_DUMP=<out.bin>` writes every decoded sample of a chart as
    // interleaved s16 stereo plus an index, so the decoder can be compared with
    // another player's without involving the mixer at all.
    if std::env::var("BMSNT_DECODE_DUMP").is_ok() {
        let chart = std::env::var("BMSNT_BMS")?;
        return run_decode_dump(std::path::Path::new(&chart));
    }

    // `BMSNT_RECORD_WAV=<out.wav>` records the endpoint's output straight to a
    // float32 WAV, with `BMSNT_RECORD_SECS` seconds and an optional
    // `BMSNT_RECORD_ENDPOINT`. It never starts an engine of its own, so it can
    // capture another player's output.
    if let Ok(out) = std::env::var("BMSNT_RECORD_WAV") {
        return run_record_wav(&out);
    }

    // `BMSNT_MIX_LR2=<chart>` is the same comparison through the production
    // mixer: real `PcmTable`, real `Mixer`, real queue and `StartCmd`s, the
    // mixer's own interpolation and master bus. `BMSNT_MIX_SEMANTICS=offline`
    // gives every event its own `sound_id` (so a repeat layers instead of
    // stopping the previous voice, like beatoraja's offline renderer);
    // `live` keeps the real ids and therefore the play0 restart.
    if let Ok(chart) = std::env::var("BMSNT_MIX_LR2") {
        return run_mix_lr2(std::path::Path::new(&chart));
    }

    if let Ok(chart) = std::env::var("BMSNT_LR2_COMPAT") {
        return run_lr2_compat(std::path::Path::new(&chart));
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
        let pcm = std::sync::Arc::new(crate::audio::pcm::Pcm {
            samples,
            channels: 2,
            sample_rate: rate,
        });
        let ok = engine.play(
            1,
            1,
            crate::audio::queue::Class::Ui,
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

/// Record the default (or the named) endpoint's loopback to a float32 WAV.
///
/// Packets are placed by `pu64DevicePosition`, so a gap becomes silence in the
/// right place instead of shifting everything after it; overlaps keep the first
/// copy and are counted. The file is written after the capture stops, so the
/// capture thread never touches the disk.
fn run_record_wav(out: &str) -> anyhow::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    let seconds: f64 = std::env::var("BMSNT_RECORD_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    let endpoint = std::env::var("BMSNT_RECORD_ENDPOINT").ok();

    let endpoint_id = match endpoint {
        Some(id) => id,
        None => {
            let _ap = crate::audio::device::ComApartment::init()?;
            let output = crate::audio::device::open_default()?;
            output.info.endpoint_id.clone()
        }
    };

    let buffer: measure::Capture = Arc::new(Mutex::new(measure::CaptureData::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let thread =
        measure::spawn_capture(endpoint_id.clone(), Arc::clone(&buffer), Arc::clone(&stop));

    let started = std::time::Instant::now();
    while started.elapsed().as_secs_f64() < seconds {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    stop.store(true, Ordering::Release);
    let _ = thread.join();

    let data = buffer.lock().expect("capture buffer poisoned");
    let (rate, channels, _is_float) = data.format.unwrap_or((48_000, 2, true));
    let channels = channels.max(1);
    let packets = data.packets.len();
    let laid: Vec<(u64, Vec<f32>)> = data
        .packets
        .iter()
        .map(|p| (p.device_position, p.samples.clone()))
        .collect();
    let (signal, first, frames, _overlaps) = measure::assemble(&laid, channels);
    let last = first + frames as u64;
    let written = (frames * channels) as u64;
    write_wav_f32(std::path::Path::new(out), rate, channels as u16, &signal)?;
    let report = format!(
        r#"{{"endpoint":"{}","sample_rate":{},"channels":{},"frames":{},"seconds":{:.3},"packets":{},"silent_packets":{},"gaps":{},"overlaps":{},"max_jump":{},"first_position":{},"last_position":{},"samples_written":{}}}"#,
        endpoint_id,
        rate,
        channels,
        frames,
        frames as f64 / rate.max(1) as f64,
        packets,
        data.silent_packets,
        data.gaps,
        data.overlaps,
        data.max_jump,
        first,
        last,
        written
    );
    std::fs::write(format!("{out}.json"), &report)?;
    println!(
        "recorded {frames} frames ({:.3} s) at {rate} Hz, {channels} ch",
        frames as f64 / rate.max(1) as f64
    );
    println!(
        "  packets {packets}, gaps {}, overlaps {}, silent {}",
        data.gaps, data.overlaps, data.silent_packets
    );
    println!("  wrote {out} and {out}.json");
    Ok(())
}

/// IEEE float WAV (format tag 3), interleaved as given.
fn write_wav_f32(
    path: &std::path::Path,
    sample_rate: u32,
    channels: u16,
    samples: &[f32],
) -> std::io::Result<()> {
    use std::io::Write;
    let data_len = (samples.len() * 4) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&3u16.to_le_bytes())?; // IEEE float
    f.write_all(&channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * channels as u32 * 4).to_le_bytes())?;
    f.write_all(&(channels * 4).to_le_bytes())?;
    f.write_all(&32u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        f.write_all(&s.to_le_bytes())?;
    }
    f.flush()
}

/// Decode every sample of a chart and write it as one s16 stereo blob plus an
/// index of `id name frames rate channels offset_bytes`.
fn run_decode_dump(path: &std::path::Path) -> anyhow::Result<()> {
    let table = PcmTable::with_capacity(crate::audio::PCM_TABLE_CAPACITY);
    let song = BmsSong::load(path, &table)?;
    let out = std::env::var("BMSNT_DECODE_DUMP")?;
    let mut blob: Vec<u8> = Vec::new();
    let mut index = String::new();
    for (id, name) in song.chart.sound_files() {
        let Some(entry) = song.cache.get(&id) else {
            continue;
        };
        let pcm = &entry.pcm;
        let channels = pcm.channels.max(1) as usize;
        let frames = pcm.frames();
        index.push_str(&format!(
            "{id}\t{name}\t{frames}\t{}\t{channels}\t{}\n",
            pcm.sample_rate,
            blob.len()
        ));
        for frame in 0..frames {
            let base = frame * channels;
            let l = (pcm.samples[base] * 32768.0)
                .round()
                .clamp(-32768.0, 32767.0) as i16;
            let r = if channels > 1 {
                (pcm.samples[base + 1] * 32768.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16
            } else {
                l
            };
            blob.extend_from_slice(&l.to_le_bytes());
            blob.extend_from_slice(&r.to_le_bytes());
        }
    }
    std::fs::write(&out, &blob)?;
    std::fs::write(format!("{out}.index"), &index)?;
    println!(
        "decode dump: {} bytes, {} samples",
        blob.len(),
        song.cache.len()
    );
    Ok(())
}

/// Render the chart through the production mixer and write the result, for the
/// LR2 comparison. The mixer is never modified: this mode only decides which
/// `StartCmd`s to push and at which frame.
fn run_mix_lr2(path: &std::path::Path) -> anyhow::Result<()> {
    use crate::audio::mixer::Mixer;
    use crate::audio::queue::{channel, Class, Cmd, StartCmd};
    use crate::bms::{frames_at_us, sound_key};

    let table = PcmTable::with_capacity(crate::audio::PCM_TABLE_CAPACITY);
    let song = BmsSong::load(path, &table)?;
    let rate: u32 = std::env::var("BMSNT_BMS_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(44_100);
    // default length is where the audio actually stops: the last timeline entry
    // and the audible tail of every sample, whichever is later
    let audio_end = song.audio_end_time();
    let seconds: f64 = std::env::var("BMSNT_BMS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(audio_end);
    let total = (seconds * rate as f64) as usize;
    let offline = std::env::var("BMSNT_MIX_SEMANTICS").unwrap_or_default() != "live";
    let base62 = song.chart.base62;

    // (start frame, sound id, sound key) in the order the commands are pushed
    let mut starts: Vec<(u64, u32, String)> = Vec::new();
    let source = match std::env::var("BMSNT_LR2_TIMES") {
        Ok(list) => {
            for line in std::fs::read_to_string(&list)?.lines() {
                let mut it = line.split_whitespace();
                let (Some(ms), Some(_kind), Some(id)) = (it.next(), it.next(), it.next()) else {
                    continue;
                };
                let (Ok(ms), Ok(id)) = (ms.parse::<i64>(), id.parse::<i64>()) else {
                    continue;
                };
                if id < 0 {
                    continue; // beatoraja stores a silent LN tail as -2
                }
                let sound = id as u32 + 1;
                let at = ms.max(0) as u64 * rate as u64 / 1000;
                starts.push((at, sound, sound_key(sound, base62)));
            }
            format!("LR2 TimeLine[] times from {list}")
        }
        Err(_) => {
            for event in &song.chart.events {
                starts.push((
                    frames_at_us(event.time_us, rate as f64),
                    event.sound,
                    sound_key(event.sound, base62),
                ));
            }
            for span in &song.chart.held {
                let head_us = (span.start * 1_000_000.0).round() as i64;
                starts.push((
                    frames_at_us(head_us, rate as f64),
                    span.start_sound,
                    sound_key(span.start_sound, base62),
                ));
                if let Some(end) = span.end_sound {
                    let end_us = (span.end * 1_000_000.0).round() as i64;
                    starts.push((
                        frames_at_us(end_us, rate as f64),
                        end,
                        sound_key(end, base62),
                    ));
                }
            }
            "our own schedule".to_string()
        }
    };

    // The game thread pushes what is due; the audio thread drains and mixes.
    // Feeding every start up front would allocate all 2566 voices at frame 0
    // and make the pool steal, which no real session does.
    starts.sort_by_key(|s| s.0);
    let (mut producer, consumer) = channel();
    let mut next = 0usize;
    let mut pushed = 0usize;
    // starts that share a frame: they are the ones the order key has to separate
    let mut same_frame = 0usize;
    let mut last_at = u64::MAX;

    let mut mixer = Mixer::new(rate, 2);
    let mut out = vec![0.0f32; total * 2];
    let mut peak_active = 0usize;
    let mut block = 0usize;
    const BLOCK: usize = 256;
    while block < total {
        let frames = BLOCK.min(total - block);
        let block_end = (block + frames) as u64;
        while next < starts.len() && starts[next].0 < block_end {
            let (at, sound, key) = &starts[next];
            if *at == last_at {
                same_frame += 1;
            }
            last_at = *at;
            if let Some(entry) = song.cache.get(key) {
                let cmd = StartCmd {
                    sound_id: if offline { next as u64 } else { *sound as u64 },
                    event_id: next as u64,
                    class: Class::Keysound,
                    gain: 1.0,
                    pcm: entry.slot,
                    at_frame: Some(*at),
                    from_frame: 0,
                    until_frame: None,
                    // the position in the sorted schedule is this start's stable
                    // order, so a diagnostic path sorts exactly like the chart
                    source_order: next as u64,
                };
                if producer.try_push(Cmd::Start(cmd)).is_err() {
                    anyhow::bail!("command ring full at start {next}");
                }
                pushed += 1;
            }
            next += 1;
        }
        let slice = &mut out[block * 2..(block + frames) * 2];
        mixer.drain_commands(&consumer, &table, block as u64, frames);
        mixer.mix(slice, block as u64, &table);
        peak_active = peak_active.max(mixer.stats().active);
        block += frames;
    }
    let stats = mixer.stats();
    let out_path = path.with_extension(if offline {
        "mixwav_offline.wav"
    } else {
        "mixwav_live.wav"
    });
    write_wav_i16(&out_path, rate, 2, &out)?;
    println!(
        "mix via production Mixer at {rate} Hz, {} starts ({same_frame} share a frame, each keeps its own source_order)",
        pushed
    );
    println!(
        "  length            {seconds:.3} s (capped: {}, audio end {audio_end:.3} s, last event {:.3} s, timeline end {:.3} s)",
        std::env::var("BMSNT_BMS_SECS").is_ok(),
        song.chart.last_event_time(),
        song.chart.timeline_end_us as f64 / 1_000_000.0
    );
    println!("  schedule          {source}");
    println!(
        "  semantics         {}",
        if offline {
            "offline (unique ids)"
        } else {
            "live (play0 restart)"
        }
    );
    println!(
        "  voices            started {}, stolen {}, rejected {} (no pcm {}, no voice {}), peak active {}",
        stats.started,
        stats.stolen,
        stats.rejected,
        stats.rejected_no_pcm,
        stats.rejected_no_voice,
        peak_active
    );
    println!(
        "  timing            late starts {}, max start error {} frames, backlog {}",
        stats.late_starts, stats.max_start_error_frames, stats.backlog
    );
    println!(
        "  held starts       deferred {}, peak {}, overflow {}",
        stats.deferred, stats.pending_peak, stats.pending_overflow
    );
    println!("  wrote             {}", out_path.display());
    Ok(())
}

/// Reproduce beatoraja's offline `BMSRenderer` with our decoded samples.
///
/// The reference semantics, taken line by line from
/// `core/src/bms/player/beatoraja/audio/BMSRenderer.java` and `ShortPCM.java`:
///
/// * a note starts at `time_ms * device_rate / 1000` for its `getMilliTime()`;
/// * every start is summed into one float buffer — the offline renderer never
///   calls `play0`, so a repeated wav layers instead of restarting;
/// * the source is converted to two channels by copying channel 0 into both;
/// * a differing source rate is converted up front with the integer resampler
///   from `ShortPCM.getSample` (integer position and remainder, integer divide,
///   result truncated back to `short`);
/// * after the whole buffer is summed each sample is multiplied by exactly 0.5,
///   clamped to [-1, 1] and truncated by `(short)(sample * 32767.0f)`.
///
/// `BMSNT_LR2_TIMES=<dump>` swaps our own chart times for an `LR2 Dump`-style
/// list (`<ms> <kind> <wav id>`), which separates "same engine, same grid" from
/// "same engine, our own grid".
fn run_lr2_compat(path: &std::path::Path) -> anyhow::Result<()> {
    use crate::bms::sound_key;

    let table = PcmTable::with_capacity(crate::audio::PCM_TABLE_CAPACITY);
    let song = BmsSong::load(path, &table)?;
    let rate: u32 = std::env::var("BMSNT_BMS_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(44_100);
    let seconds: f64 = std::env::var("BMSNT_BMS_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| song.chart.last_event_time() + 1.0);
    let total = (seconds * rate as f64) as usize;
    let base62 = song.chart.base62;

    let mut starts: Vec<(i64, String)> = Vec::new();
    if let Ok(list) = std::env::var("BMSNT_LR2_TIMES") {
        for line in std::fs::read_to_string(&list)?.lines() {
            let mut it = line.split_whitespace();
            let (Some(ms), Some(_kind), Some(id)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let (Ok(ms), Ok(id)) = (ms.parse::<i64>(), id.parse::<i64>()) else {
                continue;
            };
            if id < 0 {
                continue; // beatoraja stores a silent tail as -2 and skips it
            }
            starts.push((ms, sound_key(id as u32 + 1, base62)));
        }
    } else {
        for event in &song.chart.events {
            starts.push((event.time_us / 1000, sound_key(event.sound, base62)));
        }
        for span in &song.chart.held {
            starts.push((
                (span.start * 1_000_000.0).round() as i64 / 1000,
                sound_key(span.start_sound, base62),
            ));
            if let Some(end) = span.end_sound {
                starts.push((
                    (span.end * 1_000_000.0).round() as i64 / 1000,
                    sound_key(end, base62),
                ));
            }
        }
    }
    starts.sort();

    let mut mix = vec![0.0f32; total * 2];
    let mut summed = 0usize;
    for (ms, key) in &starts {
        let Some(entry) = song.cache.get(key) else {
            continue;
        };
        let pcm = &entry.pcm;
        let src_ch = pcm.channels.max(1) as usize;
        let frames = pcm.frames();
        // `PCM.load` converts channels only when they differ from the target:
        // a stereo source keeps both channels, anything else collapses to
        // channel 0 copied into every output channel
        let mut stereo = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let base = frame * src_ch;
            let l = pcm.samples[base] * 32768.0;
            let l = l.round().clamp(-32768.0, 32767.0) as i16;
            let r = if src_ch == 2 {
                let v = pcm.samples[base + 1] * 32768.0;
                v.round().clamp(-32768.0, 32767.0) as i16
            } else {
                l
            };
            stereo.push(l);
            stereo.push(r);
        }
        let samples = lr2_resample(&stereo, 2, pcm.sample_rate, rate);
        let at = (*ms).max(0) as u64 * rate as u64 / 1000;
        let at = at as usize * 2;
        for (i, s) in samples.iter().enumerate() {
            match mix.get_mut(at + i) {
                Some(slot) => *slot += *s as f32 / 32768.0,
                None => break,
            }
        }
        summed += 1;
    }

    for s in mix.iter_mut() {
        *s = (*s * 0.5).clamp(-1.0, 1.0);
    }
    let out_path = path.with_extension("lr2compat.wav");
    write_wav_i16(&out_path, rate, 2, &mix)?;
    println!("lr2 compat: {summed} starts, {total} frames, rate {rate}");
    println!("  wrote {}", out_path.display());
    Ok(())
}

/// `ShortPCM.getSample`: integer position and remainder, integer interpolation,
/// truncated back to `short`.
fn lr2_resample(src: &[i16], ch: usize, src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if src_rate == dst_rate || src_rate == 0 {
        return src.to_vec();
    }
    let frames = src.len() / ch;
    let out_frames = (frames as u64 * dst_rate as u64 / src_rate as u64) as usize;
    let mut out = vec![0i16; out_frames * ch];
    for i in 0..out_frames {
        let position = (i as u64 * src_rate as u64) / dst_rate as u64;
        let rem = (i as u64 * src_rate as u64) % dst_rate as u64;
        for j in 0..ch {
            let index = position as usize * ch + j;
            out[i * ch + j] = if rem != 0 && index + ch < src.len() {
                let a = src[index] as i64;
                let b = src[index + ch] as i64;
                ((a * (dst_rate as i64 - rem as i64) + b * rem as i64) / dst_rate as i64) as i16
            } else {
                src[index]
            };
        }
    }
    out
}

/// Offline check of the whole media path: parse a chart, decode every `#WAV`
/// through symphonia into one PCM table, then render the first seconds of
/// keysounds with the real mixer and write the result as a WAV.
fn run_bms_probe(path: &std::path::Path) -> anyhow::Result<()> {
    let table = PcmTable::with_capacity(crate::audio::PCM_TABLE_CAPACITY);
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
    println!("  audio end         {:.2} s", song.audio_end_time());
    if std::env::var("BMSNT_BMS_SAMPLES").is_ok() {
        for (id, name) in song.chart.sound_files() {
            if let Some(entry) = song.cache.get(&id) {
                let pcm = &entry.pcm;
                println!(
                    "  sample {} {} frames {} rate {} ch {}",
                    id,
                    name,
                    pcm.frames(),
                    pcm.sample_rate,
                    pcm.channels
                );
            }
        }
    }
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
    let mut pause_snapshot: Option<crate::audio::stream::Snapshot> = None;
    let mut transitions: Vec<(&'static str, crate::audio::stream::Snapshot)> = Vec::new();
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

        let measure_one = |label: &str, snap: &crate::audio::stream::Snapshot| {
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

    println!(
        "  live playback     events {} queued {} lost {} remaining {} deferred {} carried {}",
        playback.event_count(),
        playback.stats().queued,
        playback.stats().lost,
        playback.stats().remaining,
        playback.stats().deferred,
        playback.stats().carried
    );
    println!(
        "  live mixer        applied {} started {} deferred {} stolen {} rejected {} (no_pcm {} no_voice {}) late {} err {} backlog {} active {} long {} pending peak {} overflow {}",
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
        stats.pending_overflow.load(Ordering::Relaxed)
    );
    println!(
        "  last reject       id {} event {} frame {} long {} pool active {} free {}",
        stats.last_reject_sound_id.load(Ordering::Relaxed),
        stats.last_reject_event_id.load(Ordering::Relaxed),
        stats.last_reject_frame.load(Ordering::Relaxed),
        stats.last_reject_long.load(Ordering::Relaxed),
        stats.last_reject_active.load(Ordering::Relaxed),
        stats.last_reject_free.load(Ordering::Relaxed)
    );
    println!(
        "  last cut          id {} event {} at frame {}",
        stats.last_cut_sound_id.load(Ordering::Relaxed),
        stats.last_cut_event_id.load(Ordering::Relaxed),
        stats.last_cut_frame.load(Ordering::Relaxed)
    );
    println!(
        "  live blocks       {} blocks, free min {} max {} avg {:.1} frames, device {} Hz / buffer {} / period {}",
        stats.mix_blocks.load(Ordering::Relaxed),
        stats.mix_block_min.load(Ordering::Relaxed),
        stats.mix_block_max.load(Ordering::Relaxed),
        stats.mix_block_frames.load(Ordering::Relaxed) as f64
            / stats.mix_blocks.load(Ordering::Relaxed).max(1) as f64,
        info.sample_rate,
        info.buffer_frames,
        info.period_frames
    );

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
fn playback_silence(snap: &crate::audio::stream::Snapshot) -> Silence {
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
    stats: &std::sync::Arc<crate::audio::stream::Stats>,
    info: &crate::audio::StreamInfo,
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
                crate::audio::queue::Class::Ui,
                1.0,
                slot,
                Some(frame),
                0,
                None,
                crate::audio::queue::SOURCE_ORDER_NONE,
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
    let tone = std::sync::Arc::new(crate::audio::pcm::Pcm {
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
        crate::audio::queue::Class::Ui,
        1.0,
        slot,
        Some(head + rate as u64 / 10),
        0,
        None,
        crate::audio::queue::SOURCE_ORDER_NONE,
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
        let pcm = std::sync::Arc::new(crate::audio::pcm::Pcm {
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
                crate::audio::queue::Class::Keysound,
                1.0,
                slot,
                Some(head + rate as u64 / 50),
                0,
                None,
                crate::audio::queue::SOURCE_ORDER_NONE,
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
    use crate::audio::queue::Class;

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
    let pcm = std::sync::Arc::new(crate::audio::pcm::Pcm {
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
                        .play_ref(
                            index,
                            0,
                            class,
                            1.0,
                            slot,
                            Some(frame),
                            0,
                            None,
                            crate::audio::queue::SOURCE_ORDER_NONE,
                        )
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
        let pcm = std::sync::Arc::new(crate::audio::pcm::Pcm {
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
                crate::audio::queue::Class::Keysound,
                1.0,
                slot,
                Some(head + rate as u64 / 50),
                0,
                None,
                crate::audio::queue::SOURCE_ORDER_NONE,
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
