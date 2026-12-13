//! Reproducible baseline for `Mixer::mix`, plus the axes the profile needs.
//!
//! The measured routine is exactly [`Mixer::mix`] and nothing else: building
//! the mixer, decoding nothing, pushing start commands and draining them all
//! happen in `iter_batched`'s setup, which criterion times separately and
//! excludes. Inside the timed closure only `mix` runs, 64 times, on one
//! preallocated output buffer.
//!
//! Configuration, identical for every case unless the case name says otherwise:
//!
//! * device rate 48 000 Hz, 2 device channels;
//! * source PCM f32 interleaved, 2 channels, 48 000 Hz for the baseline groups
//!   (so `ratio == 1.0` and the resampling branch is skipped);
//! * 1.5 s per sample (72 000 frames), below `LONG_SOUND_SECONDS = 2`, so every
//!   voice draws on `KEYSOUND_POINTS` and the 120-voice case still fits;
//! * one distinct table slot per voice holding the same buffer, which is what a
//!   chart does in practice (one wav on many lanes) without collapsing voices;
//! * 256 frames per block, 64 blocks per iteration (16 384 frames per measured
//!   iteration, well inside the 72 000-frame sample, so no voice runs dry);
//! * voice gain 1.0, master gain at the production `MASTER_GAIN`.
//!
//! `mixer_mix/profile` isolates one axis at a time: source rate (interpolation
//! branch), source channel count (mono duplicated to both sides), and block
//! size. They all run 48 voices unless the case name says otherwise, because
//! that is the dense-but-realistic load the charts measured so far reach.

use std::sync::{Arc, OnceLock};

use bmsnt_framework::audio::mixer::{Mixer, MAX_VOICES};

/// The class caps are gone; 120 is the number the old `Keysound` quota used and
/// 24 the long-note sub-pool, kept so the curves stay comparable.
const KEYSOUND_POINTS: usize = 120;
const LONG_POINTS: usize = 24;
use bmsnt_framework::audio::pcm::{Pcm, PcmRef, PcmTable};
use bmsnt_framework::audio::queue::{channel, Class, Cmd, StartCmd};
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};

const DEVICE_RATE: u32 = 48_000;
const DEVICE_CHANNELS: usize = 2;
const SAMPLE_FRAMES: usize = 72_000;
/// 2.5 s at 44.1 kHz: over `LONG_SOUND_SECONDS`, so these take the reserved pool
const LONG_SAMPLE_FRAMES: usize = 110_250;
const BLOCK_FRAMES: usize = 256;
const BLOCKS_PER_ITER: u64 = 64;
const PROFILE_VOICES: usize = 48;

/// The three source shapes the mixer branches on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    /// 48 kHz stereo: `ratio == 1.0`, the interpolation branch still runs
    SameRate,
    /// 44.1 kHz stereo: `ratio != 1.0`, the interpolated read
    Resampled,
    /// 48 kHz mono: one channel duplicated to both outputs
    Mono,
    /// 44.1 kHz stereo, 2.5 s: long enough for the reserved long keysound pool
    ResampledLong,
}

struct Fixture {
    table: Arc<PcmTable>,
    pcms: Vec<PcmRef>,
}

fn fixture(source: Source) -> &'static Fixture {
    static SAME_RATE: OnceLock<Fixture> = OnceLock::new();
    static RESAMPLED: OnceLock<Fixture> = OnceLock::new();
    static MONO: OnceLock<Fixture> = OnceLock::new();
    static RESAMPLED_LONG: OnceLock<Fixture> = OnceLock::new();
    let slot = match source {
        Source::SameRate => &SAME_RATE,
        Source::Resampled => &RESAMPLED,
        Source::Mono => &MONO,
        Source::ResampledLong => &RESAMPLED_LONG,
    };
    slot.get_or_init(|| {
        let table = PcmTable::with_capacity(MAX_VOICES);
        let pcm = match source {
            Source::SameRate => Pcm::constant(0.5, SAMPLE_FRAMES, DEVICE_RATE),
            Source::Resampled => Pcm::constant(0.5, SAMPLE_FRAMES, 44_100),
            Source::ResampledLong => Pcm::constant(0.5, 110_250, 44_100),
            Source::Mono => Arc::new(Pcm {
                samples: vec![0.5; SAMPLE_FRAMES],
                channels: 1,
                sample_rate: DEVICE_RATE,
            }),
        };
        let pcms = (0..MAX_VOICES)
            .map(|_| {
                table
                    .insert(Arc::clone(&pcm))
                    .expect("a table slot per voice")
            })
            .collect();
        Fixture { table, pcms }
    })
}

fn start(sound: u64, pcm: PcmRef) -> Cmd {
    Cmd::Start(StartCmd {
        sound_id: sound,
        event_id: sound,
        class: Class::Keysound,
        gain: 1.0,
        pcm,
        at_frame: Some(0),
        from_frame: 0,
        until_frame: None,

        source_order: 0,
    })
}

fn scene(source: Source, voices: usize, block_frames: usize) -> (Mixer, Vec<f32>) {
    let fixture = fixture(source);
    let (mut producer, consumer) = channel();
    let mut mixer = Mixer::new(DEVICE_RATE, DEVICE_CHANNELS);
    for (i, &pcm) in fixture.pcms.iter().take(voices).enumerate() {
        producer
            .try_push(start(i as u64, pcm))
            .unwrap_or_else(|_| panic!("voice {i} fits in the command ring"));
    }
    mixer.drain_commands_budget(&consumer, &fixture.table, 0, block_frames, usize::MAX);
    // starts are installed by the block that hears them, so prime one block
    let mut out = vec![0.0f32; block_frames * DEVICE_CHANNELS];
    mixer.mix(&mut out, 0, &fixture.table);
    assert_eq!(
        mixer.stats().active,
        voices,
        "every fixture voice must be sounding before the block is timed"
    );
    (mixer, out)
}

/// The dense case a real chart reaches: the whole short keysound budget plus the
/// reserved long pool, both resampled, which is the only shape MESMERA actually
/// plays. The two pools live in different fixtures, so the scene publishes both
/// into one table the drain can resolve.
fn scene_polyphony(
    short: usize,
    long: usize,
    block_frames: usize,
) -> (Mixer, Vec<f32>, Arc<PcmTable>) {
    let short_pcm = Pcm::constant(0.5, SAMPLE_FRAMES, 44_100);
    let long_pcm = Pcm::constant(0.5, LONG_SAMPLE_FRAMES, 44_100);
    let table = PcmTable::with_capacity((short + long).max(1));
    let mut refs = Vec::with_capacity(short + long);
    for _ in 0..short {
        refs.push(table.insert(Arc::clone(&short_pcm)).expect("table slot"));
    }
    for _ in 0..long {
        refs.push(table.insert(Arc::clone(&long_pcm)).expect("table slot"));
    }

    let (mut producer, consumer) = channel();
    let mut mixer = Mixer::new(DEVICE_RATE, DEVICE_CHANNELS);
    for (i, pcm) in refs.iter().enumerate() {
        producer
            .try_push(start(i as u64, *pcm))
            .expect("voice fits the ring");
    }
    mixer.drain_commands_budget(&consumer, &table, 0, block_frames, usize::MAX);
    let mut out = vec![0.0f32; block_frames * DEVICE_CHANNELS];
    mixer.mix(&mut out, 0, &table);
    let active = mixer.stats().active;
    let rejected = mixer.stats().rejected;
    assert_eq!(
        rejected, 0,
        "nothing is refused: {short} short + {long} long"
    );
    assert_eq!(active, short + long, "both pools are full");
    (mixer, out, table)
}

fn mix_blocks_table(
    table: Arc<PcmTable>,
    block_frames: usize,
    mut mixer: Mixer,
    mut out: Vec<f32>,
) {
    let mut block_start = 0u64;
    for _ in 0..BLOCKS_PER_ITER {
        mixer.mix(&mut out, block_start, &table);
        block_start += block_frames as u64;
    }
    std::hint::black_box(&out);
    std::hint::black_box(mixer.stats());
}

fn mix_blocks(source: Source, block_frames: usize, mut mixer: Mixer, mut out: Vec<f32>) {
    let table = &fixture(source).table;
    let mut block_start = 0u64;
    for _ in 0..BLOCKS_PER_ITER {
        mixer.mix(&mut out, block_start, table);
        block_start += block_frames as u64;
    }
    std::hint::black_box(&out);
    std::hint::black_box(mixer.stats());
}

fn voice_counts(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/voices");
    // no voices at all: the fixed cost of one block (queue drain, the scan for
    // held starts, stats and the master bus over silence). `KEYSOUND_POINTS`
    // is the ceiling for these 1.5 s sources: asking for `MAX_VOICES` would make
    // the mixer steal and the scenario would silently measure eviction instead.
    group.bench_function("0", |b| {
        b.iter_batched(
            || scene(Source::SameRate, 0, BLOCK_FRAMES),
            |(mixer, out)| mix_blocks(Source::SameRate, BLOCK_FRAMES, mixer, out),
            BatchSize::PerIteration,
        );
    });
    group.throughput(Throughput::Elements(BLOCKS_PER_ITER * BLOCK_FRAMES as u64));
    for voices in [1usize, 8, 24, 48, 96, KEYSOUND_POINTS] {
        group.bench_with_input(
            BenchmarkId::from_parameter(voices),
            &voices,
            |b, &voices| {
                b.iter_batched(
                    || scene(Source::SameRate, voices, BLOCK_FRAMES),
                    |(mixer, out)| mix_blocks(Source::SameRate, BLOCK_FRAMES, mixer, out),
                    BatchSize::PerIteration,
                );
            },
        );
    }
    group.finish();
}

/// The path every real chart takes: a 44.1 kHz source on a 48 kHz device, so
/// `ratio == 0.91875` and the interpolated read runs for every frame.
fn interp_load(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/interp");
    group.throughput(Throughput::Elements(BLOCKS_PER_ITER * BLOCK_FRAMES as u64));
    for voices in [1usize, 8, 24, 48, 96] {
        group.bench_with_input(
            BenchmarkId::from_parameter(voices),
            &voices,
            |b, &voices| {
                b.iter_batched(
                    || scene(Source::Resampled, voices, BLOCK_FRAMES),
                    |(mixer, out)| mix_blocks(Source::Resampled, BLOCK_FRAMES, mixer, out),
                    BatchSize::PerIteration,
                );
            },
        );
    }
    // the dense end of the range: the whole short budget, then that budget plus
    // the reserved long pool — the shape a full chart reaches
    for (label, short, long) in [
        ("120", KEYSOUND_POINTS, 0usize),
        ("144", KEYSOUND_POINTS, LONG_POINTS),
    ] {
        group.bench_function(label, |b| {
            b.iter_batched(
                || scene_polyphony(short, long, BLOCK_FRAMES),
                |(mixer, out, table)| mix_blocks_table(table, BLOCK_FRAMES, mixer, out),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

/// Cost of one block that actually has to resolve starts: `starts` voices begin
/// at different frames inside the measured block, so the phase R sort, the chain
/// lookup and the segmented mixing all run.
fn dense_events(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/dense_events");
    for starts in [1usize, 16, 64, 128, 512] {
        group.bench_with_input(
            BenchmarkId::from_parameter(starts),
            &starts,
            |b, &starts| {
                b.iter_batched(
                    || {
                        let fixture = fixture(Source::Resampled);
                        let (mut producer, consumer) = channel();
                        let mut mixer = Mixer::new(DEVICE_RATE, DEVICE_CHANNELS);
                        // a pool that is already sounding, as in a real chart
                        for i in 0..PROFILE_VOICES {
                            producer
                                .try_push(start(i as u64, fixture.pcms[i]))
                                .expect("ring");
                        }
                        mixer.drain_commands_budget(
                            &consumer,
                            &fixture.table,
                            0,
                            BLOCK_FRAMES,
                            usize::MAX,
                        );
                        let mut out = vec![0.0f32; BLOCK_FRAMES * DEVICE_CHANNELS];
                        mixer.mix(&mut out, 0, &fixture.table);
                        // then the dense part: starts spread across the next block
                        for k in 0..starts {
                            let at = (k * BLOCK_FRAMES / starts.max(1)) as u64;
                            let mut cmd =
                                match start(10_000 + k as u64, fixture.pcms[k % MAX_VOICES]) {
                                    bmsnt_framework::audio::queue::Cmd::Start(cmd) => cmd,
                                    _ => unreachable!(),
                                };
                            cmd.at_frame = Some(BLOCK_FRAMES as u64 + at);
                            producer
                                .try_push(bmsnt_framework::audio::queue::Cmd::Start(cmd))
                                .expect("ring");
                        }
                        mixer.drain_commands_budget(
                            &consumer,
                            &fixture.table,
                            BLOCK_FRAMES as u64,
                            BLOCK_FRAMES,
                            usize::MAX,
                        );
                        (mixer, out, fixture.table.clone(), BLOCK_FRAMES as u64)
                    },
                    |(mut mixer, mut out, table, frame)| {
                        mixer.mix(&mut out, frame, &table);
                        std::hint::black_box(&out);
                        std::hint::black_box(mixer.stats());
                    },
                    BatchSize::PerIteration,
                );
            },
        );
    }
    group.finish();
}

/// Held starts, resolved in one block. Three points so the growth can be read as
/// a ratio: linear resolution gives `t(1024)/t(128) ~ 8`, a nested pass gives
/// `~ 64`. Above `MAX_VOICES` the cost includes `rejected_no_voice`, because the
/// surplus walks `choose_slot_for` and is refused.
fn held_burst(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/held");
    for n in [128usize, 1024, 2432, 4096] {
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, &n| {
            b.iter_batched(
                || {
                    let fixture = fixture(Source::Resampled);
                    let (mut producer, consumer) = channel();
                    let mut mixer = Mixer::new(DEVICE_RATE, DEVICE_CHANNELS);
                    for k in 0..n {
                        // every start is inside block 1, so block 0 has none due
                        let at = BLOCK_FRAMES as u64 + (k as u64 % BLOCK_FRAMES as u64);
                        let mut cmd = start(10_000 + k as u64, fixture.pcms[k % MAX_VOICES]);
                        if let bmsnt_framework::audio::queue::Cmd::Start(cmd) = &mut cmd {
                            cmd.at_frame = Some(at);
                        }
                        producer.try_push(cmd).expect("ring");
                    }
                    mixer.drain_commands_budget(
                        &consumer,
                        &fixture.table,
                        0,
                        BLOCK_FRAMES,
                        usize::MAX,
                    );
                    let mut out = vec![0.0f32; BLOCK_FRAMES * DEVICE_CHANNELS];
                    mixer.mix(&mut out, 0, &fixture.table); // block 0: nothing due
                    (mixer, out, fixture.table.clone())
                },
                |(mut mixer, mut out, table)| {
                    mixer.mix(&mut out, BLOCK_FRAMES as u64, &table); // block 1: all due
                    std::hint::black_box(&out);
                    std::hint::black_box(mixer.stats());
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn block_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/block_frames");
    for frames in [128usize, 256, 512, 1024] {
        group.throughput(Throughput::Elements(BLOCKS_PER_ITER * frames as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(frames),
            &frames,
            |b, &frames| {
                b.iter_batched(
                    || scene(Source::SameRate, PROFILE_VOICES, frames),
                    |(mixer, out)| mix_blocks(Source::SameRate, frames, mixer, out),
                    BatchSize::PerIteration,
                );
            },
        );
    }
    group.finish();
}

fn profile(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/profile");
    group.throughput(Throughput::Elements(BLOCKS_PER_ITER * BLOCK_FRAMES as u64));
    for (name, source) in [
        ("same_rate_stereo", Source::SameRate),
        ("resampled_stereo", Source::Resampled),
        ("same_rate_mono", Source::Mono),
    ] {
        group.bench_function(name, |b| {
            b.iter_batched(
                || scene(source, PROFILE_VOICES, BLOCK_FRAMES),
                |(mixer, out)| mix_blocks(source, BLOCK_FRAMES, mixer, out),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

/// Fill the short-keysound budget, then hold `held` starts whose frame is far
/// beyond the measured window: they stay in `pending` for the whole run, so the
/// block loop pays for scanning the array without anything becoming audible.
fn scene_pending(held: usize) -> (Mixer, Vec<f32>) {
    let fixture = fixture(Source::SameRate);
    let (mut producer, consumer) = channel();
    let mut mixer = Mixer::new(DEVICE_RATE, DEVICE_CHANNELS);
    for i in 0..KEYSOUND_POINTS {
        producer
            .try_push(start(i as u64, fixture.pcms[i]))
            .expect("ring");
    }
    mixer.drain_commands_budget(&consumer, &fixture.table, 0, BLOCK_FRAMES, usize::MAX);
    // starts are installed by the block that hears them
    let mut out = vec![0.0f32; BLOCK_FRAMES * DEVICE_CHANNELS];
    mixer.mix(&mut out, 0, &fixture.table);
    for i in 0..held {
        let mut cmd = match start(10_000 + i as u64, fixture.pcms[i % MAX_VOICES]) {
            bmsnt_framework::audio::queue::Cmd::Start(cmd) => cmd,
            _ => unreachable!(),
        };
        cmd.at_frame = Some(1_000_000);
        producer
            .try_push(bmsnt_framework::audio::queue::Cmd::Start(cmd))
            .expect("ring");
    }
    mixer.drain_commands_budget(&consumer, &fixture.table, 0, BLOCK_FRAMES, usize::MAX);
    let stats = mixer.stats();
    assert_eq!(stats.active, KEYSOUND_POINTS, "the pool is at its budget");
    assert_eq!(stats.rejected, 0, "nothing was refused");
    assert_eq!(stats.stolen, 0, "nothing was evicted");
    assert_eq!(stats.pending_overflow, 0, "the holding queue held them all");
    assert!(
        stats.pending_peak >= held,
        "pending_peak {} should cover {held}",
        stats.pending_peak
    );
    (mixer, out)
}

fn pending_scan(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixer_mix/pending");
    for held in [0usize, 1, 256, 512] {
        group.bench_with_input(BenchmarkId::from_parameter(held), &held, |b, &held| {
            b.iter_batched(
                || scene_pending(held),
                |(mixer, out)| mix_blocks(Source::SameRate, BLOCK_FRAMES, mixer, out),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    voice_counts,
    block_sizes,
    pending_scan,
    profile,
    interp_load,
    dense_events,
    held_burst
);
criterion_main!(benches);
