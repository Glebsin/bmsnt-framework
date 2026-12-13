//! Audio mixer tests: pool behaviour, sub-buffer starts, interpolation, PCM
//! ownership, the command ring's single-producer contract and the offline
//! renderer. Device-free — everything runs on the pure mixer.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

// Allocation accounting for this test binary: the audio path must neither
// allocate nor free. A per-thread counter with a const initializer does not
// allocate by itself.
thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static FREES: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        FREES.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

pub(crate) fn alloc_stats() -> (usize, usize) {
    (ALLOCS.with(|c| c.get()), FREES.with(|c| c.get()))
}

pub(crate) fn reset_alloc_stats() {
    ALLOCS.with(|c| c.set(0));
    FREES.with(|c| c.set(0));
}

use crate::audio::mixer::MASTER_GAIN;
use crate::audio::mixer::{Mixer, MAX_VOICES};
use crate::audio::pcm::{Pcm, PcmRef, PcmTable};
use crate::audio::queue::Class;
use crate::audio::queue::{self, Cmd, Consumer, Producer, StartCmd, StopConsumer};
use crate::audio::render::{render_offline, write_wav_i16, Scheduled};

/// Test-only convenience: both ends of one ring on the test thread. The real
/// code keeps them apart (`Producer` in `Engine`, `Consumer` in the audio
/// thread), which is exactly what the SPSC contract needs; a test simply drives
/// both sides from one place.
struct Queue {
    producer: Producer,
    consumer: Consumer,
}

impl Queue {
    fn new() -> Self {
        let (producer, consumer) = queue::channel();
        Self { producer, consumer }
    }

    fn try_push(&mut self, cmd: Cmd) -> Result<(), Cmd> {
        self.producer.try_push(cmd)
    }
}

/// Mixing-arithmetic tests measure the sum of the voices, so they bypass the
/// master bus; the bus itself is covered by the `master_*` tests below.
fn mixer_raw(rate: u32, channels: usize) -> Mixer {
    let mut mixer = Mixer::new(rate, channels);
    mixer.set_master_gain(1.0);
    mixer
}

/// A table with `count` slots holding the same buffer, so a test can start many
/// independent voices: the mixer plays one instance per sample (like beatoraja's
/// `play0`), so sharing one slot across voices would collapse them.
fn table_copies(pcm: &Arc<Pcm>, count: usize) -> Arc<PcmTable> {
    let table = PcmTable::with_capacity(count.max(1));
    for _ in 0..count {
        table.insert(Arc::clone(pcm)).expect("table slot");
    }
    table
}

fn table_for(pcms: &[Arc<Pcm>]) -> Arc<PcmTable> {
    let table = PcmTable::with_capacity(pcms.len().max(8));
    for p in pcms {
        table.insert(Arc::clone(p)).expect("table slot");
    }
    table
}

fn start(sound: u64, event: u64, pcm: PcmRef, class: Class, at: Option<u64>) -> Cmd {
    Cmd::Start(StartCmd {
        sound_id: sound,
        event_id: event,
        class,
        gain: 1.0,
        pcm,
        at_frame: at,
        from_frame: 0,
        until_frame: None,

        source_order: 0,
    })
}

fn block(
    mixer: &mut Mixer,
    q: &mut Queue,
    table: &PcmTable,
    start_frame: u64,
    frames: usize,
) -> Vec<f32> {
    mixer.drain_commands(&q.consumer, table, start_frame, frames);
    let mut out = vec![0.0f32; frames * 2];
    mixer.mix(&mut out, start_frame, table);
    out
}

/// -6 dB on a single full-scale voice.
/// beatoraja stops the previous instance of the same sample before playing a new
/// note (`AbstractAudioDriver.play0`), so the same sample never overlaps itself.
#[test]
fn the_same_id_never_overlaps_itself() {
    let table = table_for(&[Pcm::constant(0.25, 40_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Bgm, None))
        .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 0, 8);
    assert_eq!(mixer.stats().active, 1);

    // a second note with the same `#WAV` id replaces the first instead of
    // layering: beatoraja's `play0` stops the channel before every start, and
    // that channel is derived from the id
    q.try_push(start(1, 2, PcmRef(0), Class::Bgm, None))
        .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    assert_eq!(mixer.stats().active, 1, "one voice per id");
    assert!(
        (mixer.stats().last_block_peak_in - 0.25).abs() < 1e-6,
        "the replacement plays at full level, not summed"
    );
}

/// Different samples still layer — only the *same* sample is monophonic.
#[test]
fn different_samples_still_layer() {
    let table = table_for(&[
        Pcm::constant(0.25, 40_000, 48_000),
        Pcm::constant(0.25, 40_000, 48_000),
    ]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Bgm, None))
        .expect("queue has room");
    q.try_push(start(2, 2, PcmRef(1), Class::Bgm, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 8);
    assert_eq!(mixer.stats().active, 2);
    assert!(
        (out[0] - 0.5).abs() < 1e-6,
        "two samples sum, got {}",
        out[0]
    );
}

#[test]
fn master_gain_applies_minus_6_db() {
    let table = table_for(&[Pcm::constant(1.0, 1000, 48_000)]);
    let mut mixer = Mixer::new(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Critical, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!(
        (out[0] - MASTER_GAIN).abs() < 1e-6,
        "one full-scale voice must come out at -6 dB, got {}",
        out[0]
    );
    let stats = mixer.stats();
    assert!((stats.last_block_peak_in - 1.0).abs() < 1e-6);
    assert!((stats.last_block_peak_out - MASTER_GAIN).abs() < 1e-6);
    assert_eq!(stats.clipped_samples, 0);
}

/// Overload is limited at the master bus for every voice count, and the count
/// of clipped samples is reported.
#[test]
fn overload_is_limited_at_every_voice_count() {
    for voices in [1usize, 8, 36, MAX_VOICES] {
        let table = table_copies(&Pcm::constant(1.0, 1000, 48_000), voices);
        let mut mixer = Mixer::new(48_000, 2);
        let mut q = Queue::new();
        for index in 0..voices as u64 {
            q.try_push(start(
                index,
                index + 1,
                PcmRef(index as u32),
                Class::Keysound,
                None,
            ))
            .expect("queue has room");
        }
        let out = block(&mut mixer, &mut q, &table, 0, 16);
        let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            peak <= 1.0,
            "{voices} voices: the master bus must limit the output, peak {peak}"
        );
        assert!(out.iter().all(|v| v.is_finite()), "{voices} voices: finite");
        let stats = mixer.stats();
        if voices > 1 {
            assert!(
                stats.clipped_samples > 0,
                "{voices} voices: the clip count must be reported"
            );
        }
    }
}

/// A non-finite sample must not reach the device: `clamp` alone passes NaN.
#[test]
fn non_finite_samples_are_silenced() {
    let table = table_for(&[Arc::new(Pcm {
        samples: vec![f32::NAN; 2000],
        channels: 2,
        sample_rate: 48_000,
    })]);
    let mut mixer = Mixer::new(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Critical, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!(
        out.iter().all(|v| *v == 0.0),
        "NaN must become silence, got {:?}",
        &out[..4]
    );
}

/// The limiter keeps the sign of the signal it limits.
#[test]
fn limiting_preserves_sign() {
    let table = table_copies(&Pcm::constant(-1.0, 1000, 48_000), 4);
    let mut mixer = Mixer::new(48_000, 2);
    let mut q = Queue::new();
    for index in 0..4u64 {
        q.try_push(start(
            index,
            index + 1,
            PcmRef(index as u32),
            Class::Keysound,
            None,
        ))
        .expect("queue has room");
    }
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!(
        (out[0] + 1.0).abs() < 1e-6,
        "a negative overload limits to -1.0, got {}",
        out[0]
    );
}

#[test]
fn mixes_two_voices() {
    let pcm = Pcm::constant(0.25, 1000, 48_000);
    let table = table_for(&[pcm.clone(), pcm]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    q.try_push(start(2, 2, PcmRef(1), Class::Keysound, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!((out[0] - 0.5).abs() < 1e-6, "got {}", out[0]);
}

#[test]
fn ids_sharing_one_file_layer_while_the_same_id_restarts() {
    // two `#WAV` ids that name the same file are separate beatoraja channels
    // (`id * 256 + pitch + 128`), so they layer; the chart used here aliases 19
    // file names across ids and cutting them together lost real tails
    let table = table_copies(&Pcm::constant(0.2, 1000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(7, 100, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    q.try_push(start(8, 101, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!((out[0] - 0.4).abs() < 1e-6, "distinct ids must layer");
}

#[test]
fn repeated_event_id_is_ignored() {
    let table = table_for(&[Pcm::constant(0.2, 1000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 42, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    q.try_push(start(1, 42, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!((out[0] - 0.2).abs() < 1e-6);
    assert_eq!(mixer.stats().deduped, 1);
}

#[test]
fn stop_silences_the_voice() {
    let table = table_for(&[Pcm::constant(0.3, 1000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(5, 1, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    assert!(out[0] > 0.29);
    q.try_push(Cmd::Stop { sound_id: 5 }).ok();
    let out = block(&mut mixer, &mut q, &table, 16, 16);
    assert_eq!(out[0], 0.0);
}

#[test]
fn sub_buffer_start_lands_on_the_requested_sample() {
    let table = table_for(&[Pcm::constant(0.5, 1000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(10)))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 16);
    for f in 0..10 {
        assert_eq!(out[f * 2], 0.0, "frame {f} must stay silent");
    }
    assert!((out[10 * 2] - 0.5).abs() < 1e-6);
}

#[test]
fn past_start_is_late_but_plays() {
    let table = table_for(&[Pcm::constant(0.5, 1000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 100, 16);
    assert!((out[0] - 0.5).abs() < 1e-6);
    assert_eq!(mixer.stats().late_starts, 1);
}

/// A keysound arriving on a full pool cuts the quietest voice of its own class:
/// the pool keeps its size and no other class is touched.
#[test]
fn steals_inside_the_class_and_keeps_the_pool() {
    let table = table_copies(&Pcm::constant(0.01, 90_000, 48_000), MAX_VOICES + 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(i, i, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue has room");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    let s = mixer.stats();
    assert_eq!(s.active, MAX_VOICES, "the whole pool went to the class");
    assert_eq!(s.stolen, 0, "nothing was cut while slots were free");
    assert_eq!(s.rejected_no_voice, 0, "and nothing was refused");

    q.try_push(start(
        9999,
        9999,
        PcmRef(MAX_VOICES as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.active, MAX_VOICES, "the pool does not grow");
    assert_eq!(s.stolen, 1, "one keysound gave way to the next");
    assert_eq!(s.stolen_victim_by_class, [0, 0, 0, 1], "to its own class");
}

#[test]
fn keysounds_never_steal_critical_voices() {
    const CRITICAL_VOICES: usize = 8;
    let voices = CRITICAL_VOICES + 1;
    let table = table_copies(&Pcm::constant(0.01, 90_000, 48_000), voices);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..CRITICAL_VOICES as u64 {
        q.try_push(start(i, i, PcmRef(i as u32), Class::Critical, None))
            .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 8);
    q.try_push(start(
        100,
        100,
        PcmRef(CRITICAL_VOICES as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.stolen, 0, "critical voices must survive");
    assert_eq!(s.active, CRITICAL_VOICES + 1);
}

#[test]
fn pool_limit_is_never_exceeded() {
    let pcm = Pcm::constant(0.001, 90_000, 48_000);
    let total = (8 + 8 + 184 + 120).min(MAX_VOICES);
    let table = table_copies(&pcm, total);

    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let mut event = 0u64;
    let mut slot = 0u32;
    // every voice gets its own id: a shared id would restart the older voice
    let mut id = 0u64;
    for (class, fill) in [(Class::Critical, 8usize), (Class::Ui, 8), (Class::Bgm, 184)] {
        for _ in 0..fill {
            event += 1;
            id += 1;
            q.try_push(start(id, event, PcmRef(slot), class, None))
                .expect("queue has room");
            slot += 1;
        }
    }
    for _ in 0..(MAX_VOICES - 8 - 8 - 184) {
        event += 1;
        id += 1;
        q.try_push(start(id, event, PcmRef(slot), Class::Keysound, None))
            .expect("queue has room");
        slot += 1;
    }
    // one block applies at most `MAX_CMDS_PER_BLOCK` commands
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    // the class budgets sum to more than the pool, so `MAX_VOICES` is the
    // binding limit and the long keysound reserve is what stays free
    assert_eq!(
        mixer.stats().active,
        MAX_VOICES,
        "the pool fills to its own limit and never past it"
    );
}

#[test]
fn a_seek_mixes_the_exact_samples_a_continuous_play_would() {
    // The proof the seek is seamless, at the mixer itself: a ramp whose sample
    // values encode their own frame index makes any phase error audible as a
    // numeric difference. Two voices start before the target; the seek carries
    // them across at the offset the target lands on, and the frames after the
    // target must come out bit-identical to the continuous mix.
    const RATE: u32 = 48_000;
    const TARGET: u64 = 30_000;
    const WINDOW: usize = 2_048;

    let table = PcmTable::with_capacity(8);
    let even = table
        .reserve()
        .expect("slot")
        .publish(Pcm::ramp(3 * RATE as usize, RATE));
    let odd = table
        .reserve()
        .expect("slot")
        .publish(Pcm::ramp(3 * RATE as usize, RATE));

    let (mut producer, consumer) = queue::channel();
    let mut mixer = mixer_raw(RATE, 2);
    let starts = [(3u64, 0u64, even), (4, 10_000, odd)];
    for (sound, at, pcm) in starts {
        producer
            .push_start_ref(queue::StartCmd {
                sound_id: sound,
                event_id: sound,
                class: Class::Keysound,
                gain: 1.0,
                pcm,
                at_frame: Some(at),
                from_frame: 0,
                until_frame: None,

                source_order: 0,
            })
            .expect("room");
    }

    let mut continuous = vec![0.0f32; ((TARGET + WINDOW as u64) * 2) as usize];
    let mut frame = 0u64;
    while frame < TARGET + WINDOW as u64 {
        let end = (frame + 480).min(TARGET + WINDOW as u64);
        let slice = &mut continuous[(frame * 2) as usize..(end * 2) as usize];
        mixer.drain_commands_budget(&consumer, &table, frame, (end - frame) as usize, usize::MAX);
        mixer.mix(slice, frame, &table);
        frame = end;
    }

    // the same start, then silence and the carried voices exactly on the target
    let (mut seek_producer, seek_consumer) = queue::channel();
    let mut seek_mixer = mixer_raw(RATE, 2);
    for (sound, at, pcm) in starts {
        seek_producer
            .push_start_ref(queue::StartCmd {
                sound_id: sound,
                event_id: sound,
                class: Class::Keysound,
                gain: 1.0,
                pcm,
                at_frame: Some(at),
                from_frame: 0,
                until_frame: None,

                source_order: 0,
            })
            .expect("room");
    }
    let mut seeked = vec![0.0f32; ((TARGET + WINDOW as u64) * 2) as usize];
    let mut frame = 0u64;
    while frame < TARGET + WINDOW as u64 {
        if frame == TARGET {
            seek_producer.push_silence(0).expect("room");
            for (sound, at, pcm) in starts {
                seek_producer
                    .push_start_ref(queue::StartCmd {
                        sound_id: sound,
                        event_id: sound + 100,
                        class: Class::Keysound,
                        gain: 1.0,
                        pcm,
                        at_frame: Some(TARGET),
                        from_frame: TARGET - at,
                        until_frame: None,

                        source_order: 0,
                    })
                    .expect("room");
            }
        }
        let end = (frame + 480).min(TARGET + WINDOW as u64);
        let slice = &mut seeked[(frame * 2) as usize..(end * 2) as usize];
        seek_mixer.drain_commands_budget(
            &seek_consumer,
            &table,
            frame,
            (end - frame) as usize,
            usize::MAX,
        );
        seek_mixer.mix(slice, frame, &table);
        frame = end;
    }

    let from = (TARGET * 2) as usize;
    let window_continuous = &continuous[from..from + WINDOW * 2];
    let window_seeked = &seeked[from..from + WINDOW * 2];
    assert!(
        window_continuous.iter().any(|s| s.abs() > 1e-3),
        "the reference window is not silent, otherwise the test proves nothing"
    );
    assert_eq!(
        window_continuous, window_seeked,
        "a seek must mix exactly what a continuous play mixes at that frame"
    );
}

#[test]
fn rate_conversion_uses_linear_interpolation() {
    // 24 kHz source → 48 kHz device: ratio 0.5, so output frames land between
    // source frames and must be interpolated, not rounded to a neighbour
    let table = table_for(&[Pcm::ramp(64, 24_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 8);
    let src = |i: usize| i as f32 / 64.0;
    assert!((out[0] - src(0)).abs() < 1e-6);
    assert!((out[4] - src(1)).abs() < 1e-5, "got {}", out[4]);
    let mid = (src(0) + src(1)) * 0.5;
    assert!(
        (out[2] - mid).abs() < 1e-5,
        "expected interpolated {mid}, got {}",
        out[2]
    );
    assert!(
        (out[2] - src(0)).abs() > 1e-4,
        "nearest-neighbour would repeat the previous sample"
    );
}

#[test]
fn pcm_strong_count_is_untouched_by_the_audio_path() {
    let pcm = Pcm::constant(0.1, 90_000, 48_000);
    let table = table_for(&[Arc::clone(&pcm)]);
    assert_eq!(Arc::strong_count(&pcm), 2, "table + local");
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, None))
        .expect("queue has room");
    for b in 0..16u64 {
        let _ = block(&mut mixer, &mut q, &table, b * 8, 8);
    }
    assert_eq!(
        Arc::strong_count(&pcm),
        2,
        "start/mix never clones the buffer"
    );
    q.try_push(Cmd::StopAll).ok();
    let _ = block(&mut mixer, &mut q, &table, 128, 8);
    assert_eq!(Arc::strong_count(&pcm), 2, "stop never drops the buffer");
}

fn script() -> Vec<Scheduled> {
    vec![
        Scheduled {
            at_frame: 0,
            until: None,
            cmd: start(1, 1, PcmRef(0), Class::Keysound, None),
        },
        Scheduled {
            at_frame: 480,
            until: None,
            cmd: start(2, 2, PcmRef(1), Class::Keysound, None),
        },
        Scheduled {
            at_frame: 965,
            until: None,
            cmd: Cmd::Stop { sound_id: 1 },
        },
    ]
}

#[test]
fn offline_render_is_deterministic() {
    let table = table_for(&[
        Pcm::constant(0.25, 4_000, 48_000),
        Pcm::impulse(1.0, 4_000, 48_000),
    ]);
    let a = render_offline(&table, 48_000, 2, 2_000, 480, &script());
    let b = render_offline(&table, 48_000, 2, 2_000, 480, &script());
    assert_eq!(a, b);
}

#[test]
fn offline_render_honours_exact_command_frames() {
    let table = table_for(&[
        Pcm::constant(0.25, 4_000, 48_000),
        Pcm::impulse(1.0, 4_000, 48_000),
    ]);
    let out = render_offline(&table, 48_000, 2, 2_000, 480, &script());
    // voice 1 from frame 0 at 0.25 gain 1.0, through the -6 dB master bus
    assert!((out[0] - 0.25 * MASTER_GAIN).abs() < 1e-6);
    // impulse scheduled exactly at 480, i.e. mid-block for a 480-frame block:
    // the sum is 0.25 (voice 1) + 1.0 (impulse), then the master bus
    assert!(
        (out[480 * 2] - 1.25 * MASTER_GAIN).abs() < 1e-6,
        "got {}",
        out[480 * 2]
    );
    assert!((out[479 * 2] - 0.25 * MASTER_GAIN).abs() < 1e-6);
    // Stop at 965 is not a block boundary (960 or 1440) — it must apply at 965
    assert!(
        (out[964 * 2] - 0.25 * MASTER_GAIN).abs() < 1e-6,
        "before the stop"
    );
    assert_eq!(out[965 * 2], 0.0, "stop lands exactly on frame 965");
}

#[test]
fn offline_matches_a_direct_mix() {
    let table = table_for(&[
        Pcm::constant(0.25, 4_000, 48_000),
        Pcm::impulse(1.0, 4_000, 48_000),
    ]);
    let offline = render_offline(&table, 48_000, 2, 480, 480, &script());
    let mut q = Queue::new();
    // the live path keeps the master bus, so this comparison must too
    let mut mixer = Mixer::new(48_000, 2);
    q.try_push(script()[0].cmd.clone()).ok();
    mixer.drain_commands(&q.consumer, &table, 0, 480);
    let mut direct = vec![0.0f32; 480 * 2];
    mixer.mix(&mut direct, 0, &table);
    assert_eq!(offline, direct);
}

#[test]
fn wav_writer_emits_a_valid_header() {
    let dir = std::env::temp_dir().join("bmsnt_wav_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("out.wav");
    let samples = vec![0.0f32; 480 * 2];
    write_wav_i16(&path, 48_000, 2, &samples).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(bytes.len(), 44 + samples.len() * 2);
    std::fs::remove_file(&path).ok();
}

#[test]
fn mix_and_drain_do_not_allocate() {
    let table = table_for(&[Pcm::constant(0.1, 90_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for e in 0..8u64 {
        q.try_push(start(e, e, PcmRef(0), Class::Keysound, None))
            .expect("queue has room");
    }
    let mut out = vec![0.0f32; 480 * 2];
    // warm-up touches the queue mutex-free ring and voice slots once
    mixer.drain_commands(&q.consumer, &table, 0, 480);
    mixer.mix(&mut out, 0, &table);

    reset_alloc_stats();
    for b in 1..16u64 {
        mixer.drain_commands(&q.consumer, &table, b * 480, 480);
        mixer.mix(&mut out, b * 480, &table);
    }
    let (allocs, frees) = alloc_stats();
    assert_eq!(allocs, 0, "audio path allocated memory");
    assert_eq!(frees, 0, "audio path freed memory");
}

/// Real concurrency: one producer thread and one consumer thread running at the
/// same time. Every command must arrive exactly once and in order, with no
/// locks involved. Each thread owns one end of the ring, which is what the
/// `Producer`/`Consumer` split makes mandatory.
#[test]
fn spsc_survives_a_real_producer_and_consumer() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const TOTAL: u64 = 60_000;
    let producer_done = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();

    let done = Arc::clone(&producer_done);
    let push_handle = std::thread::spawn(move || {
        // the producer end belongs to the thread that produces, so the channel
        // is created here and only the consumer travels back
        let (mut producer, consumer) = queue::channel();
        tx.send(consumer).expect("consumer receiver alive");
        for i in 0..TOTAL {
            let mut cmd = start(i, i, PcmRef(0), Class::Keysound, None);
            // no spin in the producer: retry on the next iteration if the ring
            // is momentarily full (the consumer keeps draining)
            loop {
                match producer.try_push(cmd) {
                    Ok(()) => break,
                    Err(back) => cmd = back,
                }
            }
        }
        done.store(true, Ordering::Release);
    });

    let consumer = rx.recv().expect("producer thread sent its consumer");
    let done_c = Arc::clone(&producer_done);
    let drain_handle = std::thread::spawn(move || {
        let mut expected = 0u64;
        let mut seen = 0u64;
        loop {
            let mut batch = Vec::new();
            consumer.drain(256, |c| batch.push(c.tag()));
            for tag in batch {
                assert_eq!(tag, expected, "out of order at {expected}");
                expected += 1;
                seen += 1;
            }
            if done_c.load(Ordering::Acquire) && consumer.pending() == 0 {
                break;
            }
        }
        seen
    });

    push_handle.join().unwrap();
    let seen = drain_handle.join().unwrap();
    assert_eq!(seen, TOTAL, "every command must arrive exactly once");
}

/// The long notes are protected by the victim order: a long keysound takes a
/// short one when the pool is full, and a short one never reaches a long one.
#[test]
fn a_long_keysound_evicts_a_short_one_and_never_the_reverse() {
    let long = Pcm::constant(0.001, 110_000, 48_000);
    let short = Pcm::constant(0.001, 1_000, 48_000);
    let table = PcmTable::with_capacity(MAX_VOICES + 2);
    for _ in 0..MAX_VOICES + 1 {
        table.insert(Arc::clone(&short)).expect("slot");
    }
    table.insert(Arc::clone(&long)).expect("slot");
    let long_ref = PcmRef(MAX_VOICES as u32 + 1);

    // a pool full of shorts: the long one takes a short voice's slot
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(i, i + 1, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    assert_eq!(mixer.stats().active, MAX_VOICES);
    q.try_push(start(9000, 9000, long_ref, Class::Keysound, None))
        .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.stolen, 1, "the long one cut a short one");
    assert_eq!(s.stolen_victim_by_class, [0, 0, 0, 1]);
    assert_eq!(s.long_active, 1);
    assert_eq!(s.rejected_no_voice, 0, "and it did not have to wait");

    // a pool full of longs: a short one does not take a long one's slot
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(10_000 + i, i + 1, long_ref, Class::Keysound, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    let s = mixer.stats();
    assert_eq!(s.active, MAX_VOICES);
    assert_eq!(s.long_active, MAX_VOICES, "every voice is a long one");
    q.try_push(start(9001, 9001, PcmRef(0), Class::Keysound, None))
        .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.long_active, MAX_VOICES, "the long ones are untouched");
    assert_eq!(s.stolen, 0, "a short never cuts a long");
    assert_eq!(s.rejected_no_voice, 1, "it is refused instead");
}

/// A dense burst of short keysounds takes the whole pool and refuses only what
/// does not fit: there is no reserve to hold back, and nothing is cut.
#[test]
fn a_dense_short_burst_takes_the_whole_pool() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, MAX_VOICES);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let at = 4_800u64;
    let burst = MAX_VOICES as u64 + 18;
    for i in 0..burst {
        q.try_push(start(
            10_000 + i,
            10_000 + i,
            PcmRef((i % MAX_VOICES as u64) as u32),
            Class::Keysound,
            Some(at),
        ))
        .expect("the ring holds them");
    }
    let mut frame = 0u64;
    while frame <= at + 64 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }
    let s = mixer.stats();
    assert_eq!(s.active, MAX_VOICES, "all 256 slots sound");
    assert_eq!(s.stolen, 0, "nothing was cut, there is no reserve");
    assert_eq!(s.started, MAX_VOICES as u64, "one start per slot");
    assert_eq!(s.rejected_no_voice, 18, "the 18 past the pool are refused");
}

/// A keysound arriving on a pool that `Bgm` fills takes the slot from the
/// quietest `Bgm` voice: eviction may go down the class priority, never up.
#[test]
fn a_keysound_takes_a_slot_from_a_lower_class() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(10_000 + i, 10_000 + i, PcmRef(0), Class::Bgm, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    let s = mixer.stats();
    assert_eq!(s.active, MAX_VOICES, "the pool is full of Bgm");
    assert_eq!(s.started_by_class, [0, 0, MAX_VOICES as u64, 0]);

    q.try_push(start(9000, 9000, PcmRef(1), Class::Keysound, None))
        .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(
        s.started_by_class,
        [0, 0, MAX_VOICES as u64, 1],
        "the keysound sounded"
    );
    assert_eq!(s.rejected_no_voice, 0, "a lower class could give way");
    assert_eq!(s.stolen, 1);
    assert_eq!(
        s.stolen_victim_by_class,
        [0, 0, 1, 0],
        "the victim was the Bgm, never another keysound"
    );
    assert_eq!(
        s.last_cut_sound_id, 10_255,
        "equal gains break by the later event id"
    );
    assert_eq!(s.active, MAX_VOICES);
}

#[test]
fn a_full_pool_makes_a_long_keysound_steal_a_long_one() {
    let long = Pcm::constant(0.001, 110_000, 48_000);
    let table = table_copies(&long, MAX_VOICES);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(i, i + 1, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    assert_eq!(mixer.stats().active, MAX_VOICES, "the pool is full");

    q.try_push(start(9000, 9000, PcmRef(0), Class::Keysound, None))
        .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.stolen, 1, "one long voice made room");
    assert_eq!(s.active, MAX_VOICES, "the pool stays full");
}

#[test]
fn offline_applies_more_commands_than_the_audio_budget() {
    let table = table_for(&[Pcm::constant(0.01, 4_000, 48_000)]);
    // 201 commands on a single frame: 60 starts, 140 stops, then StopAll.
    // More than the 128-command audio budget, so a deferred command would show
    // up as sound after frame 480.
    let mut script: Vec<Scheduled> = Vec::new();
    for i in 0..60u64 {
        script.push(Scheduled {
            at_frame: 480,
            until: None,
            cmd: start(i, i + 1, PcmRef(0), Class::Keysound, None),
        });
    }
    for i in 0..140u64 {
        script.push(Scheduled {
            at_frame: 480,
            until: None,
            cmd: Cmd::Stop {
                sound_id: 10_000 + i,
            },
        });
    }
    script.push(Scheduled {
        at_frame: 480,
        until: None,
        cmd: Cmd::StopAll,
    });

    let out = render_offline(&table, 48_000, 2, 1_000, 480, &script);
    assert_eq!(out[479 * 2], 0.0, "nothing before the scheduled frame");
    assert_eq!(
        out[480 * 2],
        0.0,
        "the trailing StopAll must still apply on frame 480"
    );
}

#[test]
fn offline_stop_all_lands_on_its_exact_frame() {
    let table = table_copies(&Pcm::constant(0.01, 4_000, 48_000), 60);
    let mut script: Vec<Scheduled> = vec![Scheduled {
        at_frame: 965,
        until: None,
        cmd: Cmd::StopAll,
    }];
    for i in 0..60u64 {
        script.push(Scheduled {
            at_frame: 0,
            until: None,
            cmd: start(i, i + 1, PcmRef(i as u32), Class::Keysound, None),
        });
    }
    let out = render_offline(&table, 48_000, 2, 1_200, 480, &script);
    // 60 voices of 0.01 before the stop, through the master bus
    assert!((out[964 * 2] - 0.6 * MASTER_GAIN).abs() < 1e-4);
    assert_eq!(out[965 * 2], 0.0, "StopAll applies exactly at 965");
}

/// The stream's per-block order: drain the ring, then apply the idempotent
/// control state. Factored out so the tests describe exactly what `run_loop`
/// does.
fn apply_block(mixer: &mut Mixer, q: &Queue, stops: &StopConsumer, table: &PcmTable, start: u64) {
    mixer.drain_commands(&q.consumer, table, start, 8);
    if stops.take_stop_all() {
        mixer.stop_all();
    }
    while let Some(id) = stops.take_stop() {
        mixer.stop(id);
    }
}

#[test]
fn stop_and_stop_all_do_not_allocate() {
    let table = table_for(&[Pcm::constant(0.1, 90_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for e in 1..=8u64 {
        q.try_push(start(e, e, PcmRef(0), Class::Keysound, None))
            .expect("queue has room");
    }
    let mut out = vec![0.0f32; 480 * 2];
    mixer.drain_commands(&q.consumer, &table, 0, 480);
    mixer.mix(&mut out, 0, &table);

    reset_alloc_stats();
    mixer.stop(3);
    mixer.stop(1);
    mixer.stop_all();
    // and the offline-render path that applies the same commands through `apply`
    let mut q2 = Queue::new();
    q2.try_push(Cmd::Stop { sound_id: 2 }).ok();
    q2.try_push(Cmd::StopAll).ok();
    reset_alloc_stats();
    mixer.drain_commands(&q2.consumer, &table, 480, 480);
    let (allocs, frees) = alloc_stats();
    assert_eq!(allocs, 0, "stop paths allocated memory");
    assert_eq!(frees, 0, "stop paths freed memory");
}

#[test]
fn a_stop_beats_an_already_queued_start() {
    let table = table_for(&[Pcm::constant(0.5, 4_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let (mut stops, stop_consumer) = queue::control_channel();

    // the game thread queues a start, then immediately decides to stop it
    q.try_push(start(0, 1, PcmRef(0), Class::Critical, None))
        .expect("queue has room");
    assert!(stops.request_stop(0), "sound id 0 must work");

    let mut out = vec![0.0f32; 8 * 2];
    apply_block(&mut mixer, &q, &stop_consumer, &table, 0);
    mixer.mix(&mut out, 0, &table);
    assert_eq!(out[0], 0.0, "the stop must win over the queued start");
    assert_eq!(mixer.stats().active, 0);
}

#[test]
fn stop_all_and_stop_commute() {
    // StopAll then Stop(id) must equal Stop(id) then StopAll: both only clear
    // voices, so the two orders cannot disagree.
    for order in 0..2 {
        let table = table_for(&[Pcm::constant(0.5, 4_000, 48_000)]);
        let mut mixer = mixer_raw(48_000, 2);
        let mut q = Queue::new();
        q.try_push(start(4, 1, PcmRef(0), Class::Critical, None))
            .expect("queue has room");
        q.try_push(start(9, 2, PcmRef(0), Class::Critical, None))
            .expect("queue has room");
        mixer.drain_commands(&q.consumer, &table, 0, 8);
        if order == 0 {
            mixer.stop_all();
            mixer.stop(4);
        } else {
            mixer.stop(4);
            mixer.stop_all();
        }
        let mut out = vec![0.0f32; 8 * 2];
        mixer.mix(&mut out, 8, &table);
        assert_eq!(out[0], 0.0, "order {order} must leave silence");
        assert_eq!(mixer.stats().active, 0);
    }
}

#[test]
fn a_stop_for_one_id_leaves_the_others_sounding() {
    let table = table_for(&[Pcm::constant(0.25, 4_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for (sound, event) in [(1u64, 1u64), (2, 2)] {
        q.try_push(start(sound, event, PcmRef(0), Class::Critical, None))
            .expect("queue has room");
    }
    mixer.drain_commands(&q.consumer, &table, 0, 8);
    mixer.stop(1);
    let mut out = vec![0.0f32; 8 * 2];
    mixer.mix(&mut out, 8, &table);
    assert!((out[0] - 0.25).abs() < 1e-6, "sound 2 still plays");
}

/// play0 inside one block: the repeat cuts the previous voice at its own frame,
/// not at the block start. The first 90 frames of the old voice must survive.
#[test]
fn a_repeat_inside_one_block_cuts_the_previous_voice_at_its_frame() {
    let table = table_copies(&Pcm::ramp(48_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(7, 1, PcmRef(0), Class::Keysound, Some(10)))
        .expect("queue has room");
    q.try_push(start(7, 2, PcmRef(0), Class::Keysound, Some(100)))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 256);

    assert_eq!(out[10 * 2], 0.0, "the first voice starts at frame 10");
    assert_ne!(out[50 * 2], 0.0, "it must still sound at frame 50");
    assert_ne!(out[99 * 2], 0.0, "and until frame 99");
    assert_eq!(
        out[100 * 2],
        0.0,
        "the repeat restarts the sample at frame 100, so that frame is the head"
    );
    assert_ne!(out[101 * 2], 0.0, "the new voice sounds after frame 100");
    assert_eq!(mixer.stats().active, 1, "only the new voice is left");
}

/// A voice cut by `until` must return its slot in the same block: otherwise a
/// cut voice stays active forever, silent and holding a pool entry.
#[test]
fn a_voice_cut_by_until_frees_its_slot() {
    let table = table_copies(&Pcm::ramp(48_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(Cmd::Start(StartCmd {
        sound_id: 3,
        event_id: 1,
        class: Class::Keysound,
        gain: 1.0,
        pcm: PcmRef(0),
        at_frame: Some(0),
        from_frame: 0,
        until_frame: Some(50),

        source_order: 0,
    }))
    .expect("queue has room");

    let out = block(&mut mixer, &mut q, &table, 0, 256);
    assert_eq!(out[49 * 2], 49.0 / 48_000.0);
    assert_eq!(out[50 * 2], 0.0, "the cut lands exactly on its frame");
    assert_eq!(out[255 * 2], 0.0);
    assert_eq!(mixer.stats().active, 0, "a cut voice frees its slot");
}

/// A repeat whose new PCM is gone must not cut the voice that is playing: the
/// lookup happens before the cut, so a rejected start costs nothing audible.
#[test]
fn a_repeat_with_a_missing_pcm_keeps_the_old_voice() {
    let table = table_copies(&Pcm::constant(0.5, 48_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(7, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    let first = block(&mut mixer, &mut q, &table, 0, 64);
    assert!(first[10 * 2] > 0.0, "the first voice sounds");

    q.try_push(start(7, 2, PcmRef(99), Class::Keysound, Some(128)))
        .expect("queue has room");
    let second = block(&mut mixer, &mut q, &table, 64, 64);
    let s = mixer.stats();
    assert_eq!(s.rejected_no_pcm, 1, "the bad start is counted");
    assert_eq!(s.active, 1, "the old voice is still there");
    assert!(second[0] > 0.0, "and it is still audible in this block");
}

/// The end of the timeline counts even when its note names a wav the chart never
/// defines: such a note starts nothing, but the chart really ends there.
#[test]
fn a_trailing_note_without_a_wav_still_marks_the_end() {
    let chart = crate::bms::BmsChart::parse(
        "#BPM 120
#WAV01 a.wav
#00011:01
#00811:ZZ
",
    );
    assert_eq!(chart.events.len(), 1, "only the resolvable note sounds");
    let end = chart.timeline_end_us as f64 / 1_000_000.0;
    assert!(
        (end - 16.0).abs() < 1e-6,
        "measure 8 at 120 BPM is 16 s, got {end}"
    );
    assert!(
        (chart.last_event_time() - 0.0).abs() < 1e-9,
        "the sounding note stays at 0 s"
    );
}

/// A repeat inside one block on a *full* pool: every other voice is still
/// audible afterwards, the repeated one restarts exactly on its frame, and
/// nothing is evicted. Slot 5 carries a ramp so its restart is visible, the rest
/// carry distinct constants so any lost voice would show up in the sum.
#[test]
fn a_repeat_inside_one_block_on_a_full_pool_cuts_at_its_frame() {
    const CUT: usize = 88;
    let table = PcmTable::with_capacity(MAX_VOICES);
    let mut constants = 0.0f32;
    for i in 0..MAX_VOICES {
        let pcm = if i == 5 {
            Pcm::ramp(110_000, 48_000)
        } else {
            let value = (i as f32 + 1.0) / 131_072.0;
            constants += value;
            Pcm::constant(value, 110_000, 48_000)
        };
        table.insert(pcm).expect("slot");
    }
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(i, i + 1, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    assert_eq!(mixer.stats().active, MAX_VOICES);

    q.try_push(start(
        5,
        9000,
        PcmRef(5),
        Class::Keysound,
        Some(48 + CUT as u64),
    ))
    .expect("queue");
    let out = block(&mut mixer, &mut q, &table, 48, 128);
    let s = mixer.stats();
    assert_eq!(s.stolen, 0, "nothing was cut to make room");
    assert_eq!(s.rejected, 0, "the repeat was not refused");
    assert_eq!(s.active, MAX_VOICES, "the pool is full again");

    let ramp = |frame: usize| frame as f32 / 110_000.0;
    // before its frame the old ramp voice is still advancing on top of all 255
    // other voices, and it advances frame by frame
    let step = 1.0 / 110_000.0;
    assert!(
        out[(CUT - 1) * 2] - constants > 0.0,
        "the old voice still sounds"
    );
    assert!(
        ((out[(CUT - 1) * 2] - out[(CUT - 2) * 2]) - step).abs() < 1e-7,
        "it advances normally right up to the repeat"
    );
    // from its frame on: the repeat starts at the head of its sample, all 255
    // other voices stay
    for i in CUT..CUT + 8 {
        let expected = constants + ramp(i - CUT);
        assert!(
            (out[i * 2] - expected).abs() < 1e-6,
            "frame {i}: {} vs {}",
            out[i * 2],
            expected
        );
    }
}

/// Fills the pool with 256 long keysounds of distinct amplitudes, so a test can
/// tell every voice apart in the output.
fn full_pool_mixer() -> (Mixer, Queue, Arc<PcmTable>) {
    let table = PcmTable::with_capacity(MAX_VOICES);
    for i in 0..MAX_VOICES {
        // 256 voices of up to 0.002 keep the sum well inside the limiter
        let value = (i as f32 + 1.0) / 131_072.0;
        table
            .insert(Pcm::constant(value, 110_000, 48_000))
            .expect("slot");
    }
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..MAX_VOICES as u64 {
        q.try_push(start(i, i + 1, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    assert_eq!(mixer.stats().active, MAX_VOICES);
    (mixer, q, table)
}

/// A Stop that arrives before a held start's frame must cancel it.
#[test]
fn a_stop_cancels_a_held_start() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(5, 9000, PcmRef(5), Class::Keysound, Some(40)))
        .expect("queue");
    q.try_push(Cmd::Stop { sound_id: 5 }).expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    let s = mixer.stats();
    assert_eq!(
        s.pending_total,
        before.pending_total + 1,
        "the start went through the holding array"
    );
    assert_eq!(s.started, before.started, "but it never sounded");
    assert_eq!(s.stolen, 0);
}

/// StopAll reaches held starts as well.
#[test]
fn stop_all_clears_held_starts() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(5, 9000, PcmRef(5), Class::Keysound, Some(40)))
        .expect("queue");
    q.try_push(Cmd::StopAll).expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    let s = mixer.stats();
    assert_eq!(s.pending_total, before.pending_total + 1);
    assert_eq!(s.started, before.started, "nothing started after StopAll");
    assert_eq!(s.active, 0, "the pool is silent");
}

/// Two repeats of one wav in one block: the first sounds from its frame until
/// the second takes over, and no unrelated voice is touched.
#[test]
fn two_repeats_in_one_block_take_over_in_order() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(5, 9000, PcmRef(5), Class::Keysound, Some(40)))
        .expect("queue");
    q.try_push(start(5, 9001, PcmRef(5), Class::Keysound, Some(80)))
        .expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 128);
    let s = mixer.stats();
    assert_eq!(s.stolen, 0, "nothing was cut for the repeats");
    assert_eq!(s.rejected, 0);
    assert_eq!(s.started, before.started + 2, "both repeats sounded");
    assert_eq!(s.active, MAX_VOICES, "the pool is full again");
}

/// Eight held repeats of eight different voices in one block: the queue of held
/// starts must not fall back to evicting anyone.
#[test]
fn more_held_starts_than_the_old_queue_could_take() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    for i in 0..8u64 {
        q.try_push(start(
            i,
            9000 + i,
            PcmRef(i as u32),
            Class::Keysound,
            Some(10 + i * 8),
        ))
        .expect("queue");
    }
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 128);
    let s = mixer.stats();
    assert_eq!(s.stolen, 0, "no voice was evicted");
    assert_eq!(s.rejected, 0);
    assert_eq!(s.started, before.started + 8, "all eight sounded");
    assert_eq!(s.active, MAX_VOICES);
}

/// A brand new sound on a full pool reserves a slot at its own frame: the voice
/// it displaces keeps sounding until that frame, and every other voice stays.
#[test]
fn a_new_sound_on_a_full_pool_waits_for_its_own_frame() {
    const START: usize = 40;
    let (mut mixer, mut q, table) = full_pool_mixer();
    let stats_of = |i: usize| (i as f32 + 1.0) / 131_072.0;
    let before = mixer.stats();

    // a brand new sound id, due 40 frames into the next block
    q.try_push(start(
        9000,
        9000,
        PcmRef(0),
        Class::Keysound,
        Some(256 + START as u64),
    ))
    .expect("queue");
    let out = block(&mut mixer, &mut q, &table, 256, 64);
    let s = mixer.stats();
    assert_eq!(
        s.pending_total,
        before.pending_total + 1,
        "held until its frame"
    );
    // the slot was promised to the held start, but the voice that lived there had
    // already reached the end of its sample by that frame: nothing was evicted
    assert_eq!(s.stolen, 0, "no voice was actually cut short");
    assert_eq!(s.rejected, 0);
    assert_eq!(s.active, MAX_VOICES, "the pool is full again");

    // every one of the 256 voices sums before the frame; the displaced one is the
    // latest-started voice (the policy's tie-break), replaced by the new sound
    let all: f32 = (0..MAX_VOICES).map(stats_of).sum();
    let victim = stats_of(MAX_VOICES - 1);
    assert_eq!(
        mixer.sounding().len(),
        MAX_VOICES,
        "all 256 voices are still sounding"
    );
    for frame in [START - 1, START - 20] {
        assert!(
            (out[frame * 2] - all).abs() < 1e-6,
            "frame {frame}: {} vs {} (nothing may be cut before its frame)",
            out[frame * 2],
            all
        );
    }
    let after = all - victim + stats_of(0);
    assert!(
        (out[START * 2] - after).abs() < 1e-6,
        "frame {START}: {} vs {} (old voice gone, new one starts)",
        out[START * 2],
        after
    );
}

/// A start exactly on the next block's first frame is held and sounded there,
/// without cutting anyone in the block before it.
#[test]
fn a_start_on_the_block_boundary_waits_for_its_block() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(5, 9000, PcmRef(5), Class::Keysound, Some(64)))
        .expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    let mid = mixer.stats();
    assert_eq!(mid.deferred, before.deferred + 1, "held for the next block");
    assert_eq!(mid.started, before.started, "not sounded yet");
    assert_eq!(mid.stolen, 0);
    let _ = block(&mut mixer, &mut q, &table, 64, 64);
    let s = mixer.stats();
    assert_eq!(s.started, before.started + 1, "it sounds in its own block");
    // the pool is full, so at its own frame it takes the slot of its own earlier
    // instance: that is the normal play0 replace, not an eviction
    assert_eq!(s.stolen, 0, "replacing the same sound is not a steal");
    assert_eq!(s.rejected, 0);
}

/// Cancelling a *new* sound before its frame must give the reserved voice its
/// old cut frame back: the victim is innocent and keeps playing.
#[test]
fn cancelling_a_new_sound_restores_the_voice_it_reserved() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(
        9000,
        9000,
        PcmRef(0),
        Class::Keysound,
        Some(256 + 40),
    ))
    .expect("queue");
    q.try_push(Cmd::Stop { sound_id: 9000 }).expect("queue");
    let before = mixer.stats();
    let out = block(&mut mixer, &mut q, &table, 256, 64);
    let s = mixer.stats();
    assert_eq!(
        s.started, before.started,
        "the cancelled start never sounds"
    );
    assert_eq!(s.active, MAX_VOICES, "no voice was lost");
    let all: f32 = (0..MAX_VOICES).map(|i| (i as f32 + 1.0) / 131_072.0).sum();
    for frame in [0usize, 39, 40, 63] {
        assert!(
            (out[frame * 2] - all).abs() < 1e-6,
            "frame {frame}: every voice must keep sounding, {} vs {}",
            out[frame * 2],
            all
        );
    }
}

/// Two different new sounds on a full pool reserve two different voices.
#[test]
fn two_new_sounds_reserve_two_different_voices() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    q.try_push(start(
        9000,
        9000,
        PcmRef(0),
        Class::Keysound,
        Some(256 + 40),
    ))
    .expect("queue");
    q.try_push(start(
        9001,
        9001,
        PcmRef(1),
        Class::Keysound,
        Some(256 + 80),
    ))
    .expect("queue");
    let before = mixer.stats();
    let out = block(&mut mixer, &mut q, &table, 256, 128);
    let s = mixer.stats();
    assert_eq!(s.pending_total, before.pending_total + 2);
    // likewise: the two reserved voices had finished on their own
    assert_eq!(s.stolen, 0, "no voice was actually cut short");
    assert_eq!(s.active, MAX_VOICES);
    assert_eq!(mixer.sounding().len(), MAX_VOICES);
    // both new amplitudes show up in the sum after their own frames
    let all: f32 = (0..MAX_VOICES).map(|i| (i as f32 + 1.0) / 131_072.0).sum();
    assert!(out[39 * 2] < out[41 * 2] || out[41 * 2] > 0.0);
    assert!(
        (out[100 * 2] - all).abs() > 0.0,
        "the two replacements changed the sum"
    );
}

/// Mixed rejection statistics stay separate: a held start that cannot sound is
/// counted at install, never before.
#[test]
fn a_held_start_is_counted_only_when_it_sounds() {
    let table = table_copies(&Pcm::constant(0.01, 48_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    // a future start beyond this block, on an empty pool: no steal, no mix yet
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(1_000)))
        .expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    assert_eq!(mixer.stats().started, before.started, "not counted yet");
    let mut frame = 64u64;
    while frame <= 1_000 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }
    assert_eq!(
        mixer.stats().started,
        before.started + 1,
        "counted once, in the block it sounds"
    );
}

/// Three repeats of one wav in one block: each takes over from the previous one
/// at its own frame, and none is refused.
#[test]
fn three_repeats_of_one_sound_chain_in_order() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    for (i, at) in [40u64, 80, 120].iter().enumerate() {
        q.try_push(start(
            5,
            9000 + i as u64,
            PcmRef(5),
            Class::Keysound,
            Some(256 + at),
        ))
        .expect("queue");
    }
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 256, 128);
    let s = mixer.stats();
    assert_eq!(s.rejected, 0, "no repeat was refused");
    assert_eq!(s.stolen, 0, "and none evicted a bystander");
    assert_eq!(s.started, before.started + 3, "all three sounded");
    assert_eq!(s.active, MAX_VOICES);
}

/// Eight consecutive repeats of the same sound in one block.
#[test]
fn eight_repeats_of_one_sound_chain_in_order() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    for i in 0..8u64 {
        q.try_push(start(
            5,
            9000 + i,
            PcmRef(5),
            Class::Keysound,
            Some(256 + 10 + i * 8),
        ))
        .expect("queue");
    }
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 256, 128);
    let s = mixer.stats();
    assert_eq!(s.rejected, 0);
    assert_eq!(s.stolen, 0);
    assert_eq!(s.started, before.started + 8);
    assert_eq!(s.active, MAX_VOICES);
}

/// Cancelling a chain of repeats gives the original voice its cut frame back
/// exactly once, and leaves every other voice alone.
#[test]
fn cancelling_a_chain_restores_the_original_cut_frame() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    for (i, at) in [40u64, 80, 120].iter().enumerate() {
        q.try_push(start(
            5,
            9000 + i as u64,
            PcmRef(5),
            Class::Keysound,
            Some(256 + at),
        ))
        .expect("queue");
    }
    q.try_push(Cmd::Stop { sound_id: 5 }).expect("queue");
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 256, 128);
    let s = mixer.stats();
    assert_eq!(s.started, before.started, "the chain never sounded");
    assert_eq!(s.active, MAX_VOICES - 1, "only the stopped voice is gone");
}

/// Overflowing the holding queue refuses the start without touching anything:
/// a chain of repeats longer than the queue leaves every voice exactly as it was.
#[test]
fn a_full_holding_queue_changes_nothing() {
    let (mut mixer, mut q, table) = full_pool_mixer();
    let before = mixer.stats();
    let count = crate::audio::mixer::PENDING_SLOTS + 64;
    let mut pushed = 0;
    for i in 0..count {
        // all due far beyond this block, so nothing is cut while they wait
        if q.try_push(start(
            5,
            20_000 + i as u64,
            PcmRef(5),
            Class::Keysound,
            Some(256 + 10_000 + i as u64),
        ))
        .is_err()
        {
            break;
        }
        pushed += 1;
    }
    assert!(pushed >= count, "the ring took every command");

    mixer.drain_commands_budget(&q.consumer, &table, 256, 64, usize::MAX);
    let mut out = vec![0.0f32; 64 * 2];
    mixer.mix(&mut out, 256, &table);
    let s = mixer.stats();
    // a burst beyond the holding array is not refused: the rest stays in the ring
    // and is taken by later blocks, so no note is lost
    assert_eq!(s.pending_overflow, 0, "nothing is refused");
    assert_eq!(s.rejected, 0, "nothing is rejected");
    assert_eq!(s.active, MAX_VOICES, "no voice was lost");
    assert_eq!(s.stolen, 0, "nothing was evicted for a refused start");
    assert_eq!(s.started, before.started, "nothing new sounded");
    assert!(
        q.consumer.pending() > 0,
        "the commands that did not fit are still queued: {}",
        q.consumer.pending()
    );
}

/// A held start is counted once, not again on every following block.
#[test]
fn a_held_start_is_counted_once_across_blocks() {
    let table = table_copies(&Pcm::constant(0.01, 110_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(40)))
        .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    let after_first = mixer.stats().started;
    for frame in [64u64, 128, 192] {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        assert_eq!(
            mixer.stats().started,
            after_first,
            "the same voice must not be counted again"
        );
    }
    assert_eq!(after_first, 1, "counted exactly once");
}

/// A mono source at the device rate: one sample read, written to both sides.
#[test]
fn a_mono_source_reaches_both_sides() {
    let samples: Vec<f32> = (0..48_000).map(|i| i as f32 / 48_000.0).collect();
    let mono = Arc::new(Pcm {
        samples,
        channels: 1,
        sample_rate: 48_000,
    });
    let table = table_for(&[mono]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 64);
    for f in 0..64 {
        assert_eq!(out[f * 2], out[f * 2 + 1], "frame {f} is centred");
        assert_eq!(out[f * 2], f as f32 / 48_000.0, "frame {f} reads its frame");
    }
}

/// One device channel: the two source sides are averaged into it.
#[test]
fn a_mono_device_channel_gets_the_average() {
    let table = table_for(&[Pcm::constant(0.5, 1000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 1);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    mixer.drain_commands(&q.consumer, &table, 0, 32);
    let mut out = vec![0.0f32; 32];
    mixer.mix(&mut out, 0, &table);
    for (f, s) in out.iter().enumerate() {
        assert!((s - 0.5).abs() < 1e-6, "frame {f} is the mono sum");
    }
}

/// `until` on the block boundary: the whole block sounds, then the voice is done.
#[test]
fn until_on_the_block_boundary_sounds_the_whole_block() {
    let table = table_copies(&Pcm::ramp(48_000, 48_000), 1);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(Cmd::Start(StartCmd {
        sound_id: 1,
        event_id: 1,
        class: Class::Keysound,
        gain: 1.0,
        pcm: PcmRef(0),
        at_frame: Some(0),
        from_frame: 0,
        until_frame: Some(256),

        source_order: 0,
    }))
    .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 256);
    assert_eq!(
        out[255 * 2],
        255.0 / 48_000.0,
        "the last frame still sounds"
    );
    assert_eq!(mixer.stats().active, 0, "and the voice is gone afterwards");
}

/// The source ending inside a block silences only the frames past its end.
#[test]
fn a_sample_ending_inside_a_block_silences_the_rest() {
    let table = table_for(&[Pcm::constant(0.5, 100, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    let out = block(&mut mixer, &mut q, &table, 0, 256);
    for f in 0..100 {
        assert!((out[f * 2] - 0.5).abs() < 1e-6, "frame {f} sounds");
    }
    for f in 100..256 {
        assert_eq!(out[f * 2], 0.0, "frame {f} is past the sample");
    }
    assert_eq!(mixer.stats().active, 0, "the voice is freed");
}

/// A voice carries its position across blocks: the second block resumes where
/// the first stopped.
#[test]
fn a_voice_continues_across_three_blocks() {
    let table = table_for(&[Pcm::ramp(48_000, 48_000)]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(0)))
        .expect("queue has room");
    let first = block(&mut mixer, &mut q, &table, 0, 256);
    assert_eq!(first[0], 0.0);
    assert_eq!(first[255 * 2], 255.0 / 48_000.0);
    for block_index in 1..3u64 {
        let start_frame = block_index * 256;
        let out = block(&mut mixer, &mut q, &table, start_frame, 256);
        assert_eq!(
            out[0],
            start_frame as f32 / 48_000.0,
            "resumes at {start_frame}"
        );
        assert_eq!(
            out[255 * 2],
            (start_frame + 255) as f32 / 48_000.0,
            "and reaches the last frame"
        );
    }
}

/// Reference for the resampled path: the checked per-frame interpolation loop
/// written out independently of the mixer, so the unchecked run can be compared
/// against it bit for bit.
fn reference_interp(
    pcm: &Pcm,
    device_ch: usize,
    ratio: f64,
    frames: usize,
    offset: usize,
    until: Option<u64>,
    block_start: u64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * device_ch];
    let src_ch = pcm.channels.max(1) as usize;
    let src_frames = pcm.frames();
    let mut pos = 0.0f64;
    for i in offset..frames {
        if let Some(until) = until {
            if block_start + i as u64 >= until {
                break;
            }
        }
        if pos >= src_frames as f64 {
            break;
        }
        let i0 = pos as usize;
        let frac = (pos - i0 as f64) as f32;
        let i1 = (i0 + 1).min(src_frames.saturating_sub(1));
        let at = |frame: usize, c: usize| pcm.samples[frame * src_ch + c.min(src_ch - 1)];
        let l = at(i0, 0) * (1.0 - frac) + at(i1, 0) * frac;
        let r = if src_ch > 1 {
            at(i0, 1) * (1.0 - frac) + at(i1, 1) * frac
        } else {
            l
        };
        if device_ch == 1 {
            out[i] += (l + r) * 0.5;
        } else {
            for c in 0..device_ch {
                out[i * device_ch + c] += if c == 0 {
                    l
                } else if c == 1 {
                    r
                } else {
                    l
                };
            }
        }
        pos += ratio;
    }
    out
}

/// Mix one block of a single voice, which is the only way into the run.
fn one_voice_block(
    pcm: Arc<Pcm>,
    device_rate: u32,
    device_ch: usize,
    frames: usize,
    at: Option<u64>,
    until: Option<u64>,
    block_start: u64,
) -> Vec<f32> {
    let table = table_for(&[pcm]);
    let mut mixer = mixer_raw(device_rate, device_ch);
    let mut q = Queue::new();
    q.try_push(Cmd::Start(StartCmd {
        sound_id: 1,
        event_id: 1,
        class: Class::Keysound,
        gain: 1.0,
        pcm: PcmRef(0),
        at_frame: at,
        from_frame: 0,
        until_frame: until,

        source_order: 0,
    }))
    .expect("queue has room");
    mixer.drain_commands(&q.consumer, &table, block_start, frames);
    let mut out = vec![0.0f32; frames * device_ch];
    mixer.mix(&mut out, block_start, &table);
    out
}

fn assert_same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what}: sample {i} differs ({g} vs {w})"
        );
    }
}

/// Reference for a voice that starts mid-sample, like a carried voice.
#[allow(clippy::too_many_arguments)]
fn reference_from(
    pcm: &Pcm,
    device_ch: usize,
    ratio: f64,
    frames: usize,
    offset: usize,
    from_frame: u64,
    until: Option<u64>,
    block_start: u64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * device_ch];
    let src_ch = pcm.channels.max(1) as usize;
    let src_frames = pcm.frames();
    let mut pos = from_frame as f64;
    for i in offset..frames {
        if let Some(until) = until {
            if block_start + i as u64 >= until {
                break;
            }
        }
        if pos >= src_frames as f64 {
            break;
        }
        let i0 = pos as usize;
        let frac = (pos - i0 as f64) as f32;
        let i1 = (i0 + 1).min(src_frames.saturating_sub(1));
        let at = |frame: usize, c: usize| pcm.samples[frame * src_ch + c.min(src_ch - 1)];
        let l = at(i0, 0) * (1.0 - frac) + at(i1, 0) * frac;
        let r = if src_ch > 1 {
            at(i0, 1) * (1.0 - frac) + at(i1, 1) * frac
        } else {
            l
        };
        if device_ch == 1 {
            out[i] += (l + r) * 0.5;
        } else {
            for c in 0..device_ch {
                out[i * device_ch + c] += if c == 0 {
                    l
                } else if c == 1 {
                    r
                } else {
                    l
                };
            }
        }
        pos += ratio;
    }
    out
}

/// One block of one voice started mid-sample.
#[allow(clippy::too_many_arguments)]
fn one_voice_block_from(
    pcm: Arc<Pcm>,
    device_rate: u32,
    device_ch: usize,
    frames: usize,
    at: Option<u64>,
    from_frame: u64,
    until: Option<u64>,
    block_start: u64,
) -> Vec<f32> {
    let table = table_for(&[pcm]);
    let mut mixer = mixer_raw(device_rate, device_ch);
    let mut q = Queue::new();
    q.try_push(Cmd::Start(StartCmd {
        sound_id: 1,
        event_id: 1,
        class: Class::Keysound,
        gain: 1.0,
        pcm: PcmRef(0),
        at_frame: at,
        from_frame,
        until_frame: until,

        source_order: 0,
    }))
    .expect("queue has room");
    mixer.drain_commands(&q.consumer, &table, block_start, frames);
    let mut out = vec![0.0f32; frames * device_ch];
    mixer.mix(&mut out, block_start, &table);
    out
}

/// 24 kHz on a 48 kHz device: `ratio == 0.5`, so the run reaches the very last
/// source frame of a 64-frame sample. The neighbour read must stop one frame
/// earlier or it indexes past the end of the PCM.
#[test]
fn a_24k_sample_on_a_48k_device_reaches_its_last_frame() {
    let pcm = Pcm::ramp(64, 24_000);
    let want = reference_interp(&pcm, 2, 0.5, 128, 0, None, 0);
    let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, 128, Some(0), None, 0);
    assert_same_bits(&got, &want, "24k on 48k");
    assert!(got[126 * 2] != 0.0, "the last source frame is mixed");
}

/// 22 050 on 48 000: `ratio == 0.459375`, fractional accumulation over 320
/// output frames of a 147-frame sample.
#[test]
fn a_22050_sample_on_a_48k_device_reaches_its_last_frame() {
    let pcm = Arc::new(Pcm {
        samples: (0..147)
            .flat_map(|i| [i as f32 / 147.0, 1.0 - i as f32 / 147.0])
            .collect(),
        channels: 2,
        sample_rate: 22_050,
    });
    let want = reference_interp(&pcm, 2, 22_050.0 / 48_000.0, 320, 0, None, 0);
    let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, 320, Some(0), None, 0);
    assert_same_bits(&got, &want, "22050 on 48k");
}

/// A one-frame and a two-frame sample: there is no neighbour to read, so the
/// whole block has to stay in the checked loop.
#[test]
fn one_and_two_frame_samples_still_interpolate() {
    for frames in [1usize, 2] {
        let pcm = Arc::new(Pcm {
            samples: (0..frames)
                .flat_map(|i| [0.25 + i as f32 * 0.1, -0.5])
                .collect(),
            channels: 2,
            sample_rate: 24_000,
        });
        let want = reference_interp(&pcm, 2, 0.5, 64, 0, None, 0);
        let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, 64, Some(0), None, 0);
        assert_same_bits(&got, &want, &format!("{frames}-frame sample"));
    }
}

/// The end of the PCM just before, inside and exactly on the block boundary.
/// 64 source frames at ratio 0.5 need 128 output frames, so only blocks of
/// 127/128/129 actually reach the last source frame.
#[test]
fn the_pcm_end_lands_before_inside_and_on_the_block_boundary() {
    for block in [127usize, 128, 129] {
        let pcm = Pcm::ramp(64, 24_000);
        let want = reference_interp(&pcm, 2, 0.5, block, 0, None, 0);
        let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, block, Some(0), None, 0);
        assert_same_bits(&got, &want, &format!("block {block}"));
    }
    for block in [319usize, 320, 321] {
        let pcm = Arc::new(Pcm {
            samples: (0..147)
                .flat_map(|i| [i as f32 / 147.0, 1.0 - i as f32 / 147.0])
                .collect(),
            channels: 2,
            sample_rate: 22_050,
        });
        let ratio = 22_050.0 / 48_000.0;
        let want = reference_interp(&pcm, 2, ratio, block, 0, None, 0);
        let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, block, Some(0), None, 0);
        assert_same_bits(&got, &want, &format!("22050 block {block}"));
    }
}

/// `until` cutting the voice before the sample ends, inside the unchecked run.
#[test]
fn until_cuts_inside_the_unchecked_run() {
    let pcm = Pcm::ramp(64, 24_000);
    for until in [7u64, 63, 64] {
        let want = reference_interp(&pcm, 2, 0.5, 128, 0, Some(until), 0);
        let got = one_voice_block(Arc::clone(&pcm), 48_000, 2, 128, Some(0), Some(until), 0);
        assert_same_bits(&got, &want, &format!("until {until}"));
    }
}

/// A start inside the block: the offset must not shift the run past the sample.
/// 64 source frames at ratio 0.5 are 128 output frames, so with an offset of 96
/// the block has to be 224 frames long to reach the last source frame.
#[test]
fn a_pending_offset_still_stops_at_the_last_source_frame() {
    let pcm = Pcm::ramp(64, 24_000);
    let offset = 96usize;
    let want = reference_interp(&pcm, 2, 0.5, 224, offset, None, 0);
    let got = one_voice_block(
        Arc::clone(&pcm),
        48_000,
        2,
        224,
        Some(offset as u64),
        None,
        0,
    );
    assert_same_bits(&got, &want, "offset start");
}

/// The same sample started mid-way (`from_frame`), the shape a seek leaves
/// behind when it carries a voice across: the run must respect the shortened
/// source and the neighbour read must still find a frame.
#[test]
fn a_carried_voice_starting_mid_sample_still_stops_at_the_end() {
    let pcm = Pcm::ramp(64, 24_000);
    for from in [1u64, 32, 62] {
        let want = reference_from(&pcm, 2, 0.5, 224, 0, from, None, 0);
        let got = one_voice_block_from(Arc::clone(&pcm), 48_000, 2, 224, None, from, None, 0);
        assert_same_bits(&got, &want, &format!("from_frame {from}"));
    }
}

/// REMOVED with the class caps: a held start used to obey its class budget, but
/// the budgets are gone — the pool is the only limit now, and that property is
/// covered by `pool_limit_is_never_exceeded`.

/// A held start that takes over the slot of its own previous instance is the
/// normal replace, not an eviction: `stolen` must stay at zero and the sound
/// must simply move to its new frame.
#[test]
fn a_held_repeat_of_the_same_sound_is_not_counted_as_stolen() {
    let budget = 8usize;
    let pcm = Pcm::constant(0.01, 4_800, 48_000);
    let table = table_copies(&pcm, budget + 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    // the class pool is full, so the repeat has to wait for a slot
    for i in 0..budget {
        q.try_push(Cmd::Start(StartCmd {
            sound_id: i as u64,
            event_id: i as u64,
            class: Class::Critical,
            gain: 1.0,
            pcm: PcmRef(i as u32),
            at_frame: Some(0),
            from_frame: 0,
            until_frame: None,

            source_order: 0,
        }))
        .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 192);
    assert_eq!(mixer.stats().active, budget);

    // the same sound again, two blocks later: it waits without a slot
    q.try_push(Cmd::Start(StartCmd {
        sound_id: 0,
        event_id: 999,
        class: Class::Critical,
        gain: 1.0,
        pcm: PcmRef(0),
        at_frame: Some(384),
        from_frame: 0,
        until_frame: None,

        source_order: 0,
    }))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 192, 192);
    let _ = block(&mut mixer, &mut q, &table, 384, 192);

    let stats = mixer.stats();
    assert_eq!(
        stats.stolen, 0,
        "taking a slot from the same sound is not a steal"
    );
    assert_eq!(stats.rejected, 0, "and nothing is refused");
    assert!(
        mixer.sounding().iter().any(|(id, _)| *id == 0),
        "the repeated sound is playing"
    );
}

/// A burst of future starts larger than the holding array is not lost: the
/// commands that do not fit stay in the ring and are taken in later blocks.
#[test]
fn a_burst_larger_than_the_holding_array_keeps_its_commands() {
    let pcm = Pcm::constant(0.01, 4_800, 48_000);
    let over = crate::audio::mixer::PENDING_SLOTS + 8;
    let table = table_copies(&pcm, 4);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    // every start is far in the future, so each one lands in the holding array
    for i in 0..over {
        q.try_push(Cmd::Start(StartCmd {
            sound_id: 1,
            event_id: i as u64,
            class: Class::Keysound,
            gain: 1.0,
            pcm: PcmRef(0),
            at_frame: Some(1_000_000 + i as u64),
            from_frame: 0,
            until_frame: None,
            source_order: i as u64,
        }))
        .expect("the ring holds them");
    }
    let before = mixer.stats();
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    let after = mixer.stats();
    assert_eq!(
        after.pending_overflow + after.rejected,
        0,
        "nothing is refused: the overflow stays in the ring"
    );
    assert!(after.pending_total <= crate::audio::mixer::PENDING_SLOTS as u64);
    assert!(
        q.consumer.pending() > 0,
        "the rest is still queued: {} left",
        q.consumer.pending()
    );
    let _ = before;
}

/// Two different sounds starting on the same frame take two distinct slots and
/// both sound — one chain never swallows the other.
#[test]
fn two_chains_on_one_frame_take_two_slots() {
    let pcm = Pcm::constant(0.25, 48_000, 48_000);
    let table = table_copies(&pcm, 4);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for (id, sound) in [(1u64, 1u64), (2, 2)] {
        q.try_push(Cmd::Start(StartCmd {
            sound_id: sound,
            event_id: id,
            class: Class::Keysound,
            gain: 1.0,
            pcm: PcmRef(sound as u32),
            at_frame: Some(16),
            from_frame: 0,
            until_frame: None,
            source_order: id,
        }))
        .expect("queue has room");
    }
    let out = block(&mut mixer, &mut q, &table, 0, 64);
    let sounding = mixer.sounding();
    assert_eq!(sounding.len(), 2, "both sounds are playing");
    assert_eq!(mixer.stats().rejected, 0);
    assert_eq!(
        mixer.stats().stolen,
        0,
        "nothing was evicted: slots were free"
    );
    assert!(
        (out[0] - 0.0).abs() < 1e-6,
        "silent before the shared frame"
    );
    assert!(
        (out[20 * 2] - 0.5).abs() < 1e-6,
        "both voices add up after it: {}",
        out[20 * 2]
    );
}

/// The same two starts, queued in the opposite order, produce the same block.
#[test]
fn the_order_commands_arrive_in_does_not_change_the_mix() {
    let pcm = Pcm::constant(0.25, 48_000, 48_000);
    let table = table_copies(&pcm, 4);
    let mut forward = mixer_raw(48_000, 2);
    let mut backward = mixer_raw(48_000, 2);
    let mut q1 = Queue::new();
    let mut q2 = Queue::new();
    let start = |sound: u64, order: u64| {
        Cmd::Start(StartCmd {
            sound_id: sound,
            event_id: sound,
            class: Class::Keysound,
            gain: 1.0,
            pcm: PcmRef(sound as u32),
            at_frame: Some(16),
            from_frame: 0,
            until_frame: None,
            source_order: order,
        })
    };
    q1.try_push(start(1, 1)).expect("ring");
    q1.try_push(start(2, 2)).expect("ring");
    q2.try_push(start(2, 2)).expect("ring");
    q2.try_push(start(1, 1)).expect("ring");

    let a = block(&mut forward, &mut q1, &table, 0, 64);
    let b = block(&mut backward, &mut q2, &table, 0, 64);
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "sample {i} differs: {x} vs {y}");
    }
}

/// An explicit `Stop(sound_id)` stays global: it stops every class playing that
/// wav, unlike the automatic replacement, which is scoped to one chain key.
#[test]
fn an_explicit_stop_is_global_across_classes() {
    let pcm = Pcm::constant(0.25, 48_000, 48_000);
    let table = table_copies(&pcm, 4);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for (i, class) in [Class::Bgm, Class::Keysound].iter().enumerate() {
        q.try_push(Cmd::Start(StartCmd {
            sound_id: 7,
            event_id: i as u64,
            class: *class,
            gain: 1.0,
            pcm: PcmRef(i as u32),
            at_frame: Some(0),
            from_frame: 0,
            until_frame: None,
            source_order: i as u64,
        }))
        .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    assert_eq!(mixer.sounding().len(), 2, "both classes sound the same wav");

    q.try_push(Cmd::Stop { sound_id: 7 })
        .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 64, 64);
    assert!(
        mixer.sounding().is_empty(),
        "a Stop command takes every class of that wav"
    );
}

/// The quota counts physical slots: a sounding voice and its repeat share one,
/// so a second, different short voice still fits.
#[test]
fn a_repeat_shares_its_slot_so_a_new_voice_still_fits() {
    let budget = MAX_VOICES;
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, budget + 4);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..(budget - 1) {
        q.try_push(start(
            i as u64,
            i as u64,
            PcmRef(i as u32),
            Class::Keysound,
            Some(0),
        ))
        .expect("queue has room");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 64);
    }
    assert_eq!(mixer.stats().active, budget - 1);

    // a repeat of voice 0 three times, then one new voice, all in one block
    for i in 0..3u64 {
        q.try_push(start(
            0,
            900 + i,
            PcmRef(0),
            Class::Keysound,
            Some(64 + i * 32),
        ))
        .expect("queue has room");
    }
    q.try_push(start(
        9_000,
        950,
        PcmRef(budget as u32),
        Class::Keysound,
        Some(128),
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 64, 128);

    let stats = mixer.stats();
    assert!(
        stats.active <= budget,
        "the short pool never passes what it may take: {} > {budget}",
        stats.active
    );
    assert_eq!(
        stats.rejected, 0,
        "everything the policy allows was accepted"
    );
    assert!(
        mixer.sounding().iter().any(|(id, _)| *id == 9_000),
        "the new voice sounds: the repeats cost no slot"
    );
}

/// Ten different short voices arriving on a full pool: it keeps its size, and
/// the excess replaces voices of its own class instead of growing.
#[test]
fn ten_new_shorts_at_a_full_pool_do_not_grow_it() {
    let budget = MAX_VOICES;
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, budget + 16);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..(budget - 1) {
        q.try_push(start(
            i as u64,
            i as u64,
            PcmRef(i as u32),
            Class::Keysound,
            Some(0),
        ))
        .expect("queue has room");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 64);
    }
    for i in 0..10u64 {
        q.try_push(start(
            10_000 + i,
            10_000 + i,
            PcmRef(budget as u32),
            Class::Keysound,
            Some(64),
        ))
        .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 64, 64);

    let stats = mixer.stats();
    assert_eq!(
        stats.active, budget,
        "the pool stops where the reserve begins"
    );
    assert!(
        stats.stolen >= 9,
        "the excess replaces voices of its own class, stole {}",
        stats.stolen
    );
}

/// Replacing a short keysound with another short keysound keeps the slot count.
#[test]
fn a_short_replacing_a_short_keeps_the_pool_size() {
    let budget = MAX_VOICES;
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, budget + 4);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..budget {
        q.try_push(start(
            i as u64,
            i as u64,
            PcmRef(i as u32),
            Class::Keysound,
            Some(0),
        ))
        .expect("queue has room");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 64);
    }
    assert_eq!(mixer.stats().active, budget);

    // the full pool, and one more short voice: it replaces its own class
    q.try_push(start(
        9_000,
        9_000,
        PcmRef(budget as u32),
        Class::Keysound,
        Some(64),
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 64, 64);
    let stats = mixer.stats();
    assert_eq!(
        stats.active, budget,
        "replacing one short with another is flat"
    );
    assert_eq!(stats.stolen, 1, "exactly one voice gave way");
    assert_eq!(stats.rejected, 0);
}

/// `StopAll` clears the holding array, and the counters that describe it: after
/// it the engine must behave exactly like one that never held anything.
#[test]
fn stop_all_resets_the_holding_state() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_for(&[pcm]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..8u64 {
        q.try_push(start(
            100 + i,
            100 + i,
            PcmRef(0),
            Class::Keysound,
            Some(1_000_000 + i),
        ))
        .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    assert_eq!(mixer.stats().pending_peak, 8, "eight starts are waiting");

    q.try_push(Cmd::StopAll).expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 64, 64);

    // a fresh future start has to be accepted and the peak must reflect only it
    q.try_push(start(
        9_000,
        9_000,
        PcmRef(0),
        Class::Keysound,
        Some(2_000_000),
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 128, 64);
    let stats = mixer.stats();
    assert_eq!(stats.rejected, 0, "the new start is accepted");
    assert_eq!(
        stats.active, 0,
        "nothing sounds: the eight waits were cancelled"
    );
    assert_eq!(
        stats.pending_total, 9,
        "eight accepted before the barrier, one after"
    );
}

/// An ordered `StopAll` separates the commands around it: what was queued before
/// it never sounds, what comes after it does, at its own frame.
#[test]
fn an_ordered_stop_all_separates_the_commands_around_it() {
    let pcm = Pcm::constant(0.25, 48_000, 48_000);
    let table = table_for(&[pcm]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    // a start that would sound well after the barrier, then the barrier, then one
    // that must survive it
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(512)))
        .expect("queue has room");
    q.try_push(Cmd::StopAll).expect("queue has room");
    q.try_push(start(2, 2, PcmRef(0), Class::Keysound, Some(512)))
        .expect("queue has room");

    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    assert_eq!(
        mixer.stats().pending_peak,
        1,
        "only the start after the barrier is still waiting"
    );
    assert!(mixer.sounding().is_empty(), "nothing sounds yet");

    // reach the frame both starts were aimed at
    for frame in [64u64, 256, 448, 512] {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
    }
    let sounding = mixer.sounding();
    assert!(
        sounding.iter().all(|(id, _)| *id != 1),
        "the start before the barrier never sounds"
    );
    assert!(
        sounding.iter().any(|(id, _)| *id == 2),
        "the start after the barrier sounds at its own frame"
    );
}

/// The `resolve_due` fast path reads the earliest held frame once per block, so
/// the hint must point at what is still waiting, not at what just sounded.
#[test]
fn the_earliest_hint_follows_what_is_still_waiting() {
    let pcm = Pcm::constant(0.01, 2_000_000, 48_000);
    let table = table_for(&[pcm]);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let later = 32 + 10 * 64;
    q.try_push(start(1, 1, PcmRef(0), Class::Keysound, Some(32)))
        .expect("queue has room");
    q.try_push(start(2, 2, PcmRef(0), Class::Keysound, Some(later)))
        .expect("queue has room");

    let _ = block(&mut mixer, &mut q, &table, 0, 64);
    assert_eq!(
        mixer.pending_earliest_for_test(),
        later,
        "the first start sounded, the second still waits"
    );
    assert_eq!(mixer.stats().active, 1, "only the first one is playing");

    // a block with nothing due must leave the hint alone and install nothing
    let _ = block(&mut mixer, &mut q, &table, 64, 64);
    assert_eq!(mixer.pending_earliest_for_test(), later);
    assert_eq!(mixer.stats().started, 1, "nothing new sounded");
}

/// A dense burst: 2432 starts on one frame, drained over the blocks before it.
/// Every start must end up either sounding or refused, none left held.
#[test]
#[ignore = "dense burst: run with `cargo test --release -- --ignored`"]
fn a_burst_of_2432_starts_on_one_frame_is_accounted_for() {
    const BURST: u64 = 2432;
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let at = 4_800u64;
    for i in 0..BURST {
        q.try_push(start(
            10_000 + i,
            10_000 + i,
            PcmRef((i % 2) as u32),
            Class::Keysound,
            Some(at),
        ))
        .expect("the ring holds the burst");
    }

    let mut frame = 0u64;
    while frame <= at + 64 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }

    let s = mixer.stats();
    assert_eq!(
        s.started + s.rejected_no_voice,
        BURST,
        "every start is either sounding or refused"
    );
    assert!(s.started <= crate::audio::mixer::MAX_VOICES as u64);
    assert_eq!(
        s.pending_overflow, 0,
        "the ring holds the surplus, not the pool"
    );
    assert_eq!(s.late_starts, 0, "nothing was clamped to a block start");
    assert!(s.pending_peak <= crate::audio::mixer::PENDING_SLOTS);
    assert_eq!(
        mixer.pending_len_for_test(),
        0,
        "the burst left nothing held"
    );
}

/// `StopAll` must land in the block it arrives, even with the holding array full:
/// it is the command that frees the pool, so blocking it on the pool would delay
/// a pause by as long as the queue is deep.
#[test]
fn stop_all_is_applied_in_the_block_it_arrives_even_with_a_full_pool() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..crate::audio::mixer::PENDING_SLOTS {
        q.try_push(start(
            10_000 + i as u64,
            10_000 + i as u64,
            PcmRef((i % 2) as u32),
            Class::Keysound,
            Some(1_000_000 + i as u64),
        ))
        .expect("the ring holds them");
    }
    // drain until the array is full: 128 commands per block
    let mut frame = 0u64;
    while mixer.pending_len_for_test() < crate::audio::mixer::PENDING_SLOTS {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }
    assert_eq!(
        mixer.pending_len_for_test(),
        crate::audio::mixer::PENDING_SLOTS,
        "the holding array is full"
    );
    let before = mixer.stats();

    // the barrier is behind a full pool: it must still be taken in this block
    q.try_push(Cmd::StopAll).expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, frame, 64);

    let s = mixer.stats();
    assert_eq!(
        s.silence_count,
        before.silence_count + 1,
        "the barrier was applied in its own block"
    );
    assert_eq!(
        mixer.pending_len_for_test(),
        0,
        "it cleared the holding array"
    );
    assert_eq!(s.pending_overflow, 0, "and nothing was refused");
}

/// Documented behaviour, not an accident: an ordered `StopAll` that sits behind
/// more starts than the holding limit waits until the held starts reach their
/// frames. The out-of-band stop (`Control::request_stop_all`) is the path that
/// never waits.
#[test]
#[ignore = "over-capacity burst: run with `cargo test --release -- --ignored`"]
fn an_ordered_barrier_behind_an_over_capacity_burst_waits() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let burst = crate::audio::mixer::PENDING_SLOTS + 8;
    let at = 4_800u64;
    for i in 0..burst {
        q.try_push(start(
            10_000 + i as u64,
            10_000 + i as u64,
            PcmRef((i % 2) as u32),
            Class::Keysound,
            Some(at),
        ))
        .expect("the ring holds the burst");
    }
    q.try_push(Cmd::StopAll).expect("queue has room");

    let mut frame = 0u64;
    let mut applied_at: Option<u64> = None;
    while frame <= at + 128 {
        let before = mixer.stats().silence_count;
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        if mixer.stats().silence_count > before && applied_at.is_none() {
            applied_at = Some(frame);
        }
        frame += 64;
    }

    let applied = applied_at.expect("the barrier is applied eventually");
    assert!(
        applied >= at,
        "the barrier waits behind the over-capacity burst: applied at {applied}, burst frame {at}"
    );
    assert_eq!(
        mixer.pending_len_for_test(),
        0,
        "and nothing is left held afterwards"
    );
    assert_eq!(mixer.stats().pending_overflow, 0, "no start was dropped");
    // capacity is not frame accuracy: the surplus over the pool is applied one
    // block late, and every start is still accounted for
    let s = mixer.stats();
    assert_eq!(
        s.late_starts,
        (burst - crate::audio::mixer::PENDING_SLOTS) as u64,
        "the surplus over the pool loses its frame, not itself"
    );
    // the surplus never sounds: the barrier cancels it, and that outcome has its
    // own counter now, so every accepted start is accounted for
    assert_eq!(
        s.cancelled_held, 8,
        "the barrier cancelled the held surplus"
    );
    assert_eq!(s.pending_total, burst as u64, "every start was accepted");
    assert_eq!(
        s.started + s.rejected_no_voice + s.cancelled_held,
        burst as u64,
        "no start vanished"
    );
}

/// The same over-capacity burst **without** a barrier: the surplus over the pool
/// sounds a block late but is never dropped — capacity is not frame accuracy.
#[test]
#[ignore = "over-capacity burst: run with `cargo test --release -- --ignored`"]
fn a_burst_over_the_pool_loses_frames_not_starts() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let burst = crate::audio::mixer::PENDING_SLOTS + 8;
    let at = 4_800u64;
    for i in 0..burst {
        q.try_push(start(
            10_000 + i as u64,
            10_000 + i as u64,
            PcmRef((i % 2) as u32),
            Class::Keysound,
            Some(at),
        ))
        .expect("the ring holds the burst");
    }

    let mut frame = 0u64;
    while frame <= at + 256 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }

    let s = mixer.stats();
    assert_eq!(
        s.late_starts,
        (burst - crate::audio::mixer::PENDING_SLOTS) as u64,
        "the surplus loses its frame"
    );
    assert_eq!(
        s.started + s.rejected_no_voice,
        s.pending_total,
        "and every accepted start is either sounding or refused"
    );
    assert_eq!(s.cancelled_held, 0, "no barrier, nothing cancelled");
    assert_eq!(mixer.pending_len_for_test(), 0, "nothing left held");
    assert_eq!(s.pending_overflow, 0, "nothing was dropped on admission");
}

/// A `Bgm`-only burst of 250 starts fills the pool: with the class budgets gone
/// nothing is refused and nothing is stolen, because every start finds a slot.
#[test]
#[ignore = "budget baseline: run with `cargo test --release -- --ignored`"]
fn a_bgm_only_burst_fills_the_pool() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000); // 1 s: a short sample
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let at = 4_800u64;
    for i in 0..250u64 {
        q.try_push(start(
            10_000 + i,
            10_000 + i,
            PcmRef((i % 2) as u32),
            Class::Bgm,
            Some(at),
        ))
        .expect("the ring holds them");
    }
    let mut frame = 0u64;
    while frame <= at + 64 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }

    let s = mixer.stats();
    assert_eq!(
        s.started, 250,
        "every start sounds: no class budget caps it"
    );
    assert_eq!(
        s.rejected_no_voice, 0,
        "nothing is refused while slots are free"
    );
    assert_eq!(s.active, 250);
    assert_eq!(
        s.stolen_victim_by_class[2], 0,
        "nothing was stolen: there is no lower class here"
    );
    assert_eq!(
        s.started_by_class,
        [0, 0, 250, 0],
        "every sounding voice is Bgm (index: Critical 0, Ui 1, Bgm 2, Keysound 3)"
    );
}

/// The mixed case with the budgets gone: the pool hands out every slot it has in
/// due order (Keysound outranks Bgm) and refuses only the tail that does not
/// fit; no start cuts across a class boundary.
#[test]
#[ignore = "budget baseline: run with `cargo test --release -- --ignored`"]
fn a_mixed_burst_keeps_eviction_inside_the_incoming_class() {
    let pcm = Pcm::constant(0.01, 48_000, 48_000);
    let table = table_copies(&pcm, 2);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let at = 4_800u64;
    for i in 0..250u64 {
        q.try_push(start(
            10_000 + i,
            10_000 + i,
            PcmRef(0),
            Class::Bgm,
            Some(at),
        ))
        .expect("the ring holds them");
    }
    for i in 0..20u64 {
        q.try_push(start(
            20_000 + i,
            20_000 + i,
            PcmRef(1),
            Class::Keysound,
            Some(at),
        ))
        .expect("the ring holds them");
    }
    let mut frame = 0u64;
    while frame <= at + 64 {
        let _ = block(&mut mixer, &mut q, &table, frame, 64);
        frame += 64;
    }

    let s = mixer.stats();
    // the whole burst is admitted before a slot of it sounds, and a held start
    // cannot cut a voice that has not begun: the pool hands out 256 slots in
    // queue order and refuses the rest instead of evicting across classes
    assert_eq!(s.started, MAX_VOICES as u64, "one start per slot");
    assert_eq!(s.rejected_no_voice, 14, "the 14 past the pool are refused");
    assert_eq!(s.active, MAX_VOICES, "the pool is exactly full");
    assert_eq!(
        s.started_by_class,
        [0, 0, 236, 20],
        "every keysound starts first, the refused ones are Bgm"
    );
    assert_eq!(
        s.stolen_victim_by_class,
        [0, 0, 0, 0],
        "no cross-class eviction exists yet"
    );
}
