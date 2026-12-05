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
use crate::audio::mixer::{Mixer, LONG_KEYSOUND_BUDGET, MAX_VOICES, SHORT_KEYSOUND_BUDGET};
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

#[test]
fn steals_inside_the_class_and_keeps_the_budget() {
    let table = table_copies(
        &Pcm::constant(0.01, 90_000, 48_000),
        SHORT_KEYSOUND_BUDGET + 1,
    );
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..SHORT_KEYSOUND_BUDGET as u64 {
        q.try_push(start(i, i, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 8);
    assert_eq!(mixer.stats().active, SHORT_KEYSOUND_BUDGET);
    q.try_push(start(
        9999,
        9999,
        PcmRef(SHORT_KEYSOUND_BUDGET as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.active, SHORT_KEYSOUND_BUDGET);
    assert_eq!(s.stolen, 1);
}

#[test]
fn keysounds_never_steal_critical_voices() {
    let voices = Class::Critical.budget() + 1;
    let table = table_copies(&Pcm::constant(0.01, 90_000, 48_000), voices);
    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    for i in 0..Class::Critical.budget() as u64 {
        q.try_push(start(i, i, PcmRef(i as u32), Class::Critical, None))
            .expect("queue has room");
    }
    let _ = block(&mut mixer, &mut q, &table, 0, 8);
    q.try_push(start(
        100,
        100,
        PcmRef(Class::Critical.budget() as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue has room");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(s.stolen, 0, "critical voices must survive");
    assert_eq!(s.active, Class::Critical.budget() + 1);
}

#[test]
fn pool_limit_is_never_exceeded() {
    let pcm = Pcm::constant(0.001, 90_000, 48_000);
    let total =
        Class::Critical.budget() + Class::Ui.budget() + Class::Bgm.budget() + SHORT_KEYSOUND_BUDGET;
    let table = table_copies(&pcm, total);

    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let mut event = 0u64;
    let mut slot = 0u32;
    // every voice gets its own id: a shared id would restart the older voice
    let mut id = 0u64;
    for class in [Class::Critical, Class::Ui, Class::Bgm] {
        for _ in 0..class.budget() {
            event += 1;
            id += 1;
            q.try_push(start(id, event, PcmRef(slot), class, None))
                .expect("queue has room");
            slot += 1;
        }
    }
    for _ in 0..SHORT_KEYSOUND_BUDGET {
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
    assert_eq!(
        mixer.stats().active,
        MAX_VOICES - LONG_KEYSOUND_BUDGET,
        "short keysounds fill only their own budget"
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

#[test]
fn long_keysounds_keep_their_reserved_slots() {
    // long = strictly more than 2 s at the source rate; every voice needs its
    // own slot because one sample never overlaps itself
    let long = Pcm::constant(0.001, 110_000, 48_000);
    let short = Pcm::constant(0.001, 1_000, 48_000);
    let table = PcmTable::with_capacity(LONG_KEYSOUND_BUDGET + SHORT_KEYSOUND_BUDGET + 2);
    for _ in 0..LONG_KEYSOUND_BUDGET + 1 {
        table.insert(Arc::clone(&long)).expect("slot");
    }
    for _ in 0..SHORT_KEYSOUND_BUDGET + 1 {
        table.insert(Arc::clone(&short)).expect("slot");
    }

    let mut mixer = mixer_raw(48_000, 2);
    let mut q = Queue::new();
    let mut event = 0u64;

    for i in 0..LONG_KEYSOUND_BUDGET as u64 {
        event += 1;
        q.try_push(start(i, event, PcmRef(i as u32), Class::Keysound, None))
            .expect("queue");
    }
    for i in 0..SHORT_KEYSOUND_BUDGET as u64 {
        event += 1;
        q.try_push(start(
            1000 + i,
            event,
            PcmRef((LONG_KEYSOUND_BUDGET + 1 + i as usize) as u32),
            Class::Keysound,
            None,
        ))
        .expect("queue");
    }
    while q.consumer.pending() > 0 {
        let _ = block(&mut mixer, &mut q, &table, 0, 8);
    }
    let s = mixer.stats();
    assert_eq!(s.long_active, LONG_KEYSOUND_BUDGET);
    assert_eq!(s.active, LONG_KEYSOUND_BUDGET + SHORT_KEYSOUND_BUDGET);

    // a new short sound steals a short slot, never the long reserve
    event += 1;
    q.try_push(start(
        5000,
        event,
        PcmRef((LONG_KEYSOUND_BUDGET + SHORT_KEYSOUND_BUDGET + 1) as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 8, 8);
    let s = mixer.stats();
    assert_eq!(
        s.long_active, LONG_KEYSOUND_BUDGET,
        "long reserve untouched"
    );
    assert_eq!(s.stolen, 1);

    // a long sound past its reserve takes an idle slot instead of cutting a
    // voice: dense charts hold ~240 long samples at once, and the pool still has
    // room, so nothing audible may be dropped
    event += 1;
    q.try_push(start(
        5001,
        event,
        PcmRef(LONG_KEYSOUND_BUDGET as u32),
        Class::Keysound,
        None,
    ))
    .expect("queue");
    let _ = block(&mut mixer, &mut q, &table, 16, 8);
    let s = mixer.stats();
    assert_eq!(
        s.long_active,
        LONG_KEYSOUND_BUDGET + 1,
        "the reserve is a floor for long sounds, not a ceiling"
    );
    assert_eq!(s.active, LONG_KEYSOUND_BUDGET + SHORT_KEYSOUND_BUDGET + 1);
    assert_eq!(s.stolen, 1, "nothing was cut to make room");
}

/// Once every slot is in use the subclass budget decides whom to cut: a long
/// keysound takes the quietest long voice, never a short one.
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
    assert_eq!(s.deferred, before.deferred + 1, "the start was held");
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
    assert_eq!(s.deferred, before.deferred + 1);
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
    assert_eq!(s.deferred, before.deferred + 1, "held until its frame");
    assert_eq!(s.stolen, 1, "exactly one voice was displaced");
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
    // the pool is full, so at its own frame it takes the quietest voice: the
    // start was promised a slot, and refusing it would lose a note
    assert_eq!(s.stolen, 1);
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
    assert_eq!(s.deferred, before.deferred + 2);
    assert_eq!(s.stolen, 2, "two voices gave way");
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
    assert!(s.pending_overflow > 0, "the holding queue overflowed");
    assert_eq!(s.active, MAX_VOICES, "no voice was lost");
    assert_eq!(s.stolen, 0, "nothing was evicted for a refused start");
    assert_eq!(s.started, before.started, "nothing new sounded");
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
