//! Event-driven output thread. It owns the WASAPI client (COM apartment and
//! interface lifetime stay in one thread), waits for the engine event and
//! hands the device silence. M1 telemetry lives in [`Stats`]; the reason the
//! thread ended is reported back so a WASAPI failure cannot look like a clean
//! stop.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, WaitForSingleObject,
};

use super::device::{self, ComApartment, EventHandle};
use super::mixer::Mixer;
use super::pcm::PcmTable;
use super::queue::{Consumer, StopConsumer};
use super::StreamInfo;

/// Counters the game thread and the probe read without locking.
#[derive(Debug, Default)]
pub struct Stats {
    pub frames_submitted: AtomicU64,
    pub wakeups: AtomicU64,
    /// every gap between wakeups, max only (µs)
    pub max_gap_us: AtomicU64,
    /// wakeups where the engine had no free space at all
    pub no_room_wakeups: AtomicU64,
    /// wakeups that found the queue empty (padding == 0) — an empty queue is
    /// NOT by itself an underrun, it only means we were about to refill
    pub empty_queue_wakeups: AtomicU64,
    /// `GetCurrentPadding` at the most recent wakeup
    pub last_padding: AtomicU64,
    /// total µs spent inside fill+submit
    pub busy_us: AtomicU64,
    /// voices the mixer had active in the last block
    pub active_voices: AtomicU64,
    /// frames the device has actually played, from `IAudioClock`
    pub played_frames: AtomicU64,
    /// QPC timestamp of that reading, 100 ns units
    pub played_qpc_100ns: AtomicU64,
    /// `IAudioClock::GetFrequency`, the unit `GetPosition` counts in
    pub clock_freq: AtomicU64,
    /// worst start error the mixer has seen, in frames (scheduling, not latency)
    pub max_start_error_frames: AtomicU64,
    /// voices the mixer started since the stream began
    pub voices_started: AtomicU64,
    /// commands the mixer rejected, and why
    pub voices_rejected: AtomicU64,
    pub voices_rejected_no_pcm: AtomicU64,
    pub voices_rejected_no_voice: AtomicU64,
    /// commands still queued after the last drain
    pub backlog: AtomicU64,
    /// long keysounds sounding in the last block
    pub long_active: AtomicU64,
    /// starts held for a slot that frees later
    pub voices_deferred: AtomicU64,
    /// largest number of starts held at once
    pub pending_peak: AtomicU64,
    /// starts refused because the holding queue was full
    pub pending_overflow: AtomicU64,
    /// the last start refused for want of a voice: who, when, and the pool state
    pub last_reject_sound_id: AtomicU64,
    pub last_reject_event_id: AtomicU64,
    pub last_reject_frame: AtomicU64,
    pub last_reject_long: AtomicU64,
    pub last_reject_active: AtomicU64,
    pub last_reject_free: AtomicU64,
    /// the last voice a held start displaced while it was still sounding
    pub last_cut_sound_id: AtomicU64,
    pub last_cut_event_id: AtomicU64,
    pub last_cut_frame: AtomicU64,
    /// blocks handed to `Mixer::mix`, and their size in frames
    pub mix_blocks: AtomicU64,
    /// smallest `free` handed to `Mixer::mix`; 0 means "no block measured yet",
    /// the stream writes the first measured size directly
    pub mix_block_min: AtomicU64,
    pub mix_block_max: AtomicU64,
    pub mix_block_frames: AtomicU64,
    /// commands taken out of the ring
    pub voices_applied: AtomicU64,
    pub voices_deduped: AtomicU64,
    pub voices_stolen: AtomicU64,
    pub voices_late_starts: AtomicU64,
    /// loudest summed sample of the last block, before the master bus (f32 bits)
    pub mix_block_peak: AtomicU64,
    /// loudest sample after the master bus (f32 bits)
    pub mix_block_peak_out: AtomicU64,
    /// samples clipped by the master bus, cumulative
    pub clipped_samples: AtomicU64,
    /// seqlock for the `(played, head, silence)` tuple: odd while being written
    snapshot_seq: AtomicU64,
    snapshot_played: AtomicU64,
    snapshot_head: AtomicU64,
    snapshot_silence_count: AtomicU64,
    snapshot_silence_from: AtomicU64,
    snapshot_qpc: AtomicU64,
}

/// Sentinel for "no ordered silence has been applied yet".
const NO_SILENCE: u64 = u64::MAX;

/// One coherent `(played, head)` pair.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub played: u64,
    /// QPC stamp of that `played` reading, 100 ns units
    pub played_qpc_100ns: u64,
    pub head: u64,
    /// ordered `StopAll` commands applied so far
    pub silence_count: u64,
    /// frame from which the mixer writes silence, if any
    pub silence_from: Option<u64>,
}

impl Stats {
    /// The two counters as of one instant. `played_frames` and
    /// `frames_submitted` are written by different code, so a pair read naively
    /// can be one audio block apart — which in the transport would become a
    /// constant offset in every scheduled frame. The seqlock makes the pair
    /// coherent: the writer bumps `snapshot_seq` odd, writes both, bumps it even.
    pub fn snapshot(&self) -> Snapshot {
        loop {
            let before = self.snapshot_seq.load(Ordering::Acquire);
            if before & 1 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let played = self.snapshot_played.load(Ordering::Relaxed);
            let head = self.snapshot_head.load(Ordering::Relaxed);
            let played_qpc_100ns = self.snapshot_qpc.load(Ordering::Relaxed);
            let silence_count = self.snapshot_silence_count.load(Ordering::Relaxed);
            let silence_from = self.snapshot_silence_from.load(Ordering::Relaxed);
            if self.snapshot_seq.load(Ordering::Acquire) == before {
                return Snapshot {
                    played,
                    played_qpc_100ns,
                    head,
                    silence_count,
                    silence_from: (silence_from != NO_SILENCE).then_some(silence_from),
                };
            }
        }
    }

    /// Publish a coherent pair. Called by the audio thread once per wakeup.
    fn publish_snapshot(
        &self,
        played: u64,
        played_qpc_100ns: u64,
        head: u64,
        silence_count: u64,
        silence_from: Option<u64>,
    ) {
        let seq = self.snapshot_seq.load(Ordering::Relaxed);
        self.snapshot_seq.store(seq + 1, Ordering::Release);
        self.snapshot_played.store(played, Ordering::Relaxed);
        self.snapshot_qpc.store(played_qpc_100ns, Ordering::Relaxed);
        self.snapshot_head.store(head, Ordering::Relaxed);
        self.snapshot_silence_count
            .store(silence_count, Ordering::Relaxed);
        self.snapshot_silence_from
            .store(silence_from.unwrap_or(NO_SILENCE), Ordering::Relaxed);
        self.snapshot_seq.store(seq + 2, Ordering::Release);
    }
}

pub struct Stream {
    stop: Arc<AtomicBool>,
    stats: Arc<Stats>,
    end_reason: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
    pub info: StreamInfo,
}

/// How the output thread finished.
#[derive(Debug)]
pub enum StreamEnd {
    /// asked to stop and stopped cleanly
    Stopped,
    /// the WASAPI loop failed; the string names the call and the error
    Failed(String),
    /// the thread panicked
    Crashed,
}

impl Stream {
    /// Open the default endpoint on a worker thread and start the loop.
    /// Returns once the stream is running (or fails to open).
    ///
    /// `queue` is the command channel from the game thread; the mixer created
    /// here consumes it inside the audio loop.
    ///
    /// `table` is **borrowed**, not taken: the caller keeps its own reference
    /// and this function clones it for the audio thread. That is the contract,
    /// not a convention — it means a failed start can never leave the audio
    /// thread holding the last reference to the sample table, so
    /// `PcmTable::drop` (and with it every PCM buffer) always runs on the
    /// calling thread. Keep the caller's `Arc` alive across this call.
    pub fn spawn(
        queue: Consumer,
        control: StopConsumer,
        table: &Arc<PcmTable>,
    ) -> Result<(Self, StreamInfo)> {
        Self::spawn_with(queue, control, table, device::open_default)
    }

    /// [`Stream::spawn`] with the endpoint opener injected, so the start-up
    /// path — COM, opener, the worker join and the table ownership — can be
    /// exercised without a device. Production code only ever uses the `spawn`
    /// wrapper above. The `IAudioClient::Start` step needs a real COM client
    /// and is covered only through [`start_failure`].
    fn spawn_with<O>(
        queue: Consumer,
        control: StopConsumer,
        table: &Arc<PcmTable>,
        open: O,
    ) -> Result<(Self, StreamInfo)>
    where
        O: FnOnce() -> Result<device::Output> + Send + 'static,
    {
        let table = Arc::clone(table);
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Stats::default());
        let end_reason: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let thread_stop = Arc::clone(&stop);
        let thread_stats = Arc::clone(&stats);
        let thread_end = Arc::clone(&end_reason);

        // `start_worker` owns the failure paths: if the thread reports an error
        // or dies before reporting at all, it is joined before this returns, so
        // the caller still holds `table` while the worker's clone is released.
        let (thread, info) = start_worker("bmsnt-audio", move |tx| {
            // COM lives and dies on this thread
            let apartment = match ComApartment::init() {
                Ok(a) => a,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let output = match open() {
                Ok(o) => o,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            if let Err(e) = unsafe { output.client.Start() } {
                let _ = tx.send(Err(start_failure(e)));
                return;
            }
            let _ = tx.send(Ok(output.info.clone()));
            let reason = run_loop(
                output,
                &queue,
                &control,
                &table,
                &thread_stop,
                &thread_stats,
            );
            if let StreamEnd::Failed(msg) = &reason {
                if let Ok(mut slot) = thread_end.lock() {
                    *slot = Some(msg.clone());
                }
            }
            drop(apartment);
        })?;

        Ok((
            Self {
                stop,
                stats,
                end_reason,
                thread: Some(thread),
                info: info.clone(),
            },
            info,
        ))
    }

    /// Snapshot handle for the audio thread's counters.
    pub fn stats(&self) -> Arc<Stats> {
        Arc::clone(&self.stats)
    }

    /// Ask the thread to stop, wait for it, and report how it ended.
    pub fn shutdown(mut self) -> StreamEnd {
        self.stop.store(true, Ordering::Release);
        let joined = match self.thread.take() {
            Some(t) => t.join(),
            None => return StreamEnd::Stopped,
        };
        if joined.is_err() {
            return StreamEnd::Crashed;
        }
        match self.end_reason.lock().ok().and_then(|mut s| s.take()) {
            Some(msg) => StreamEnd::Failed(msg),
            None => StreamEnd::Stopped,
        }
    }
}

/// Run `body` on a dedicated thread, wait for its one report, and return the
/// handle only when that report was `Ok`.
///
/// Every failure path joins the thread **before** returning: a reported error,
/// a worker that panicked before reporting, and a worker that exited without
/// reporting. That is what keeps the caller's `Arc`s alive until the worker is
/// gone, so a table shared with the worker can never be released on it.
/// The error text a failed `IAudioClient::Start` is reported with. Kept as its
/// own function because the branch itself needs a real COM client: only a fake
/// endpoint abstraction could drive it, and that would mean abstracting over
/// WASAPI for a path that is structurally identical to the opener failure.
fn start_failure(e: windows::core::Error) -> anyhow::Error {
    anyhow!("IAudioClient::Start: {e}")
}

fn start_worker<T, F>(name: &str, body: F) -> Result<(std::thread::JoinHandle<()>, T)>
where
    T: Send + 'static,
    F: FnOnce(mpsc::Sender<Result<T>>) + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || body(tx))
        .with_context(|| format!("spawn {name} thread"))?;

    match rx.recv() {
        Ok(Ok(value)) => Ok((thread, value)),
        Ok(Err(e)) => {
            let _ = thread.join();
            Err(e)
        }
        // nothing was reported, so the worker did not get as far as running
        // its body to completion: it panicked or the channel closed
        Err(_) => {
            let joined = thread.join();
            Err(match joined {
                Err(_) => anyhow!("{name} thread panicked before reporting"),
                Ok(()) => anyhow!("{name} thread stopped before reporting"),
            })
        }
    }
}

impl Drop for Stream {
    /// Same stop-and-join as [`Stream::shutdown`], so dropping an `Engine`
    /// without calling it can never leave the audio thread reading a table that
    /// is already being torn down.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Read `IAudioClock` and publish it in device frames plus the QPC stamp the
/// same call returns. A failed read leaves the previous value alone: a stale
/// position is better than a fabricated one.
fn sample_clock(
    clock: &windows::Win32::Media::Audio::IAudioClock,
    sample_rate: u32,
    stats: &Stats,
) {
    let frequency = match unsafe { clock.GetFrequency() } {
        Ok(f) if f > 0 => f,
        _ => return,
    };
    let mut position = 0u64;
    let mut qpc = 0u64;
    if unsafe { clock.GetPosition(&mut position, Some(&mut qpc)) }.is_err() {
        return;
    }
    stats.clock_freq.store(frequency, Ordering::Relaxed);
    stats.played_qpc_100ns.store(qpc, Ordering::Relaxed);
    stats.played_frames.store(
        device::clock_frames(position, frequency, sample_rate),
        Ordering::Relaxed,
    );
}

fn run_loop(
    output: device::Output,
    queue: &Consumer,
    control: &StopConsumer,
    table: &PcmTable,
    stop: &AtomicBool,
    stats: &Stats,
) -> StreamEnd {
    let device::Output {
        client,
        render,
        clock,
        event,
        info,
    } = output;
    let EventHandle(handle) = event;

    // MMCSS "Pro Audio": without it Windows hands this thread an ordinary
    // quantum and the mixer is preempted under load.
    let task = wide("Pro Audio");
    let mut task_index = 0u32;
    let mmcss = unsafe { AvSetMmThreadCharacteristicsW(PCWSTR(task.as_ptr()), &mut task_index) };

    let buffer_frames = info.buffer_frames;
    let channels = info.channels as usize;
    let mut mixer = Mixer::new(info.sample_rate, channels);
    // preallocated for the largest block the engine can hand us: the mix loop
    // itself must not allocate
    let mut scratch = vec![0.0f32; buffer_frames as usize * channels];
    let mut last_wakeup = Instant::now();
    let mut failure: Option<String> = None;

    while !stop.load(Ordering::Acquire) {
        let wait = unsafe { WaitForSingleObject(handle, 200) };
        if wait == WAIT_FAILED {
            failure = Some("WaitForSingleObject failed".to_string());
            break;
        }
        if wait != WAIT_OBJECT_0 {
            // 200 ms timeout: re-check the stop flag and wait again
            continue;
        }

        // What is actually audible, before anything is written for this wakeup.
        // `frames_submitted` below is only our own write head, never time.
        sample_clock(&clock, info.sample_rate, stats);
        // a coherent pair: the clock position and the write head at the same
        // moment, before this wakeup adds anything
        let mix = mixer.stats();
        stats.publish_snapshot(
            stats.played_frames.load(Ordering::Relaxed),
            stats.played_qpc_100ns.load(Ordering::Relaxed),
            stats.frames_submitted.load(Ordering::Relaxed),
            mix.silence_count,
            mix.silence_from_frame,
        );

        let t0 = Instant::now();
        stats.max_gap_us.fetch_max(
            t0.duration_since(last_wakeup).as_micros() as u64,
            Ordering::Relaxed,
        );
        last_wakeup = t0;
        stats.wakeups.fetch_add(1, Ordering::Relaxed);

        let padding = match unsafe { client.GetCurrentPadding() } {
            Ok(p) => p,
            Err(e) => {
                failure = Some(format!("GetCurrentPadding: {e}"));
                break;
            }
        };
        stats.last_padding.store(padding as u64, Ordering::Relaxed);
        let free = buffer_frames.saturating_sub(padding);
        if free == 0 {
            stats.no_room_wakeups.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if padding == 0 {
            stats.empty_queue_wakeups.fetch_add(1, Ordering::Relaxed);
        }

        let buf = match unsafe { render.GetBuffer(free) } {
            Ok(b) => b,
            Err(e) => {
                failure = Some(format!("GetBuffer: {e}"));
                break;
            }
        };
        // mix one block; `frames_submitted` is the absolute frame index this
        // block starts at
        let block_start = stats.frames_submitted.load(Ordering::Relaxed);
        mixer.drain_commands(queue, table, block_start, free as usize);
        // stops are idempotent state: applied after the ring so they win
        if control.take_stop_all() {
            mixer.stop_all();
        }
        while let Some(id) = control.take_stop() {
            mixer.stop(id);
        }
        let out = &mut scratch[..free as usize * channels];
        mixer.mix(out, block_start, table);
        let mix = mixer.stats();
        stats
            .active_voices
            .store(mix.active as u64, Ordering::Relaxed);
        stats
            .max_start_error_frames
            .store(mix.max_start_error_frames, Ordering::Relaxed);
        stats.voices_started.store(mix.started, Ordering::Relaxed);
        stats.voices_applied.store(mix.applied, Ordering::Relaxed);
        stats.voices_rejected.store(mix.rejected, Ordering::Relaxed);
        stats
            .voices_rejected_no_pcm
            .store(mix.rejected_no_pcm, Ordering::Relaxed);
        stats
            .voices_rejected_no_voice
            .store(mix.rejected_no_voice, Ordering::Relaxed);
        stats.voices_deduped.store(mix.deduped, Ordering::Relaxed);
        stats.voices_stolen.store(mix.stolen, Ordering::Relaxed);
        stats
            .voices_late_starts
            .store(mix.late_starts, Ordering::Relaxed);
        stats.backlog.store(mix.backlog as u64, Ordering::Relaxed);
        stats
            .long_active
            .store(mix.long_active as u64, Ordering::Relaxed);
        stats.voices_deferred.store(mix.deferred, Ordering::Relaxed);
        stats
            .pending_peak
            .store(mix.pending_peak as u64, Ordering::Relaxed);
        stats
            .pending_overflow
            .store(mix.pending_overflow, Ordering::Relaxed);
        // one increment per block: its old value tells whether this is the first
        // measured block, which must be stored rather than compared against the
        // `0` a default-initialised counter starts from
        stats
            .last_reject_sound_id
            .store(mix.last_reject_sound_id, Ordering::Relaxed);
        stats
            .last_reject_event_id
            .store(mix.last_reject_event_id, Ordering::Relaxed);
        stats
            .last_reject_frame
            .store(mix.last_reject_frame, Ordering::Relaxed);
        stats
            .last_reject_long
            .store(u64::from(mix.last_reject_long), Ordering::Relaxed);
        stats
            .last_reject_active
            .store(mix.last_reject_active as u64, Ordering::Relaxed);
        stats
            .last_reject_free
            .store(mix.last_reject_free as u64, Ordering::Relaxed);
        stats
            .last_cut_sound_id
            .store(mix.last_cut_sound_id, Ordering::Relaxed);
        stats
            .last_cut_event_id
            .store(mix.last_cut_event_id, Ordering::Relaxed);
        stats
            .last_cut_frame
            .store(mix.last_cut_frame, Ordering::Relaxed);
        let block_index = stats.mix_blocks.fetch_add(1, Ordering::Relaxed);
        stats
            .mix_block_frames
            .fetch_add(free as u64, Ordering::Relaxed);
        if block_index == 0 {
            stats.mix_block_min.store(free as u64, Ordering::Relaxed);
        } else {
            stats
                .mix_block_min
                .fetch_min(free as u64, Ordering::Relaxed);
        }
        stats
            .mix_block_max
            .fetch_max(free as u64, Ordering::Relaxed);
        stats
            .mix_block_peak
            .store(mix.last_block_peak_in.to_bits() as u64, Ordering::Relaxed);
        stats
            .mix_block_peak_out
            .store(mix.last_block_peak_out.to_bits() as u64, Ordering::Relaxed);
        stats
            .clipped_samples
            .store(mix.clipped_samples, Ordering::Relaxed);
        write_block(buf, out, &info);
        if let Err(e) = unsafe { render.ReleaseBuffer(free, 0) } {
            failure = Some(format!("ReleaseBuffer: {e}"));
            break;
        }
        stats
            .frames_submitted
            .fetch_add(free as u64, Ordering::Relaxed);
        stats
            .busy_us
            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    unsafe {
        let _ = client.Stop();
    }
    if let Ok(h) = mmcss {
        let _ = unsafe { AvRevertMmThreadCharacteristics(h) };
    }
    // the event handle is closed by `EventHandle`'s drop here
    match failure {
        Some(msg) => StreamEnd::Failed(msg),
        None => StreamEnd::Stopped,
    }
}

/// Convert interleaved f32 into whatever the endpoint mix format expects.
fn write_block(dst: *mut u8, src: &[f32], info: &StreamInfo) {
    unsafe {
        match (info.is_float, info.bits_per_sample, info.is_pcm) {
            (true, 32, _) => {
                let out = std::slice::from_raw_parts_mut(dst as *mut f32, src.len());
                out.copy_from_slice(src);
            }
            (false, 16, _) => {
                let out = std::slice::from_raw_parts_mut(dst as *mut i16, src.len());
                for (o, s) in out.iter_mut().zip(src) {
                    *o = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                }
            }
            (false, 32, _) => {
                let out = std::slice::from_raw_parts_mut(dst as *mut i32, src.len());
                for (o, s) in out.iter_mut().zip(src) {
                    *o = (s.clamp(-1.0, 1.0) * i32::MAX as f32) as i32;
                }
            }
            // unknown layout: silence is always safe
            _ => std::ptr::write_bytes(dst, 0, src.len() * 4),
        }
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records whether its destructor ran on a thread other than its owner's.
    struct Probe {
        owner: std::thread::ThreadId,
        dropped_elsewhere: Arc<AtomicBool>,
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            if std::thread::current().id() != self.owner {
                self.dropped_elsewhere.store(true, Ordering::SeqCst);
            }
        }
    }

    /// A worker that fails before reporting (COM init, `open_default`,
    /// `IAudioClient::Start`) must be joined before `spawn` returns, so the
    /// caller still owns the table while the worker's clone dies.
    #[test]
    fn a_reported_start_failure_joins_the_worker_first() {
        let dropped_elsewhere = Arc::new(AtomicBool::new(false));
        let probe = Arc::new(Probe {
            owner: std::thread::current().id(),
            dropped_elsewhere: Arc::clone(&dropped_elsewhere),
        });
        let weak = Arc::downgrade(&probe);

        let owned = Arc::clone(&probe);
        let result = start_worker::<(), _>("bmsnt-test-fail", move |tx| {
            // the worker holds its own clone, like `run_loop`'s `&table`
            let _ = Arc::strong_count(&owned);
            let _ = tx.send(Err(anyhow!("open_default: no endpoint")));
            drop(owned);
        });

        let err = result.expect_err("the failure must be reported");
        assert!(
            err.to_string().contains("open_default"),
            "the worker's own error must be passed through, got: {err}"
        );
        assert_eq!(
            weak.strong_count(),
            1,
            "the worker was joined, only the local reference remains"
        );
        assert!(
            !dropped_elsewhere.load(Ordering::Acquire),
            "nothing may be released on the worker thread"
        );
    }

    /// A worker that panics before reporting anything must also be joined.
    #[test]
    fn a_worker_that_panics_before_reporting_is_joined_first() {
        let dropped_elsewhere = Arc::new(AtomicBool::new(false));
        let probe = Arc::new(Probe {
            owner: std::thread::current().id(),
            dropped_elsewhere: Arc::clone(&dropped_elsewhere),
        });
        let weak = Arc::downgrade(&probe);

        let owned = Arc::clone(&probe);
        let result = start_worker::<(), _>("bmsnt-test-panic", move |_tx| {
            let _ = Arc::strong_count(&owned);
            panic!("device init blew up");
        });

        let err = result.expect_err("the panic must surface as an error");
        assert!(
            err.to_string().contains("panicked before reporting"),
            "got: {err}"
        );
        assert_eq!(weak.strong_count(), 1, "the panicking worker was joined");
        assert!(
            !dropped_elsewhere.load(Ordering::Acquire),
            "nothing may be released on the worker thread"
        );
    }

    /// A worker that exits without reporting (channel closed) is joined too.
    #[test]
    fn a_worker_that_exits_without_reporting_is_joined_first() {
        let dropped_elsewhere = Arc::new(AtomicBool::new(false));
        let probe = Arc::new(Probe {
            owner: std::thread::current().id(),
            dropped_elsewhere: Arc::clone(&dropped_elsewhere),
        });
        let weak = Arc::downgrade(&probe);

        let owned = Arc::clone(&probe);
        let result = start_worker::<(), _>("bmsnt-test-silent", move |tx| {
            let _ = Arc::strong_count(&owned);
            drop(tx); // closes the channel without sending anything
            drop(owned);
        });

        let err = result.expect_err("a silent worker is an error");
        assert!(
            err.to_string().contains("stopped before reporting"),
            "got: {err}"
        );
        assert_eq!(weak.strong_count(), 1, "the silent worker was joined");
        assert!(
            !dropped_elsewhere.load(Ordering::Acquire),
            "nothing may be released on the worker thread"
        );
    }

    /// The contract `Stream::spawn(&Arc<PcmTable>)` rests on: the caller keeps
    /// its own reference and only a clone goes to the worker, so a failed start
    /// leaves the table — and every buffer in it — owned by the caller.
    #[test]
    fn a_failed_start_releases_the_table_on_the_calling_thread() {
        use super::super::pcm::{Pcm, PcmTable};

        let table = PcmTable::with_capacity(4);
        let pcm = Pcm::constant(0.1, 8, 48_000);
        table.insert(Arc::clone(&pcm)).expect("slot");
        assert_eq!(Arc::strong_count(&pcm), 2, "local + table");

        // exactly what `spawn` does with a borrowed table
        let worker_table = Arc::clone(&table);
        let result = start_worker::<(), _>("bmsnt-test-table", move |tx| {
            let _ = worker_table.len();
            let _ = tx.send(Err(anyhow!("open_default: no endpoint")));
        });

        assert!(result.is_err(), "the start must fail");
        // the worker is joined by now, so the only owner left is the caller and
        // its buffer is still alive
        assert_eq!(
            Arc::strong_count(&pcm),
            2,
            "the table must still be owned by the caller"
        );

        let key = table.test_id();
        drop(table);
        assert_eq!(
            Arc::strong_count(&pcm),
            1,
            "the table and its buffers are released"
        );
        assert_eq!(
            super::super::pcm::drop_log::thread_that_dropped(key),
            Some(std::thread::current().id()),
            "the destructor must run on the calling thread, not the worker"
        );
    }

    /// End to end through the real start-up path: `spawn_with` with an opener
    /// that always fails. The worker reports, `start_worker` joins it, `spawn`
    /// returns `Err` — and the table is still owned here, then destroyed here.
    #[test]
    fn a_real_failed_spawn_returns_after_joining_and_releases_the_table_here() {
        use super::super::pcm::{Pcm, PcmTable};

        let (_, consumer) = super::super::queue::channel();
        let (_, stop_consumer) = super::super::queue::control_channel();
        let table = PcmTable::with_capacity(4);
        let pcm = Pcm::constant(0.1, 8, 48_000);
        table.insert(Arc::clone(&pcm)).expect("slot");
        assert_eq!(Arc::strong_count(&pcm), 2, "local + table");

        let key = table.test_id();
        let err = match Stream::spawn_with(consumer, stop_consumer, &table, || {
            Err(anyhow!("open_default: no endpoint"))
        }) {
            Ok(_) => panic!("the injected opener always fails"),
            Err(e) => e,
        };

        if std::env::var("BMSNT_DEBUG_SPAWN").is_ok() {
            eprintln!("failed spawn error: {err:#}");
        }
        assert_eq!(
            Arc::strong_count(&pcm),
            2,
            "the worker is gone and the table is still owned here"
        );

        drop(table);
        assert_eq!(Arc::strong_count(&pcm), 1, "buffers released once");
        assert_eq!(
            super::super::pcm::drop_log::thread_that_dropped(key),
            Some(std::thread::current().id()),
            "released on the calling thread, never on the audio worker"
        );
    }

    /// `IAudioClient::Start` failures are reported with the HRESULT intact, so a
    /// log line names the reason (device invalidated, not stopped, …).
    #[test]
    fn a_client_start_failure_keeps_its_error_text() {
        use windows::core::HRESULT;

        // AUDCLNT_E_DEVICE_INVALIDATED
        let error = windows::core::Error::from_hresult(HRESULT(0x8889_0004u32 as i32));
        let message = start_failure(error).to_string();
        assert!(
            message.starts_with("IAudioClient::Start:"),
            "got: {message}"
        );
        assert!(
            message.contains("88890004"),
            "the HRESULT must survive: {message}"
        );
    }

    /// The success path hands back a live handle and the value it reported.
    #[test]
    fn a_successful_start_keeps_the_worker_running() {
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);

        let (handle, reported) = start_worker("bmsnt-test-ok", move |tx| {
            let _ = tx.send(Ok(7u32));
            while !thread_stop.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
        })
        .expect("worker reported success");

        assert_eq!(reported, 7);
        // the handle is live: stopping it and joining must work
        stop.store(true, Ordering::Release);
        handle.join().expect("worker joined");
    }
}
