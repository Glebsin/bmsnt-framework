//! Audio subsystem: WASAPI shared-mode output with an event-driven mixer
//! thread, plus sample decoding (symphonia) and the PCM table everything blocks
//! read from.

#[path = "cache.rs"]
pub mod cache;
#[path = "decode.rs"]
pub mod decode;
#[path = "device.rs"]
pub mod device;
#[path = "feeder.rs"]
pub mod feeder;
#[path = "mixer.rs"]
pub mod mixer;
#[path = "pcm.rs"]
pub mod pcm;
#[path = "playback.rs"]
pub mod playback;
#[path = "Probe/mod.rs"]
pub mod probe;
#[path = "queue.rs"]
pub mod queue;
#[path = "render.rs"]
pub mod render;
#[path = "stream.rs"]
pub mod stream;

/// Everything M1 collects about the output path, for the log.
#[derive(Debug, Clone)]
pub struct StreamInfo {
    pub endpoint_id: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub is_float: bool,
    pub is_pcm: bool,
    pub block_align: u16,
    /// period the engine actually uses (`GetBufferSize` in shared event mode)
    pub buffer_frames: u32,
    pub period_frames: u32,
    pub default_period_frames: u32,
    pub fundamental_period_frames: u32,
    pub min_period_frames: u32,
    pub max_period_frames: u32,
    /// `IAudioClient::GetStreamLatency`, 100 ns units
    pub stream_latency_hns: i64,
}

use std::sync::Arc;

/// The output thread together with the sample table it reads, in an order that
/// carries the teardown guarantee.
///
/// The audio thread holds its own `Arc<T>`, so *which* reference is the last one
/// decides where `T::drop` runs. Fields drop in declaration order and
/// [`Drop`] here takes the worker first: the thread is stopped and joined while
/// `value` still holds a reference, so the thread's clone can never be the last
/// one and `T::drop` always runs on the thread that owns this struct — never on
/// the audio thread. Reordering these two fields brings back exactly the bug
/// where every PCM buffer is freed inside the audio thread's exit.
struct JoinFirst<W, T> {
    worker: Option<W>,
    value: Arc<T>,
}

impl<W, T> JoinFirst<W, T> {
    fn new(worker: W, value: Arc<T>) -> Self {
        Self {
            worker: Some(worker),
            value,
        }
    }
}

impl<W, T> Drop for JoinFirst<W, T> {
    fn drop(&mut self) {
        // stops and joins the output thread while `value` is still alive
        self.worker.take();
    }
}

/// Game-thread handle for the audio device: owns the producing end of the
/// command ring and the output stream. Every method here is non-blocking.
///
/// The engine holds the ring's [`Producer`](queue::Producer), which is
/// move-only and `!Sync`, so an `Engine` cannot be shared between threads: the
/// SPSC ring can never acquire a second producer by accident.
pub struct Engine {
    producer: queue::Producer,
    control: queue::StopProducer,
    /// stream and table together, so `drop(engine)` without `shutdown` still
    /// joins the audio thread before the table is released
    output: JoinFirst<stream::Stream, pcm::PcmTable>,
    pub info: StreamInfo,
    /// samples rejected because the table ran out of slots
    pub dropped_pcm: std::sync::atomic::AtomicU64,
}

/// Why a playback request could not be queued. Defined next to the ring that
/// enforces the limits, re-exported here so callers only need `audio`.
pub use queue::PlayError;

/// PCM table capacity: enough for a full BMS keysound set plus UI sounds.
pub const PCM_TABLE_CAPACITY: usize = 65_536;

impl Engine {
    pub fn start() -> anyhow::Result<Self> {
        let (producer, consumer) = queue::channel();
        let (stop_producer, stop_consumer) = queue::control_channel();
        let table = pcm::PcmTable::with_capacity(PCM_TABLE_CAPACITY);
        // `table` stays owned here until `spawn` returns; the stream only clones it
        let (stream, info) = stream::Stream::spawn(consumer, stop_consumer, &table)?;
        Ok(Self {
            producer,
            control: stop_producer,
            output: JoinFirst::new(stream, table),
            info,
            dropped_pcm: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Register a sample buffer and queue one playback instance. The engine
    /// keeps the buffer alive; the mixer only ever borrows it.
    ///
    /// Either the whole request is accepted — PCM published *and* command
    /// queued, in that order — or nothing happens at all: a full ring is
    /// refused before a table slot is reserved, so retrying on a later frame
    /// never leaks slots.
    #[allow(clippy::too_many_arguments)]
    pub fn play(
        &mut self,
        sound_id: u64,
        event_id: u64,
        class: queue::Class,
        gain: f32,
        pcm: Arc<pcm::Pcm>,
        at_frame: Option<u64>,
        from_frame: u64,
        until_frame: Option<u64>,
    ) -> Result<(), PlayError> {
        let cmd = queue::StartCmd {
            sound_id,
            event_id,
            class,
            gain,
            pcm: pcm::PcmRef(0),
            at_frame,
            from_frame,
            until_frame,
            // a direct call has no chart event behind it
            source_order: queue::SOURCE_ORDER_NONE,
        };
        match self.producer.push_start(&self.output.value, pcm, cmd) {
            Ok(_) => Ok(()),
            Err(PlayError::NoPcmSlot) => {
                self.dropped_pcm
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Err(PlayError::NoPcmSlot)
            }
            Err(e) => Err(e),
        }
    }

    /// Queue one playback instance for a sample that is already in the table —
    /// the path live playback uses, where `SoundCache` decoded and published it
    /// long ago. No slot is reserved and nothing is decoded here.
    #[allow(clippy::too_many_arguments)]
    pub fn play_ref(
        &mut self,
        sound_id: u64,
        event_id: u64,
        class: queue::Class,
        gain: f32,
        pcm: pcm::PcmRef,
        at_frame: Option<u64>,
        from_frame: u64,
        until_frame: Option<u64>,
        source_order: u64,
    ) -> Result<(), PlayError> {
        let cmd = queue::StartCmd {
            sound_id,
            event_id,
            class,
            gain,
            pcm,
            at_frame,
            from_frame,
            until_frame,
            source_order,
        };
        self.producer.push_start_ref(cmd)
    }

    /// The sample table, so a loader can publish decoded buffers into the same
    /// table the mixer reads.
    pub fn table(&self) -> &pcm::PcmTable {
        &self.output.value
    }

    /// A second handle to that table: the feeder thread owns the engine, while
    /// the game thread still decodes samples into the shared table.
    pub fn table_arc(&self) -> Arc<pcm::PcmTable> {
        Arc::clone(&self.output.value)
    }

    /// Silence everything queued so far, in command order (see
    /// [`queue::Producer::push_silence`]). Used by the transport as a pause
    /// barrier: commands queued after it are unaffected.
    pub fn silence_ordered(&mut self) -> Result<(), PlayError> {
        self.producer.push_silence(0)
    }

    /// Commands still queued on the game-thread side, for diagnostics.
    pub fn queue_pending(&self) -> usize {
        self.producer.pending()
    }

    /// Stop every voice of this sound. Idempotent and never lost: it uses the
    /// stop ring, not the command ring. `false` only when all 64 pending-stop
    /// entries are still queued — retry on a later frame.
    pub fn stop(&mut self, sound_id: u64) -> bool {
        self.control.request_stop(sound_id)
    }

    /// Stop everything. Idempotent and never lost.
    pub fn stop_all(&mut self) {
        self.control.request_stop_all();
    }

    pub fn stats(&self) -> Option<Arc<stream::Stats>> {
        self.output.worker.as_ref().map(|s| s.stats())
    }

    pub fn shutdown(mut self) -> stream::StreamEnd {
        match self.output.worker.take() {
            Some(s) => s.shutdown(),
            None => stream::StreamEnd::Stopped,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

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

    /// Stand-in for the audio thread: holds its own clone of the shared value
    /// and joins on drop, exactly like `stream::Stream`.
    struct Worker {
        handle: Option<std::thread::JoinHandle<()>>,
        stop: Arc<AtomicBool>,
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[test]
    fn the_worker_is_joined_before_the_last_reference_is_released() {
        let stop = Arc::new(AtomicBool::new(false));
        let exited = Arc::new(AtomicBool::new(false));
        let dropped_elsewhere = Arc::new(AtomicBool::new(false));

        let probe = Arc::new(Probe {
            owner: std::thread::current().id(),
            dropped_elsewhere: Arc::clone(&dropped_elsewhere),
        });
        let weak = Arc::downgrade(&probe);

        let (thread_stop, thread_exited) = (Arc::clone(&stop), Arc::clone(&exited));
        let owned = Arc::clone(&probe);
        let handle = std::thread::spawn(move || {
            while !thread_stop.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            thread_exited.store(true, Ordering::Release);
            drop(owned);
        });

        let pair = JoinFirst::new(
            Worker {
                handle: Some(handle),
                stop,
            },
            Arc::clone(&probe),
        );
        // from here the value is owned only by the pair and the worker, which
        // is exactly the real situation: engine + audio thread
        drop(probe);
        assert_eq!(weak.strong_count(), 2, "pair + worker");

        drop(pair);

        assert!(
            exited.load(Ordering::Acquire),
            "dropping the pair must stop and join the worker"
        );
        assert_eq!(weak.strong_count(), 0, "the shared value was released");
        assert!(
            !dropped_elsewhere.load(Ordering::Acquire),
            "the shared value must not be dropped on the worker thread"
        );
    }
}
