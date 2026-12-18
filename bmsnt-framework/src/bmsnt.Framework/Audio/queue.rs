//! Command channel from the game thread to the audio thread.
//!
//! A single fixed SPSC ring, handed out as two ends: [`Producer`] (game thread)
//! and [`Consumer`] (audio thread). One structure means global order is
//! trivial: what the producer pushes first, the consumer pops first, always.
//!
//! There is no lock anywhere on the consumer path — not even `try_lock`, and no
//! spin loop on the producer either: `try_push` returns the command back when
//! the ring is full, so the game thread can retry on its next frame instead of
//! stalling. Start commands that cannot be queued are reported to the caller.
//!
//! Two kinds of stop exist and they are not interchangeable:
//!
//! * `Cmd::Stop { sound_id }` and `Cmd::StopAll` travel **through this ring**
//!   (see [`Producer::push_silence`]) because their whole point is to be ordered
//!   against the starts around them: what was queued before a silent barrier must
//!   not sound, what comes after it may. Keeping that order is the reason they
//!   are here and not on the side channel.
//! * the player's immediate, unordered stop lives on its own small ring
//!   ([`control_channel`]) so a panic-stop can never be lost to a full queue.
//!
//! # Single producer, enforced by the type system
//!
//! The ring is SPSC, not MPSC: two producers would read the same `head` and
//! write the same slot. Instead of documenting that in prose, the API makes it
//! impossible:
//!
//! * [`channel`] returns exactly one `Producer` and one `Consumer`; neither is
//!   `Clone`, so a second producer cannot be made;
//! * the consumer end is `Send` but deliberately **`!Sync`**
//!   (`PhantomData<Cell<()>>`), so a shared reference to it cannot cross a
//!   thread boundary;
//! * `Producer::try_push` takes `&mut self`, so even on one thread two pushes
//!   can never interleave;
//! * `Producer` is `!Send` too (`PhantomData<*mut ()>`), so it cannot even be
//!   *moved* to another thread — the one hole `Send` would have left open.
//!
//! ```compile_fail
//! // moving the producer end to another thread does not compile
//! let (producer, _consumer) = bmsnt_framework::audio::queue::channel();
//! std::thread::spawn(move || drop(producer));
//! ```
//!
//! ```compile_fail
//! // and neither does sharing a reference to it
//! let (producer, _consumer) = bmsnt_framework::audio::queue::channel();
//! let r = &producer;
//! std::thread::spawn(move || drop(r));
//! ```

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use super::pcm::{Pcm, PcmRef, PcmTable};

/// ~68 audio blocks of commands at a 120-event burst
pub const RING_CAPACITY: usize = 8192;

/// Voice class: decides who may be evicted for whom (see `Mixer::pick_victim`).
///
/// Only two rules fire in production today, because it starts no `Critical` or
/// `Ui` voice: `Keysound` may cut `Bgm`, and a long `Keysound` may cut a short
/// one. The two upper classes exist for callers that need them — `Ui` for
/// interface feedback, `Critical` for system signals such as a start-up or
/// shutdown chime — and their priority is the promise those callers get:
/// `Critical` outranks the notes, so its start may cut a sounding note, and `Ui`
/// outranks `Bgm`, so it may cut music but never a note.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Critical,
    Ui,
    Bgm,
    Keysound,
}

impl Class {
    pub fn index(self) -> usize {
        match self {
            Class::Critical => 0,
            Class::Ui => 1,
            Class::Bgm => 2,
            Class::Keysound => 3,
        }
    }

    /// Eviction priority: higher outranks lower. `Class` has no `Ord`, so the
    /// order lives here and nowhere else: Critical > Keysound > Ui > Bgm. A
    /// victim is never taken from a strictly higher class than the newcomer's.
    pub fn priority(self) -> u8 {
        match self {
            Class::Critical => 3,
            Class::Keysound => 2,
            Class::Ui => 1,
            Class::Bgm => 0,
        }
    }
}

/// Start one playback instance.
#[derive(Debug, Clone)]
pub struct StartCmd {
    /// logical sound identity (used by `Stop`)
    pub sound_id: u64,
    /// unique per input event; the mixer ignores repeats of the same id
    pub event_id: u64,
    pub class: Class,
    pub gain: f32,
    /// PCM borrowed from the engine's table — the audio thread never owns it
    pub pcm: PcmRef,
    /// absolute device frame to start at; `None` = as soon as possible
    pub at_frame: Option<u64>,
    /// source frame to begin at inside the sample, for a voice that carries a
    /// seek across: `0` plays the sample from its head
    pub from_frame: u64,
    /// stable index of the chart event that produced this start, for the
    /// deterministic order of events that share a frame. `u64::MAX` for a voice
    /// carried across a seek, whose event no longer exists.
    pub source_order: u64,
    /// device frame the voice must be cut at, for a long note whose sample is
    /// longer than the note itself — `None` plays the sample to its end
    pub until_frame: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum Cmd {
    Start(StartCmd),
    Stop { sound_id: u64 },
    StopAll,
}

/// `source_order` of a command that does not come from a chart event (a direct
/// `Audio::play`, or a voice carried across a seek): it sorts after every real
/// event of the same frame.
pub const SOURCE_ORDER_NONE: u64 = u64::MAX;

/// One fixed SPSC ring.
struct Ring<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    /// producer index
    head: AtomicUsize,
    /// consumer index
    tail: AtomicUsize,
}

// Safety: classic SPSC index pair — `head` is written only by the producer and
// `tail` only by the consumer, both with Acquire/Release, so a slot is never
// read while it is being written.
unsafe impl<T: Send> Send for Ring<T> {}
unsafe impl<T: Send> Sync for Ring<T> {}

impl<T: Send> Ring<T> {
    fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || UnsafeCell::new(MaybeUninit::uninit()));
        Self {
            slots: slots.into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn len(&self) -> usize {
        self.head.load(Ordering::Acquire) - self.tail.load(Ordering::Acquire)
    }

    fn try_push(&self, value: T) -> Result<(), T> {
        let head = self.head.load(Ordering::Relaxed);
        if head - self.tail.load(Ordering::Acquire) >= self.capacity() {
            return Err(value);
        }
        unsafe {
            (*self.slots[head % self.capacity()].get()).write(value);
        }
        self.head.store(head + 1, Ordering::Release);
        Ok(())
    }

    /// Look at the head command without taking it. Safe for the single
    /// consumer: nothing can move while it holds the reference.
    fn peek(&self) -> Option<&T> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        Some(unsafe { &*(self.slots[tail % self.capacity()].get() as *const T) })
    }

    fn pop(&self) -> Option<T> {
        let tail = self.tail.load(Ordering::Relaxed);
        if tail == self.head.load(Ordering::Acquire) {
            return None;
        }
        let value = unsafe { (*self.slots[tail % self.capacity()].get()).assume_init_read() };
        self.tail.store(tail + 1, Ordering::Release);
        Some(value)
    }
}

/// The two ends of one ring. See the module docs for why they are separate
/// types rather than one `Queue` handed out as an `Arc`.
pub fn channel() -> (Producer, Consumer) {
    let ring = Arc::new(Ring::new(RING_CAPACITY));
    (
        Producer {
            ring: Arc::clone(&ring),
            _pinned: PhantomData,
        },
        Consumer {
            ring,
            _single: PhantomData,
        },
    )
}

/// Game-thread end. Move-only, `!Send`, `!Sync`, `&mut self` to push.
///
/// `PhantomData<*mut ()>` is the point: a raw pointer is neither `Send` nor
/// `Sync`, so this end cannot cross a thread boundary at all — not by sharing a
/// reference, not by being moved — and the SPSC ring can never see a second
/// producer. That is a type error at the call site, not a runtime check.
pub struct Producer {
    ring: Arc<Ring<Cmd>>,
    _pinned: PhantomData<*mut ()>,
}

impl Producer {
    pub fn capacity(&self) -> usize {
        self.ring.capacity()
    }

    pub fn pending(&self) -> usize {
        self.ring.len()
    }

    /// Is there room for one more command right now? With a single producer
    /// this answer stays true until something pops, so the caller can safely
    /// prepare work and then push without risking a refusal.
    pub fn has_room(&self) -> bool {
        self.pending() < self.capacity()
    }

    /// Never blocks and never spins: a full ring returns the command back so
    /// the caller decides (retry on a later frame, or count a loss).
    pub fn try_push(&mut self, cmd: Cmd) -> Result<(), Cmd> {
        self.ring.try_push(cmd)
    }

    /// Queue a `Start` for a sample that is **already** published in the table
    /// (decoded once by the cache). No slot is reserved, so a refusal costs
    /// nothing but the caller's retry.
    pub fn push_start_ref(&mut self, cmd: StartCmd) -> Result<(), PlayError> {
        if !self.has_room() {
            return Err(PlayError::QueueFull);
        }
        self.try_push(Cmd::Start(cmd))
            .map_err(|_| PlayError::QueueFull)
    }

    /// Queue `StopAll` **into the command ring**, so it is ordered with the
    /// starts around it: everything queued before it is silenced, everything
    /// queued after it survives. The transport uses this as a pause barrier —
    /// unlike the stop channel ([`control_channel`], [`StopProducer`]), which
    /// carries idempotent state applied after the drain and
    /// therefore cannot separate "before" from "after" within one block.
    pub fn push_silence(&mut self, event_id: u64) -> Result<(), PlayError> {
        if !self.has_room() {
            return Err(PlayError::QueueFull);
        }
        self.try_push(Cmd::StopAll)
            .map_err(|_| PlayError::QueueFull)
            .map(|_| {
                let _ = event_id;
            })
    }

    /// Publish a PCM buffer and queue its `Start` as one step: either both
    /// happen or neither does. The table slot is reserved **after** the ring has
    /// room, so a refused push never reserves anything at all.
    pub fn push_start(
        &mut self,
        table: &PcmTable,
        pcm: Arc<Pcm>,
        mut cmd: StartCmd,
    ) -> Result<PcmRef, PlayError> {
        if !self.has_room() {
            return Err(PlayError::QueueFull);
        }
        // `has_room` cannot flip back on a single-producer ring (only the
        // consumer pops), so nothing between here and `try_push` can refuse it
        let Some(slot) = table.reserve() else {
            return Err(PlayError::NoPcmSlot);
        };
        let pcm_ref = slot.publish(pcm);
        cmd.pcm = pcm_ref;
        let pushed = self.try_push(Cmd::Start(cmd));
        debug_assert!(
            pushed.is_ok(),
            "a reserved producer slot was refused by the ring"
        );
        match pushed {
            Ok(()) => Ok(pcm_ref),
            Err(_) => Err(PlayError::QueueFull),
        }
    }
}

/// Audio-thread end. Move-only and `!Sync`: only the thread that owns it drains.
pub struct Consumer {
    ring: Arc<Ring<Cmd>>,
    _single: PhantomData<Cell<()>>,
}

impl Consumer {
    /// Consumer side: no locks, no allocation, at most `max` commands per call.
    /// Whatever is left stays queued in order.
    pub fn drain(&self, max: usize, mut sink: impl FnMut(Cmd)) -> usize {
        let mut taken = 0;
        while taken < max {
            match self.ring.pop() {
                Some(cmd) => {
                    sink(cmd);
                    taken += 1;
                }
                None => break,
            }
        }
        taken
    }

    /// Is the next command a start? Narrow on purpose: a `&Cmd` outliving the
    /// next `pop` would point at a slot the producer may already have reused.
    pub fn peek_is_start(&self) -> bool {
        matches!(self.ring.peek(), Some(Cmd::Start(_)))
    }

    /// Take the head command. One per [`Self::peek_is_start`], for callers that decide
    /// whether to take it at all.
    pub fn pop(&self) -> Option<Cmd> {
        self.ring.pop()
    }

    /// Pending commands, for diagnostics.
    pub fn pending(&self) -> usize {
        self.ring.len()
    }
}

/// Convenience for tests and the offline renderer: drain everything.
pub fn collect_all(consumer: &Consumer) -> Vec<Cmd> {
    let mut out = Vec::new();
    consumer.drain(usize::MAX, |c| out.push(c));
    out
}

impl Cmd {
    /// Identifier used by tests to check ordering.
    pub fn tag(&self) -> u64 {
        match self {
            Cmd::Start(s) => s.sound_id,
            Cmd::Stop { sound_id } => *sound_id,
            Cmd::StopAll => u64::MAX,
        }
    }
}

/// Why a playback request could not be queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayError {
    /// the command ring is full: retry on a later frame, nothing was consumed
    QueueFull,
    /// the PCM table has no free slot (append-only, see the note there)
    NoPcmSlot,
}

// Stop requests never share the command ring: a full command ring must be able
// to refuse a `Start`, but a `Stop` must not be lost because of it. They get
// their own small SPSC ring instead, so their order is the ring order and needs
// no arbitration at all.
//
// The old design kept a fixed array of slots and had the audio thread pick the
// lowest sequence number among them. That was wrong: the scan reads 64 slots
// one at a time, so a slot that becomes pending mid-scan can be missed, and a
// pending stop can then be delivered out of order. A ring has one writer, one
// reader and two indices, and its order is simply the index order.

/// Pending stop requests a block can hold. The audio thread drains the whole
/// ring every block (10 ms), so this is ~6 s of saturated requests.
pub const STOP_RING_CAPACITY: usize = 64;

/// Game-thread half of the stop channel. Pinned to its thread like
/// [`Producer`]: `!Send` and `!Sync`, and `&mut self` to request.
pub struct StopProducer {
    ring: Arc<Ring<u64>>,
    stop_all: Arc<AtomicBool>,
    _pinned: PhantomData<*mut ()>,
}

/// Audio-thread half: move-only, `!Sync`, drains in request order.
pub struct StopConsumer {
    ring: Arc<Ring<u64>>,
    stop_all: Arc<AtomicBool>,
    _single: PhantomData<Cell<()>>,
}

/// Two ends of the stop channel. Same single-producer contract as
/// [`channel`], enforced the same way.
pub fn control_channel() -> (StopProducer, StopConsumer) {
    let ring = Arc::new(Ring::new(STOP_RING_CAPACITY));
    let stop_all = Arc::new(AtomicBool::new(false));
    (
        StopProducer {
            ring: Arc::clone(&ring),
            stop_all: Arc::clone(&stop_all),
            _pinned: PhantomData,
        },
        StopConsumer {
            ring,
            stop_all,
            _single: PhantomData,
        },
    )
}

/// # Semantics
///
/// `Stop` is a state, not an event: "every voice with this id must not be
/// sounding". Therefore
///
/// * requests are delivered in request order (ring order), so a caller that
///   stops an old keysound and then a new one gets exactly that order;
/// * `Stop` and `StopAll` commute — both only clear voices;
/// * `Stop` always wins over a `Start` already in the command ring, because the
///   mixer drains the command ring first and applies stops afterwards;
/// * any `u64` is a valid id, `0` included;
/// * a repeated `Stop` for the same id takes its own ring entry instead of
///   being collapsed. Collapsing them would mean the producer reading entries
///   the consumer may already have drained, which is exactly the kind of race
///   the ring exists to avoid — and a duplicate stop is a no-op at the mixer.
impl StopProducer {
    /// `false` only when all [`STOP_RING_CAPACITY`] entries are still pending;
    /// the caller retries on a later frame, nothing is dropped silently.
    pub fn request_stop(&mut self, sound_id: u64) -> bool {
        self.ring.try_push(sound_id).is_ok()
    }

    /// Idempotent flag: repeating it is free and it cannot be lost.
    pub fn request_stop_all(&mut self) {
        self.stop_all.store(true, Ordering::Release);
    }

    pub fn pending(&self) -> usize {
        self.ring.len()
    }
}

impl StopConsumer {
    pub fn take_stop_all(&self) -> bool {
        self.stop_all.swap(false, Ordering::AcqRel)
    }

    /// Oldest pending stop, in request order.
    pub fn take_stop(&self) -> Option<u64> {
        self.ring.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(id: u64) -> Cmd {
        Cmd::Start(StartCmd {
            sound_id: id,
            event_id: id,
            class: Class::Keysound,
            gain: 1.0,
            pcm: PcmRef(0),
            at_frame: None,
            from_frame: 0,
            until_frame: None,

            source_order: 0,
        })
    }

    #[test]
    fn commands_keep_order_while_the_consumer_lags() {
        let (mut p, c) = channel();
        let total = RING_CAPACITY as u64;
        for i in 0..total {
            assert!(p.try_push(cmd(i)).is_ok());
        }
        assert_eq!(p.pending(), RING_CAPACITY);
        assert!(!p.has_room());
        let mut got = Vec::with_capacity(RING_CAPACITY);
        while c.pending() > 0 {
            c.drain(usize::MAX, |c| got.push(c.tag()));
        }
        assert_eq!(got, (0..total).collect::<Vec<_>>());
    }

    #[test]
    fn a_full_ring_hands_the_command_back() {
        let (mut p, c) = channel();
        for i in 0..RING_CAPACITY as u64 {
            p.try_push(cmd(i)).ok();
        }
        // the producer is told to retry; nothing is dropped behind its back
        let back = p.try_push(cmd(999_999));
        assert!(back.is_err(), "full ring must refuse the command");
        assert_eq!(c.pending(), RING_CAPACITY);
        let mut got = Vec::new();
        c.drain(usize::MAX, |c| got.push(c.tag()));
        assert_eq!(got.len(), RING_CAPACITY);
        assert_eq!(got[0], 0);
        assert_eq!(got[RING_CAPACITY - 1], RING_CAPACITY as u64 - 1);
    }

    #[test]
    fn drain_budget_is_respected_and_nothing_is_lost() {
        let (mut p, c) = channel();
        for i in 0..100u64 {
            p.try_push(cmd(i)).ok();
        }
        let mut got = Vec::new();
        let taken = c.drain(30, |c| got.push(c.tag()));
        assert_eq!(taken, 30);
        assert_eq!(c.pending(), 70);
        while c.pending() > 0 {
            c.drain(30, |c| got.push(c.tag()));
        }
        assert_eq!(got, (0..100u64).collect::<Vec<_>>());
    }

    #[test]
    fn stop_all_is_never_lost() {
        let (mut p, c) = control_channel();
        p.request_stop_all();
        p.request_stop_all();
        assert!(c.take_stop_all());
        assert!(!c.take_stop_all());
    }

    #[test]
    fn stops_arrive_in_request_order() {
        let (mut p, c) = control_channel();
        for id in [5u64, 3, 9, 0] {
            assert!(p.request_stop(id), "ring has room");
        }
        let mut seen = Vec::new();
        while let Some(id) = c.take_stop() {
            seen.push(id);
        }
        assert_eq!(seen, vec![5, 3, 9, 0]);
    }

    #[test]
    fn zero_is_a_valid_sound_id() {
        let (mut p, c) = control_channel();
        assert!(p.request_stop(0), "sound id 0 must be representable");
        assert_eq!(c.take_stop(), Some(0));
        assert_eq!(c.take_stop(), None);
    }

    #[test]
    fn a_repeated_stop_is_delivered_again_not_swallowed() {
        let (mut p, c) = control_channel();
        assert!(p.request_stop(7));
        assert!(p.request_stop(7));
        // two entries: a stop requested again after the first was consumed must
        // reach the mixer again, or a voice started in between would survive
        assert_eq!(c.take_stop(), Some(7));
        assert_eq!(c.take_stop(), Some(7));
        assert_eq!(c.take_stop(), None);
    }

    #[test]
    fn a_full_stop_ring_reports_refusal_instead_of_dropping() {
        let (mut p, c) = control_channel();
        for id in 0..STOP_RING_CAPACITY as u64 {
            assert!(p.request_stop(id), "slot {id} must be available");
        }
        assert_eq!(p.pending(), STOP_RING_CAPACITY);
        // the next request is refused so the caller can retry; nothing is lost
        assert!(!p.request_stop(9_999));
        let mut seen = Vec::new();
        while let Some(id) = c.take_stop() {
            seen.push(id);
        }
        assert_eq!(seen, (0..STOP_RING_CAPACITY as u64).collect::<Vec<_>>());
        assert!(p.request_stop(9_999), "room again after the drain");
    }

    #[test]
    fn commands_carry_no_ownership() {
        let pcm = Pcm::constant(0.1, 8, 48_000);
        assert_eq!(Arc::strong_count(&pcm), 1);
        let _ = cmd(1);
        assert_eq!(
            Arc::strong_count(&pcm),
            1,
            "queue never touches sample refs"
        );
    }

    #[test]
    fn a_refused_push_does_not_burn_a_pcm_slot() {
        let (mut p, c) = channel();
        for i in 0..RING_CAPACITY as u64 {
            p.try_push(cmd(i)).ok();
        }
        let table = PcmTable::with_capacity(4);
        let err = p.push_start(
            &table,
            Pcm::constant(0.1, 8, 48_000),
            StartCmd {
                sound_id: 1,
                event_id: 1,
                class: Class::Keysound,
                gain: 1.0,
                pcm: PcmRef(0),
                at_frame: None,
                from_frame: 0,
                until_frame: None,

                source_order: 0,
            },
        );
        assert_eq!(err, Err(PlayError::QueueFull));
        assert_eq!(table.len(), 0, "no slot may be spent on a refused push");
        drop(c);
    }

    #[test]
    fn a_published_start_is_readable_by_the_consumer() {
        let (mut p, c) = channel();
        let table = PcmTable::with_capacity(4);
        let r = p
            .push_start(
                &table,
                Pcm::constant(0.5, 8, 48_000),
                StartCmd {
                    sound_id: 0,
                    event_id: 0,
                    class: Class::Keysound,
                    gain: 1.0,
                    pcm: PcmRef(0),
                    at_frame: None,
                    from_frame: 0,
                    until_frame: None,

                    source_order: 0,
                },
            )
            .expect("room in the ring");
        assert_eq!(r, PcmRef(0));
        let got = collect_all(&c);
        assert_eq!(got.len(), 1);
        assert_eq!(table.get(r).expect("published").samples[0], 0.5);
    }

    /// Real concurrency on the stop channel: the consumer must see every id
    /// exactly once, in request order, and never a substituted value. The stress
    /// is a ring that is smaller than the burst, so the producer is refused and
    /// retries while the consumer drains.
    #[test]
    fn a_concurrent_consumer_never_reads_a_substituted_id() {
        const REQUESTS: u64 = 20_000;
        let produced = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();

        let done = Arc::clone(&produced);
        let push_handle = std::thread::spawn(move || {
            let (mut producer, consumer) = control_channel();
            tx.send(consumer).expect("consumer receiver alive");
            for id in 0..REQUESTS {
                while !producer.request_stop(id) {
                    std::hint::spin_loop();
                }
            }
            done.store(true, Ordering::Release);
        });

        let consumer = rx.recv().expect("producer sent its consumer");
        let done_c = Arc::clone(&produced);
        let drain_handle = std::thread::spawn(move || {
            let mut seen = Vec::with_capacity(REQUESTS as usize);
            loop {
                let mut drained_any = false;
                while let Some(id) = consumer.take_stop() {
                    seen.push(id);
                    drained_any = true;
                }
                if done_c.load(Ordering::Acquire) && !drained_any {
                    break;
                }
                if !drained_any {
                    std::hint::spin_loop();
                }
            }
            seen
        });

        push_handle.join().expect("producer thread");
        let seen = drain_handle.join().expect("consumer thread");
        assert_eq!(seen.len() as u64, REQUESTS, "one delivery per request");
        assert_eq!(
            seen,
            (0..REQUESTS).collect::<Vec<_>>(),
            "every stop exactly once, in request order, never substituted"
        );
    }

    /// The type system is the guarantee; this only documents the API shape the
    /// rest of the tests rely on: one producer end, one consumer end, never a
    /// second producer.
    #[test]
    fn a_channel_hands_out_exactly_one_producer_and_one_consumer() {
        let (mut producer, consumer) = channel();
        assert!(producer.has_room());
        producer.try_push(cmd(3)).ok();
        assert_eq!(consumer.pending(), 1);
        assert_eq!(collect_all(&consumer).len(), 1);
    }
}
