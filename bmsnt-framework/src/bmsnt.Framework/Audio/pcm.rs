//! PCM storage.
//!
//! The audio thread must never allocate, and never drop the last reference to a
//! sample buffer. So the mixer does not own `Arc<Pcm>` at all: the engine keeps
//! every buffer alive in a preallocated, append-only table and the mixer only
//! borrows it through a small index ([`PcmRef`]).

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

/// Interleaved f32 PCM at a source sample rate.
#[derive(Debug)]
pub struct Pcm {
    pub samples: Vec<f32>,
    pub channels: u16,
    pub sample_rate: u32,
}

impl Pcm {
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    pub fn constant(value: f32, frames: usize, rate: u32) -> Arc<Self> {
        Arc::new(Self {
            samples: vec![value; frames * 2],
            channels: 2,
            sample_rate: rate,
        })
    }

    pub fn impulse(value: f32, frames: usize, rate: u32) -> Arc<Self> {
        let mut samples = vec![0.0; frames * 2];
        samples[0] = value;
        samples[1] = value;
        Arc::new(Self {
            samples,
            channels: 2,
            sample_rate: rate,
        })
    }

    /// Ramp 0 → 1 over `frames`, for interpolation tests.
    pub fn ramp(frames: usize, rate: u32) -> Arc<Self> {
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = i as f32 / frames.max(1) as f32;
            samples.push(v);
            samples.push(v);
        }
        Arc::new(Self {
            samples,
            channels: 2,
            sample_rate: rate,
        })
    }
}

/// Borrowed handle to a table slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmRef(pub u32);

/// Append-only, lock-free-readable table of loaded samples.
///
/// **Known M2 limitation:** slots are never reused and never freed. A buffer
/// stays in memory until the engine itself is destroyed, and once
/// [`with_capacity`](Self::with_capacity) slots are used every further
/// `insert` returns `None` (the engine counts that as
/// `PlayError::NoPcmSlot`). Returning slots safely needs a scheme where the
/// audio thread hands ownership back without freeing — deliberately deferred
/// until M3/M4, when real sample lifetimes exist.
///
/// Index allocation and publication are two separate atomics, and both are
/// disjoint by construction:
///
/// * `claimed` hands out an index with a compare-exchange, so two concurrent
///   reservations can never receive the same index — no double write into one
///   `UnsafeCell`;
/// * `states` marks a slot published after its `Arc` is in place, and `len` is
///   the length of the **resolved prefix** the audio thread may look at: a slot
///   counts once it is published or cancelled. A publisher or a cancelling
///   `PcmSlot` advances `len` by scanning forward, and `get` checks the slot's
///   own state before touching the `Arc`.
///
/// A cancelled reservation therefore costs one index and no memory: it can
/// never block a slot claimed after it, and it is never read as data. The
/// engine keeps exactly one publisher, so a refused `Start` (which is checked
/// before anything is reserved) costs nothing at all; the atomics mean that
/// *if* a second publisher ever appeared it would still be memory-safe —
/// distinct indices, one shared prefix, never a data race.
pub struct PcmTable {
    /// stable test-only identity, used by `drop_log`
    #[cfg(test)]
    id: u64,
    slots: Box<[UnsafeCell<MaybeUninit<Arc<Pcm>>>]>,
    states: Box<[AtomicU8]>,
    /// next index to hand out
    claimed: AtomicUsize,
    /// length of the readable, contiguous published prefix
    len: AtomicUsize,
}

/// Slot has not been written yet.
const SLOT_EMPTY: u8 = 0;
/// Slot holds a published `Arc<Pcm>`; readable once it is inside the prefix.
const SLOT_PUBLISHED: u8 = 1;
/// Reservation was cancelled: the slot was never written and never will be. It
/// counts as resolved for prefix purposes, so the index is lost (costs no
/// memory), but it can never block a slot claimed after it.
const SLOT_CANCELLED: u8 = 2;

// Safety: a slot is written exactly once, by whoever claimed its index, before
// it is marked published; it is read only while it is inside the published
// prefix, which the Acquire/Release pair on `states` and `len` orders.
unsafe impl Send for PcmTable {}
unsafe impl Sync for PcmTable {}

impl PcmTable {
    pub fn with_capacity(capacity: usize) -> Arc<Self> {
        let mut slots = Vec::with_capacity(capacity);
        slots.resize_with(capacity, || UnsafeCell::new(MaybeUninit::uninit()));
        let mut states = Vec::with_capacity(capacity);
        states.resize_with(capacity, || AtomicU8::new(SLOT_EMPTY));
        Arc::new(Self {
            #[cfg(test)]
            id: drop_log::new_table_id(),
            slots: slots.into_boxed_slice(),
            states: states.into_boxed_slice(),
            claimed: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
        })
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Claim the next slot **without publishing it**: the audio thread cannot
    /// see it until [`PcmSlot::publish`] runs. That is what makes a refused
    /// `Start` free — the caller claims, discovers it cannot queue the command,
    /// and drops the claim. Nothing was ever visible, so no slot is burned and
    /// nothing has to be freed in the audio thread.
    ///
    /// The index is taken with a compare-exchange, so two reservations can
    /// never receive the same index: concurrent use stays memory-safe instead
    /// of merely being "expected to be single-threaded".
    pub fn reserve(&self) -> Option<PcmSlot<'_>> {
        let mut probe = self.claimed.load(Ordering::Relaxed);
        loop {
            if probe >= self.slots.len() {
                return None;
            }
            match self.claimed.compare_exchange(
                probe,
                probe + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return Some(PcmSlot {
                        table: self,
                        index: probe,
                        published: false,
                    })
                }
                Err(actual) => probe = actual,
            }
        }
    }

    /// Game-thread only. Reserve and publish in one step. Returns `None` when
    /// the table is full.
    pub fn insert(&self, pcm: Arc<Pcm>) -> Option<PcmRef> {
        Some(self.reserve()?.publish(pcm))
    }

    /// Extend the readable prefix over every slot that has been resolved —
    /// published or cancelled. Free either way, so no index claimed after a
    /// cancelled one can be blocked by it.
    fn advance_prefix(&self) {
        let states = &self.states;
        let mut end = self.len.load(Ordering::Acquire);
        while end < states.len() {
            match states[end].load(Ordering::Acquire) {
                SLOT_PUBLISHED | SLOT_CANCELLED => end += 1,
                _ => break,
            }
        }
        self.len.fetch_max(end, Ordering::AcqRel);
    }

    /// Test-only identity, for `drop_log::thread_that_dropped`.
    #[cfg(test)]
    pub(crate) fn test_id(&self) -> u64 {
        self.id
    }

    /// Audio-thread safe: no allocation, no refcount traffic.
    ///
    /// Checks the slot's own state, so a cancelled (never written) slot inside
    /// the prefix is never read as if it held an `Arc`.
    pub fn get(&self, r: PcmRef) -> Option<&Pcm> {
        let index = r.0 as usize;
        if index >= self.len.load(Ordering::Acquire) {
            return None;
        }
        if self.states[index].load(Ordering::Acquire) != SLOT_PUBLISHED {
            return None;
        }
        unsafe {
            let slot = (*self.slots[index].get()).assume_init_ref();
            Some(slot.as_ref())
        }
    }
}

/// A claimed table slot that the audio thread cannot see yet.
///
/// Either `publish` it (and get a [`PcmRef`] the mixer can resolve) or drop it
/// unused — an unpublished claim is marked cancelled and never read, so it
/// costs one index and no memory, and it never blocks a later slot.
pub struct PcmSlot<'a> {
    table: &'a PcmTable,
    index: usize,
    published: bool,
}

impl PcmSlot<'_> {
    /// Index this slot holds once published.
    pub fn index(&self) -> u32 {
        self.index as u32
    }

    /// Fill the slot and publish it to the audio thread. Returns the reference
    /// the mixer resolves through [`PcmTable::get`].
    pub fn publish(mut self, pcm: Arc<Pcm>) -> PcmRef {
        unsafe { (*self.table.slots[self.index].get()).write(pcm) };
        self.table.states[self.index].store(SLOT_PUBLISHED, Ordering::Release);
        self.published = true;
        self.table.advance_prefix();
        PcmRef(self.index as u32)
    }
}

impl Drop for PcmSlot<'_> {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        // The slot was never written, so it holds no `Arc` to drop. Mark it
        // cancelled — resolved, but unreadable — and let the prefix move past
        // it. Rolling `claimed` back instead would hand the same index to a
        // second reservation while a later one is already published, which is
        // exactly the duplicate-index race `reserve` exists to prevent.
        self.table.states[self.index].store(SLOT_CANCELLED, Ordering::Release);
        self.table.advance_prefix();
    }
}

/// Test-only record of which thread destroyed which table, so a test can assert
/// that PCM buffers are released on the calling thread and not on the audio
/// thread — checking the thread of the destructor itself, not just refcounts.
#[cfg(test)]
pub(crate) mod drop_log {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::thread::ThreadId;

    fn next_id() -> u64 {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        COUNTER.fetch_add(1, Ordering::Relaxed)
    }

    /// A table's identity, unique for the whole process run — so a test never
    /// has to rely on an address that the allocator may hand out again.
    pub(crate) fn new_table_id() -> u64 {
        next_id()
    }

    fn log() -> &'static Mutex<Vec<(u64, ThreadId)>> {
        static LOG: OnceLock<Mutex<Vec<(u64, ThreadId)>>> = OnceLock::new();
        LOG.get_or_init(|| Mutex::new(Vec::new()))
    }

    pub(crate) fn record(table: u64, thread: ThreadId) {
        if let Ok(mut entries) = log().lock() {
            entries.push((table, thread));
        }
    }

    pub(crate) fn thread_that_dropped(table: u64) -> Option<ThreadId> {
        let entries = log().lock().ok()?;
        entries
            .iter()
            .rev()
            .find(|(id, _)| *id == table)
            .map(|(_, thread)| *thread)
    }
}

impl Drop for PcmTable {
    /// Release the buffers of every **published** slot.
    ///
    /// `MaybeUninit` does not run the destructor of an `Arc`, so without this
    /// every sample the engine ever loaded would outlive the engine itself.
    /// Only `SLOT_PUBLISHED` cells hold an `Arc`: `SLOT_EMPTY` was never
    /// written and `SLOT_CANCELLED` was reserved and abandoned, so those two
    /// must never be dropped as if they were initialised (that would be UB).
    ///
    /// Runs on the thread that drops the table — the game thread, after
    /// [`Stream::shutdown`](super::stream::Stream::shutdown) has joined the
    /// audio thread — never inside the audio callback.
    fn drop(&mut self) {
        #[cfg(test)]
        drop_log::record(self.id, std::thread::current().id());
        for i in 0..self.slots.len() {
            if self.states[i].load(Ordering::Acquire) == SLOT_PUBLISHED {
                unsafe { (*self.slots[i].get()).assume_init_drop() };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// slots that are readable right now
    fn published_len(table: &PcmTable) -> usize {
        (0..table.capacity())
            .filter(|i| table.get(PcmRef(*i as u32)).is_some())
            .count()
    }

    #[test]
    fn frame_count_follows_channel_count() {
        let pcm = Pcm::constant(0.5, 10, 48_000);
        assert_eq!(pcm.frames(), 10);
        assert_eq!(pcm.samples.len(), 20);
    }

    #[test]
    fn table_publishes_slots_in_order() {
        let table = PcmTable::with_capacity(4);
        let a = table.insert(Pcm::constant(0.1, 8, 48_000)).expect("slot");
        let b = table.insert(Pcm::constant(0.2, 8, 48_000)).expect("slot");
        assert_eq!(table.get(a).unwrap().samples[0], 0.1);
        assert_eq!(table.get(b).unwrap().samples[0], 0.2);
        assert!(table.get(PcmRef(9)).is_none());
    }

    #[test]
    fn dropping_the_table_releases_published_buffers() {
        let pcm = Pcm::constant(0.25, 64, 48_000);
        assert_eq!(Arc::strong_count(&pcm), 1, "local only");

        let table = PcmTable::with_capacity(4);
        table.insert(Arc::clone(&pcm)).expect("slot");
        assert_eq!(Arc::strong_count(&pcm), 2, "table holds one reference");

        drop(table);
        assert_eq!(
            Arc::strong_count(&pcm),
            1,
            "dropping the table must release the buffers it published"
        );
    }

    #[test]
    fn only_published_slots_are_released() {
        let a = Pcm::constant(0.1, 32, 48_000);
        let b = Pcm::constant(0.2, 32, 48_000);
        let unused = Pcm::constant(0.3, 32, 48_000);

        let table = PcmTable::with_capacity(8);
        let ra = table.insert(Arc::clone(&a)).expect("slot");
        {
            // a reservation that is abandoned after claiming its index
            let cancelled = table.reserve().expect("slot");
            assert_eq!(cancelled.index(), 1);
        }
        let rb = table.insert(Arc::clone(&b)).expect("slot");
        // `unused` is never inserted, so the table holds no reference to it
        assert_eq!(Arc::strong_count(&unused), 1);

        assert_eq!(published_len(&table), 2, "two published, one cancelled");
        assert!(
            table.get(PcmRef(1)).is_none(),
            "the cancelled slot is empty"
        );

        drop(table);
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 1);
        assert_eq!(Arc::strong_count(&unused), 1);
        // the cancelled slot is never dropped as an initialised `Arc` — this
        // test would abort or corrupt memory if it were
        assert_eq!((ra, rb), (PcmRef(0), PcmRef(2)));
    }

    #[test]
    fn a_cancelled_reservation_does_not_hide_a_published_one() {
        // The exact order that used to break the table: A claims index 0, B
        // claims 1 and publishes it, then A cancels its reservation. Index 1
        // must still become readable, and index 0 must never be read as data.
        use std::sync::Barrier;

        let table = PcmTable::with_capacity(4);
        let a_reserved = Arc::new(Barrier::new(2));
        let b_published = Arc::new(Barrier::new(2));

        let (a1, a2) = (Arc::clone(&a_reserved), Arc::clone(&b_published));
        let table_a = Arc::clone(&table);
        let a = std::thread::spawn(move || {
            let slot = table_a.reserve().expect("slot");
            assert_eq!(slot.index(), 0, "A claims the first index");
            a1.wait();
            a2.wait();
            drop(slot); // cancel
        });

        let (b1, b2) = (Arc::clone(&a_reserved), Arc::clone(&b_published));
        let table_b = Arc::clone(&table);
        let b = std::thread::spawn(move || {
            b1.wait();
            let slot = table_b.reserve().expect("slot");
            assert_eq!(slot.index(), 1, "B claims the next index");
            let r = slot.publish(Pcm::constant(0.75, 8, 48_000));
            // B's slot is behind A's still-open reservation: not readable yet
            assert!(table_b.get(r).is_none(), "blocked by the open reservation");
            b2.wait();
            r
        });

        a.join().expect("thread A");
        let r_b = b.join().expect("thread B");

        assert_eq!(
            table.len(),
            2,
            "the cancelled slot is resolved, not blocking"
        );
        assert_eq!(
            table
                .get(r_b)
                .expect("published slot must be readable")
                .samples[0],
            0.75
        );
        assert!(
            table.get(PcmRef(0)).is_none(),
            "a cancelled slot must never be read as an Arc"
        );
    }

    #[test]
    fn cancelled_and_published_reservations_mix_without_blocking() {
        const THREADS: usize = 4;
        const PER_THREAD: usize = 200;

        let table = PcmTable::with_capacity(THREADS * PER_THREAD);
        let published = Arc::new(std::sync::Mutex::new(Vec::new()));

        std::thread::scope(|s| {
            for _t in 0..THREADS {
                let table = Arc::clone(&table);
                let published = Arc::clone(&published);
                s.spawn(move || {
                    for i in 0..PER_THREAD {
                        let slot = table.reserve().expect("capacity covers the run");
                        if i % 2 == 0 {
                            drop(slot); // cancel every other reservation
                        } else {
                            let r = slot.publish(Pcm::constant(i as f32, 4, 48_000));
                            published.lock().expect("no poisoning").push((r, i as f32));
                        }
                    }
                });
            }
        });

        let published = Arc::try_unwrap(published)
            .expect("no other owner")
            .into_inner()
            .expect("no poisoning");
        assert_eq!(table.len(), THREADS * PER_THREAD, "every claim resolved");
        for (r, value) in &published {
            let pcm = table
                .get(*r)
                .unwrap_or_else(|| panic!("published slot {:?} is not readable", r));
            assert!((pcm.samples[0] - value).abs() < 1e-6);
        }
    }

    #[test]
    fn concurrent_reservations_never_share_an_index() {
        use std::collections::HashSet;
        use std::sync::Mutex;

        const THREADS: usize = 4;
        const PER_THREAD: usize = 250;
        let table = PcmTable::with_capacity(THREADS * PER_THREAD);
        let seen: Mutex<HashSet<u32>> = Mutex::new(HashSet::new());

        std::thread::scope(|s| {
            for t in 0..THREADS {
                let table = Arc::clone(&table);
                let seen = &seen;
                s.spawn(move || {
                    for i in 0..PER_THREAD {
                        let value = (t * PER_THREAD + i) as f32;
                        let slot = table.reserve().expect("capacity covers the run");
                        let index = slot.index();
                        let r = slot.publish(Pcm::constant(value, 4, 48_000));
                        assert_eq!(r.0, index);
                        // visibility is via the contiguous prefix, so this slot
                        // becomes readable once every earlier index is published
                        let mut set = seen.lock().expect("no poisoning");
                        assert!(set.insert(index), "index {index} handed out twice");
                    }
                });
            }
        });

        assert_eq!(
            table.len(),
            THREADS * PER_THREAD,
            "prefix covers every slot"
        );
        assert_eq!(seen.lock().unwrap().len(), THREADS * PER_THREAD);
        // every slot in the prefix is readable and holds the value its
        // publisher wrote — no slot was written twice
        let mut values: Vec<f32> = (0..table.len())
            .map(|i| table.get(PcmRef(i as u32)).expect("in prefix").samples[0])
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(values
            .iter()
            .enumerate()
            .all(|(i, v)| (*v - i as f32).abs() < 1e-6));
    }

    #[test]
    fn table_refuses_past_capacity() {
        let table = PcmTable::with_capacity(1);
        assert!(table.insert(Pcm::constant(0.1, 8, 48_000)).is_some());
        assert!(table.insert(Pcm::constant(0.1, 8, 48_000)).is_none());
    }
}
