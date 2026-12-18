//! Off-frame work: one worker thread, a bounded queue, and a synchronous
//! fallback that never loses a job.
//!
//! The frame path must not encode a PNG, write a log line through a mutex, or
//! block on a filesystem call: at 6 000 fps a single millisecond of work in the
//! loop is six frames of budget. Anything that can happen "after the fence, but
//! not in the frame" goes here.
//!
//! Engine infrastructure, not stand-specific: the test browser is its first
//! user (PNG encoding, log writing), and the game's own off-frame work belongs
//! here too unless it needs its own thread.

use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

/// One unit of off-frame work.
///
/// Every worker in this crate follows one shutdown protocol: an explicit
/// `shutdown()` (or `Drop`) sends a stop signal and joins the thread. Dropping
/// a static or calling `process::exit` does not replace it — a worker whose
/// channel never closes leaves the process hanging on exit, and that looks
/// exactly like a harness that never finishes. The log writer learned this the
/// hard way: `shutdown_log()` sends an empty chunk, then joins.
pub type Job = Box<dyn FnOnce() + Send + 'static>;

/// The worker and its queue.
///
/// Dropping the scheduler closes the queue and joins the worker, so a job
/// posted before shutdown always runs before the process can exit.
pub struct Scheduler {
    tx: SyncSender<Job>,
    worker: Option<JoinHandle<()>>,
    /// jobs the queue refused and the caller had to run inline
    pub inline: std::sync::atomic::AtomicU64,
}

impl Scheduler {
    /// Start the worker. `capacity` bounds the queue: a full queue makes
    /// [`post`](Self::post) return `false` instead of blocking the caller.
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = sync_channel::<Job>(capacity.max(1));
        let worker = thread::Builder::new()
            .name("dev-jobs".to_string())
            .spawn(move || {
                // ends when the sender is dropped
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .expect("spawn dev-jobs");
        Self {
            tx,
            worker: Some(worker),
            inline: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Hand `job` to the worker. Returns `false` when the queue is full or the
    /// worker is gone: the caller must then run the job itself, inline, so no
    /// work is ever silently dropped.
    pub fn post(&self, job: Job) -> bool {
        match self.tx.try_send(job) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Post, or run inline when the queue refuses: the frame path never blocks
    /// and the job is never dropped.
    pub fn post_or_run(&self, job: Job) {
        match self.tx.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(job)) | Err(TrySendError::Disconnected(job)) => {
                self.inline
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                job();
            }
        }
    }

    /// Jobs that had to run inline because the queue was full.
    pub fn inline_count(&self) -> u64 {
        self.inline.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        // close the queue: the worker drains what is left and returns
        let (tx, _) = sync_channel(1);
        let tx = std::mem::replace(&mut self.tx, tx);
        drop(tx);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn job_runs_on_the_worker() {
        let s = Scheduler::new(8);
        let (tx, rx) = channel();
        assert!(s.post(Box::new(move || {
            let _ = tx.send(7u32);
        })));
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), 7);
    }

    #[test]
    fn jobs_keep_their_order() {
        let s = Scheduler::new(8);
        let (tx, rx) = channel();
        for i in 0..5u32 {
            let tx = tx.clone();
            assert!(s.post(Box::new(move || {
                let _ = tx.send(i);
            })));
        }
        drop(tx);
        let got: Vec<u32> = rx.iter().collect();
        assert_eq!(got, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_full_queue_reports_false_instead_of_blocking() {
        // capacity 1, and the worker is blocked on a job that waits for us
        let s = Scheduler::new(1);
        let (gate_tx, gate_rx) = channel::<()>();
        assert!(s.post(Box::new(move || {
            let _ = gate_rx.recv_timeout(Duration::from_secs(5));
        })));
        // occupy the queue while the worker is busy
        let mut refused = 0;
        for _ in 0..64 {
            if !s.post(Box::new(|| {})) {
                refused += 1;
            }
        }
        let _ = gate_tx.send(());
        assert!(
            refused > 0,
            "a bounded queue must refuse instead of blocking"
        );
    }

    #[test]
    fn a_refused_job_still_runs_inline() {
        // the worker is blocked, so the queue fills and the rest run inline
        let s = Scheduler::new(1);
        let (gate_tx, gate_rx) = channel::<()>();
        assert!(s.post(Box::new(move || {
            let _ = gate_rx.recv_timeout(Duration::from_secs(5));
        })));
        let (done_tx, done_rx) = channel::<u32>();
        for _ in 0..64 {
            let done_tx = done_tx.clone();
            s.post_or_run(Box::new(move || {
                let _ = done_tx.send(1);
            }));
        }
        let _ = gate_tx.send(());
        assert!(
            s.inline_count() > 0,
            "a bounded queue must have refused something"
        );
        // every job ran exactly once: queued ones on the worker, the rest inline
        drop(done_tx);
        assert_eq!(done_rx.iter().count(), 64);
    }

    #[test]
    fn drop_runs_pending_jobs() {
        let (tx, rx) = channel();
        {
            let s = Scheduler::new(16);
            for i in 0..3u32 {
                let tx = tx.clone();
                assert!(s.post(Box::new(move || {
                    let _ = tx.send(i);
                })));
            }
        }
        drop(tx);
        let got: Vec<u32> = rx.iter().collect();
        assert_eq!(got, vec![0, 1, 2], "shutdown must not lose queued work");
    }
}
