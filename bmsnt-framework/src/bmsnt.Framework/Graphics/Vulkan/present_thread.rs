//! Off-thread present: vkQueuePresentKHR runs on a second queue of the same
//! family, driven by a worker thread. The ~100 us driver-side present call
//! then overlaps the next frame's CPU work (acquire/draw/submit) instead of
//! serializing inside the frame loop. Measured headroom on the target machine:
//! frame floor was present (~100 us) + submit (~32 us) while the GPU itself
//! needed ~110 us at idle downclocks — hiding present lifts the FPS ceiling.
//!
//! Safety: the worker holds only raw vk handles and a copy of the swapchain
//! function table; the main thread guarantees (wait_idle + Stop before any
//! destroy) that the device/swapchain outlive every in-flight present.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use ash::vk;

enum Job {
    Present {
        img_idx: u32,
        done_sem: vk::Semaphore,
        swap: vk::SwapchainKHR,
    },
    Stop,
}

pub struct PresentWorker {
    tx: Option<mpsc::Sender<Job>>,
    /// jobs enqueued minus jobs fully processed (present call returned)
    pending: Arc<AtomicUsize>,
    /// last non-success present result, consumed by the main thread
    last_error: Arc<Mutex<Option<vk::Result>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PresentWorker {
    pub fn spawn(queue: vk::Queue, present_fn: vk::PFN_vkQueuePresentKHR) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let pending = Arc::new(AtomicUsize::new(0));
        let last_error: Arc<Mutex<Option<vk::Result>>> = Arc::new(Mutex::new(None));
        let p = pending.clone();
        let le = last_error.clone();
        let handle = std::thread::Builder::new()
            .name("bmsnt-present".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Present {
                            img_idx,
                            done_sem,
                            swap,
                        } => {
                            let pi = vk::PresentInfoKHR {
                                wait_semaphore_count: 1,
                                p_wait_semaphores: &done_sem,
                                swapchain_count: 1,
                                p_swapchains: &swap,
                                p_image_indices: &img_idx,
                                ..Default::default()
                            };
                            let r = unsafe { (present_fn)(queue, &pi) };
                            if r != vk::Result::SUCCESS && r != vk::Result::SUBOPTIMAL_KHR {
                                *le.lock().unwrap() = Some(r);
                            }
                            p.fetch_sub(1, Ordering::Release);
                        }
                        Job::Stop => break,
                    }
                }
            })
            .expect("spawn present thread");
        Self {
            tx: Some(tx),
            pending,
            last_error,
            handle: Some(handle),
        }
    }

    /// Queue one present. `pending` is incremented BEFORE the send so
    /// wait_idle() also covers jobs still sitting in the channel.
    pub fn enqueue(&self, img_idx: u32, done_sem: vk::Semaphore, swap: vk::SwapchainKHR) {
        self.pending.fetch_add(1, Ordering::AcqRel);
        let _ = self
            .tx
            .as_ref()
            .expect("present worker alive")
            .send(Job::Present {
                img_idx,
                done_sem,
                swap,
            });
    }

    /// Take the last non-success present result (if any).
    pub fn take_error(&self) -> Option<vk::Result> {
        self.last_error.lock().unwrap().take()
    }

    /// Block until every enqueued present has returned from the driver.
    pub fn wait_idle(&self) {
        while self.pending.load(Ordering::Acquire) > 0 {
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }

    /// Send Stop and join the thread. Safe to call at any quiescent point;
    /// queued presents are processed before Stop (FIFO channel).
    pub fn shutdown(mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Job::Stop);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
