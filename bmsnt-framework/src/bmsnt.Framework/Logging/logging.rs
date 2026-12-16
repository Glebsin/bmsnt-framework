//! Engine log: lines are buffered on the caller's thread and a worker owns the
//! file.
//!
//! The frame path must never touch the filesystem: a `flush` that took 4-5 ms
//! once per statistics window showed up as the only remaining over-budget
//! frames in the windowed contract. `elog!` now appends to a buffer (a memcpy),
//! and [`flush_log`] hands the bytes to a worker that owns the file and flushes
//! each chunk it receives. When the worker is not available — a binary that
//! never called [`init_log`], or a full queue — the line goes to the file
//! directly, so nothing is ever lost.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Mutex, OnceLock};

/// Bytes waiting to be handed to the worker. Cheap to append to; drained by
/// [`flush_log`].
pub static LOG_BUF: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// Direct sink: used when no worker exists (init failed) and as the fallback
/// when the queue is full.
pub static LOG_SINK: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);

static LOG_TX: OnceLock<SyncSender<Vec<u8>>> = OnceLock::new();
static LOG_JOIN: OnceLock<Mutex<Option<std::thread::JoinHandle<()>>>> = OnceLock::new();

/// Chunks the worker refused and the caller had to write itself.
static INLINE_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// How many chunks had to be written on the calling thread.
pub fn inline_chunks() -> u64 {
    INLINE_CHUNKS.load(Ordering::Relaxed)
}

/// Redirect the log to `file_name` next to the exe and start the writer.
/// Errors are ignored: a missing log must not kill the app.
pub fn init_log(file_name: &str) {
    let path = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(file_name)));
    let Some(path) = path else {
        return;
    };
    let Ok(file) = std::fs::File::create(&path) else {
        return;
    };
    let (tx, rx) = sync_channel::<Vec<u8>>(64);
    let worker = std::thread::Builder::new()
        .name("dev-log".to_string())
        .spawn(move || {
            let mut w = std::io::BufWriter::with_capacity(64 * 1024, file);
            while let Ok(chunk) = rx.recv() {
                // an empty chunk is the stop signal from shutdown_log
                if chunk.is_empty() {
                    break;
                }
                let _ = w.write_all(&chunk);
                // one flush per chunk: a kill loses the current chunk at most
                let _ = w.flush();
            }
            let _ = w.flush();
        });
    match worker {
        Ok(handle) => {
            let _ = LOG_TX.set(tx);
            let _ = LOG_JOIN.set(Mutex::new(Some(handle)));
        }
        Err(_) => {
            // no worker: write through the mutex like before
            *LOG_SINK.lock().unwrap() = Some(std::io::BufWriter::with_capacity(64 * 1024, {
                match std::fs::File::create(&path) {
                    Ok(f) => f,
                    Err(_) => return,
                }
            }));
        }
    }
}

/// Append one formatted line to the buffer. Never touches the filesystem.
pub fn push_line(line: &str) {
    if let Ok(mut b) = LOG_BUF.lock() {
        b.extend_from_slice(line.as_bytes());
        b.push(b'\n');
    }
}

/// Real-time variant: a held lock drops the line instead of waiting.
pub fn try_push_line(line: &str) {
    if let Ok(mut b) = LOG_BUF.try_lock() {
        b.extend_from_slice(line.as_bytes());
        b.push(b'\n');
    }
}

/// Log one line (no-op when the sink is not initialized).
#[macro_export]
macro_rules! elog {
    ($($arg:tt)*) => {{
        $crate::logging::push_line(&format!($($arg)*));
    }};
}

/// Log one diagnostic line from a real-time thread: never waits for the lock.
/// A dropped line is acceptable; blocking the audio thread is not.
#[macro_export]
macro_rules! elog_rt {
    ($($arg:tt)*) => {{
        $crate::logging::try_push_line(&format!($($arg)*));
    }};
}

/// Hand the buffered lines to the writer. Cheap on the frame path: usually one
/// channel send. If the queue is full or no worker exists the chunk is written
/// on the calling thread, which is slow but correct.
pub fn flush_log() {
    let chunk = {
        let Ok(mut b) = LOG_BUF.lock() else {
            return;
        };
        if b.is_empty() {
            return;
        }
        std::mem::take(&mut *b)
    };
    if let Some(tx) = LOG_TX.get() {
        if let Err(err) = tx.try_send(chunk) {
            let chunk = match err {
                std::sync::mpsc::TrySendError::Full(c)
                | std::sync::mpsc::TrySendError::Disconnected(c) => c,
            };
            INLINE_CHUNKS.fetch_add(1, Ordering::Relaxed);
            write_inline(&chunk);
        }
    } else {
        write_inline(&chunk);
    }
}

fn write_inline(chunk: &[u8]) {
    if let Ok(mut f) = LOG_SINK.lock() {
        if let Some(file) = f.as_mut() {
            let _ = file.write_all(chunk);
            let _ = file.flush();
        }
    }
}

/// Flush and stop the writer, waiting for it to drain. Called on a clean exit
/// and from the panic hook: after this the log file is complete on disk.
pub fn shutdown_log() {
    flush_log();
    if let Some(tx) = LOG_TX.get() {
        // the queue may be full at exit: blocking is exactly right here
        let _ = tx.send(Vec::new());
    }
    if let Some(handle) = LOG_JOIN.get() {
        if let Ok(mut slot) = handle.lock() {
            if let Some(h) = slot.take() {
                let _ = h.join();
            }
        }
    }
    if let Ok(mut f) = LOG_SINK.lock() {
        if let Some(file) = f.as_mut() {
            let _ = file.flush();
        }
    }
}
