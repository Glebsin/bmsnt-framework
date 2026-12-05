//! Sample cache: one decode and one [`PcmTable`] slot per distinct file.
//!
//! A BMS chart references its keysounds by index and repeats them hundreds of
//! times, so the same buffer must be decoded once and published once. The cache
//! is game-thread state: it is the only thing that grows the append-only PCM
//! table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;

use super::decode;
use super::pcm::{Pcm, PcmRef, PcmTable};

/// One decoded sample, already published to the table.
#[derive(Debug, Clone)]
pub struct CachedSound {
    pub pcm: Arc<Pcm>,
    pub slot: PcmRef,
    pub path: PathBuf,
}

/// Decoded samples keyed by the caller's own label (a path, a `#WAV` id, …).
#[derive(Default)]
pub struct SoundCache {
    entries: HashMap<String, CachedSound>,
}

impl SoundCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, key: &str) -> Option<&CachedSound> {
        self.entries.get(key)
    }

    /// Decode `path` and publish it, unless `key` is already cached. A repeated
    /// key costs one hash lookup and no new PCM slot.
    pub fn load(&mut self, table: &PcmTable, key: &str, path: &Path) -> Result<PcmRef> {
        if let Some(hit) = self.entries.get(key) {
            return Ok(hit.slot);
        }
        let pcm = decode::decode_file(path)?;
        let slot = table
            .insert(Arc::clone(&pcm))
            .ok_or_else(|| anyhow::anyhow!("PCM table is full"))?;
        self.entries.insert(
            key.to_string(),
            CachedSound {
                pcm,
                slot,
                path: path.to_path_buf(),
            },
        );
        Ok(slot)
    }

    /// Load every `(key, file_name)` pair resolved against `dir`. A missing file
    /// is recorded in the report instead of aborting: BMS charts routinely
    /// reference keysounds that were never shipped.
    pub fn load_all(
        &mut self,
        table: &PcmTable,
        dir: &Path,
        files: impl IntoIterator<Item = (String, String)>,
    ) -> LoadReport {
        self.load_all_cancellable(table, dir, files, None)
    }

    /// [`load_all`](Self::load_all) with a cancel flag, checked twice per file:
    /// before the decode and again after it, before anything is published. A
    /// cancelled request therefore never publishes a sample it finished
    /// decoding after the flag went up, and stops on the next file otherwise.
    pub fn load_all_cancellable(
        &mut self,
        table: &PcmTable,
        dir: &Path,
        files: impl IntoIterator<Item = (String, String)>,
        cancel: Option<&AtomicBool>,
    ) -> LoadReport {
        let mut report = LoadReport::default();
        let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Acquire));
        for (key, name) in files {
            if cancelled() {
                report.cancelled = true;
                break;
            }
            if self.entries.contains_key(&key) {
                continue;
            }
            let Some(path) = decode::resolve(dir, &name) else {
                report.missing.push(name);
                continue;
            };
            let pcm = match decode::decode_file(&path) {
                Ok(pcm) => pcm,
                Err(e) => {
                    report.failed.push((name, format!("{e:#}")));
                    continue;
                }
            };
            if cancelled() {
                report.cancelled = true;
                break;
            }
            match table.insert(Arc::clone(&pcm)) {
                Some(slot) => {
                    self.entries.insert(key, CachedSound { pcm, slot, path });
                    report.loaded += 1;
                }
                None => report.failed.push((name, "PCM table is full".to_string())),
            }
        }
        report
    }
}

/// Outcome of [`SoundCache::load_all`].
#[derive(Debug, Default)]
pub struct LoadReport {
    /// samples decoded and published to the table
    pub loaded: usize,
    /// `#WAV` entries whose file does not exist
    pub missing: Vec<String>,
    /// files that exist but could not be decoded
    pub failed: Vec<(String, String)>,
    /// the request was cancelled: the list stopped early and nothing was
    /// published for the file that was in flight
    pub cancelled: bool,
}

impl LoadReport {
    pub fn is_clean(&self) -> bool {
        !self.cancelled && self.missing.is_empty() && self.failed.is_empty()
    }
}
