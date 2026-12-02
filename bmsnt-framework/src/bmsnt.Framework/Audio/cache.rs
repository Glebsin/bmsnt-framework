//! Sample cache: one decode and one [`PcmTable`] slot per distinct file.
//!
//! A BMS chart references its keysounds by index and repeats them hundreds of
//! times, so the same buffer must be decoded once and published once. The cache
//! is game-thread state: it is the only thing that grows the append-only PCM
//! table.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
        let mut report = LoadReport::default();
        for (key, name) in files {
            if self.entries.contains_key(&key) {
                continue;
            }
            let Some(path) = decode::resolve(dir, &name) else {
                report.missing.push(name);
                continue;
            };
            match self.load(table, &key, &path) {
                Ok(_) => report.loaded += 1,
                Err(e) => report.failed.push((name, format!("{e:#}"))),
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
}

impl LoadReport {
    pub fn is_clean(&self) -> bool {
        self.missing.is_empty() && self.failed.is_empty()
    }
}
