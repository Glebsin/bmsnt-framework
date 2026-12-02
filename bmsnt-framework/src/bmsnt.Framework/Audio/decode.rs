//! Sample decoding: any file symphonia understands becomes an [`Arc<Pcm>`] with
//! interleaved `f32` samples.
//!
//! Decoding happens on the game thread when a chart loads, never inside the
//! audio callback. The source stays at its own sample rate — the mixer already
//! resamples with linear interpolation, so decoding to the device rate here
//! would only bake one device's rate into the cache.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

use super::pcm::Pcm;

/// File extensions the [`resolve`] helper will try for a BMS `#WAV` entry that
/// names a file without one.
pub const SAMPLE_EXTENSIONS: [&str; 4] = ["wav", "ogg", "flac", "mp3"];

/// Decode a whole file to interleaved stereo `f32` at the file's own rate.
pub fn decode_file(path: &Path) -> Result<std::sync::Arc<Pcm>> {
    let file =
        std::fs::File::open(path).with_context(|| format!("open sample {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .with_context(|| format!("probe {}", path.display()))?;

    let (mut track_id, mut params) = audio_track(format.as_ref(), path)?;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .with_context(|| format!("{}: unsupported codec", path.display()))?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate = 0u32;
    let mut block: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // clean end of stream
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break
            }
            // A chained stream (several streams in one file) starts here: the
            // track layout changed, so the audio track is chosen again and the
            // decoder is rebuilt from its current parameters. Just continuing
            // with the old track id would drop the rest of the file.
            Err(SymphoniaError::ResetRequired) => {
                let (id, codec) = audio_track(format.as_ref(), path)?;
                track_id = id;
                params = codec;
                decoder = symphonia::default::get_codecs()
                    .make_audio_decoder(&params, &AudioDecoderOptions::default())
                    .with_context(|| {
                        format!(
                            "{}: cannot rebuild the decoder after a reset",
                            path.display()
                        )
                    })?;
                continue;
            }
            Err(e) => return Err(e).with_context(|| format!("{}: read", path.display())),
        };
        if packet.track_id != track_id {
            continue;
        }

        // the decode result borrows the decoder, so the outcome is reduced to
        // plain values before a possible rebuild
        enum Step {
            Decoded { rate: u32, channels: usize },
            Reset,
        }
        let step = match decoder.decode(&packet) {
            Ok(decoded) => {
                block.clear();
                decoded.copy_to_vec_interleaved::<f32>(&mut block);
                Step::Decoded {
                    rate: decoded.spec().rate(),
                    channels: decoded.spec().channels().count(),
                }
            }
            // the decoder must be rebuilt for the stream that follows
            Err(SymphoniaError::ResetRequired) => Step::Reset,
            Err(e) => return Err(e).with_context(|| format!("{}: decode", path.display())),
        };

        match step {
            Step::Decoded { rate, channels } => {
                if sample_rate == 0 {
                    sample_rate = rate;
                } else if rate != sample_rate {
                    // concatenating buffers of different rates under one header
                    // would produce a file that plays at the wrong speed
                    return Err(anyhow!(
                        "{}: chained stream changes the sample rate {} -> {} Hz; \
                         only one rate per sample is supported",
                        path.display(),
                        sample_rate,
                        rate
                    ));
                }
                append_as_stereo(&mut samples, &block, channels);
            }
            // the decoder asks for a reset mid-packet: rebuild it, and fail
            // loudly if that is not possible
            Step::Reset => {
                decoder = symphonia::default::get_codecs()
                    .make_audio_decoder(&params, &AudioDecoderOptions::default())
                    .with_context(|| {
                        format!(
                            "{}: cannot rebuild the decoder after a reset",
                            path.display()
                        )
                    })?;
            }
        }
    }

    let pcm = Pcm {
        samples,
        channels: 2,
        sample_rate,
    };
    if pcm.frames() == 0 {
        return Err(anyhow!("{}: decoded to zero frames", path.display()));
    }
    Ok(std::sync::Arc::new(pcm))
}

/// Current audio track id and codec parameters of a reader.
fn audio_track(
    format: &dyn symphonia::core::formats::FormatReader,
    path: &Path,
) -> Result<(u32, symphonia::core::codecs::audio::AudioCodecParameters)> {
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("{}: no audio track", path.display()))?;
    let params = track
        .codec_params
        .clone()
        .and_then(|p| p.audio().cloned())
        .ok_or_else(|| anyhow!("{}: not an audio codec", path.display()))?;
    Ok((track.id, params))
}

/// Mono is duplicated to both channels; anything wider keeps the first two.
fn append_as_stereo(out: &mut Vec<f32>, interleaved: &[f32], channels: usize) {
    match channels {
        0 => {}
        1 => {
            out.reserve(interleaved.len() * 2);
            for s in interleaved {
                out.push(*s);
                out.push(*s);
            }
        }
        2 => out.extend_from_slice(interleaved),
        n => {
            out.reserve(interleaved.len() / n * 2);
            for frame in interleaved.chunks_exact(n) {
                out.push(frame[0]);
                out.push(frame[1]);
            }
        }
    }
}

/// Find the file a BMS `#WAV` entry refers to: the exact name first, then the
/// common sample extensions.
pub fn resolve(dir: &Path, name: &str) -> Option<std::path::PathBuf> {
    if name.is_empty() {
        return None;
    }
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }
    // A chart may name `foo.wav` while the library shipped `foo.ogg` (this is
    // common in re-released BMS packs), so the same stem is tried with every
    // known extension, not only when the name has no extension at all.
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(name);
    for ext in SAMPLE_EXTENSIONS {
        let candidate = dir.join(format!("{stem}.{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
