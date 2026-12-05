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
#[hotpath::measure]

/// What the Ogg structure of a file says about its Vorbis streams.
pub(crate) struct OggStreams {
    /// BOS pages whose first packet is a Vorbis identification header
    pub streams: usize,
    /// a logical stream announced a codec that is not Vorbis (Opus, …)
    pub other_codec: bool,
    /// the container is damaged: a page is short, its CRC is wrong, or the
    /// capture pattern breaks where a page should start
    pub malformed: bool,
}

/// Count Vorbis streams by walking Ogg pages from the start of the file.
///
/// Every page is validated: capture pattern, version, segment table, the whole
/// payload being present, and the CRC. A BOS page is a Vorbis stream only when
/// its first packet is a well-formed 30-byte identification header. Damage stops
/// the walk and is reported, so a broken file is never quietly treated as a
/// normal single-stream one.
pub(crate) fn vorbis_streams(bytes: &[u8]) -> OggStreams {
    const HEADER: usize = 27;
    let mut streams = 0usize;
    let mut other_codec = false;
    let mut malformed = false;
    // live logical streams by serial: expected next page sequence, and whether
    // the previous page ended in the middle of a packet
    let mut live: std::collections::BTreeMap<u32, (u32, bool)> = std::collections::BTreeMap::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        if bytes.len() - offset < HEADER || &bytes[offset..offset + 4] != b"OggS" {
            malformed = true;
            break;
        }
        let version = bytes[offset + 4];
        let header_type = bytes[offset + 5];
        let serial = u32::from_le_bytes([
            bytes[offset + 14],
            bytes[offset + 15],
            bytes[offset + 16],
            bytes[offset + 17],
        ]);
        let sequence = u32::from_le_bytes([
            bytes[offset + 18],
            bytes[offset + 19],
            bytes[offset + 20],
            bytes[offset + 21],
        ]);
        let segments = bytes[offset + 26] as usize;
        let table_end = offset + HEADER + segments;
        if version != 0 || table_end > bytes.len() {
            malformed = true;
            break;
        }
        let mut payload = 0usize;
        let mut last_lacing = 0u8;
        for s in 0..segments {
            let value = bytes[offset + HEADER + s];
            payload += value as usize;
            last_lacing = value;
        }
        let page_end = table_end + payload;
        if page_end > bytes.len() {
            malformed = true;
            break;
        }
        let stored = u32::from_le_bytes([
            bytes[offset + 22],
            bytes[offset + 23],
            bytes[offset + 24],
            bytes[offset + 25],
        ]);
        if ogg_crc(&bytes[offset..page_end]) != stored {
            malformed = true;
            break;
        }

        // bits 3..7 of the page flags are reserved and must be zero
        if header_type & !0x07 != 0 {
            malformed = true;
            break;
        }

        let bos = header_type & 0x02 != 0;
        let eos = header_type & 0x04 != 0;
        let continued = header_type & 0x01 != 0;

        if bos {
            // a BOS page opens a stream: it is page 0 and cannot continue a
            // packet of a stream that does not exist yet
            if sequence != 0 || continued || live.contains_key(&serial) {
                malformed = true;
                break;
            }
            // the first packet of a BOS page is the identification header; it
            // ends at the first lacing value below 255
            let mut packet_len = 0usize;
            for s in 0..segments {
                let value = bytes[offset + HEADER + s] as usize;
                packet_len += value;
                if value < 255 {
                    break;
                }
            }
            let body = &bytes[table_end..table_end + packet_len.min(payload)];
            let looks_vorbis =
                body.first() == Some(&0x01) && body.get(1..7) == Some(&b"vorbis"[..]);
            if looks_vorbis && packet_len != 30 {
                // the signature says Vorbis but the identification header has the
                // wrong size: damaged, not a different codec
                malformed = true;
                break;
            }
            if packet_len == 30 && looks_vorbis {
                let version = u32::from_le_bytes([body[7], body[8], body[9], body[10]]);
                let channels = body[11];
                let rate = u32::from_le_bytes([body[12], body[13], body[14], body[15]]);
                let blocksize = body[28];
                let framing = body[29];
                let sizes_ok = (blocksize & 0x0f) >= 6
                    && (blocksize & 0x0f) <= 13
                    && (blocksize >> 4) >= (blocksize & 0x0f)
                    && (blocksize >> 4) <= 13;
                if version == 0 && channels > 0 && rate > 0 && sizes_ok && framing & 1 == 1 {
                    streams += 1;
                } else {
                    malformed = true;
                    break;
                }
            } else {
                other_codec = true;
            }
            if eos {
                // a stream that ends on the page that opened it must still end
                // on a finished packet
                if last_lacing == 255 {
                    malformed = true;
                    break;
                }
            } else {
                live.insert(serial, (sequence.wrapping_add(1), last_lacing == 255));
            }
        } else {
            let Some(state) = live.get_mut(&serial) else {
                // a page for a stream that never started, or one already closed
                malformed = true;
                break;
            };
            if state.0 != sequence {
                malformed = true;
                break;
            }
            if continued != state.1 {
                malformed = true;
                break;
            }
            let was_continuing = state.1;
            state.0 = sequence.wrapping_add(1);
            state.1 = last_lacing == 255;
            if eos {
                // an EOS page with no segments cannot finish a packet that the
                // previous page left open
                if segments == 0 && was_continuing {
                    malformed = true;
                    break;
                }
                if last_lacing == 255 {
                    // the stream claims to end in the middle of a packet
                    malformed = true;
                    break;
                }
                live.remove(&serial);
            }
        }
        offset = page_end;
    }
    // a file that ends with a stream still open is truncated, even when it ends
    // exactly on a page boundary
    if !live.is_empty() {
        malformed = true;
    }
    OggStreams {
        streams,
        other_codec,
        malformed,
    }
}

/// CRC-32 as Ogg defines it: polynomial 0x04c11db7, no reflection, init 0, and
/// the checksum field itself read as zero while computing.
fn ogg_crc(page: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for (index, byte) in page.iter().enumerate() {
        // the checksum field itself counts as zero while computing
        let byte = if (22..26).contains(&index) { 0 } else { *byte };
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Decode an Ogg Vorbis file with the stb_vorbis port.
fn decode_ogg_with_stb(path: &Path) -> Result<std::sync::Arc<Pcm>> {
    let bytes = std::fs::read(path).with_context(|| format!("read sample {}", path.display()))?;
    let (channels, rate, pcm) = rustb_vorbis::decode_memory(&bytes)
        .map_err(|e| anyhow!("{}: vorbis decode failed: {e:?}", path.display()))?;
    let channels = channels.max(1);
    if pcm.is_empty() {
        return Err(anyhow!("{}: decoded to zero frames", path.display()));
    }
    let frames = pcm.len() / channels;
    let mut samples = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let base = frame * channels;
        let l = pcm[base] as f32 / 32768.0;
        let r = if channels > 1 {
            pcm[base + 1] as f32 / 32768.0
        } else {
            l
        };
        samples.push(l);
        samples.push(r);
    }
    Ok(std::sync::Arc::new(Pcm {
        samples,
        channels: 2,
        sample_rate: rate,
    }))
}

pub fn decode_file(path: &Path) -> Result<std::sync::Arc<Pcm>> {
    // Ogg Vorbis goes through `rustb-vorbis`, the Rust port of stb_vorbis: that
    // is the decoder beatoraja's *live* path uses (libGDX 1.13.1 `Ogg$Sound` ->
    // `STBVorbis.stb_vorbis_decode_memory`), so the source samples match the
    // player being compared against instead of being one rounding step away.
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ogg"))
    {
        // stb_vorbis decodes one logical stream. Only a structurally identified
        // second Vorbis stream goes to the general decoder; any other failure of
        // the stb path is returned as an error, never hidden by re-decoding the
        // file with a different implementation.
        let bytes = std::fs::read(path)?;
        let structure = vorbis_streams(&bytes);
        // exactly one well-formed Vorbis stream is the only case stb_vorbis can
        // be trusted with: several streams, another codec (Opus…), no Vorbis at
        // all or a damaged container all take the general decoder
        if structure.malformed || structure.other_codec || structure.streams != 1 {
            return decode_with_symphonia(path);
        }
        return decode_ogg_with_stb(path);
    }
    decode_with_symphonia(path)
}

/// The general decoder, used for everything that is not a single Vorbis stream.
fn decode_with_symphonia(path: &Path) -> Result<std::sync::Arc<Pcm>> {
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

#[cfg(test)]
mod ogg_tests {
    use super::{ogg_crc, vorbis_streams};

    /// Build one Ogg page: header, segment table, payload, correct CRC.
    fn page_seq(serial: u32, sequence: u32, flags: u8, packet: &[u8]) -> Vec<u8> {
        let mut out = page_with(serial, flags, packet);
        out[18..22].copy_from_slice(&sequence.to_le_bytes());
        let crc = ogg_crc(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    fn page_with(serial: u32, flags: u8, packet: &[u8]) -> Vec<u8> {
        let mut header = vec![0u8; 27];
        header[..4].copy_from_slice(b"OggS");
        header[4] = 0;
        header[5] = flags;
        header[14..18].copy_from_slice(&serial.to_le_bytes());
        // an empty page carries no segments at all
        let segments: u8 = if packet.is_empty() { 0 } else { 1 };
        header[26] = segments;
        let mut table = if segments == 0 {
            Vec::new()
        } else {
            vec![packet.len() as u8]
        };
        let mut out = header.clone();
        out.append(&mut table);
        out.extend_from_slice(packet);
        let crc = ogg_crc(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    fn page(serial: u32, bos: bool, packet: &[u8]) -> Vec<u8> {
        page_with(serial, if bos { 0x02 } else { 0x00 }, packet)
    }

    /// A page with an explicit lacing table, for payloads that span several
    /// segments (a length above 255 cannot fit in one lacing value).
    fn page_lacing(
        serial: u32,
        sequence: u32,
        flags: u8,
        lacing: &[u8],
        payload: &[u8],
    ) -> Vec<u8> {
        let mut header = vec![0u8; 27];
        header[..4].copy_from_slice(b"OggS");
        header[5] = flags;
        header[14..18].copy_from_slice(&serial.to_le_bytes());
        header[18..22].copy_from_slice(&sequence.to_le_bytes());
        header[26] = lacing.len() as u8;
        let mut out = header;
        out.extend_from_slice(lacing);
        out.extend_from_slice(payload);
        let crc = ogg_crc(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// A complete single-stream file: BOS page, then an EOS page with a finished
    /// packet. A stream without EOS is truncated by definition.
    fn complete_stream(serial: u32) -> Vec<u8> {
        let mut file = page_seq(serial, 0, 0x02, &vorbis_id());
        file.extend_from_slice(&page_seq(serial, 1, 0x04, &[0u8; 4]));
        file
    }

    fn vorbis_id() -> Vec<u8> {
        let mut id = vec![0x01];
        id.extend_from_slice(b"vorbis");
        id.resize(30, 0);
        id[11] = 2; // stereo
        id[12..16].copy_from_slice(&44_100u32.to_le_bytes());
        id[28] = 0xb8; // block sizes 8 (low) and 11 (high)
        id[29] = 1; // framing flag
        id
    }

    #[test]
    fn one_valid_stream_is_one_stream() {
        let s = vorbis_streams(&complete_stream(7));
        assert_eq!((s.streams, s.other_codec, s.malformed), (1, false, false));
    }

    #[test]
    fn two_concatenated_copies_with_the_same_serial_are_two_streams() {
        // a real stream closes with an EOS page before the next one may reuse
        // its serial, which is exactly the concatenation case
        let one = {
            let mut file = page_seq(7, 0, 0x02, &vorbis_id());
            file.extend_from_slice(&page_seq(7, 1, 0x04, &[0u8; 4]));
            file
        };
        let mut both = one.clone();
        both.extend_from_slice(&one);
        let s = vorbis_streams(&both);
        assert_eq!(s.streams, 2, "the same serial twice is still two streams");
    }

    #[test]
    fn another_codec_is_not_vorbis() {
        let opus = {
            let mut id = b"OpusHead".to_vec();
            id.resize(19, 0);
            id
        };
        let mut file = page_seq(3, 0, 0x02, &opus);
        file.extend_from_slice(&page_seq(3, 1, 0x04, &[0u8; 4]));
        let s = vorbis_streams(&file);
        assert_eq!(s.streams, 0);
        assert!(s.other_codec, "a non-Vorbis BOS page must be reported");
        assert!(!s.malformed);
    }

    #[test]
    fn a_bos_page_with_a_nonzero_sequence_is_damage() {
        let file = page_seq(7, 1, 0x02, &vorbis_id());
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn a_bos_page_with_the_continuation_flag_is_damage() {
        let file = page_seq(7, 0, 0x03, &vorbis_id()); // BOS | continued
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn a_bos_page_that_also_ends_the_stream_must_finish_its_packet() {
        // identification header followed by a 255-byte segment: the packet is
        // left open, yet the page claims BOS | EOS
        let mut payload = vorbis_id();
        payload.extend_from_slice(&[0u8; 255]);
        // two lacing values: the 30-byte header, then a full 255-byte segment
        // that leaves the packet open
        let file = page_lacing(7, 0, 0x06, &[30, 255], &payload); // BOS | EOS
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn an_empty_eos_page_cannot_finish_an_open_packet() {
        // the BOS page leaves a packet open (lacing 255), and the closing page
        // is empty: the stream claims to end mid-packet
        let mut file = page_seq(7, 0, 0x02, &[0u8; 255]);
        file.extend_from_slice(&page_seq(7, 1, 0x05, &[])); // continued | EOS
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn a_stream_without_eos_is_truncated() {
        let file = page_seq(7, 0, 0x02, &vorbis_id());
        assert!(
            vorbis_streams(&file).malformed,
            "a stream left open at the end of the file is truncated"
        );
    }

    #[test]
    fn an_eos_page_ending_mid_packet_is_damage() {
        let mut file = page_seq(7, 0, 0x02, &vorbis_id());
        file.extend_from_slice(&page_seq(7, 1, 0x04, &[0u8; 255]));
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn a_reserved_page_flag_is_damage() {
        // BOS plus a reserved bit: the CRC is recomputed by the builder, so the
        // walk really reaches the flag check instead of failing earlier
        let file = page_seq(7, 0, 0x0a, &vorbis_id());
        assert!(vorbis_streams(&file).malformed);
    }

    #[test]
    fn a_plain_bos_page_still_passes() {
        let s = vorbis_streams(&complete_stream(7));
        assert_eq!((s.streams, s.other_codec, s.malformed), (1, false, false));
    }

    #[test]
    fn a_broken_crc_is_malformed() {
        let mut file = page(7, true, &vorbis_id());
        file[22] ^= 0xff; // corrupt the stored CRC
        let s = vorbis_streams(&file);
        assert!(s.malformed, "a wrong CRC must not pass as a clean file");
    }

    #[test]
    fn a_truncated_page_is_malformed() {
        let file = page(7, true, &vorbis_id());
        let short = &file[..file.len() - 5];
        assert!(vorbis_streams(short).malformed);
    }

    #[test]
    fn a_short_identification_header_is_damage() {
        let mut id = vec![0x01];
        id.extend_from_slice(b"vorbis");
        id.resize(12, 0); // not the 30 bytes Vorbis requires
        let s = vorbis_streams(&page(7, true, &id));
        assert_eq!(s.streams, 0);
        assert!(
            s.malformed,
            "a Vorbis signature with a wrong header size is damage, not a codec"
        );
    }
}
