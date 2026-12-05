//! Measurement instrument for the live playback probe: a loopback capture of the
//! *same* endpoint the renderer opened, plus a correlation-based calibration
//! marker.
//!
//! Nothing here touches the engine — it only listens to what the device plays.
//! The marker is a linear chirp, so it is found by correlating the captured
//! signal with the exact template: a loudness threshold would trip on any system
//! sound, a correlation does not.
//!
//! Packet timing comes from `IAudioCaptureClient::GetBuffer`'s
//! `pu64DevicePosition` (frames, in the endpoint's own timeline). The timeline is
//! rebuilt from those positions, so gaps and overlaps between packets are
//! visible instead of being smoothed over by adding frame counts.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bmsnt_framework::audio::device::{EventHandle, Loopback};
use bmsnt_framework::audio::pcm::Pcm;

use windows::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::AUDCLNT_BUFFERFLAGS_SILENT;
use windows::Win32::System::Threading::WaitForSingleObject;

/// One loopback packet with the position and time WASAPI attaches to it.
pub struct Captured {
    /// `pu64DevicePosition`: frame index in the endpoint's timeline
    pub device_position: u64,
    /// when this packet reached us, for "how long after opening did audio stop"
    pub arrived: std::time::Instant,
    /// WASAPI flagged the packet as silent
    pub flagged_silent: bool,
    pub samples: Vec<f32>,
}

/// A capture target the main thread reads.
pub type Capture = Arc<Mutex<CaptureData>>;

/// Everything the measurement needs to know about the capture stream.
#[derive(Default)]
pub struct CaptureData {
    pub packets: Vec<Captured>,
    pub silent_packets: u64,
    pub gaps: u64,
    pub overlaps: u64,
    /// packets whose device position jumped by more than one packet
    pub max_jump: u64,
    pub format: Option<(u32, usize, bool)>,
}

/// Chirp template: 20 ms sweeping 2 kHz → 8 kHz, well away from music content.
pub const MARKER_MS: u32 = 20;
const MARKER_AMPLITUDE: f32 = 0.35;

pub fn marker_pcm(rate: u32) -> Arc<Pcm> {
    let frames = (rate as u64 * MARKER_MS as u64 / 1000) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    let (f0, f1) = (2_000.0f32, 8_000.0f32);
    let duration = MARKER_MS as f32 / 1000.0;
    for i in 0..frames {
        let t = i as f32 / rate as f32;
        let phase = 2.0 * std::f32::consts::PI * (f0 * t + (f1 - f0) * t * t / (2.0 * duration));
        let envelope = (std::f32::consts::PI * (i as f32 / frames as f32)).sin();
        let value = MARKER_AMPLITUDE * envelope * phase.sin();
        samples.push(value);
        samples.push(value);
    }
    Arc::new(Pcm {
        samples,
        channels: 2,
        sample_rate: rate,
    })
}

/// Start the capture thread on the endpoint the renderer uses. COM lives and
/// dies on this thread; the game loop never touches the client.
pub fn spawn_capture(
    endpoint_id: String,
    buffer: Capture,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        // COM must be initialised on this thread: everything below creates COM
        // objects, and the engine's audio thread does the same on its own
        let apartment = match bmsnt_framework::audio::device::ComApartment::init() {
            Ok(apartment) => apartment,
            Err(e) => {
                eprintln!("loopback capture: COM init failed: {e:#}");
                return;
            }
        };
        let (loopback, event) = match bmsnt_framework::audio::device::open_loopback(&endpoint_id) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("loopback capture unavailable: {e:#}");
                return;
            }
        };
        // the buffer is read as f32, so the format has to be exactly that
        let is_f32 = loopback.info.is_float
            && loopback.info.bits_per_sample == 32
            && loopback.info.block_align as usize == loopback.info.channels as usize * 4;
        if !is_f32 {
            eprintln!(
                "loopback capture: unsupported format (float {}, {} bit, block align {}) — measurement disabled",
                loopback.info.is_float, loopback.info.bits_per_sample, loopback.info.block_align
            );
            return;
        }
        let channels = loopback.info.channels as usize;
        if let Ok(mut data) = buffer.lock() {
            data.format = Some((loopback.info.sample_rate, channels, loopback.info.is_float));
        }
        run_capture(&loopback, event, channels, &buffer, &stop);
        let _ = unsafe { loopback.client.Stop() };
        drop(loopback);
        drop(apartment);
        eprintln!("loopback capture stopped");
    })
}

fn run_capture(
    loopback: &Loopback,
    event: EventHandle,
    channels: usize,
    buffer: &Capture,
    stop: &std::sync::atomic::AtomicBool,
) {
    let EventHandle(handle) = event;
    let mut expected_next = 0u64;
    while !stop.load(std::sync::atomic::Ordering::Acquire) {
        // event-driven: wait for the engine to signal new data
        let wait = unsafe { WaitForSingleObject(handle, 100) };
        if wait == WAIT_FAILED {
            eprintln!("loopback capture: WaitForSingleObject failed");
            return;
        }
        if wait != WAIT_OBJECT_0 {
            std::thread::sleep(Duration::from_millis(1));
        }

        loop {
            let ready = unsafe { loopback.capture.GetNextPacketSize() }.unwrap_or(0);
            if ready == 0 {
                break;
            }
            let mut data: *mut u8 = std::ptr::null_mut();
            let mut frames = 0u32;
            let mut flags = 0u32;
            let mut device_position = 0u64;
            let mut qpc = 0u64;
            let got = unsafe {
                loopback.capture.GetBuffer(
                    &mut data,
                    &mut frames,
                    &mut flags,
                    Some(&mut device_position),
                    Some(&mut qpc),
                )
            };
            if got.is_err() {
                break;
            }
            let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0;
            let count = frames as usize * channels;
            let samples = if silent || data.is_null() || frames == 0 {
                vec![0.0; count]
            } else {
                unsafe { std::slice::from_raw_parts(data as *const f32, count).to_vec() }
            };
            let _ = unsafe { loopback.capture.ReleaseBuffer(frames) };

            if let Ok(mut guard) = buffer.lock() {
                if guard.packets.is_empty() {
                    // the first packet defines where the timeline starts
                } else if device_position > expected_next {
                    guard.gaps += 1;
                    guard.max_jump = guard.max_jump.max(device_position - expected_next);
                } else if device_position < expected_next {
                    guard.overlaps += 1;
                }
                if silent {
                    guard.silent_packets += 1;
                }
                expected_next = device_position + frames as u64;
                guard.packets.push(Captured {
                    device_position,

                    arrived: std::time::Instant::now(),
                    flagged_silent: silent,
                    samples,
                });
            }
        }
    }
}

/// Rebuild one mono signal from the packets, keyed by device position. Gaps stay
/// gaps (silence is filled in), overlaps are resolved in favour of the first
/// packet that covered the frame.
pub fn timeline(data: &CaptureData, channels: usize) -> (Vec<f32>, u64, Vec<bool>) {
    let first = data.packets.first().map(|p| p.device_position).unwrap_or(0);
    let last = data
        .packets
        .iter()
        .map(|p| p.device_position + (p.samples.len() / channels.max(1)) as u64)
        .max()
        .unwrap_or(first);
    let length = (last - first) as usize;
    let mut mono = vec![0.0f32; length];
    let mut written = vec![false; length];
    for packet in &data.packets {
        let frames = packet.samples.len() / channels.max(1);
        for frame in 0..frames {
            let index = (packet.device_position - first) as usize + frame;
            if index >= length || written[index] {
                continue;
            }
            let base = frame * channels;
            mono[index] =
                packet.samples[base..base + channels].iter().sum::<f32>() / channels as f32;
            written[index] = true;
        }
    }
    (mono, first, written)
}

/// Match the template against the captured signal and return the `count` best
/// distinct peaks as `(score, device position)`, strongest first.
///
/// This is a matched filter, not a normalised correlation: the score is
/// `sum(x·template) / sum(template²)` — "how much of the template is present" —
/// which stays meaningful while loud music plays. Window energy in the
/// denominator, what a normalised correlation uses, is what buried the marker
/// under the chart.
pub fn find_peaks(mono: &[f32], first: u64, template: &[f32], count: usize) -> Vec<(f64, i64)> {
    if mono.len() < template.len() || count == 0 {
        return Vec::new();
    }
    let template_energy: f64 = template.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    if template_energy <= 0.0 {
        return Vec::new();
    }

    let mut scores: Vec<(f64, i64)> = Vec::with_capacity(mono.len());
    for start in 0..=mono.len() - template.len() {
        let mut dot = 0.0f64;
        for (index, value) in template.iter().enumerate() {
            dot += mono[start + index] as f64 * (*value as f64);
        }
        scores.push((dot / template_energy, first as i64 + start as i64));
    }

    let mut peaks: Vec<(f64, i64)> = Vec::new();
    for index in 1..scores.len().saturating_sub(1) {
        let value = scores[index].0;
        if value <= 0.0 {
            continue;
        }
        if value >= scores[index - 1].0 && value >= scores[index + 1].0 {
            peaks.push((value, scores[index].1));
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let separation = template.len() as i64;
    let mut kept: Vec<(f64, i64)> = Vec::new();
    for (value, at) in peaks {
        if kept
            .iter()
            .any(|(_, other)| (other - at).abs() < separation)
        {
            continue;
        }
        kept.push((value, at));
        if kept.len() == count {
            break;
        }
    }
    kept
}

/// Edge profile around `s_capture`, in three strictly separate regions: what is
/// above the threshold strictly before it, the sample at it, and where a steady
/// silence starts strictly after it.
#[derive(Debug, Clone, Copy, Default)]
pub struct EdgeProfile {
    /// last sample above the threshold strictly before S
    pub last_before: Option<i64>,
    /// amplitude exactly at S, `None` when that frame is missing
    pub at_s: Option<f32>,
    /// first sample after S from which the signal stays below the threshold for
    /// at least the full hold window
    pub first_stable: Option<i64>,
    /// samples above the threshold before and after S
    pub loud_before: usize,
    pub loud_after: usize,
}

pub fn edge_profile(
    mono: &[f32],
    present: &[bool],
    first: u64,
    s_capture: i64,
    threshold: f32,
    hold: usize,
) -> EdgeProfile {
    let mut profile = EdgeProfile::default();
    let at_index = s_capture - first as i64;
    if at_index >= 0 && (at_index as usize) < mono.len() && present[at_index as usize] {
        profile.at_s = Some(mono[at_index as usize].abs());
    }
    for (index, value) in mono.iter().enumerate() {
        if !present[index] {
            continue;
        }
        let frame = first as i64 + index as i64;
        if frame < s_capture {
            if value.abs() > threshold {
                profile.last_before = Some(frame);
                profile.loud_before += 1;
            }
        } else if frame > s_capture {
            if value.abs() > threshold {
                profile.loud_after += 1;
            }
            if profile.first_stable.is_none() && value.abs() <= threshold {
                // a partial window at the end of the capture proves nothing
                let end = index + hold;
                if end > mono.len() {
                    continue;
                }
                if present[index..end].iter().all(|p| *p)
                    && mono[index..end].iter().all(|v| v.abs() <= threshold)
                {
                    profile.first_stable = Some(frame);
                }
            }
        }
    }
    profile
}

/// How much of `[from, to]` is actually present in the rebuilt timeline.
pub fn coverage(present: &[bool], first: u64, from: i64, to: i64) -> (usize, usize) {
    let mut have = 0usize;
    let mut missing = 0usize;
    for (index, ok) in present.iter().enumerate() {
        let frame = first as i64 + index as i64;
        if frame < from || frame > to {
            continue;
        }
        if *ok {
            have += 1;
        } else {
            missing += 1;
        }
    }
    (have, missing)
}

/// Peak amplitude and the number of samples above `threshold` in the window
/// around `s_capture`.
pub fn window_profile(
    mono: &[f32],
    first: u64,
    s_capture: i64,
    half: i64,
    threshold: f32,
) -> (f32, usize) {
    let mut peak = 0.0f32;
    let mut loud = 0usize;
    for (index, value) in mono.iter().enumerate() {
        let frame = first as i64 + index as i64;
        if (frame - s_capture).abs() > half {
            continue;
        }
        peak = peak.max(value.abs());
        if value.abs() > threshold {
            loud += 1;
        }
    }
    (peak, loud)
}

/// Lay captured packets back onto the device timeline.
///
/// `pos` is the device frame each packet starts at, so a gap is filled with
/// silence in place instead of shifting everything after it. Where packets
/// overlap, the first copy of a sample wins and the conflict is counted. The
/// returned tuple is `(samples, first, frames, overlaps)`, interleaved.
pub fn assemble(packets: &[(u64, Vec<f32>)], channels: usize) -> (Vec<f32>, u64, usize, u64) {
    let Some((first, _)) = packets.first() else {
        return (Vec::new(), 0, 0, 0);
    };
    let first = *first;
    let last = packets
        .iter()
        .map(|(pos, samples)| pos + (samples.len() / channels.max(1)) as u64)
        .max()
        .unwrap_or(first);
    let frames = last.saturating_sub(first) as usize;
    let mut out = vec![0.0f32; frames * channels];
    let mut filled = vec![false; frames];
    let mut overlaps = 0u64;
    for (pos, samples) in packets {
        let start = pos.saturating_sub(first) as usize;
        for (frame, chunk) in samples.chunks(channels).enumerate() {
            let index = start + frame;
            if index >= frames {
                break;
            }
            if filled[index] {
                overlaps += 1;
                continue;
            }
            filled[index] = true;
            out[index * channels..index * channels + chunk.len()].copy_from_slice(chunk);
        }
    }
    (out, first, frames, overlaps)
}

#[cfg(test)]
mod tests {
    use super::assemble;

    fn packet(pos: u64, frames: usize, channels: usize, value: f32) -> (u64, Vec<f32>) {
        (pos, vec![value; frames * channels])
    }

    #[test]
    fn contiguous_packets_keep_their_order() {
        let packets = [packet(100, 4, 2, 0.5), packet(104, 4, 2, 0.75)];
        let (samples, first, frames, overlaps) = assemble(&packets, 2);
        assert_eq!(first, 100);
        assert_eq!(frames, 8);
        assert_eq!(overlaps, 0);
        assert_eq!(samples.len(), 16);
        assert_eq!(samples[0], 0.5);
        assert_eq!(samples[15], 0.75);
    }

    #[test]
    fn a_gap_becomes_silence_where_it_belongs() {
        // packet 1 covers 100..104, packet 2 starts at 108: frames 104..108 are
        // silence, and packet 2 is not shifted backwards
        let packets = [packet(100, 4, 2, 0.5), packet(108, 4, 2, 0.75)];
        let (samples, first, frames, _) = assemble(&packets, 2);
        assert_eq!(first, 100);
        assert_eq!(frames, 12);
        assert_eq!(samples[(4 * 2)], 0.0, "first gap frame is silent");
        assert_eq!(samples[(7 * 2)], 0.0, "last gap frame is silent");
        assert_eq!(
            samples[(8 * 2)],
            0.75,
            "the next packet lands after the gap"
        );
    }

    #[test]
    fn an_overlap_keeps_the_first_copy_and_counts_it() {
        let packets = [packet(100, 4, 2, 0.5), packet(102, 4, 2, 0.75)];
        let (samples, _, frames, overlaps) = assemble(&packets, 2);
        assert_eq!(frames, 6);
        assert_eq!(overlaps, 2, "two frames were offered twice");
        assert_eq!(samples[2 * 2], 0.5, "the first copy wins");
        assert_eq!(
            samples[5 * 2],
            0.75,
            "the tail of the second packet is kept"
        );
    }

    #[test]
    fn a_first_packet_that_starts_late_is_the_origin() {
        let packets = [packet(5_000, 4, 2, 0.25)];
        let (samples, first, frames, _) = assemble(&packets, 2);
        assert_eq!(first, 5_000);
        assert_eq!(frames, 4);
        assert_eq!(samples[0], 0.25);
    }

    #[test]
    fn every_channel_survives() {
        let packets = [(100u64, vec![1.0, 2.0, 3.0, 4.0])];
        let (samples, _, frames, _) = assemble(&packets, 2);
        assert_eq!(frames, 2);
        assert_eq!(samples, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn an_empty_capture_has_no_frames() {
        let (samples, first, frames, overlaps) = assemble(&[], 2);
        assert!(samples.is_empty());
        assert_eq!((first, frames, overlaps), (0, 0, 0));
    }
}
