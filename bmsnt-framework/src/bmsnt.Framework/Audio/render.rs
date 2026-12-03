//! Offline rendering: drive the mixer with a scripted command list into a
//! buffer, with no device involved. `Scheduled::at_frame` is the exact frame a
//! command takes effect at: a block is split at every command frame, so a `Stop`
//! at frame 965 lands on 965 and not on the block start.

use super::mixer::{MixStats, Mixer};
use super::pcm::PcmTable;
use super::queue::{self, Cmd};

/// One scripted command at an exact absolute frame.
pub struct Scheduled {
    pub at_frame: u64,
    /// device frame the voice must be cut at (a long note's tail), if any
    pub until: Option<u64>,
    pub cmd: Cmd,
}

/// Render `total_frames` of output. `block_frames` only limits how much is
/// mixed between two command frames — it never moves a command.
pub fn render_offline(
    table: &PcmTable,
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    block_frames: usize,
    script: &[Scheduled],
) -> Vec<f32> {
    render_offline_stats(
        table,
        sample_rate,
        channels,
        total_frames,
        block_frames,
        script,
    )
    .0
}

/// Same render, but also reports what the mixer had to do: voices started,
/// stolen and rejected.
pub fn render_offline_stats(
    table: &PcmTable,
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    block_frames: usize,
    script: &[Scheduled],
) -> (Vec<f32>, MixStats) {
    let (mut producer, consumer) = queue::channel();
    let mut mixer = Mixer::new(sample_rate, channels);
    let mut out = vec![0.0f32; total_frames * channels];
    let mut frame = 0usize;

    while frame < total_frames {
        // commands that take effect exactly here, in script order
        for s in script.iter().filter(|s| s.at_frame == frame as u64) {
            // offline rendering applies every command at its exact frame: if
            // the ring is momentarily full, drain it (no budget here) and retry
            // rather than deferring the command
            let mut cmd = s.cmd.clone();
            if let Cmd::Start(start) = &mut cmd {
                start.until_frame = s.until;
            }
            loop {
                match producer.try_push(cmd) {
                    Ok(()) => break,
                    Err(back) => {
                        mixer.drain_commands_budget(
                            &consumer,
                            table,
                            frame as u64,
                            block_frames,
                            usize::MAX,
                        );
                        cmd = back;
                    }
                }
            }
        }
        // no per-block budget: everything scheduled for this frame applies now
        mixer.drain_commands_budget(&consumer, table, frame as u64, block_frames, usize::MAX);

        // mix up to the next command frame, never past this block
        let next_cmd = script
            .iter()
            .filter(|s| s.at_frame > frame as u64)
            .map(|s| s.at_frame)
            .min();
        let block_end = (frame + block_frames).min(total_frames) as u64;
        let seg_end = next_cmd.map(|f| f.min(block_end)).unwrap_or(block_end) as usize;
        if seg_end <= frame {
            frame = block_end as usize;
            continue;
        }
        let slice = &mut out[frame * channels..seg_end * channels];
        mixer.mix(slice, frame as u64, table);
        frame = seg_end;
    }
    (out, mixer.stats())
}

/// Write interleaved f32 as a 16-bit PCM WAV file.
pub fn write_wav_i16(
    path: &std::path::Path,
    sample_rate: u32,
    channels: u16,
    samples: &[f32],
) -> std::io::Result<()> {
    use std::io::Write;
    let data_len = (samples.len() * 2) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&channels.to_le_bytes())?;
    f.write_all(&sample_rate.to_le_bytes())?;
    let byte_rate = sample_rate * channels as u32 * 2;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&(channels * 2).to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()
}
