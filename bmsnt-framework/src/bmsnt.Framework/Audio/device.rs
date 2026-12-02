//! WASAPI device layer: COM apartment, default render endpoint, `IAudioClient3`
//! activation and the shared-mode stream parameters.
//!
//! Resource rules: the mix format (`CoTaskMemFree`) and the wake-up event
//! (`CloseHandle`) are owned by guards, so every error path releases them; the
//! COM apartment is a guard too and is released on the thread that created it.

use anyhow::{anyhow, Context, Result};
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Media::Audio::{
    eConsole, eRender, IAudioCaptureClient, IAudioClient, IAudioClient3, IAudioClock,
    IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_LOOPBACK, DEVICE_STATE_ACTIVE,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
};
use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::CreateEventW;

use super::StreamInfo;

/// COM apartment guard: initialise and release on the same thread.
pub struct ComApartment(());

impl ComApartment {
    pub fn init() -> Result<Self> {
        unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }
            .ok()
            .map_err(|e| anyhow!("CoInitializeEx: {e}"))?;
        Ok(Self(()))
    }
}

impl Drop for ComApartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() };
    }
}

/// Owned `WAVEFORMATEX` as returned by `GetMixFormat`.
struct MixFormat(*mut WAVEFORMATEX);

impl Drop for MixFormat {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { CoTaskMemFree(Some(self.0 as *const _)) };
        }
    }
}

/// Owned auto-reset event used to wake the output thread.
pub struct EventHandle(pub HANDLE);

impl Drop for EventHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// One opened shared-mode output stream, ready to be started.
pub struct Output {
    pub client: IAudioClient,
    pub render: IAudioRenderClient,
    /// playback position clock — the only honest answer to "what is audible now"
    pub clock: IAudioClock,
    pub event: EventHandle,
    pub info: StreamInfo,
}

/// Playback position in device frames, derived from `IAudioClock`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClockReading {
    /// frames played since the stream started
    pub frames: u64,
    /// QPC timestamp of this reading, in 100 ns units (as WASAPI reports it)
    pub qpc_100ns: u64,
}

/// Convert an `IAudioClock` position to device frames.
///
/// `position` is in `frequency` units per second, `sample_rate` in frames per
/// second. The product overflows `u64` after a few days of continuous playback
/// (`position * rate`), so the multiplication runs in `u128`.
pub fn clock_frames(position: u64, frequency: u64, sample_rate: u32) -> u64 {
    if frequency == 0 {
        return 0;
    }
    ((position as u128 * sample_rate as u128) / frequency as u128) as u64
}

/// Parsed mix format, including the `WAVE_FORMAT_EXTENSIBLE` subformat.
#[derive(Debug, Clone, Copy)]
pub struct FormatInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub block_align: u16,
    pub is_float: bool,
    pub is_pcm: bool,
}

/// Read a `WAVEFORMATEX`, resolving `WAVE_FORMAT_EXTENSIBLE` through its
/// `SubFormat` — plain `wFormatTag` alone misreads float devices as PCM.
fn describe_format(fmt: *const WAVEFORMATEX) -> FormatInfo {
    let f = unsafe { &*fmt };
    let extensible = f.wFormatTag == WAVE_FORMAT_EXTENSIBLE as u16 && f.cbSize >= 22;
    let (is_float, is_pcm) = if extensible {
        let ext = unsafe { &*(fmt as *const WAVEFORMATEXTENSIBLE) };
        let sub = ext.SubFormat;
        (
            sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            sub == KSDATAFORMAT_SUBTYPE_PCM,
        )
    } else {
        (
            f.wFormatTag == 3,
            f.wFormatTag == 1, // WAVE_FORMAT_PCM
        )
    };
    FormatInfo {
        sample_rate: f.nSamplesPerSec,
        channels: f.nChannels,
        bits_per_sample: f.wBitsPerSample,
        block_align: f.nBlockAlign,
        is_float,
        is_pcm,
    }
}

/// Default render endpoint id.
pub fn default_endpoint_id(enumerator: &IMMDeviceEnumerator) -> Result<String> {
    let device = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole) }
        .context("GetDefaultAudioEndpoint")?;
    endpoint_id(&device)
}

fn endpoint_id(device: &windows::Win32::Media::Audio::IMMDevice) -> Result<String> {
    let pw = unsafe { device.GetId() }.context("IMMDevice::GetId")?;
    let s = unsafe { pw.to_string() }.context("endpoint id not utf-8")?;
    unsafe { CoTaskMemFree(Some(pw.0 as *const _)) };
    Ok(s)
}

/// Every active render endpoint as `(id, is_default)`.
pub fn render_endpoints() -> Result<Vec<(String, bool)>> {
    let enumerator: IMMDeviceEnumerator =
        unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
            .context("CoCreateInstance(MMDeviceEnumerator)")?;
    let default_id = default_endpoint_id(&enumerator).unwrap_or_default();
    let collection = unsafe { enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) }
        .context("EnumAudioEndpoints")?;
    let count = unsafe { collection.GetCount() }.context("GetCount")?;
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count {
        let device = unsafe { collection.Item(i) }.context("device item")?;
        let id = endpoint_id(&device)?;
        out.push((id.clone(), id == default_id));
    }
    Ok(out)
}

/// Smallest legal period: a multiple of the fundamental period inside
/// `[min, max]`. Returns `None` when the driver's numbers are unusable.
fn choose_period(fundamental: u32, min: u32, max: u32, default: u32) -> Option<u32> {
    if fundamental == 0 || min == 0 || max < min {
        return None;
    }
    // `steps * fundamental` can overflow u32 for absurd driver values
    let aligned = min.div_ceil(fundamental).checked_mul(fundamental)?;
    if aligned <= max {
        return Some(aligned);
    }
    // the whole range is below one fundamental step: fall back to default if it
    // is legal, otherwise refuse rather than hand WASAPI an invalid period
    if default >= min && default <= max && default.is_multiple_of(fundamental) {
        Some(default)
    } else {
        None
    }
}

/// Open the default render endpoint in shared event-driven mode and start
/// nothing yet: the caller owns the returned client.
pub fn open_default() -> Result<Output> {
    let enumerator: IMMDeviceEnumerator =
        unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
            .context("CoCreateInstance(MMDeviceEnumerator)")?;
    let id = default_endpoint_id(&enumerator)?;
    let device = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole) }
        .context("GetDefaultAudioEndpoint")?;

    // IAudioClient always exists; IAudioClient3 is Windows 10+ only, so it is
    // requested separately and its absence just selects the plain shared path
    let client: IAudioClient =
        unsafe { device.Activate(CLSCTX_ALL, None) }.context("IAudioClient activation")?;
    let client3: Option<IAudioClient3> = client.cast().ok();

    let format = MixFormat(unsafe { client.GetMixFormat() }.context("GetMixFormat")?);
    let fmt = format.0;
    let parsed = describe_format(fmt);

    let (mut default_p, mut fundamental_p, mut min_p, mut max_p) = (0u32, 0u32, 0u32, 0u32);
    // BMSNT_AUDIO_NO_CLIENT3=1 forces the plain shared path, so the fallback can
    // be exercised on hardware that does offer IAudioClient3 periods
    let force_fallback = std::env::var("BMSNT_AUDIO_NO_CLIENT3").is_ok();
    let periods = match (client3.as_ref(), force_fallback) {
        (Some(c3), false) => unsafe {
            c3.GetSharedModeEnginePeriod(
                fmt,
                &mut default_p,
                &mut fundamental_p,
                &mut min_p,
                &mut max_p,
            )
        },
        _ => Err(windows::core::Error::from(
            windows::Win32::Foundation::E_FAIL,
        )),
    };

    let chosen = periods
        .ok()
        .and_then(|()| choose_period(fundamental_p, min_p, max_p, default_p));

    let mut period_frames = 0u32;
    let event_callbacks = AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
    match (chosen, client3.as_ref()) {
        (Some(p), Some(c3)) => {
            period_frames = p;
            unsafe { c3.InitializeSharedAudioStream(event_callbacks, p, fmt, None) }
                .context("InitializeSharedAudioStream")?;
        }
        _ => {
            // no IAudioClient3, or no usable periods: plain shared init with the
            // engine-chosen period
            // Shared event-driven streams must ask for zero duration and zero
            // periodicity: the engine owns both. A non-zero duration here makes
            // Initialize fail on devices where IAudioClient3 periods are absent.
            unsafe {
                client.Initialize(AUDCLNT_SHAREMODE_SHARED, event_callbacks, 0, 0, fmt, None)
            }
            .context("IAudioClient::Initialize(shared)")?;
        }
    }

    let event =
        EventHandle(unsafe { CreateEventW(None, false, false, None) }.context("CreateEventW")?);
    unsafe { client.SetEventHandle(event.0) }.context("SetEventHandle")?;

    let buffer_frames = unsafe { client.GetBufferSize() }.context("GetBufferSize")?;
    let stream_latency_hns = unsafe { client.GetStreamLatency() }.context("GetStreamLatency")?;
    let render: IAudioRenderClient =
        unsafe { client.GetService() }.context("GetService(render)")?;
    // IAudioClock is how the game learns what has actually been played, instead
    // of trusting the number of frames we handed to the buffer
    let clock: IAudioClock = unsafe { client.GetService() }.context("GetService(clock)")?;

    // `format` drops here, freeing the COM allocation
    Ok(Output {
        client,
        render,
        clock,
        event,
        info: StreamInfo {
            endpoint_id: id,
            sample_rate: parsed.sample_rate,
            channels: parsed.channels,
            bits_per_sample: parsed.bits_per_sample,
            is_float: parsed.is_float,
            is_pcm: parsed.is_pcm,
            block_align: parsed.block_align,
            buffer_frames,
            period_frames,
            default_period_frames: default_p,
            fundamental_period_frames: fundamental_p,
            min_period_frames: min_p,
            max_period_frames: max_p,
            stream_latency_hns,
        },
    })
}

/// Loopback capture of the default render endpoint: what the device is actually
/// playing, not what we asked it to play. Used to verify that a pause really
/// stops the sound at the frame the transport believes.
pub struct Loopback {
    pub client: IAudioClient,
    pub capture: IAudioCaptureClient,
    pub info: StreamInfo,
}

/// Open loopback capture **on the endpoint the renderer already opened**, by its
/// id. Selecting the default endpoint again would be a different device on
/// systems where the console and multimedia defaults differ — and would capture
/// someone else's silence.
///
/// The capture is event-driven (`AUDCLNT_STREAMFLAGS_LOOPBACK` with
/// `AUDCLNT_STREAMFLAGS_EVENTCALLBACK` and its own wait handle); `EventHandle`
/// is returned so the caller can wait on it.
pub fn open_loopback(endpoint_id: &str) -> Result<(Loopback, EventHandle)> {
    let enumerator: IMMDeviceEnumerator =
        unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
            .context("CoCreateInstance(MMDeviceEnumerator)")?;
    let wide: Vec<u16> = endpoint_id
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let device = unsafe { enumerator.GetDevice(PCWSTR(wide.as_ptr())) }
        .context("IMMDeviceEnumerator::GetDevice")?;
    let client: IAudioClient =
        unsafe { device.Activate(CLSCTX_ALL, None) }.context("IAudioClient activation")?;

    let format = MixFormat(unsafe { client.GetMixFormat() }.context("GetMixFormat")?);
    let fmt = format.0;
    let parsed = describe_format(fmt);

    let event =
        EventHandle(unsafe { CreateEventW(None, false, false, None) }.context("CreateEventW")?);
    unsafe {
        client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            0,
            0,
            fmt,
            None,
        )
    }
    .context("IAudioClient::Initialize(loopback)")?;
    unsafe { client.SetEventHandle(event.0) }.context("SetEventHandle(loopback)")?;

    let capture: IAudioCaptureClient =
        unsafe { client.GetService() }.context("GetService(capture)")?;
    let buffer_frames = unsafe { client.GetBufferSize() }.context("GetBufferSize")?;
    unsafe { client.Start() }.context("IAudioClient::Start(loopback)")?;

    Ok((
        Loopback {
            client,
            capture,
            info: StreamInfo {
                endpoint_id: endpoint_id.to_string(),
                sample_rate: parsed.sample_rate,
                channels: parsed.channels,
                bits_per_sample: parsed.bits_per_sample,
                is_float: parsed.is_float,
                is_pcm: parsed.is_pcm,
                block_align: parsed.block_align,
                buffer_frames,
                period_frames: 0,
                default_period_frames: 0,
                fundamental_period_frames: 0,
                min_period_frames: 0,
                max_period_frames: 0,
                stream_latency_hns: 0,
            },
        },
        event,
    ))
}

#[cfg(test)]
mod tests {
    use super::choose_period;

    #[test]
    fn rejects_unusable_driver_values() {
        // fundamental of zero, or an inverted range, must not produce a period
        assert_eq!(choose_period(0, 480, 480, 480), None);
        assert_eq!(choose_period(480, 1000, 500, 480), None);
        assert_eq!(choose_period(480, 0, 480, 480), None);
    }

    #[test]
    fn picks_smallest_aligned_period() {
        // already aligned: stays as is
        assert_eq!(choose_period(480, 480, 480, 480), Some(480));
        // not aligned: rounds up to the next fundamental step
        assert_eq!(choose_period(480, 500, 1000, 480), Some(960));
        assert_eq!(choose_period(144, 100, 1000, 480), Some(144));
    }

    #[test]
    fn falls_back_to_default_when_aligned_step_exceeds_max() {
        // 960 > max, but 960 is not multiple-free... default 960 is legal here
        assert_eq!(choose_period(480, 500, 959, 960), None);
        // default fits and is aligned
        assert_eq!(choose_period(480, 500, 600, 0), None);
        assert_eq!(choose_period(2, 5, 9, 8), Some(6));
    }

    #[test]
    fn does_not_overflow_on_absurd_bounds() {
        // steps * fundamental would wrap around; refusal instead of a bogus value
        assert_eq!(choose_period(480, u32::MAX - 10, u32::MAX, 0), None);
    }
}
