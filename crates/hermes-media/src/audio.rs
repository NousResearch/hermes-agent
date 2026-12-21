//! Audio container detection, WAV PCM16 framing, payload limits, voice activity
//! detection, and normalized wake-word matching.
//!
//! The module intentionally stays dependency-free and allocation-light: container
//! sniffing inspects only fixed magic prefixes, WAV parsing walks chunk headers,
//! and VAD works on caller-supplied PCM16 frames so it composes with any capture
//! backend.

use std::path::Path;
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};

use crate::voice::MAX_VOICE_TURN_CHARS;

/// Hard upper bound for any audio payload accepted by this crate (25 MiB).
pub const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;

/// Length in bytes of a canonical PCM16 WAV header.
pub const WAV_HEADER_BYTES: usize = 44;

/// Bits per sample used by every WAV this module builds or parses.
pub const PCM16_BITS_PER_SAMPLE: u16 = 16;

/// WAV format tag for uncompressed integer PCM.
const WAV_FORMAT_PCM: u16 = 1;

/// Number of PCM16 samples represented by one unit of normalized energy.
const PCM16_SCALE: f64 = 32_768.0;

/// Supported audio container and raw-sample formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    /// RIFF/WAVE container carrying PCM16 samples.
    Wav,
    /// MPEG audio layers I-III, including ID3v2-prefixed streams.
    Mp3,
    /// Ogg container (Vorbis or Opus).
    Ogg,
    /// Native FLAC stream.
    Flac,
    /// WebM/Matroska audio container.
    Webm,
    /// ISO base media (MP4/M4A) audio container.
    M4a,
    /// Headerless signed 16-bit little-endian PCM samples.
    Pcm16,
}

impl AudioFormat {
    /// Stable lowercase identifier used in tool metadata and configuration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Ogg => "ogg",
            Self::Flac => "flac",
            Self::Webm => "webm",
            Self::M4a => "m4a",
            Self::Pcm16 => "pcm16",
        }
    }

    /// Canonical MIME type for the format.
    #[must_use]
    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Mp3 => "audio/mpeg",
            Self::Ogg => "audio/ogg",
            Self::Flac => "audio/flac",
            Self::Webm => "audio/webm",
            Self::M4a => "audio/mp4",
            Self::Pcm16 => "audio/L16",
        }
    }

    /// Conventional filename extension (without a leading dot).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Ogg => "ogg",
            Self::Flac => "flac",
            Self::Webm => "webm",
            Self::M4a => "m4a",
            Self::Pcm16 => "pcm",
        }
    }

    /// Parse a format from a case-insensitive name or extension.
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        let normalized = raw.trim().trim_start_matches('.').to_ascii_lowercase();
        match normalized.as_str() {
            "wav" | "wave" => Some(Self::Wav),
            "mp3" | "mpga" | "mpeg" => Some(Self::Mp3),
            "ogg" | "oga" | "opus" | "vorbis" => Some(Self::Ogg),
            "flac" => Some(Self::Flac),
            "webm" | "matroska" | "mkv" => Some(Self::Webm),
            "m4a" | "m4b" | "mp4" | "aac" => Some(Self::M4a),
            "pcm" | "pcm16" | "raw" | "s16le" => Some(Self::Pcm16),
            _ => None,
        }
    }

    /// Infer a format from a path's extension.
    #[must_use]
    pub fn from_path(path: &Path) -> Option<Self> {
        path.extension()
            .and_then(|extension| extension.to_str())
            .and_then(Self::from_name)
    }
}

/// Detect a container format from its leading magic bytes.
///
/// Headerless [`AudioFormat::Pcm16`] cannot be recognized structurally and yields
/// `None`; use [`sniff_audio_format_or_pcm16`] when raw PCM is also acceptable.
#[must_use]
pub fn sniff_audio_format(bytes: &[u8]) -> Option<AudioFormat> {
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        return Some(AudioFormat::Wav);
    }
    if bytes.starts_with(b"ID3") {
        return Some(AudioFormat::Mp3);
    }
    if bytes.len() >= 4 && bytes.starts_with(b"OggS") {
        return Some(AudioFormat::Ogg);
    }
    if bytes.starts_with(b"fLaC") {
        return Some(AudioFormat::Flac);
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Some(AudioFormat::Webm);
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let brand = &bytes[8..12];
        if matches!(
            brand,
            b"M4A " | b"M4B " | b"M4P " | b"mp42" | b"isom" | b"iso2" | b"dash"
        ) {
            return Some(AudioFormat::M4a);
        }
    }
    if is_mpeg_audio_frame(bytes) {
        return Some(AudioFormat::Mp3);
    }
    None
}

/// Detect a container, falling back to raw PCM16 for a non-empty even byte stream.
///
/// The fallback is deliberately opt-in because arbitrary binary data is
/// indistinguishable from headerless samples.
#[must_use]
pub fn sniff_audio_format_or_pcm16(bytes: &[u8]) -> Option<AudioFormat> {
    sniff_audio_format(bytes).or_else(|| {
        (!bytes.is_empty() && bytes.len().is_multiple_of(2)).then_some(AudioFormat::Pcm16)
    })
}

/// Whether `bytes` begins with a plausible MPEG audio frame header.
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    if bytes.len() < 3 || bytes[0] != 0xFF {
        return false;
    }
    let sync_and_flags = bytes[1];
    if sync_and_flags & 0xE0 != 0xE0 {
        return false;
    }
    // Layer bits `00` are reserved; version bits `01` are reserved.
    if sync_and_flags & 0x06 == 0 || sync_and_flags & 0x18 == 0x08 {
        return false;
    }
    // Reject the free/invalid bitrate index and reserved sample-rate index.
    let rate_index = bytes[2];
    rate_index & 0xF0 != 0xF0 && rate_index & 0x0C != 0x0C
}

/// Validate an audio payload length against [`MAX_AUDIO_BYTES`].
pub fn ensure_audio_size(len: usize) -> HermesResult<()> {
    if len == 0 {
        return Err(HermesError::Validation(
            "audio payload must not be empty".to_owned(),
        ));
    }
    if len > MAX_AUDIO_BYTES {
        return Err(HermesError::Validation(format!(
            "audio payload of {len} bytes exceeds the {MAX_AUDIO_BYTES}-byte limit"
        )));
    }
    Ok(())
}

/// Metadata recovered from an audio payload.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AudioMetadata {
    /// Detected container or raw format.
    pub format: AudioFormat,
    /// Total payload length in bytes.
    pub byte_len: usize,
    /// Sample rate in Hertz when the container exposes it.
    pub sample_rate: Option<u32>,
    /// Channel count when the container exposes it.
    pub channels: Option<u16>,
    /// Duration in seconds when the container exposes enough information.
    pub duration_secs: Option<f64>,
}

/// Inspect an audio payload, enforcing [`MAX_AUDIO_BYTES`] and parsing known headers.
#[allow(clippy::cast_precision_loss)]
pub fn inspect_audio(bytes: &[u8]) -> HermesResult<AudioMetadata> {
    ensure_audio_size(bytes.len())?;
    let format = sniff_audio_format_or_pcm16(bytes).ok_or_else(|| {
        HermesError::Validation("unrecognized audio container or raw PCM payload".to_owned())
    })?;
    let mut metadata = AudioMetadata {
        format,
        byte_len: bytes.len(),
        sample_rate: None,
        channels: None,
        duration_secs: None,
    };
    match format {
        AudioFormat::Wav => {
            let header = parse_wav_header(bytes)?;
            metadata.sample_rate = Some(header.sample_rate);
            metadata.channels = Some(header.channels);
            let frames = u64::from(header.data_len)
                / (u64::from(header.channels) * u64::from(header.bits_per_sample / 8));
            metadata.duration_secs = Some(frames as f64 / f64::from(header.sample_rate));
        }
        AudioFormat::Flac => {
            if let Some((sample_rate, channels, duration_secs)) = parse_flac_streaminfo(bytes) {
                metadata.sample_rate = Some(sample_rate);
                metadata.channels = Some(channels);
                metadata.duration_secs = Some(duration_secs);
            }
        }
        AudioFormat::Mp3
        | AudioFormat::Ogg
        | AudioFormat::Webm
        | AudioFormat::M4a
        | AudioFormat::Pcm16 => {}
    }
    Ok(metadata)
}

/// Parse the FLAC STREAMINFO metadata block for sample rate, channels, and duration.
#[allow(clippy::cast_precision_loss)]
fn parse_flac_streaminfo(bytes: &[u8]) -> Option<(u32, u16, f64)> {
    if bytes.len() < 42 || !bytes.starts_with(b"fLaC") {
        return None;
    }
    let block_type = bytes[4] & 0x7F;
    if block_type != 0 {
        return None;
    }
    let block_len = u32::from_be_bytes([0, bytes[5], bytes[6], bytes[7]]);
    if block_len < 34 || bytes.len() < 8 + usize::try_from(block_len).ok()? {
        return None;
    }
    let info = &bytes[8..8 + 34];
    let sample_rate =
        (u32::from(info[10]) << 12) | (u32::from(info[11]) << 4) | (u32::from(info[12]) >> 4);
    let channels = u16::from((info[12] >> 1) & 0x07) + 1;
    let total_samples = (u64::from(info[13] & 0x0F) << 32)
        | (u64::from(info[14]) << 24)
        | (u64::from(info[15]) << 16)
        | (u64::from(info[16]) << 8)
        | u64::from(info[17]);
    if sample_rate == 0 || total_samples == 0 {
        return None;
    }
    Some((
        sample_rate,
        channels,
        total_samples as f64 / f64::from(sample_rate),
    ))
}

/// Parsed and validated canonical PCM16 WAV header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavHeader {
    /// Sample rate in Hertz.
    pub sample_rate: u32,
    /// Channel count (one or two).
    pub channels: u16,
    /// Bits per sample (always 16).
    pub bits_per_sample: u16,
    /// Declared size of the `data` chunk in bytes.
    pub data_len: u32,
    /// Byte offset at which sample data begins.
    pub data_offset: u32,
}

/// Build a canonical 44-byte-header PCM16 mono/stereo WAV payload.
pub fn build_wav_pcm16(samples: &[i16], sample_rate: u32, channels: u16) -> HermesResult<Vec<u8>> {
    if channels != 1 && channels != 2 {
        return Err(HermesError::Validation(format!(
            "WAV builder supports mono or stereo, got {channels} channels"
        )));
    }
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(HermesError::Validation(format!(
            "WAV sample rate {sample_rate} is outside 8000..=192000 Hz"
        )));
    }
    if !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(HermesError::Validation(format!(
            "WAV sample count {} is not divisible by {channels} channels",
            samples.len()
        )));
    }
    let data_len = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| HermesError::Validation("WAV sample byte length overflowed".to_owned()))?;
    let total_len = data_len
        .checked_add(WAV_HEADER_BYTES)
        .ok_or_else(|| HermesError::Validation("WAV total byte length overflowed".to_owned()))?;
    if total_len > MAX_AUDIO_BYTES {
        return Err(HermesError::Validation(format!(
            "WAV payload of {total_len} bytes exceeds the {MAX_AUDIO_BYTES}-byte limit"
        )));
    }
    let data_len = u32::try_from(data_len)
        .map_err(|_| HermesError::Validation("WAV data chunk exceeds u32".to_owned()))?;
    let block_align = channels
        .checked_mul(PCM16_BITS_PER_SAMPLE / 8)
        .ok_or_else(|| HermesError::Validation("WAV block alignment overflowed".to_owned()))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| HermesError::Validation("WAV byte rate overflowed".to_owned()))?;
    let riff_size = data_len
        .checked_add(36)
        .ok_or_else(|| HermesError::Validation("WAV RIFF size overflowed".to_owned()))?;

    let mut payload = Vec::with_capacity(total_len);
    payload.extend_from_slice(b"RIFF");
    payload.extend_from_slice(&riff_size.to_le_bytes());
    payload.extend_from_slice(b"WAVE");
    payload.extend_from_slice(b"fmt ");
    payload.extend_from_slice(&16_u32.to_le_bytes());
    payload.extend_from_slice(&WAV_FORMAT_PCM.to_le_bytes());
    payload.extend_from_slice(&channels.to_le_bytes());
    payload.extend_from_slice(&sample_rate.to_le_bytes());
    payload.extend_from_slice(&byte_rate.to_le_bytes());
    payload.extend_from_slice(&block_align.to_le_bytes());
    payload.extend_from_slice(&PCM16_BITS_PER_SAMPLE.to_le_bytes());
    payload.extend_from_slice(b"data");
    payload.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(payload)
}

/// Parse and validate a canonical PCM16 mono/stereo WAV payload.
pub fn parse_wav_header(bytes: &[u8]) -> HermesResult<WavHeader> {
    if bytes.len() < 12 || !bytes.starts_with(b"RIFF") || &bytes[8..12] != b"WAVE" {
        return Err(HermesError::Validation(
            "payload is not a RIFF/WAVE stream".to_owned(),
        ));
    }
    let mut offset = 12_usize;
    let mut format: Option<(u16, u32)> = None;
    let mut data: Option<(u32, u32)> = None;
    while offset.saturating_add(8) <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        let data_start = offset + 8;
        let data_end = usize::try_from(chunk_size)
            .ok()
            .and_then(|size| data_start.checked_add(size))
            .ok_or_else(|| HermesError::Validation("WAV chunk size overflowed".to_owned()))?;
        if data_end > bytes.len() {
            return Err(HermesError::Validation(format!(
                "WAV chunk at offset {offset} extends past the payload"
            )));
        }
        match chunk_id {
            b"fmt " => {
                if format.is_some() {
                    return Err(HermesError::Validation(
                        "WAV payload contains duplicate fmt chunks".to_owned(),
                    ));
                }
                if chunk_size < 16 {
                    return Err(HermesError::Validation(
                        "WAV fmt chunk is shorter than 16 bytes".to_owned(),
                    ));
                }
                let format_tag = u16::from_le_bytes([bytes[data_start], bytes[data_start + 1]]);
                let channels = u16::from_le_bytes([bytes[data_start + 2], bytes[data_start + 3]]);
                let sample_rate = u32::from_le_bytes([
                    bytes[data_start + 4],
                    bytes[data_start + 5],
                    bytes[data_start + 6],
                    bytes[data_start + 7],
                ]);
                let bits = u16::from_le_bytes([bytes[data_start + 14], bytes[data_start + 15]]);
                if format_tag != WAV_FORMAT_PCM {
                    return Err(HermesError::Validation(format!(
                        "WAV format tag {format_tag} is not integer PCM"
                    )));
                }
                if channels != 1 && channels != 2 {
                    return Err(HermesError::Validation(format!(
                        "WAV parser supports mono or stereo, got {channels} channels"
                    )));
                }
                if sample_rate == 0 {
                    return Err(HermesError::Validation(
                        "WAV sample rate must be non-zero".to_owned(),
                    ));
                }
                if bits != PCM16_BITS_PER_SAMPLE {
                    return Err(HermesError::Validation(format!(
                        "WAV bit depth {bits} is not PCM16"
                    )));
                }
                format = Some((channels, sample_rate));
            }
            b"data" => {
                if data.is_some() {
                    return Err(HermesError::Validation(
                        "WAV payload contains duplicate data chunks".to_owned(),
                    ));
                }
                let offset_u32 = u32::try_from(data_start).map_err(|_| {
                    HermesError::Validation("WAV data offset exceeds u32".to_owned())
                })?;
                data = Some((chunk_size, offset_u32));
            }
            _ => {}
        }
        offset = data_end;
        if chunk_size % 2 == 1 {
            offset = offset.saturating_add(1);
        }
    }
    let (channels, sample_rate) =
        format.ok_or_else(|| HermesError::Validation("WAV payload has no fmt chunk".to_owned()))?;
    let (data_len, data_offset) =
        data.ok_or_else(|| HermesError::Validation("WAV payload has no data chunk".to_owned()))?;
    let block_align = u32::from(channels) * u32::from(PCM16_BITS_PER_SAMPLE / 8);
    if !data_len.is_multiple_of(block_align) {
        return Err(HermesError::Validation(format!(
            "WAV data chunk of {data_len} bytes is not aligned to {block_align}-byte frames"
        )));
    }
    Ok(WavHeader {
        sample_rate,
        channels,
        bits_per_sample: PCM16_BITS_PER_SAMPLE,
        data_len,
        data_offset,
    })
}

/// Root-mean-square energy of PCM16 samples, normalized to `0.0..=1.0`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn pcm16_rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|sample| {
            let normalized = f64::from(*sample) / PCM16_SCALE;
            normalized * normalized
        })
        .sum();
    (sum / samples.len() as f64).sqrt()
}

/// Tunable thresholds for energy-based voice activity detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    /// Minimum normalized RMS energy considered speech (`0.0..=1.0`).
    pub energy_threshold: f64,
    /// Consecutive voiced frames required to transition into speech.
    pub min_speech_frames: usize,
    /// Consecutive silent frames required to transition out of speech.
    pub min_silence_frames: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.01,
            min_speech_frames: 2,
            min_silence_frames: 3,
        }
    }
}

/// State transition emitted by [`VadDetector::observe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadEvent {
    /// The frame is silence and no speech run is active.
    Silence,
    /// Speech just began on this frame.
    SpeechStarted,
    /// Speech is active (including short inter-word pauses).
    Speech,
    /// The trailing silence threshold was reached after speech.
    SpeechEnded,
}

/// Energy-based VAD with speech-start and hangover hysteresis.
#[derive(Debug, Clone, Default)]
pub struct VadDetector {
    config: VadConfig,
    active: bool,
    speech_frames: usize,
    silence_frames: usize,
}

impl VadDetector {
    /// Create a detector after validating `config`.
    pub fn new(config: VadConfig) -> HermesResult<Self> {
        if !config.energy_threshold.is_finite()
            || config.energy_threshold <= 0.0
            || config.energy_threshold > 1.0
        {
            return Err(HermesError::Validation(
                "VAD energy threshold must be in (0.0, 1.0]".to_owned(),
            ));
        }
        if config.min_speech_frames == 0 || config.min_silence_frames == 0 {
            return Err(HermesError::Validation(
                "VAD frame run lengths must be at least one".to_owned(),
            ));
        }
        Ok(Self {
            config,
            active: false,
            speech_frames: 0,
            silence_frames: 0,
        })
    }

    /// Configuration this detector was constructed with.
    #[must_use]
    pub fn config(&self) -> VadConfig {
        self.config
    }

    /// Whether a speech run is currently active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Feed one PCM16 frame and return the resulting state transition.
    pub fn observe(&mut self, samples: &[i16]) -> VadEvent {
        let voiced = pcm16_rms(samples) >= self.config.energy_threshold;
        if voiced {
            self.speech_frames = self.speech_frames.saturating_add(1);
            self.silence_frames = 0;
        } else {
            self.silence_frames = self.silence_frames.saturating_add(1);
            self.speech_frames = 0;
        }
        if !self.active {
            if voiced && self.speech_frames >= self.config.min_speech_frames {
                self.active = true;
                return VadEvent::SpeechStarted;
            }
            return VadEvent::Silence;
        }
        if !voiced && self.silence_frames >= self.config.min_silence_frames {
            self.active = false;
            return VadEvent::SpeechEnded;
        }
        VadEvent::Speech
    }

    /// Reset all accumulated state without changing the configuration.
    pub fn reset(&mut self) {
        self.active = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
    }
}

/// Case-insensitive normalized phrase matcher with a cooldown window.
#[derive(Debug, Clone)]
pub struct WakeWordMatcher {
    phrase: String,
    normalized: String,
    cooldown: Duration,
    last_match: Option<Instant>,
}

impl WakeWordMatcher {
    /// Create a matcher for `phrase`, triggering at most once per `cooldown`.
    pub fn new(phrase: &str, cooldown: Duration) -> HermesResult<Self> {
        let normalized = normalize_phrase(phrase);
        if normalized.is_empty() {
            return Err(HermesError::Validation(
                "wake-word phrase must contain at least one word character".to_owned(),
            ));
        }
        Ok(Self {
            phrase: phrase.trim().to_owned(),
            normalized,
            cooldown,
            last_match: None,
        })
    }

    /// Original phrase supplied at construction.
    #[must_use]
    pub fn phrase(&self) -> &str {
        &self.phrase
    }

    /// Cooldown enforced between triggered matches.
    #[must_use]
    pub const fn cooldown(&self) -> Duration {
        self.cooldown
    }

    /// Stateless case/punctuation-insensitive phrase match.
    ///
    /// Transcripts longer than [`crate::voice::MAX_VOICE_TURN_CHARS`] scalar values
    /// are rejected before normalization so oversized ambient audio cannot drive
    /// unbounded work.
    #[must_use]
    pub fn matches(&self, transcript: &str) -> bool {
        if transcript.chars().nth(MAX_VOICE_TURN_CHARS).is_some() {
            return false;
        }
        contains_phrase(&normalize_phrase(transcript), &self.normalized)
    }

    /// Match and apply the cooldown using the current instant.
    pub fn check(&mut self, transcript: &str) -> bool {
        self.check_at(transcript, Instant::now())
    }

    /// Match at an explicit instant, enabling deterministic cooldown tests.
    pub fn check_at(&mut self, transcript: &str, now: Instant) -> bool {
        if !self.matches(transcript) {
            return false;
        }
        if let Some(last_match) = self.last_match
            && now.saturating_duration_since(last_match) < self.cooldown
        {
            return false;
        }
        self.last_match = Some(now);
        true
    }

    /// Clear the cooldown state.
    pub fn reset(&mut self) {
        self.last_match = None;
    }
}

/// Normalize text to lowercase alphanumeric words separated by single spaces.
#[must_use]
pub fn normalize_phrase(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    for character in text.chars().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() {
            normalized.push(character);
        } else if !normalized.is_empty() && !normalized.ends_with(' ') {
            normalized.push(' ');
        }
    }
    normalized.trim_end().to_owned()
}

/// Whether normalized `haystack` contains `needle` as a whole word sequence.
fn contains_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut search_from = 0_usize;
    while search_from <= haystack.len() {
        let Some(relative) = haystack[search_from..].find(needle) else {
            return false;
        };
        let start = search_from + relative;
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| c == ' ');
        let after_ok = haystack[end..].chars().next().is_none_or(|c| c == ' ');
        if before_ok && after_ok {
            return true;
        }
        let advance = haystack[start..]
            .chars()
            .next()
            .map_or(needle.len().max(1), char::len_utf8);
        search_from = start + advance;
    }
    false
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sniff_audio_format_excludes_rf64() {
        let mut rf64 = [0_u8; 16];
        rf64[..4].copy_from_slice(b"RF64");
        rf64[8..12].copy_from_slice(b"WAVE");
        assert_eq!(sniff_audio_format(&rf64), None);
        assert_eq!(
            sniff_audio_format(&build_wav_pcm16(&[0, 0], 16_000, 1).unwrap()),
            Some(AudioFormat::Wav)
        );
    }

    #[test]
    fn wav_parser_rejects_duplicate_fmt_and_data_chunks() {
        let wav = build_wav_pcm16(&[1, 2, 3, 4], 16_000, 1).unwrap();

        let mut duplicate_fmt = wav.clone();
        duplicate_fmt.truncate(36);
        duplicate_fmt.extend_from_slice(&wav[12..]);
        let error = parse_wav_header(&duplicate_fmt).unwrap_err();
        assert!(error.to_string().contains("duplicate fmt"), "{error}");

        let mut duplicate_data = wav;
        let data_chunk = duplicate_data[36..].to_vec();
        duplicate_data.extend_from_slice(&data_chunk);
        let error = parse_wav_header(&duplicate_data).unwrap_err();
        assert!(error.to_string().contains("duplicate data"), "{error}");
    }

    #[test]
    fn wake_word_matcher_rejects_oversized_transcripts() {
        let matcher = WakeWordMatcher::new("hey hermes", Duration::ZERO).unwrap();
        let prefix = "hey hermes ";
        let within = format!(
            "{prefix}{}",
            "a".repeat(MAX_VOICE_TURN_CHARS - prefix.len())
        );
        assert_eq!(within.chars().count(), MAX_VOICE_TURN_CHARS);
        assert!(matcher.matches(&within));

        let oversized = format!("{within}a");
        assert_eq!(oversized.chars().count(), MAX_VOICE_TURN_CHARS + 1);
        assert!(!matcher.matches(&oversized));
    }
}
