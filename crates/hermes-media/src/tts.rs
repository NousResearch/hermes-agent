//! Text-to-speech provider contracts and hardened OpenAI, ElevenLabs, and local
//! command implementations.
//!
//! Remote providers validate their base URL with
//! [`crate::validate_media_endpoint`], disable redirects, bound the synthesized
//! audio to [`MAX_AUDIO_BYTES`], and redact both credential shapes and the exact
//! API key from error bodies. The command provider never invokes a shell: it receives
//! a pre-rendered argv vector, a cleared environment, and a hard deadline.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::audio::{AudioFormat, MAX_AUDIO_BYTES, ensure_audio_size};
use crate::http::{
    build_pinned_client, join_endpoint, read_bounded_response_with_secret, read_error_body,
    sanitize_secret_text, status_error, strip_control_chars, transport_error_with_secret,
    truncate_chars, validate_media_endpoint,
};
use crate::process::{
    CommandPlan, TempMediaFile, contains_placeholder, read_file_bounded, render_args, run_command,
    validate_substituted_option, validate_text_argument,
};

/// Maximum number of Unicode scalar values accepted in one synthesis request.
pub const MAX_TTS_TEXT_CHARS: usize = 4_096;

/// Request deadline for remote TTS providers.
const TTS_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum characters retained for ElevenLabs error `code` and `request_id` fields.
const MAX_ELEVENLABS_META_CHARS: usize = 256;

/// Maximum characters retained for ElevenLabs error `message` fields.
const MAX_ELEVENLABS_MESSAGE_CHARS: usize = 1_024;

/// Default OpenAI speech model.
const OPENAI_DEFAULT_MODEL: &str = "tts-1";

/// Default OpenAI voice.
const OPENAI_DEFAULT_VOICE: &str = "alloy";

/// Default ElevenLabs model.
const ELEVENLABS_DEFAULT_MODEL: &str = "eleven_multilingual_v2";

/// Default ElevenLabs voice identifier.
const ELEVENLABS_DEFAULT_VOICE: &str = "21m00Tcm4TlvDq8ikWAM";

/// Default command-provider timeout.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum standard-error bytes retained from a command provider.
const MAX_COMMAND_STDERR: usize = 64 * 1024;

/// One text-to-speech synthesis request.
#[derive(Debug, Clone, PartialEq)]
pub struct TtsRequest {
    /// Text to synthesize; whitespace-only text is rejected.
    pub text: String,
    /// Optional provider-specific voice identifier.
    pub voice: Option<String>,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Desired output container.
    pub format: AudioFormat,
    /// Optional playback speed multiplier (`0.25..=4.0`).
    pub speed: Option<f32>,
    /// Optional speaking-style instructions for providers that support them.
    pub instructions: Option<String>,
}

impl TtsRequest {
    /// Build a request with the default MP3 format and provider defaults.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            model: None,
            format: AudioFormat::Mp3,
            speed: None,
            instructions: None,
        }
    }

    /// Validate request bounds, metadata fields, and numeric ranges.
    pub fn validate(&self) -> HermesResult<()> {
        if self.text.trim().is_empty() {
            return Err(HermesError::Validation(
                "TTS text must not be empty".to_owned(),
            ));
        }
        if self.text.contains('\0') {
            return Err(HermesError::Validation(
                "TTS text must not contain NUL bytes".to_owned(),
            ));
        }
        let characters = self.text.chars().count();
        if characters > MAX_TTS_TEXT_CHARS {
            return Err(HermesError::Validation(format!(
                "TTS text of {characters} characters exceeds the {MAX_TTS_TEXT_CHARS}-character limit"
            )));
        }
        validate_label("TTS voice", self.voice.as_deref())?;
        validate_label("TTS model", self.model.as_deref())?;
        if let Some(instructions) = self.instructions.as_deref() {
            if instructions.contains('\0') {
                return Err(HermesError::Validation(
                    "TTS instructions must not contain NUL bytes".to_owned(),
                ));
            }
            let count = instructions.chars().count();
            if count > MAX_TTS_TEXT_CHARS {
                return Err(HermesError::Validation(format!(
                    "TTS instructions of {count} characters exceed the {MAX_TTS_TEXT_CHARS}-character limit"
                )));
            }
        }
        if let Some(speed) = self.speed
            && (!speed.is_finite() || !(0.25..=4.0).contains(&speed))
        {
            return Err(HermesError::Validation(format!(
                "TTS speed {speed} is outside 0.25..=4.0"
            )));
        }
        Ok(())
    }
}

impl Default for TtsRequest {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// Reject empty or control-bearing optional provider labels.
fn validate_label(label: &str, value: Option<&str>) -> HermesResult<()> {
    if let Some(value) = value {
        if value.trim().is_empty() {
            return Err(HermesError::Validation(format!(
                "{label} must not be empty"
            )));
        }
        if value.chars().any(char::is_control) {
            return Err(HermesError::Validation(format!(
                "{label} must not contain control characters"
            )));
        }
        if value.chars().count() > 256 {
            return Err(HermesError::Validation(format!(
                "{label} must be at most 256 characters"
            )));
        }
    }
    Ok(())
}

/// Synthetic audio returned by a TTS provider.
#[derive(Debug, Clone, PartialEq)]
pub struct TtsResponse {
    /// Encoded audio bytes, bounded by [`MAX_AUDIO_BYTES`].
    pub audio: Vec<u8>,
    /// Format of the returned bytes.
    pub format: AudioFormat,
    /// Upstream `Content-Type` header when one was supplied.
    pub content_type: Option<String>,
    /// PCM sample rate reported by the provider, or the OpenAI-compatible 24 kHz default.
    /// This is `None` for container formats and providers without a known raw-PCM rate.
    pub sample_rate: Option<u32>,
    /// Stable provider identifier that produced the audio.
    pub provider: String,
}

/// Asynchronous text-to-speech provider contract.
#[async_trait]
pub trait TtsProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Synthesize `request` into bounded audio bytes.
    async fn synthesize(&self, request: &TtsRequest) -> HermesResult<TtsResponse>;
}

/// OpenAI-compatible speech provider (`POST /v1/audio/speech`).
pub struct OpenAiTtsProvider {
    api_key: Zeroizing<String>,
    endpoint: Url,
    allow_loopback: bool,
}

impl fmt::Debug for OpenAiTtsProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiTtsProvider")
            .field("endpoint", &self.endpoint.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl OpenAiTtsProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    ///
    /// Intended for local mock servers and on-device OpenAI-compatible gateways.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "OpenAI TTS API key is not configured".to_owned(),
            ));
        }
        let base = validate_media_endpoint(base_url, allow_loopback)?;
        let endpoint = join_endpoint(&base, "v1/audio/speech")?;
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            endpoint,
            allow_loopback,
        })
    }

    /// Fully resolved synthesis endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }
}

#[async_trait]
impl TtsProvider for OpenAiTtsProvider {
    fn name(&self) -> &str {
        "openai-tts"
    }

    async fn synthesize(&self, request: &TtsRequest) -> HermesResult<TtsResponse> {
        request.validate()?;
        let voice = request.voice.as_deref().unwrap_or(OPENAI_DEFAULT_VOICE);
        let model = request.model.as_deref().unwrap_or(OPENAI_DEFAULT_MODEL);
        let mut body = Map::new();
        body.insert("model".to_owned(), json!(model));
        body.insert("input".to_owned(), json!(request.text));
        body.insert("voice".to_owned(), json!(voice));
        body.insert(
            "response_format".to_owned(),
            json!(openai_response_format(request.format)),
        );
        if let Some(speed) = request.speed {
            body.insert("speed".to_owned(), json!(speed));
        }
        if let Some(instructions) = request.instructions.as_deref() {
            body.insert("instructions".to_owned(), json!(instructions));
        }
        let (endpoint, client) =
            build_pinned_client(self.endpoint.as_str(), self.allow_loopback, TTS_TIMEOUT).await?;
        let idempotency_key = uuid::Uuid::new_v4().to_string();
        let response = client
            .post(endpoint)
            .bearer_auth(self.api_key.as_str())
            .header("x-idempotency-key", idempotency_key)
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("OpenAI TTS", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "OpenAI TTS",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let sample_rate = (request.format == AudioFormat::Pcm16)
            .then(|| response_sample_rate(&response).unwrap_or(24_000));
        let content_type = header_string(&response, CONTENT_TYPE);
        let audio = read_bounded_response_with_secret(
            response,
            MAX_AUDIO_BYTES,
            "OpenAI TTS",
            Some(self.api_key.as_str()),
        )
        .await?;
        ensure_audio_size(audio.len())?;
        Ok(TtsResponse {
            audio,
            format: request.format,
            content_type,
            sample_rate,
            provider: self.name().to_owned(),
        })
    }
}

/// Map an [`AudioFormat`] onto the OpenAI `response_format` vocabulary.
const fn openai_response_format(format: AudioFormat) -> &'static str {
    match format {
        AudioFormat::Wav => "wav",
        AudioFormat::Mp3 => "mp3",
        AudioFormat::Ogg | AudioFormat::Webm => "opus",
        AudioFormat::Flac => "flac",
        AudioFormat::M4a => "aac",
        AudioFormat::Pcm16 => "pcm",
    }
}

fn response_sample_rate(response: &reqwest::Response) -> Option<u32> {
    if let Some(rate) = header_string(
        response,
        reqwest::header::HeaderName::from_static("x-audio-sample-rate"),
    )
    .as_deref()
    .and_then(parse_sample_rate)
    {
        return Some(rate);
    }
    let content_type = header_string(response, CONTENT_TYPE)?;
    content_type.split(';').skip(1).find_map(|parameter| {
        let (name, value) = parameter.trim().split_once('=')?;
        (name.trim().eq_ignore_ascii_case("rate"))
            .then(|| parse_sample_rate(value))
            .flatten()
    })
}

fn parse_sample_rate(raw: &str) -> Option<u32> {
    raw.trim()
        .trim_matches('"')
        .parse::<u32>()
        .ok()
        .filter(|rate| (8_000..=192_000).contains(rate))
}

/// Extract a response header as an owned UTF-8 string.
fn header_string(
    response: &reqwest::Response,
    name: reqwest::header::HeaderName,
) -> Option<String> {
    response
        .headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// Structured ElevenLabs error payload with sanitized diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElevenLabsError {
    /// HTTP status code returned by ElevenLabs.
    pub status: u16,
    /// Provider error code/status string when supplied.
    pub code: Option<String>,
    /// Sanitized, human-readable error message.
    pub message: String,
    /// Provider request identifier for support escalation, when supplied.
    pub request_id: Option<String>,
}

impl fmt::Display for ElevenLabsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "ElevenLabs API error (HTTP {}", self.status)?;
        if let Some(code) = self.code.as_deref() {
            write!(formatter, " [{code}]")?;
        }
        write!(formatter, ": {}", self.message)?;
        if let Some(request_id) = self.request_id.as_deref() {
            write!(formatter, " (request_id={request_id})")?;
        }
        Ok(())
    }
}

impl std::error::Error for ElevenLabsError {}

impl From<ElevenLabsError> for HermesError {
    fn from(value: ElevenLabsError) -> Self {
        Self::Provider(value.to_string())
    }
}

/// Parse an ElevenLabs error body into a structured, credential-free error.
///
/// Scrub secrets, strip control characters, and truncate a short ElevenLabs metadata field.
fn sanitize_elevenlabs_field(raw: &str, api_key: Option<&str>, max_chars: usize) -> Option<String> {
    let scrubbed = sanitize_secret_text(raw, api_key);
    let cleaned = strip_control_chars(&scrubbed);
    let trimmed = cleaned.trim();
    (!trimmed.is_empty()).then(|| truncate_chars(trimmed, max_chars))
}

/// Supports the documented `{"detail":{"status":...,"message":...}}` shape, plain
/// `detail` strings, `{"error":{...}}`, and flat `message`/`code` objects. All
/// extracted fields and the fallback raw body pass through exact-value and
/// shape-based redaction plus length truncation.
#[must_use]
pub fn parse_elevenlabs_error(status: u16, body: &str, api_key: Option<&str>) -> ElevenLabsError {
    let parsed = serde_json::from_str::<Value>(body).ok();
    let detail = parsed.as_ref().and_then(|value| value.get("detail"));
    let error_object = parsed.as_ref().and_then(|value| value.get("error"));
    let message = detail
        .and_then(|value| value.as_str())
        .or_else(|| {
            detail
                .and_then(|value| value.get("message"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            error_object
                .and_then(|value| value.get("message"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|value| value.get("message"))
                .and_then(Value::as_str)
        })
        .map(|text| sanitize_secret_text(text, api_key))
        .filter(|text| !text.trim().is_empty())
        .map_or_else(
            || {
                truncate_chars(
                    &sanitize_secret_text(body.trim(), api_key),
                    MAX_ELEVENLABS_MESSAGE_CHARS,
                )
            },
            |text| truncate_chars(&text, MAX_ELEVENLABS_MESSAGE_CHARS),
        );
    let code = detail
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str)
        .or_else(|| {
            detail
                .and_then(|value| value.get("code"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            error_object
                .and_then(|value| value.get("code"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|value| value.get("code"))
                .and_then(Value::as_str)
        })
        .and_then(|value| sanitize_elevenlabs_field(value, api_key, MAX_ELEVENLABS_META_CHARS));
    let request_id = parsed
        .as_ref()
        .and_then(|value| value.get("request_id"))
        .and_then(Value::as_str)
        .or_else(|| {
            detail
                .and_then(|value| value.get("request_id"))
                .and_then(Value::as_str)
        })
        .and_then(|value| sanitize_elevenlabs_field(value, api_key, MAX_ELEVENLABS_META_CHARS));
    ElevenLabsError {
        status,
        code,
        message,
        request_id,
    }
}

/// ElevenLabs speech provider (`POST /v1/text-to-speech/{voice_id}`).
pub struct ElevenLabsTtsProvider {
    api_key: Zeroizing<String>,
    base: Url,
    allow_loopback: bool,
}

impl fmt::Debug for ElevenLabsTtsProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ElevenLabsTtsProvider")
            .field("base", &self.base.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl ElevenLabsTtsProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "ElevenLabs API key is not configured".to_owned(),
            ));
        }
        let base = validate_media_endpoint(base_url, allow_loopback)?;
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            base,
            allow_loopback,
        })
    }

    /// Build the synthesis URL after validating the voice identifier.
    fn endpoint_for(&self, voice_id: &str) -> HermesResult<Url> {
        if voice_id.is_empty()
            || voice_id.len() > 128
            || !voice_id.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
            })
        {
            return Err(HermesError::Validation(
                "ElevenLabs voice id must be 1-128 alphanumeric, '-' or '_' characters".to_owned(),
            ));
        }
        join_endpoint(&self.base, &format!("v1/text-to-speech/{voice_id}"))
    }
}

#[async_trait]
impl TtsProvider for ElevenLabsTtsProvider {
    fn name(&self) -> &str {
        "elevenlabs-tts"
    }

    async fn synthesize(&self, request: &TtsRequest) -> HermesResult<TtsResponse> {
        request.validate()?;
        let voice = request.voice.as_deref().unwrap_or(ELEVENLABS_DEFAULT_VOICE);
        let endpoint = self.endpoint_for(voice)?;
        let model = request.model.as_deref().unwrap_or(ELEVENLABS_DEFAULT_MODEL);
        let mut body = Map::new();
        body.insert("text".to_owned(), json!(request.text));
        body.insert("model_id".to_owned(), json!(model));
        body.insert(
            "voice_settings".to_owned(),
            json!({"stability": 0.5, "similarity_boost": 0.75}),
        );
        let (endpoint, client) =
            build_pinned_client(endpoint.as_str(), self.allow_loopback, TTS_TIMEOUT).await?;
        let response = client
            .post(endpoint)
            .header("xi-api-key", self.api_key.as_str())
            .header("accept", "audio/mpeg")
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("ElevenLabs TTS", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let request_id = header_string(
                &response,
                reqwest::header::HeaderName::from_static("request-id"),
            );
            let error_body = read_error_body(response).await;
            let mut structured =
                parse_elevenlabs_error(status.as_u16(), &error_body, Some(self.api_key.as_str()));
            if structured.request_id.is_none() {
                structured.request_id = request_id.as_deref().and_then(|value| {
                    sanitize_elevenlabs_field(
                        value,
                        Some(self.api_key.as_str()),
                        MAX_ELEVENLABS_META_CHARS,
                    )
                });
            }
            return Err(structured.into());
        }
        let content_type = header_string(&response, CONTENT_TYPE);
        let audio = read_bounded_response_with_secret(
            response,
            MAX_AUDIO_BYTES,
            "ElevenLabs TTS",
            Some(self.api_key.as_str()),
        )
        .await?;
        ensure_audio_size(audio.len())?;
        Ok(TtsResponse {
            audio,
            // ElevenLabs defaults to MP3 when no output_format query is supplied.
            format: AudioFormat::Mp3,
            content_type,
            sample_rate: None,
            provider: self.name().to_owned(),
        })
    }
}

/// Local command-based TTS provider using an argv template.
///
/// Placeholders substituted literally in arguments are `{text}`, `{output}`,
/// `{format}`, `{voice}`, and `{model}`. When `{output}` is present the child writes
/// encoded audio there; otherwise standard output is treated as audio. When `{text}`
/// is absent the request text is streamed to standard input, which also avoids argv
/// option injection. A `{text}` value beginning with `-` is refused unless the
/// template inserts it immediately after a literal `--`; `{voice}` and `{model}`
/// values beginning with `-` or containing control characters are always refused.
#[derive(Debug, Clone)]
pub struct CommandTtsProvider {
    program: String,
    args: Vec<String>,
    format: AudioFormat,
    timeout: Duration,
}

impl CommandTtsProvider {
    /// Create a command provider with a 120-second timeout.
    #[must_use]
    pub fn new(program: impl Into<String>, args: Vec<String>, format: AudioFormat) -> Self {
        Self {
            program: program.into(),
            args,
            format,
            timeout: COMMAND_TIMEOUT,
        }
    }

    /// Override the command deadline.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Configured format for the emitted audio.
    #[must_use]
    pub const fn format(&self) -> AudioFormat {
        self.format
    }
}

#[async_trait]
impl TtsProvider for CommandTtsProvider {
    fn name(&self) -> &str {
        "command-tts"
    }

    async fn synthesize(&self, request: &TtsRequest) -> HermesResult<TtsResponse> {
        request.validate()?;
        let voice = request.voice.as_deref().unwrap_or_default();
        let model = request.model.as_deref().unwrap_or_default();
        if contains_placeholder(&self.args, "{voice}") {
            validate_substituted_option("TTS voice", voice)?;
        }
        if contains_placeholder(&self.args, "{model}") {
            validate_substituted_option("TTS model", model)?;
        }
        validate_text_argument(&self.args, &request.text)?;
        let output_file = if contains_placeholder(&self.args, "{output}") {
            Some(TempMediaFile::reserve("tts", self.format.extension())?)
        } else {
            None
        };
        let output_path = output_file.as_ref().map_or_else(String::new, |file| {
            file.path().to_string_lossy().into_owned()
        });
        let rendered = render_args(
            &self.args,
            &[
                ("{text}", request.text.as_str()),
                ("{output}", output_path.as_str()),
                ("{format}", self.format.as_str()),
                ("{voice}", voice),
                ("{model}", model),
            ],
        );
        let text_in_argv = contains_placeholder(&self.args, "{text}");
        let stdin = if text_in_argv {
            None
        } else {
            Some(request.text.as_bytes())
        };
        let output = run_command(CommandPlan {
            program: &self.program,
            args: &rendered,
            stdin,
            timeout: self.timeout,
            max_stdout: MAX_AUDIO_BYTES,
            max_stderr: MAX_COMMAND_STDERR,
            label: "TTS",
        })
        .await?;
        let audio = if let Some(file) = output_file.as_ref() {
            let path = file.path().to_path_buf();
            tokio::task::spawn_blocking(move || {
                read_file_bounded(&path, MAX_AUDIO_BYTES, "TTS output")
            })
            .await
            .map_err(|error| {
                HermesError::Io(std::io::Error::other(format!(
                    "TTS output read task failed: {error}"
                )))
            })??
        } else {
            output.stdout
        };
        ensure_audio_size(audio.len())?;
        Ok(TtsResponse {
            audio,
            format: self.format,
            content_type: Some(self.format.mime_type().to_owned()),
            sample_rate: None,
            provider: self.name().to_owned(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::{HeaderValue, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::post;

    #[test]
    fn parse_elevenlabs_error_scrubs_strips_controls_and_truncates_fields() {
        let key = "xi-secret-value-987654321";
        let long_msg = format!("{}{key}{}", "m".repeat(1_018), "z".repeat(400));
        let long_code = format!("err\r\n_{key}\x07_{}", "c".repeat(400));
        let long_req = format!("req\t_{key}\x1b[31m_{}", "r".repeat(400));
        let body = json!({
            "detail": {
                "status": long_code,
                "message": long_msg,
                "request_id": long_req,
            }
        })
        .to_string();

        let parsed = parse_elevenlabs_error(429, &body, Some(key));
        assert!(parsed.message.chars().count() <= MAX_ELEVENLABS_MESSAGE_CHARS);
        assert!(!parsed.message.contains("xi-secret"), "{}", parsed.message);

        let code = parsed.code.as_deref().unwrap();
        assert!(code.chars().count() <= MAX_ELEVENLABS_META_CHARS);
        assert!(!code.contains("xi-secret"), "{code}");
        assert!(!code.chars().any(char::is_control), "{code:?}");
        assert!(code.contains("[REDACTED]"), "{code}");

        let request_id = parsed.request_id.as_deref().unwrap();
        assert!(request_id.chars().count() <= MAX_ELEVENLABS_META_CHARS);
        assert!(!request_id.contains("xi-secret"), "{request_id}");
        assert!(!request_id.chars().any(char::is_control), "{request_id:?}");
        assert!(request_id.contains("[REDACTED]"), "{request_id}");

        let control_only = parse_elevenlabs_error(
            400,
            &json!({"code": "\r\n\t ", "request_id": "\x00\x1f", "message": "ok"}).to_string(),
            None,
        );
        assert_eq!(control_only.code, None);
        assert_eq!(control_only.request_id, None);
    }

    #[tokio::test]
    async fn elevenlabs_header_request_id_is_scrubbed_and_truncated() {
        let key = "xi-header-secret-112233";
        let header_val = format!("hdr-{key}\t-{}", "x".repeat(400));
        let app = Router::new().route(
            "/v1/text-to-speech/{voice}",
            post(move || {
                let header_val = header_val.clone();
                async move {
                    let mut resp = (StatusCode::BAD_REQUEST, r#"{"detail":"bad"}"#).into_response();
                    resp.headers_mut()
                        .insert("request-id", HeaderValue::from_str(&header_val).unwrap());
                    resp
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let provider =
            ElevenLabsTtsProvider::new_with_loopback(key, &format!("http://{addr}")).unwrap();
        let err = provider
            .synthesize(&TtsRequest::new("hello"))
            .await
            .unwrap_err();
        handle.abort();

        let rendered = err.to_string();
        assert!(!rendered.contains("xi-header-secret"), "{rendered}");
        assert!(!rendered.contains('\t'), "{rendered:?}");
        assert!(rendered.len() < 400, "{rendered}");
    }
}
