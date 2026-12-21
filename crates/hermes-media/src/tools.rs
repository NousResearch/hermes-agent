//! Four model-facing media tools: speech synthesis, transcription, image
//! generation, and video generation.
//!
//! Every tool resolves credentials through the session
//! [`hermes_core::SecretScope`] and confines every filesystem path through the
//! session [`hermes_security::PathPolicy`]. Tool metadata never contains API keys or
//! raw image bytes, and transcript/revised-prompt text is redacted before it reaches
//! the model.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{PathPolicy, Redactor};
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde_json::{Value, json};

use crate::audio::{AudioFormat, MAX_AUDIO_BYTES, ensure_audio_size, sniff_audio_format};
use crate::generation::{
    FalImageProvider, FalVideoProvider, ImageGenProvider, ImageGenRequest, OpenAiImageProvider,
    PollConfig, VideoGenProvider, VideoGenRequest, write_generated_image,
};
use crate::http::{truncate_chars, validate_media_endpoint};
use crate::process::read_open_file_bounded;
use crate::stt::{CommandSttProvider, OpenAiSttProvider, SttProvider, SttRequest, SttResponse};
use crate::tts::{
    CommandTtsProvider, ElevenLabsTtsProvider, OpenAiTtsProvider, TtsProvider, TtsRequest,
    TtsResponse,
};

/// Maximum bytes of a transcript exposed in one tool result.
const MAX_TOOL_TRANSCRIPT_BYTES: usize = 256 * 1024;

/// Maximum Unicode scalar values retained for a provider-revised image prompt.
const MAX_REVISED_PROMPT_CHARS: usize = 4_096;

/// Session handles required by the media tools.
///
/// This narrow view keeps tool logic testable without constructing the much larger
/// [`ToolContext`], while preserving the two security-critical dependencies: path
/// confinement and secret resolution.
pub struct MediaToolContext<'a> {
    /// Fail-closed workspace path policy supplied by the session.
    pub path_policy: &'a PathPolicy,
    /// Session secret scope used to resolve provider keys and redact output.
    pub secrets: &'a SecretScope,
}

impl<'a> MediaToolContext<'a> {
    /// Build a media context from explicit security handles.
    #[must_use]
    pub fn new(path_policy: &'a PathPolicy, secrets: &'a SecretScope) -> Self {
        Self {
            path_policy,
            secrets,
        }
    }

    /// Read an audio file confined to the workspace and bounded by [`MAX_AUDIO_BYTES`].
    pub fn read_audio(&self, raw_path: &str) -> HermesResult<(PathBuf, Vec<u8>)> {
        if raw_path.trim().is_empty() {
            return Err(HermesError::Validation(
                "audio path must not be empty".to_owned(),
            ));
        }
        let (file, target) = self.path_policy.open_read_resolved(Path::new(raw_path))?;
        let bytes = read_open_file_bounded(file, &target, MAX_AUDIO_BYTES, "audio input")?;
        ensure_audio_size(bytes.len())?;
        Ok((target, bytes))
    }

    /// Write generated media to a path confined to the workspace.
    pub fn write_media(&self, raw_path: &str, bytes: &[u8]) -> HermesResult<PathBuf> {
        if raw_path.trim().is_empty() {
            return Err(HermesError::Validation(
                "output path must not be empty".to_owned(),
            ));
        }
        if bytes.is_empty() {
            return Err(HermesError::Validation(
                "generated media must not be empty".to_owned(),
            ));
        }
        let outcome =
            self.path_policy
                .write_atomic_with_status(Path::new(raw_path), bytes, true)?;
        Ok(outcome.path)
    }
}

impl<'a> From<&'a ToolContext> for MediaToolContext<'a> {
    fn from(context: &'a ToolContext) -> Self {
        Self {
            path_policy: &context.path_policy,
            secrets: context.secrets.as_ref(),
        }
    }
}

/// Resolve a configured API key without ever logging its value.
fn resolve_secret(context: &MediaToolContext<'_>, key: &str) -> HermesResult<String> {
    if key.trim().is_empty() {
        return Err(HermesError::Config(
            "media tool API key environment name is empty".to_owned(),
        ));
    }
    context
        .secrets
        .get(key)
        .map(|value| value.to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            HermesError::Config(format!("media provider API key '{key}' is not configured"))
        })
}

/// Read a required, non-empty string argument.
fn required_string(args: &Value, key: &str) -> HermesResult<String> {
    match args.get(key) {
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(value.trim().to_owned()),
        Some(Value::String(_)) => Err(invalid_arguments(format!("'{key}' must not be empty"))),
        Some(_) => Err(invalid_arguments(format!("'{key}' must be a string"))),
        None => Err(invalid_arguments(format!("missing required field '{key}'"))),
    }
}

/// Read an optional string argument.
fn optional_string(args: &Value, key: &str) -> HermesResult<Option<String>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if value.trim().is_empty() => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.trim().to_owned())),
        Some(_) => Err(invalid_arguments(format!("'{key}' must be a string"))),
    }
}

/// Read an optional unsigned integer argument.
fn optional_u64(args: &Value, key: &str) -> HermesResult<Option<u64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| invalid_arguments(format!("'{key}' must be an unsigned integer"))),
    }
}

/// Read an optional floating point argument.
fn optional_f64(args: &Value, key: &str) -> HermesResult<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| invalid_arguments(format!("'{key}' must be a number"))),
    }
}

/// Build a stable argument-validation error.
fn invalid_arguments(message: impl std::fmt::Display) -> HermesError {
    HermesError::Tool(format!("invalid tool arguments: {message}"))
}

/// Parse a requested format argument.
fn parse_format(args: &Value, key: &str) -> HermesResult<Option<AudioFormat>> {
    optional_string(args, key)?
        .map(|raw| {
            AudioFormat::from_name(&raw).ok_or_else(|| {
                invalid_arguments(format!(
                    "'{key}' must be one of wav, mp3, ogg, flac, webm, m4a, pcm16"
                ))
            })
        })
        .transpose()
}

/// Whether `path` carries an explicit raw-PCM extension.
fn has_raw_pcm_extension(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("pcm")
                || extension.eq_ignore_ascii_case("pcm16")
                || extension.eq_ignore_ascii_case("raw")
        })
}

/// Require container magic matching the declared or sniffed audio format.
///
/// Raw PCM16 is accepted only for an explicit `pcm16` request on a `.pcm`, `.pcm16`,
/// or `.raw` file with a non-empty even byte length.
fn resolve_transcribe_audio_format(
    explicit: Option<AudioFormat>,
    target: &Path,
    audio: &[u8],
) -> HermesResult<AudioFormat> {
    let sniffed = sniff_audio_format(audio);
    match explicit {
        Some(AudioFormat::Pcm16) => {
            if !has_raw_pcm_extension(target) {
                return Err(HermesError::Validation(
                    "raw PCM16 transcription requires a .pcm, .pcm16, or .raw extension"
                        .to_owned(),
                ));
            }
            if audio.is_empty() || !audio.len().is_multiple_of(2) {
                return Err(HermesError::Validation(
                    "raw PCM16 transcription requires a non-empty even byte length".to_owned(),
                ));
            }
            Ok(AudioFormat::Pcm16)
        }
        Some(format) => match sniffed {
            Some(detected) if detected == format => Ok(format),
            Some(detected) => Err(HermesError::Validation(format!(
                "audio file contents are {} but 'format' declared {}",
                detected.as_str(),
                format.as_str()
            ))),
            None => Err(HermesError::Validation(format!(
                "audio file contents do not match declared format '{}'",
                format.as_str()
            ))),
        },
        None => sniffed.ok_or_else(|| {
            HermesError::Validation(
                "audio file is not a recognized container; supply 'format': 'pcm16' only for raw .pcm, .pcm16, or .raw files"
                    .to_owned(),
            )
        }),
    }
}

/// Convert text for a tool result while redacting session secrets.
fn redact_for_tool(text: &str, context: &MediaToolContext<'_>) -> String {
    Redactor::redact_text(text, Some(context.secrets))
}

/// Validate a provider-returned video URL and redact secrets before exposure.
fn sanitize_video_url(
    url: &str,
    allow_loopback: bool,
    context: &MediaToolContext<'_>,
) -> HermesResult<String> {
    validate_media_endpoint(url, allow_loopback)?;
    Ok(redact_for_tool(url, context))
}

/// Render a confined path relative to the workspace root with forward slashes.
fn workspace_relative_path(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Build a tool result from structured metadata and an error flag.
fn tool_result(metadata: Value, is_error: bool) -> ToolResult {
    ToolResult {
        output: metadata.to_string(),
        is_error,
        metadata,
    }
}

/// Build a successful tool result from structured metadata.
fn tool_success(metadata: Value) -> ToolResult {
    tool_result(metadata, false)
}

/// Remote TTS backend selected by [`SpeakTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsBackend {
    /// OpenAI-compatible `/v1/audio/speech` endpoint.
    OpenAi,
    /// ElevenLabs `/v1/text-to-speech/{voice_id}` endpoint.
    ElevenLabs,
}

/// `speak` tool: synthesize text into a workspace audio file.
#[derive(Debug, Clone)]
pub struct SpeakTool {
    backend: TtsBackend,
    base_url: String,
    api_key_env: String,
    model: String,
    voice: String,
    format: AudioFormat,
    allow_loopback: bool,
}

impl SpeakTool {
    /// Build an OpenAI-backed synthesis tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: TtsBackend::OpenAi,
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "tts-1".to_owned(),
            voice: "alloy".to_owned(),
            format: AudioFormat::Mp3,
            allow_loopback: false,
        }
    }

    /// Build an ElevenLabs-backed synthesis tool.
    #[must_use]
    pub fn elevenlabs() -> Self {
        Self {
            backend: TtsBackend::ElevenLabs,
            base_url: "https://api.elevenlabs.io".to_owned(),
            api_key_env: "ELEVENLABS_API_KEY".to_owned(),
            model: "eleven_multilingual_v2".to_owned(),
            voice: "21m00Tcm4TlvDq8ikWAM".to_owned(),
            format: AudioFormat::Mp3,
            allow_loopback: false,
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the default voice.
    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = voice.into();
        self
    }

    /// Override the default output format.
    #[must_use]
    pub const fn with_format(mut self, format: AudioFormat) -> Self {
        self.format = format;
        self
    }

    /// Execute synthesis with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        let text = required_string(&args, "text")?;
        let path = required_string(&args, "path")?;
        // Best-effort preflight before spending money on a remote request; workspace
        // confinement is re-enforced atomically by `write_atomic_with_status`.
        context.path_policy.check_write(Path::new(&path))?;
        let voice = optional_string(&args, "voice")?.unwrap_or_else(|| self.voice.clone());
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let format = parse_format(&args, "format")?.unwrap_or(self.format);
        let speed = optional_f64(&args, "speed")?
            .map(validate_speed)
            .transpose()?;
        let request = TtsRequest {
            text,
            voice: Some(voice),
            model: Some(model),
            format,
            speed,
            instructions: optional_string(&args, "instructions")?,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider: Box<dyn TtsProvider> = match self.backend {
            TtsBackend::OpenAi => Box::new(if self.allow_loopback {
                OpenAiTtsProvider::new_with_loopback(api_key, &self.base_url)?
            } else {
                OpenAiTtsProvider::new(api_key, &self.base_url)?
            }),
            TtsBackend::ElevenLabs => Box::new(if self.allow_loopback {
                ElevenLabsTtsProvider::new_with_loopback(api_key, &self.base_url)?
            } else {
                ElevenLabsTtsProvider::new(api_key, &self.base_url)?
            }),
        };
        let response: TtsResponse = provider.synthesize(&request).await?;
        ensure_audio_size(response.audio.len())?;
        let path_policy = context.path_policy.clone();
        let audio = response.audio.clone();
        let target = tokio::task::spawn_blocking(move || -> HermesResult<PathBuf> {
            let outcome = path_policy.write_atomic_with_status(Path::new(&path), &audio, true)?;
            Ok(outcome.path)
        })
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "speech media write task failed: {error}"
            )))
        })??;
        let relative_path = workspace_relative_path(&target, context.path_policy.root());
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "format": response.format.as_str(),
            "bytes": response.audio.len(),
            "path": relative_path,
            "content_type": response.content_type,
        });
        Ok(tool_success(metadata))
    }
}

impl Default for SpeakTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SpeakTool {
    fn name(&self) -> &str {
        "speak"
    }

    fn description(&self) -> &str {
        "Synthesize text to speech and save the audio inside the workspace."
    }

    fn toolset(&self) -> &str {
        "speech"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to synthesize."},
                "path": {"type": "string", "description": "Workspace-relative output audio path."},
                "voice": {"type": "string", "description": "Optional provider voice id."},
                "model": {"type": "string", "description": "Optional provider model id."},
                "format": {
                    "type": "string",
                    "enum": ["wav", "mp3", "ogg", "flac", "webm", "m4a", "pcm16"]
                },
                "speed": {"type": "number", "minimum": 0.25, "maximum": 4.0},
                "instructions": {"type": "string", "description": "Optional speaking style."}
            },
            "required": ["text", "path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        self.run(args, &MediaToolContext::from(context)).await
    }
}

/// `transcribe` tool: transcribe a workspace audio file.
#[derive(Debug, Clone)]
pub struct TranscribeTool {
    base_url: String,
    api_key_env: String,
    model: String,
    allow_loopback: bool,
}

impl TranscribeTool {
    /// Build an OpenAI Whisper-backed transcription tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "whisper-1".to_owned(),
            allow_loopback: false,
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Execute transcription with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        let path = required_string(&args, "path")?;
        let path_policy = context.path_policy.clone();
        let (target, audio) =
            tokio::task::spawn_blocking(move || -> HermesResult<(PathBuf, Vec<u8>)> {
                let (file, target) = path_policy.open_read_resolved(Path::new(&path))?;
                let bytes = read_open_file_bounded(file, &target, MAX_AUDIO_BYTES, "audio input")?;
                ensure_audio_size(bytes.len())?;
                Ok((target, bytes))
            })
            .await
            .map_err(|error| {
                HermesError::Io(std::io::Error::other(format!(
                    "audio read task failed: {error}"
                )))
            })??;
        let explicit_format = parse_format(&args, "format")?;
        let format = resolve_transcribe_audio_format(explicit_format, &target, &audio)?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let request = SttRequest {
            audio,
            format,
            model: Some(model),
            language: optional_string(&args, "language")?,
            prompt: optional_string(&args, "prompt")?,
            filename: None,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider: Box<dyn SttProvider> = Box::new(if self.allow_loopback {
            OpenAiSttProvider::new_with_loopback(api_key, &self.base_url)?
        } else {
            OpenAiSttProvider::new(api_key, &self.base_url)?
        });
        let response: SttResponse = provider.transcribe(&request).await?;
        let transcript = redact_for_tool(&response.text, context);
        let transcript = truncate_transcript(&transcript);
        let relative_path = workspace_relative_path(&target, context.path_policy.root());
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "text": transcript,
            "language": response.language,
            "duration_secs": response.duration_secs,
            "path": relative_path,
            "format": format.as_str(),
            "bytes": request.audio.len(),
        });
        Ok(tool_success(metadata))
    }
}

impl Default for TranscribeTool {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate a requested TTS speed and convert it to the provider's `f32` field.
fn validate_speed(value: f64) -> HermesResult<f32> {
    if !value.is_finite() || !(0.25..=4.0).contains(&value) {
        return Err(invalid_arguments(
            "'speed' must be a finite number between 0.25 and 4.0".to_owned(),
        ));
    }
    Ok(truncate_f64_to_f32(value))
}

/// Convert a validated JSON speed value to the provider's `f32` field.
#[allow(clippy::cast_possible_truncation)]
fn truncate_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Trim a transcript to the tool-result byte budget on a character boundary.
fn truncate_transcript(text: &str) -> String {
    if text.len() <= MAX_TOOL_TRANSCRIPT_BYTES {
        return text.to_owned();
    }
    let mut cutoff = MAX_TOOL_TRANSCRIPT_BYTES - "...".len();
    while cutoff > 0 && !text.is_char_boundary(cutoff) {
        cutoff -= 1;
    }
    format!("{}...", &text[..cutoff])
}

#[async_trait]
impl Tool for TranscribeTool {
    fn name(&self) -> &str {
        "transcribe"
    }

    fn description(&self) -> &str {
        "Transcribe a workspace audio file to text."
    }

    fn toolset(&self) -> &str {
        "speech"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative audio path."},
                "model": {"type": "string", "description": "Optional transcription model."},
                "language": {"type": "string", "description": "Optional language hint."},
                "prompt": {"type": "string", "description": "Optional vocabulary hint."},
                "format": {
                    "type": "string",
                    "enum": ["wav", "mp3", "ogg", "flac", "webm", "m4a", "pcm16"]
                }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        self.run(args, &MediaToolContext::from(context)).await
    }
}

/// Image backend selected by [`ImageGenerationTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageBackend {
    /// OpenAI `/v1/images/generations` endpoint.
    OpenAi,
    /// FAL queue API.
    Fal,
}

/// `image_generation` tool: generate an image and save it inside the workspace.
#[derive(Debug, Clone)]
pub struct ImageGenerationTool {
    backend: ImageBackend,
    base_url: String,
    api_key_env: String,
    model: String,
    size: Option<String>,
    allow_loopback: bool,
    poll: PollConfig,
}

impl ImageGenerationTool {
    /// Build an OpenAI image tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: ImageBackend::OpenAi,
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "dall-e-3".to_owned(),
            size: None,
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Build a FAL queue image tool.
    #[must_use]
    pub fn fal() -> Self {
        Self {
            backend: ImageBackend::Fal,
            base_url: "https://queue.fal.run".to_owned(),
            api_key_env: "FAL_KEY".to_owned(),
            model: "fal-ai/flux/schnell".to_owned(),
            size: None,
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the default image size.
    #[must_use]
    pub fn with_size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }

    /// Override the polling policy used by the FAL backend.
    #[must_use]
    pub const fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Execute generation with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        let prompt = required_string(&args, "prompt")?;
        let path = required_string(&args, "path")?;
        // Best-effort preflight before spending money on a remote request; workspace
        // confinement is re-enforced atomically by `write_atomic_with_status`.
        context.path_policy.check_write(Path::new(&path))?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let size = optional_string(&args, "size")?.or_else(|| self.size.clone());
        let quality = optional_string(&args, "quality")?;
        let count = optional_u64(&args, "count")?
            .map(|value| {
                if !(1..=8).contains(&value) {
                    return Err(invalid_arguments("'count' must be between 1 and 8"));
                }
                u8::try_from(value)
                    .map_err(|_| invalid_arguments("'count' must be between 1 and 8"))
            })
            .transpose()?
            .unwrap_or(1);
        let request = ImageGenRequest {
            prompt,
            model: Some(model),
            size,
            quality,
            count,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider: Box<dyn ImageGenProvider> = match self.backend {
            ImageBackend::OpenAi => Box::new(if self.allow_loopback {
                OpenAiImageProvider::new_with_loopback(api_key, &self.base_url)?
            } else {
                OpenAiImageProvider::new(api_key, &self.base_url)?
            }),
            ImageBackend::Fal => Box::new(
                (if self.allow_loopback {
                    FalImageProvider::new_with_loopback(api_key, &self.base_url)?
                } else {
                    FalImageProvider::new(api_key, &self.base_url)?
                })
                .with_poll_config(self.poll),
            ),
        };
        let response = provider.generate(&request).await?;
        let image =
            response.images.into_iter().next().ok_or_else(|| {
                HermesError::Provider("image provider returned no images".to_owned())
            })?;
        let path_policy = context.path_policy.clone();
        let image_to_write = image.clone();
        let target = tokio::task::spawn_blocking(move || {
            write_generated_image(&path_policy, Path::new(&path), &image_to_write)
        })
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "generated image write task failed: {error}"
            )))
        })??;
        let revised = image
            .revised_prompt
            .as_deref()
            .map(|text| truncate_chars(&redact_for_tool(text, context), MAX_REVISED_PROMPT_CHARS));
        let relative_path = workspace_relative_path(&target, context.path_policy.root());
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "model": response.model,
            "path": relative_path,
            "mime_type": image.mime_type,
            "bytes": image.bytes.len(),
            "revised_prompt": revised,
        });
        Ok(tool_success(metadata))
    }
}

impl Default for ImageGenerationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ImageGenerationTool {
    fn name(&self) -> &str {
        "image_generation"
    }

    fn description(&self) -> &str {
        "Generate an image from a prompt and save it inside the workspace."
    }

    fn toolset(&self) -> &str {
        "media"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Image description."},
                "path": {"type": "string", "description": "Workspace-relative output image path."},
                "model": {"type": "string", "description": "Optional provider model."},
                "size": {"type": "string", "description": "Optional size hint."},
                "quality": {"type": "string", "description": "Optional quality hint."},
                "count": {"type": "integer", "minimum": 1, "maximum": 8}
            },
            "required": ["prompt", "path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        self.run(args, &MediaToolContext::from(context)).await
    }
}

/// `video_generation` tool: submit and poll a FAL-compatible video job.
#[derive(Debug, Clone)]
pub struct VideoGenerationTool {
    base_url: String,
    api_key_env: String,
    model: String,
    allow_loopback: bool,
    poll: PollConfig,
}

impl VideoGenerationTool {
    /// Build a FAL-compatible video tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_url: "https://queue.fal.run".to_owned(),
            api_key_env: "FAL_KEY".to_owned(),
            model: "fal-ai/veo3".to_owned(),
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the polling policy.
    #[must_use]
    pub const fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Execute video generation with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        let prompt = required_string(&args, "prompt")?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let duration_seconds = optional_u64(&args, "duration_seconds")?
            .map(|value| {
                if !(1..=60).contains(&value) {
                    return Err(invalid_arguments(
                        "'duration_seconds' must be between 1 and 60",
                    ));
                }
                u32::try_from(value)
                    .map_err(|_| invalid_arguments("'duration_seconds' must be between 1 and 60"))
            })
            .transpose()?;
        let image_url = optional_string(&args, "image_url")?;
        if let Some(url) = image_url.as_deref() {
            validate_media_endpoint(url, self.allow_loopback)?;
        }
        let request = VideoGenRequest {
            prompt,
            model: Some(model),
            image_url,
            duration_seconds,
            aspect_ratio: optional_string(&args, "aspect_ratio")?,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider = (if self.allow_loopback {
            FalVideoProvider::new_with_loopback(api_key, &self.base_url)?
        } else {
            FalVideoProvider::new(api_key, &self.base_url)?
        })
        .with_poll_config(self.poll);
        let job = provider.submit(&request).await?;
        let polled = provider.wait(&job).await?;
        let status = match polled.status {
            crate::generation::VideoJobStatus::Queued => "queued",
            crate::generation::VideoJobStatus::Running => "running",
            crate::generation::VideoJobStatus::Completed => "completed",
            crate::generation::VideoJobStatus::Failed => "failed",
        };
        let failed = polled.status == crate::generation::VideoJobStatus::Failed;
        let error = polled
            .error
            .as_deref()
            .map(|text| redact_for_tool(text, context));
        let video_url = polled
            .video_url
            .as_deref()
            .map(|url| sanitize_video_url(url, self.allow_loopback, context))
            .transpose()?;
        let metadata = json!({
            "status": status,
            "provider": job.provider,
            "request_id": polled.request_id,
            "model": job.model,
            "video_url": video_url,
            "error": error,
        });
        Ok(tool_result(metadata, failed))
    }
}

impl Default for VideoGenerationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for VideoGenerationTool {
    fn name(&self) -> &str {
        "video_generation"
    }

    fn description(&self) -> &str {
        "Generate a video from a prompt, polling the provider until completion."
    }

    fn toolset(&self) -> &str {
        "media"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Video description."},
                "model": {"type": "string", "description": "Optional provider model."},
                "image_url": {"type": "string", "description": "Optional reference image URL."},
                "duration_seconds": {"type": "integer", "minimum": 1, "maximum": 60},
                "aspect_ratio": {"type": "string", "description": "Optional aspect ratio like 16:9."}
            },
            "required": ["prompt"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        self.run(args, &MediaToolContext::from(context)).await
    }
}

/// Convenience constructor for the local command TTS provider.
#[must_use]
pub fn command_tts_provider(
    program: impl Into<String>,
    args: Vec<String>,
    format: AudioFormat,
) -> CommandTtsProvider {
    CommandTtsProvider::new(program, args, format)
}

/// Convenience constructor for the local command STT provider.
#[must_use]
pub fn command_stt_provider(program: impl Into<String>, args: Vec<String>) -> CommandSttProvider {
    CommandSttProvider::new(program, args)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn read_audio_rejects_symlinks_and_directories() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("real")).unwrap();
        std::fs::write(directory.path().join("real/input.wav"), b"audio").unwrap();
        std::fs::create_dir(directory.path().join("directory.wav")).unwrap();
        symlink("real/input.wav", directory.path().join("linked.wav")).unwrap();
        symlink("real", directory.path().join("linked-parent")).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        for path in ["linked.wav", "linked-parent/input.wav", "directory.wav"] {
            let error = context.read_audio(path).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
    }

    #[test]
    fn write_media_creates_nested_parents() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        let target = context
            .write_media("nested/media/output.wav", b"audio")
            .unwrap();
        assert_eq!(target, policy.root().join("nested/media/output.wav"));
        assert_eq!(std::fs::read(target).unwrap(), b"audio");
    }

    #[cfg(unix)]
    #[test]
    fn write_media_rejects_symlink_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("original.wav"), b"original").unwrap();
        symlink("original.wav", directory.path().join("linked.wav")).unwrap();
        symlink("missing.wav", directory.path().join("dangling.wav")).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        for path in ["linked.wav", "dangling.wav"] {
            let error = context.write_media(path, b"replacement").unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        assert_eq!(
            std::fs::read(directory.path().join("original.wav")).unwrap(),
            b"original"
        );
        assert!(!directory.path().join("missing.wav").exists());
    }

    #[test]
    fn truncate_transcript_reserves_ellipsis_inside_byte_cap() {
        let ascii = "a".repeat(MAX_TOOL_TRANSCRIPT_BYTES + 64);
        let truncated = truncate_transcript(&ascii);
        assert!(truncated.len() <= MAX_TOOL_TRANSCRIPT_BYTES);
        assert_eq!(truncated.len(), MAX_TOOL_TRANSCRIPT_BYTES);
        assert!(truncated.ends_with("..."));

        let multibyte = "é".repeat(MAX_TOOL_TRANSCRIPT_BYTES);
        let truncated = truncate_transcript(&multibyte);
        assert!(truncated.len() <= MAX_TOOL_TRANSCRIPT_BYTES);
        assert!(truncated.ends_with("..."));
        assert!(truncated.is_char_boundary(truncated.len()));
    }

    #[tokio::test]
    async fn image_generation_tool_redacts_and_truncates_revised_prompt() {
        use axum::Router;
        use axum::routing::post;
        use base64::Engine as _;

        let secret = "top_secret_revised_prompt_token_42";
        // Place the secret directly across the 4,096-char truncation boundary.
        let revised = format!("{}{secret}{}", "p".repeat(4_085), "q".repeat(500));
        let png_b64 = base64::engine::general_purpose::STANDARD
            .encode([0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00]);
        let app = Router::new().route(
            "/v1/images/generations",
            post(move || {
                let revised = revised.clone();
                let png_b64 = png_b64.clone();
                async move {
                    axum::Json(json!({
                        "data": [{"b64_json": png_b64, "revised_prompt": revised}]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-openai-key").unwrap();
        secrets.set("EXTRA_SECRET", secret).unwrap();
        let context = MediaToolContext::new(&policy, &secrets);

        let tool = ImageGenerationTool::new().with_base_url(format!("http://{addr}"), true);
        let result = tool
            .run(json!({"prompt": "cat", "path": "cat.png"}), &context)
            .await
            .unwrap();
        handle.abort();

        let returned = result.metadata["revised_prompt"].as_str().unwrap();
        assert_eq!(returned.chars().count(), MAX_REVISED_PROMPT_CHARS);
        assert!(!returned.contains("top_secret"), "{returned}");
        assert!(returned.ends_with("..."), "{returned}");
        assert_eq!(result.metadata["path"], "cat.png");
    }

    #[tokio::test]
    async fn image_generation_tool_rejects_out_of_range_count() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = ImageGenerationTool::new();
        for count in [0_u64, 9, 255] {
            let error = tool
                .run(
                    json!({"prompt": "cat", "path": "cat.png", "count": count}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("1 and 8"), "{error}");
        }
    }

    #[tokio::test]
    async fn video_generation_tool_rejects_out_of_range_duration() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for duration in [0_u64, 61, u64::from(u32::MAX)] {
            let error = tool
                .run(
                    json!({"prompt": "paper boat", "duration_seconds": duration}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("1 and 60"), "{error}");
        }
    }

    #[tokio::test]
    async fn speak_tool_rejects_invalid_speed_before_provider_call() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::new();
        for speed in [1e308_f64, 0.0, -1.0, 5.0] {
            let error = tool
                .run(
                    json!({"text": "hello", "path": "out.mp3", "speed": speed}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("speed"), "{error}");
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(validate_speed(value).is_err());
        }
        assert!(validate_speed(0.25).is_ok());
        assert!(validate_speed(4.0).is_ok());
    }

    #[test]
    fn transcribe_format_validation_requires_magic_or_explicit_raw_pcm() {
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        let pcm = [0_u8, 1, 2, 3];

        assert_eq!(
            resolve_transcribe_audio_format(None, Path::new("input.wav"), &wav).unwrap(),
            AudioFormat::Wav
        );
        assert_eq!(
            resolve_transcribe_audio_format(Some(AudioFormat::Wav), Path::new("input.wav"), &wav)
                .unwrap(),
            AudioFormat::Wav
        );
        for name in ["voice.pcm", "voice.pcm16", "voice.raw", "voice.PCM"] {
            assert_eq!(
                resolve_transcribe_audio_format(Some(AudioFormat::Pcm16), Path::new(name), &pcm)
                    .unwrap(),
                AudioFormat::Pcm16
            );
        }
        assert!(
            resolve_transcribe_audio_format(Some(AudioFormat::Mp3), Path::new("input.mp3"), &wav)
                .is_err()
        );
        assert!(resolve_transcribe_audio_format(None, Path::new("voice.pcm"), &pcm).is_err());
        assert!(
            resolve_transcribe_audio_format(
                Some(AudioFormat::Pcm16),
                Path::new("voice.pcm"),
                b"odd"
            )
            .is_err()
        );
        assert!(
            resolve_transcribe_audio_format(Some(AudioFormat::Pcm16), Path::new("voice.pcm"), b"")
                .is_err()
        );

        for name in [
            ".env",
            "secret.pem",
            "key.key",
            "conf.json",
            "conf.toml",
            "notes.txt",
            "src.rs",
            "no-extension",
        ] {
            for explicit in [None, Some(AudioFormat::Wav), Some(AudioFormat::Pcm16)] {
                assert!(
                    resolve_transcribe_audio_format(explicit, Path::new(name), b"ab").is_err(),
                    "{name} {explicit:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn transcribe_tool_accepts_audio_and_rejects_non_audio_files() {
        use axum::Router;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async { axum::Json(json!({"text": "spoken"})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();
        std::fs::write(directory.path().join("raw.pcm"), b"\x00\x01\x02\x03").unwrap();
        std::fs::write(directory.path().join(".env"), b"API_KEY=abcdefghijklmnop").unwrap();
        std::fs::write(directory.path().join("notes.txt"), b"plain text").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "tool-stt-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = TranscribeTool::new().with_base_url(format!("http://{addr}"), true);

        for args in [
            json!({"path": ".env"}),
            json!({"path": ".env", "format": "wav"}),
            json!({"path": ".env", "format": "pcm16"}),
            json!({"path": "notes.txt"}),
            json!({"path": "notes.txt", "format": "wav"}),
            json!({"path": "notes.txt", "format": "pcm16"}),
        ] {
            let error = tool.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        }

        let container_result = tool
            .run(json!({"path": "voice.wav"}), &context)
            .await
            .unwrap();
        assert_eq!(container_result.metadata["format"], "wav");
        assert_eq!(container_result.metadata["path"], "voice.wav");

        let raw_pcm_result = tool
            .run(json!({"path": "raw.pcm", "format": "pcm16"}), &context)
            .await
            .unwrap();
        assert_eq!(raw_pcm_result.metadata["format"], "pcm16");
        assert_eq!(raw_pcm_result.metadata["path"], "raw.pcm");
        assert_eq!(raw_pcm_result.metadata["text"], "spoken");
        handle.abort();
    }

    #[tokio::test]
    async fn video_generation_tool_rejects_unsafe_image_urls() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for url in [
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "javascript:alert(1)",
            concat!("https://user:pass@", "example.com/reference.png"),
            "http://127.0.0.1/reference.png",
        ] {
            let error = tool
                .run(json!({"prompt": "paper boat", "image_url": url}), &context)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{url}: {error:?}"
            );
        }
    }

    #[test]
    fn returned_video_urls_are_validated_and_redacted() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        for url in [
            "http://169.254.169.254/video.mp4",
            "http://10.0.0.1/video.mp4",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "http://127.0.0.1/video.mp4",
        ] {
            let error = sanitize_video_url(url, false, &context).unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{url}: {error:?}"
            );
        }
        let redacted = sanitize_video_url(
            "https://cdn.example.com/clip.mp4?token=video-query-secret-123",
            false,
            &context,
        )
        .unwrap();
        assert!(redacted.contains("[REDACTED]"), "{redacted}");
        assert!(!redacted.contains("video-query-secret-123"), "{redacted}");
        assert!(sanitize_video_url("http://127.0.0.1/video.mp4", true, &context).is_ok());
    }

    #[tokio::test]
    async fn video_generation_tool_redacts_returned_video_url() {
        use axum::Router;
        use axum::routing::{get, post};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submit_base = base.clone();
        let route_base = base.clone();
        let app = Router::new()
            .route(
                "/fal-ai/veo3",
                post(move || {
                    let base = submit_base.clone();
                    async move {
                        axum::Json(json!({
                            "request_id": "video-tool-redact",
                            "status_url": format!("{base}/status"),
                            "response_url": format!("{base}/result")
                        }))
                    }
                }),
            )
            .route(
                "/status",
                get(move || {
                    let base = route_base.clone();
                    async move {
                        axum::Json(json!({
                            "status": "COMPLETED",
                            "video": {
                                "url": format!("{base}/clip.mp4?token=video-query-secret-123")
                            }
                        }))
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new()
            .with_base_url(&base, true)
            .with_poll_config(PollConfig {
                max_attempts: 2,
                interval: std::time::Duration::from_millis(1),
            });
        let outcome = tool
            .run(
                json!({
                    "prompt": "a paper boat",
                    "image_url": format!("{base}/reference.png")
                }),
                &context,
            )
            .await;
        handle.abort();
        let result = outcome.unwrap();
        assert!(!result.is_error);
        let video_url = result.metadata["video_url"].as_str().unwrap();
        assert!(video_url.contains("[REDACTED]"), "{video_url}");
        assert!(!video_url.contains("video-query-secret-123"), "{video_url}");
    }

    #[tokio::test]
    async fn speak_tool_returns_workspace_relative_path() {
        use axum::Router;
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/audio/speech",
            post(|| async {
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "audio/mpeg")
                    .body(Body::from(b"ID3fake-mp3".to_vec()))
                    .unwrap()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "tool-tts-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::new().with_base_url(format!("http://{addr}"), true);
        let result = tool
            .run(
                json!({"text": "hello", "path": "voice/out.mp3", "format": "mp3"}),
                &context,
            )
            .await
            .unwrap();
        handle.abort();
        assert_eq!(result.metadata["path"], "voice/out.mp3");
        assert_eq!(result.metadata["format"], "mp3");
        assert_eq!(
            std::fs::read(directory.path().join("voice/out.mp3")).unwrap(),
            b"ID3fake-mp3"
        );
    }
}
