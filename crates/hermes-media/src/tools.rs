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

use crate::audio::{
    AudioFormat, MAX_AUDIO_BYTES, ensure_audio_size, sniff_audio_format,
    sniff_audio_format_or_pcm16,
};
use crate::generation::{
    FalImageProvider, FalVideoProvider, ImageGenProvider, ImageGenRequest, OpenAiImageProvider,
    PollConfig, VideoGenProvider, VideoGenRequest, write_generated_image,
};
use crate::http::truncate_chars;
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

/// Convert text for a tool result while redacting session secrets.
fn redact_for_tool(text: &str, context: &MediaToolContext<'_>) -> String {
    Redactor::redact_text(text, Some(context.secrets))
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
        // Validate confinement before spending money on a remote request.
        context.path_policy.check_write(Path::new(&path))?;
        let voice = optional_string(&args, "voice")?.unwrap_or_else(|| self.voice.clone());
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let format = parse_format(&args, "format")?.unwrap_or(self.format);
        let speed = optional_f64(&args, "speed")?.map(truncate_f64_to_f32);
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
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "format": response.format.as_str(),
            "bytes": response.audio.len(),
            "path": target.display().to_string(),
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
        let format = if let Some(format) = parse_format(&args, "format")? {
            format
        } else {
            sniff_audio_format(&audio)
                .or_else(|| AudioFormat::from_path(&target))
                .or_else(|| sniff_audio_format_or_pcm16(&audio))
                .ok_or_else(|| {
                    HermesError::Validation(
                        "could not determine audio format; supply the 'format' argument".to_owned(),
                    )
                })?
        };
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
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "text": transcript,
            "language": response.language,
            "duration_secs": response.duration_secs,
            "path": target.display().to_string(),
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

/// Convert a validated JSON speed value to the provider's `f32` field.
#[allow(clippy::cast_possible_truncation)]
fn truncate_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Trim a transcript to the tool-result budget on a character boundary.
fn truncate_transcript(text: &str) -> String {
    if text.len() <= MAX_TOOL_TRANSCRIPT_BYTES {
        return text.to_owned();
    }
    let mut cutoff = MAX_TOOL_TRANSCRIPT_BYTES;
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
        context.path_policy.check_write(Path::new(&path))?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let size = optional_string(&args, "size")?.or_else(|| self.size.clone());
        let quality = optional_string(&args, "quality")?;
        let count = optional_u64(&args, "count")?
            .map(|value| {
                u8::try_from(value)
                    .map_err(|_| invalid_arguments("'count' must be between 1 and 8".to_owned()))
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
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "model": response.model,
            "path": target.display().to_string(),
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
                u32::try_from(value).map_err(|_| {
                    invalid_arguments("'duration_seconds' must be between 1 and 60".to_owned())
                })
            })
            .transpose()?;
        let request = VideoGenRequest {
            prompt,
            model: Some(model),
            image_url: optional_string(&args, "image_url")?,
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
        let metadata = json!({
            "status": status,
            "provider": job.provider,
            "request_id": polled.request_id,
            "model": job.model,
            "video_url": polled.video_url,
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
    }
}
