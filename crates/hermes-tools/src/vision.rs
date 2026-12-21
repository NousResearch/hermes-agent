//! Hardened raster-image analysis through an optional multimodal provider.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::{Component, Path};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
#[cfg(test)]
use hermes_core::MAX_IMAGE_BASE64_BYTES;
use hermes_core::{
    HermesError, HermesResult, ImageInput, MAX_IMAGE_BYTES, MAX_VIDEO_BASE64_BYTES,
    MAX_VIDEO_BYTES, Message, SecretScope, VideoInput,
};
use hermes_providers::{ChatRequest, LlmProvider};
use hermes_security::{OutboundPathDenial, Redactor, SsrfPolicy, check_raw_path};
use reqwest::header::CONTENT_TYPE;
use reqwest::{Client, Response, redirect::Policy};
use serde_json::{Value, json};
use url::{Host, Url};

use crate::bounded_compact_json;
use crate::fs_tools::file_safety_policy_for;
use crate::trait_def::{Tool, ToolContext, ToolResult};
use crate::web_tools::resolve_and_validate_url_bounded;

const MAX_IMAGE_BYTES_U64: u64 = 10 * 1024 * 1024;
const MAX_VIDEO_BYTES_U64: u64 = 37 * 1024 * 1024;
const MAX_VIDEO_URL_BYTES: usize = 4096;
const MAX_QUESTION_BYTES: usize = 64 * 1024;
const MAX_ANALYSIS_BYTES: usize = 256 * 1024;
const MAX_ERROR_CHARS: usize = 8 * 1024;
const VISION_TIMEOUT: Duration = Duration::from_secs(30);
const VIDEO_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// Extension-to-MIME mapping carried by the upstream video analysis entrypoint.
///
/// Order mirrors the upstream table; AVI and MKV containers fall back to the
/// MP4 declaration.
pub const VIDEO_MIME_TYPES: &[(&str, &str)] = &[
    (".mp4", "video/mp4"),
    (".webm", "video/webm"),
    (".mov", "video/mov"),
    (".avi", "video/mp4"),
    (".mkv", "video/mp4"),
    (".mpeg", "video/mpeg"),
    (".mpg", "video/mpeg"),
];

/// Supported extensions in the exact wording of the upstream rejection.
const SUPPORTED_VIDEO_EXTENSIONS: &str = ".avi, .mkv, .mov, .mp4, .mpeg, .mpg, .webm";

/// Video MIME type from a file extension, or `None` when unsupported.
#[must_use]
pub fn detect_video_mime_type(path: &Path) -> Option<&'static str> {
    let extension = path.extension().and_then(|extension| extension.to_str())?;
    VIDEO_MIME_TYPES.iter().find_map(|(suffix, media_type)| {
        extension
            .eq_ignore_ascii_case(&suffix[1..])
            .then_some(*media_type)
    })
}

/// Upstream-worded rejection for a video path with an unsupported extension.
fn unsupported_video_extension(path: &Path) -> HermesError {
    let suffix = path
        .extension()
        .map_or_default(|extension| format!(".{}", extension.to_string_lossy()));
    HermesError::Validation(format!(
        "Unsupported video format: '{suffix}'. Supported: {SUPPORTED_VIDEO_EXTENSIONS}"
    ))
}

/// Shared auxiliary multimodal completion backend.
#[derive(Clone)]
struct MultimodalBackend {
    provider: Arc<dyn LlmProvider>,
    model: String,
}

/// Analyze one image from a confined file, public HTTPS URL, or inline data URL.
#[derive(Clone, Default)]
pub struct VisionAnalyzeTool {
    backend: Option<MultimodalBackend>,
}

impl std::fmt::Debug for VisionAnalyzeTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VisionAnalyzeTool")
            .field("provider_configured", &self.backend.is_some())
            .finish()
    }
}

impl VisionAnalyzeTool {
    /// Construct an offline tool that returns structured configuration errors.
    #[must_use]
    pub const fn new() -> Self {
        Self { backend: None }
    }

    /// Attach the provider and model used for non-streaming image analysis.
    #[must_use]
    pub fn with_provider(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        let model = model.into().trim().to_owned();
        let backend = if model.is_empty() {
            None
        } else {
            Some(MultimodalBackend { provider, model })
        };
        Self { backend }
    }

    async fn analyze(
        &self,
        question: String,
        region: Option<[u64; 4]>,
        image: ImageInput,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let Some(backend) = &self.backend else {
            return Ok(structured_failure(
                "vision provider is not configured",
                ctx.secrets.as_ref(),
                "vision analysis failed",
            ));
        };
        let media_type = image.media_type.clone();
        let bytes = image.decoded_len();
        let prompt = match region {
            Some([x1, y1, x2, y2]) => format!(
                "{question}\n\nAnalyze only the rectangular region [x1={x1}, y1={y1}, x2={x2}, y2={y2}]."
            ),
            None => question,
        };
        let request = ChatRequest {
            model: backend.model.clone(),
            messages: vec![Message::with_images(prompt, vec![image])],
            tools: Vec::new(),
            max_tokens: Some(4_096),
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        };
        let response = match backend.provider.complete(&request, None).await {
            Ok(response) => response,
            Err(error) => {
                let message = format!(
                    "vision provider request failed: {}",
                    Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref()))
                );
                return Ok(structured_failure(
                    message,
                    ctx.secrets.as_ref(),
                    "vision analysis failed",
                ));
            }
        };
        let analysis =
            Redactor::redact_text(response.message.content.trim(), Some(ctx.secrets.as_ref()));
        if analysis.is_empty() {
            return Ok(structured_failure(
                "vision provider returned an empty analysis",
                ctx.secrets.as_ref(),
                "vision analysis failed",
            ));
        }
        let analysis = bounded_text(&analysis, MAX_ANALYSIS_BYTES);
        let value = json!({
            "success": true,
            "analysis": analysis,
            "media_type": media_type,
            "bytes": bytes,
        });
        let output =
            bounded_compact_json(&value, MAX_ANALYSIS_BYTES + 4_096, "vision analysis output")?;
        Ok(ToolResult {
            output,
            is_error: false,
            metadata: value,
        })
    }
}

#[async_trait]
impl Tool for VisionAnalyzeTool {
    fn name(&self) -> &str {
        "vision_analyze"
    }

    fn description(&self) -> &str {
        "Analyze a PNG, JPEG, GIF, or WebP image from a confined file path, public HTTPS URL, or base64 data URL, optionally limited to a rectangular region."
    }

    fn toolset(&self) -> &str {
        "vision"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "image_url": {
                    "type": "string",
                    "description": "Public HTTPS URL, confined local file path, or data:image/<type>;base64 URL."
                },
                "question": {
                    "type": "string",
                    "description": "Question to answer about the image."
                },
                "region": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional rectangle [x1, y1, x2, y2] with x2 > x1 and y2 > y1."
                }
            },
            "required": ["image_url", "question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let source = required_string(&args, "image_url")?;
        let question = required_string(&args, "question")?;
        if question.len() > MAX_QUESTION_BYTES {
            return Err(HermesError::Validation(format!(
                "'question' exceeds the {MAX_QUESTION_BYTES}-byte limit"
            )));
        }
        let region = parse_region(&args)?;
        let image = ingest_image(source, ctx).await?;
        self.analyze(question.to_owned(), region, image, ctx).await
    }
}

/// Analyze one video from a confined file or public HTTPS URL.
#[derive(Clone, Default)]
pub struct VideoAnalyzeTool {
    backend: Option<MultimodalBackend>,
}

impl std::fmt::Debug for VideoAnalyzeTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VideoAnalyzeTool")
            .field("provider_configured", &self.backend.is_some())
            .finish()
    }
}

impl VideoAnalyzeTool {
    /// Construct an offline tool that returns structured configuration errors.
    #[must_use]
    pub const fn new() -> Self {
        Self { backend: None }
    }

    /// Attach the provider and model used for non-streaming video analysis.
    #[must_use]
    pub fn with_provider(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        let model = model.into().trim().to_owned();
        let backend = if model.is_empty() {
            None
        } else {
            Some(MultimodalBackend { provider, model })
        };
        Self { backend }
    }

    async fn analyze(
        &self,
        question: String,
        video: VideoInput,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let Some(backend) = &self.backend else {
            return Ok(structured_failure(
                "video provider is not configured",
                ctx.secrets.as_ref(),
                "video analysis failed",
            ));
        };
        let media_type = video.media_type.clone();
        let bytes = video.decoded_len();
        let prompt = format!(
            "Fully describe and explain everything happening in this video, \
including visual content, motion, audio cues, text overlays, and scene \
transitions. Then answer the following question:\n\n{question}"
        );
        let request = ChatRequest {
            model: backend.model.clone(),
            messages: vec![Message::with_videos(prompt, vec![video])],
            tools: Vec::new(),
            max_tokens: Some(4_096),
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        };
        let response = match backend.provider.complete(&request, None).await {
            Ok(response) => response,
            Err(error) => {
                let message = format!(
                    "video provider request failed: {}",
                    Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref()))
                );
                return Ok(structured_failure(
                    message,
                    ctx.secrets.as_ref(),
                    "video analysis failed",
                ));
            }
        };
        let analysis =
            Redactor::redact_text(response.message.content.trim(), Some(ctx.secrets.as_ref()));
        if analysis.is_empty() {
            return Ok(structured_failure(
                "video provider returned an empty analysis",
                ctx.secrets.as_ref(),
                "video analysis failed",
            ));
        }
        let analysis = bounded_text(&analysis, MAX_ANALYSIS_BYTES);
        let value = json!({
            "success": true,
            "analysis": analysis,
            "media_type": media_type,
            "bytes": bytes,
        });
        let output =
            bounded_compact_json(&value, MAX_ANALYSIS_BYTES + 4_096, "video analysis output")?;
        Ok(ToolResult {
            output,
            is_error: false,
            metadata: value,
        })
    }
}

#[async_trait]
impl Tool for VideoAnalyzeTool {
    fn name(&self) -> &str {
        "video_analyze"
    }

    fn description(&self) -> &str {
        "Analyze an MP4, WebM, MOV, AVI, MKV, or MPEG video from a confined local file path or public HTTPS URL through a video-capable multimodal provider. Use this for video files; for images use vision_analyze instead. Large videos over 20 MB may be slow; the hard ceiling is 50 MB."
    }

    fn toolset(&self) -> &str {
        "video"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "video_url": {
                    "type": "string",
                    "description": "Video URL (http/https) or local file path to analyze."
                },
                "question": {
                    "type": "string",
                    "description": "Your specific question about the video. The analysis describes what happens in the video and answers your question."
                }
            },
            "required": ["video_url", "question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let source = required_string(&args, "video_url")?;
        let question = required_string(&args, "question")?;
        if question.len() > MAX_QUESTION_BYTES {
            return Err(HermesError::Validation(format!(
                "'question' exceeds the {MAX_QUESTION_BYTES}-byte limit"
            )));
        }
        if source.len() > MAX_VIDEO_URL_BYTES {
            return Err(HermesError::Validation(format!(
                "'video_url' exceeds the {MAX_VIDEO_URL_BYTES}-byte limit"
            )));
        }
        let video = ingest_video(source, ctx).await?;
        self.analyze(question.to_owned(), video, ctx).await
    }
}

/// Materialize a video from a confined local file or a public HTTPS URL.
///
/// `data:` URLs are rejected: upstream resolves videos from terminal-backed
/// paths, local files, or remote URLs only.
async fn ingest_video(source: &str, ctx: &ToolContext) -> HermesResult<VideoInput> {
    let source = source.strip_prefix("file://").unwrap_or(source);
    if source.starts_with("data:") {
        return Err(HermesError::Validation(
            "video data URLs are not supported; provide an HTTP(S) URL or local file path"
                .to_owned(),
        ));
    }
    if let Some((scheme, _)) = source.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            return fetch_remote_video(source, ctx.secrets.as_ref()).await;
        }
        return Err(HermesError::Validation(
            "only HTTP(S) video URLs are supported".to_owned(),
        ));
    }
    read_local_video(Path::new(source), ctx)
}

/// Read a video inside the workspace after every file-safety gate passes.
///
/// Security gates run before the extension allowlist so credential paths and
/// symlink escapes are refused by policy; the extension check then rejects
/// unsupported formats before any file is opened.
fn read_local_video(path: &Path, ctx: &ToolContext) -> HermesResult<VideoInput> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "video path must not contain '..' components".to_owned(),
        ));
    }
    check_raw_path(path).map_err(video_file_safety_error)?;
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        ctx.workspace_root.join(path)
    };
    let safety = file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home)
        .map_err(video_file_safety_error)?;
    safety
        .check_read_path(&anchored)
        .map_err(video_file_safety_error)?;
    let media_type =
        detect_video_mime_type(path).ok_or_else(|| unsupported_video_extension(path))?;
    let (file, resolved) = ctx.path_policy.open_read_resolved(path)?;
    safety
        .check_read_path(&resolved)
        .map_err(video_file_safety_error)?;
    if file.metadata()?.len() > MAX_VIDEO_BYTES_U64 {
        return Err(HermesError::Validation(format!(
            "video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
        )));
    }
    let mut bytes = Vec::new();
    file.take(MAX_VIDEO_BYTES_U64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_VIDEO_BYTES {
        return Err(HermesError::Validation(format!(
            "video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
        )));
    }
    video_from_bytes(&bytes, Some(media_type))
}

fn video_file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!(
        "video path refused by file-safety policy: {denial}"
    ))
}

/// Download a video after SSRF validation, refusing redirects entirely.
async fn fetch_remote_video(raw_url: &str, secrets: &SecretScope) -> HermesResult<VideoInput> {
    let parsed = Url::parse(raw_url)
        .map_err(|_| HermesError::Security("video URL is invalid".to_owned()))?;
    if parsed.scheme() != "https" {
        return Err(HermesError::Security("video URL must use HTTPS".to_owned()));
    }
    SsrfPolicy::validate_url(raw_url, false)
        .map_err(|_| HermesError::Security("video URL was rejected by SSRF policy".to_owned()))?;
    let (validated_url, addresses) = resolve_and_validate_url_bounded(raw_url.to_owned(), false)
        .await
        .map_err(|error| video_resolution_error(&error))?;
    let declared_media_type = detect_video_mime_type(Path::new(parsed.path()));
    let client = video_client(&validated_url, &addresses, secrets)?;
    let response = client
        .get(validated_url)
        .send()
        .await
        .map_err(|error| video_request_error(error, secrets))?;
    if !response.status().is_success() {
        return Err(HermesError::Tool(format!(
            "video request returned HTTP {}",
            response.status().as_u16()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_VIDEO_BYTES_U64)
    {
        return Err(HermesError::Validation(format!(
            "remote video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
        )));
    }
    let bytes = read_remote_video_body(response, secrets).await?;
    video_from_bytes(&bytes, declared_media_type)
}

fn video_resolution_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => {
            HermesError::Security("video URL was rejected by SSRF policy".to_owned())
        }
        HermesError::Timeout(_) => {
            HermesError::Timeout("video URL resolution timed out".to_owned())
        }
        _ => HermesError::Tool("video URL could not be resolved safely".to_owned()),
    }
}

fn video_client(
    validated_url: &Url,
    addresses: &[std::net::SocketAddr],
    secrets: &SecretScope,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(VIDEO_DOWNLOAD_TIMEOUT)
        .timeout(VIDEO_DOWNLOAD_TIMEOUT)
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")));
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|error| video_request_error(error, secrets))
}

async fn read_remote_video_body(
    mut response: Response,
    secrets: &SecretScope,
) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| video_request_error(error, secrets))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_VIDEO_BYTES {
            return Err(HermesError::Validation(format!(
                "remote video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn video_request_error(error: reqwest::Error, secrets: &SecretScope) -> HermesError {
    let message = Redactor::redact_text(
        &format!("video request failed: {}", error.without_url()),
        Some(secrets),
    );
    HermesError::Tool(message)
}

/// Build a video from raw bytes, sniffing the container when nothing is declared.
fn video_from_bytes(bytes: &[u8], declared_media_type: Option<&str>) -> HermesResult<VideoInput> {
    let media_type = declared_media_type.or_else(|| sniff_video_media_type(bytes));
    let media_type = media_type.ok_or_else(|| {
        HermesError::Validation(
            "input is not a supported MP4, WebM, MOV, AVI, MKV, or MPEG video".to_owned(),
        )
    })?;
    let video = VideoInput::from_bytes(media_type, bytes)?;
    if video.data_base64.len() > MAX_VIDEO_BASE64_BYTES {
        return Err(HermesError::Validation(format!(
            "video exceeds the {MAX_VIDEO_BASE64_BYTES}-byte base64 size limit"
        )));
    }
    Ok(video)
}

/// Sniff a supported video MIME type from fixed container header bytes.
///
/// AVI and Matroska containers fall back to the MP4 declaration, mirroring
/// the upstream extension mapping. A lone `0x47` sync byte proves nothing, so
/// transport streams must repeat the 188-byte packet rhythm and M2TS must
/// repeat it behind its 4-byte timecode prefix before either counts as MPEG.
fn sniff_video_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        Some("video/mp4")
    } else if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        Some("video/webm")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"AVI " {
        Some("video/mp4")
    } else if is_mpeg_stream(bytes) {
        Some("video/mpeg")
    } else {
        None
    }
}

/// Whether the bytes carry a genuine MPEG program, transport, or M2TS stream.
fn is_mpeg_stream(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x00, 0x00, 0x01, 0xBA])
        || bytes.starts_with(&[0x00, 0x00, 0x01, 0xB3])
        || (bytes.len() >= 376 && bytes[0] == 0x47 && bytes[188] == 0x47)
        || (bytes.len() >= 384 && bytes[4] == 0x47 && bytes[196] == 0x47)
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn parse_region(args: &Value) -> HermesResult<Option<[u64; 4]>> {
    let Some(value) = args.get("region").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation(
            "'region' must be an array of four non-negative integers".to_owned(),
        )
    })?;
    if values.len() != 4 {
        return Err(HermesError::Validation(
            "'region' must contain exactly four integers".to_owned(),
        ));
    }
    let mut region = [0_u64; 4];
    for (target, value) in region.iter_mut().zip(values) {
        *target = value.as_u64().ok_or_else(|| {
            HermesError::Validation("'region' coordinates must be non-negative integers".to_owned())
        })?;
    }
    if region[2] <= region[0] || region[3] <= region[1] {
        return Err(HermesError::Validation(
            "'region' requires x2 > x1 and y2 > y1".to_owned(),
        ));
    }
    Ok(Some(region))
}

async fn ingest_image(source: &str, ctx: &ToolContext) -> HermesResult<ImageInput> {
    if let Some(data_url) = source.strip_prefix("data:") {
        return ingest_data_url(data_url);
    }
    if let Some((scheme, _)) = source.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            return fetch_remote_image(source, ctx.secrets.as_ref()).await;
        }
        return Err(HermesError::Validation(
            "only HTTPS image URLs are supported".to_owned(),
        ));
    }
    read_local_image(Path::new(source), ctx)
}

fn ingest_data_url(data_url: &str) -> HermesResult<ImageInput> {
    let (metadata, payload) = data_url
        .split_once(',')
        .ok_or_else(|| HermesError::Validation("invalid image data URL".to_owned()))?;
    let media_type = metadata.strip_suffix(";base64").ok_or_else(|| {
        HermesError::Validation("image data URL must use base64 encoding".to_owned())
    })?;
    if !matches!(
        media_type,
        "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/webp"
    ) {
        return Err(HermesError::Validation(
            "image data URL has an unsupported media type".to_owned(),
        ));
    }
    ImageInput::new(media_type, payload, None)
}

fn read_local_image(path: &Path, ctx: &ToolContext) -> HermesResult<ImageInput> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "image path must not contain '..' components".to_owned(),
        ));
    }
    check_raw_path(path).map_err(file_safety_error)?;
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        ctx.workspace_root.join(path)
    };
    let safety =
        file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home).map_err(file_safety_error)?;
    safety
        .check_read_path(&anchored)
        .map_err(file_safety_error)?;
    let (file, resolved) = ctx.path_policy.open_read_resolved(path)?;
    safety
        .check_read_path(&resolved)
        .map_err(file_safety_error)?;
    if file.metadata()?.len() > MAX_IMAGE_BYTES_U64 {
        return Err(HermesError::Validation(format!(
            "image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
        )));
    }
    let mut bytes = Vec::new();
    file.take(MAX_IMAGE_BYTES_U64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
        )));
    }
    image_from_bytes(&bytes, None)
}

fn file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!(
        "image path refused by file-safety policy: {denial}"
    ))
}

async fn fetch_remote_image(raw_url: &str, secrets: &SecretScope) -> HermesResult<ImageInput> {
    let parsed = Url::parse(raw_url)
        .map_err(|_| HermesError::Security("image URL is invalid".to_owned()))?;
    if parsed.scheme() != "https" {
        return Err(HermesError::Security("image URL must use HTTPS".to_owned()));
    }
    SsrfPolicy::validate_url(raw_url, false)
        .map_err(|_| HermesError::Security("image URL was rejected by SSRF policy".to_owned()))?;
    let (validated_url, addresses) = resolve_and_validate_url_bounded(raw_url.to_owned(), false)
        .await
        .map_err(|error| remote_resolution_error(&error))?;
    let client = vision_client(&validated_url, &addresses, secrets)?;
    let response = client
        .get(validated_url)
        .send()
        .await
        .map_err(|error| request_error(error, secrets))?;
    if !response.status().is_success() {
        return Err(HermesError::Tool(format!(
            "image request returned HTTP {}",
            response.status().as_u16()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_IMAGE_BYTES_U64)
    {
        return Err(HermesError::Validation(format!(
            "remote image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
        )));
    }
    let declared_media_type = remote_media_type(&response)?;
    let bytes = read_remote_body(response, secrets).await?;
    image_from_bytes(&bytes, declared_media_type.as_deref())
}

fn remote_resolution_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => {
            HermesError::Security("image URL was rejected by SSRF policy".to_owned())
        }
        HermesError::Timeout(_) => {
            HermesError::Timeout("image URL resolution timed out".to_owned())
        }
        _ => HermesError::Tool("image URL could not be resolved safely".to_owned()),
    }
}

fn vision_client(
    validated_url: &Url,
    addresses: &[std::net::SocketAddr],
    secrets: &SecretScope,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(VISION_TIMEOUT)
        .timeout(VISION_TIMEOUT)
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")));
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|error| request_error(error, secrets))
}

fn remote_media_type(response: &Response) -> HermesResult<Option<String>> {
    let Some(value) = response.headers().get(CONTENT_TYPE) else {
        return Ok(None);
    };
    let value = value.to_str().map_err(|_| {
        HermesError::Validation("remote image has a non-UTF-8 Content-Type".to_owned())
    })?;
    let media_type = value
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        media_type.as_str(),
        "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/webp"
    ) {
        return Err(HermesError::Validation(
            "remote response Content-Type is not a supported raster image".to_owned(),
        ));
    }
    Ok(Some(media_type))
}

async fn read_remote_body(mut response: Response, secrets: &SecretScope) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| request_error(error, secrets))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_IMAGE_BYTES {
            return Err(HermesError::Validation(format!(
                "remote image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn request_error(error: reqwest::Error, secrets: &SecretScope) -> HermesError {
    let message = Redactor::redact_text(
        &format!("image request failed: {}", error.without_url()),
        Some(secrets),
    );
    HermesError::Tool(message)
}

fn image_from_bytes(bytes: &[u8], declared_media_type: Option<&str>) -> HermesResult<ImageInput> {
    let media_type = sniff_media_type(bytes).ok_or_else(|| {
        HermesError::Validation("input is not a supported PNG, JPEG, GIF, or WebP image".to_owned())
    })?;
    if let Some(declared) = declared_media_type {
        let declared = match declared {
            "image/png" => Some("image/png"),
            "image/jpeg" | "image/jpg" => Some("image/jpeg"),
            "image/gif" => Some("image/gif"),
            "image/webp" => Some("image/webp"),
            _ => None,
        }
        .ok_or_else(|| {
            HermesError::Validation("declared image media type is unsupported".to_owned())
        })?;
        if declared != media_type {
            return Err(HermesError::Validation(
                "image magic bytes do not match the declared media type".to_owned(),
            ));
        }
    }
    ImageInput::from_bytes(media_type, bytes, None)
}

fn sniff_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn bounded_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    text[..text.floor_char_boundary(max_bytes)].to_owned()
}

fn structured_failure(
    message: impl Into<String>,
    secrets: &SecretScope,
    fallback: &str,
) -> ToolResult {
    let message = Redactor::redact_text(&message.into(), Some(secrets));
    let message: String = message.chars().take(MAX_ERROR_CHARS).collect();
    let metadata = json!({"success": false, "error": message});
    let output = match serde_json::to_string(&metadata) {
        Ok(output) => output,
        Err(_) => format!("{{\"success\":false,\"error\":\"{fallback}\"}}"),
    };
    ToolResult {
        output,
        is_error: true,
        metadata,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path as TestPath;

    use hermes_core::{Role, TokenUsage};
    use hermes_providers::{ChatResponse, MockProvider};

    use super::*;

    fn context(root: &TestPath) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    fn data_url(media_type: &str, bytes: &[u8]) -> String {
        let image = ImageInput::from_bytes(media_type, bytes, None).unwrap();
        format!("data:{media_type};base64,{}", image.data_base64)
    }

    #[tokio::test]
    async fn schema_and_magic_bytes_cover_every_supported_raster_format() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(tool.name(), "vision_analyze");
        assert_eq!(tool.toolset(), "vision");
        assert_eq!(schema["required"], json!(["image_url", "question"]));
        assert_eq!(schema["properties"]["region"]["minItems"], 4);
        assert_eq!(schema["properties"]["region"]["maxItems"], 4);

        let cases = [
            ("image/png", b"\x89PNG\r\n\x1a\n".as_slice()),
            ("image/jpeg", b"\xff\xd8\xff".as_slice()),
            ("image/gif", b"GIF87a".as_slice()),
            ("image/gif", b"GIF89a".as_slice()),
            ("image/webp", b"RIFF\0\0\0\0WEBP".as_slice()),
        ];
        for (media_type, bytes) in cases {
            let image = ingest_image(&data_url(media_type, bytes), &ctx)
                .await
                .unwrap();
            assert_eq!(image.media_type, media_type);
            assert_eq!(image.decoded_len(), bytes.len());
        }
        let jpg = ingest_image(&data_url("image/jpg", b"\xff\xd8\xff"), &ctx)
            .await
            .unwrap();
        assert_eq!(jpg.media_type, "image/jpeg");
    }

    #[tokio::test]
    async fn data_urls_reject_invalid_mismatched_non_image_and_oversized_payloads() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let valid = ingest_image("data:image/png;base64,iVBORw0KGgo=", &ctx)
            .await
            .unwrap();
        assert_eq!(valid.decoded_len(), 8);

        for source in [
            "data:image/svg+xml;base64,PHN2Zz4=",
            "data:text/plain;base64,PHN2Zz4=",
            "data:image/png;base64,PHN2Zz4=",
            "data:image/png;base64,PGh0bWw+",
            "data:image/png;base64,PHNjcmlwdD4=",
            "data:image/png;base64,",
            "data:image/png;base64,not*base64",
            "data:image/png;base64,iVBORw0KGgo",
            "data:image/png;base64,/9j/",
            "data:image/png,iVBORw0KGgo=",
            "data:image/png;base64",
        ] {
            let error = ingest_image(source, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{source}");
        }

        let oversized = format!(
            "data:image/png;base64,{}",
            "A".repeat(MAX_IMAGE_BASE64_BYTES + 4)
        );
        let error = ingest_image(&oversized, &ctx).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn offline_execution_returns_a_structured_error() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let result = VisionAnalyzeTool::new()
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "What is shown?"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["success"], false);
        assert!(
            result.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
        let decoded: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(decoded, result.metadata);
    }

    #[tokio::test]
    async fn confined_file_analysis_sends_the_exact_multimodal_message_and_redacts_output() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("image.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        let mut ctx = context(directory.path());
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_IMAGE_SECRET", "fixture-scoped-sensitive-value")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        let response = ChatResponse {
            message: Message::assistant(
                "A safe description with fixture-scoped-sensitive-value and api_key = \"visible123\".",
                None,
                Vec::new(),
            ),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "vision-test".to_owned(),
        };
        let provider = Arc::new(MockProvider::new(vec![response]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let tool = VisionAnalyzeTool::with_provider(backend, "vision-test");
        let result = tool
            .execute(
                json!({
                    "image_url": "image.png",
                    "question": "Inspect details",
                    "region": [1, 2, 20, 30]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["success"], true);
        assert_eq!(result.metadata["media_type"], "image/png");
        assert_eq!(result.metadata["bytes"], 8);
        let analysis = result.metadata["analysis"].as_str().unwrap();
        assert!(analysis.starts_with("A safe description"));
        assert!(!result.output.contains("fixture-scoped-sensitive-value"));
        assert!(!result.output.contains("visible123"));
        assert!(result.output.contains("[REDACTED]"));

        let requests = provider.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "vision-test");
        assert!(!requests[0].stream);
        assert_eq!(requests[0].tools.len(), 0);
        assert_eq!(requests[0].messages.len(), 1);
        let message = &requests[0].messages[0];
        assert_eq!(message.role, Role::User);
        assert_eq!(
            message.content,
            "Inspect details\n\nAnalyze only the rectangular region [x1=1, y1=2, x2=20, y2=30]."
        );
        assert_eq!(message.images.len(), 1);
        assert_eq!(message.images[0].media_type, "image/png");
        assert_eq!(message.images[0].data_base64, "iVBORw0KGgo=");
        assert_eq!(message.images[0].detail, None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_inputs_reject_symlinks_external_paths_credentials_and_oversized_files() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ctx = context(workspace.path());
        let tool = VisionAnalyzeTool::new();
        let outside_image = outside.path().join("outside.png");
        std::fs::write(&outside_image, b"\x89PNG\r\n\x1a\n").unwrap();
        std::os::unix::fs::symlink(&outside_image, workspace.path().join("linked.png")).unwrap();
        std::fs::write(workspace.path().join(".env"), b"\x89PNG\r\n\x1a\n").unwrap();
        std::fs::create_dir(workspace.path().join("directory.png")).unwrap();
        std::fs::create_dir(workspace.path().join("nested")).unwrap();
        std::fs::write(workspace.path().join("inside.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        let oversized = workspace.path().join("oversized.png");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_IMAGE_BYTES_U64 + 1)
            .unwrap();

        let mut sources = vec![
            "linked.png".to_owned(),
            ".env".to_owned(),
            "directory.png".to_owned(),
            "nested/../inside.png".to_owned(),
            outside_image.display().to_string(),
            "../outside.png".to_owned(),
        ];
        for source in sources.drain(..) {
            let error = tool
                .execute(json!({"image_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                HermesError::Security(_) | HermesError::Io(_)
            ));
        }
        let error = tool
            .execute(
                json!({"image_url": "oversized.png", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn remote_inputs_reject_plain_http_private_loopback_metadata_and_userinfo() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        for source in [
            "http://example.com/image.png",
            "https://127.0.0.1/image.png",
            "https://[::1]/image.png",
            "https://10.0.0.8/image.png",
            "https://169.254.169.254/latest/meta-data?token=hidden-token",
            "https://user:pass@example.com/image.png?api_key=hidden-key",
        ] {
            let error = tool
                .execute(json!({"image_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{source}: {error}"
            );
            let rendered = error.to_string();
            assert!(!rendered.contains("hidden-token"), "{rendered}");
            assert!(!rendered.contains("hidden-key"), "{rendered}");
            assert!(!rendered.contains("user:pass"), "{rendered}");
        }
    }

    #[tokio::test]
    async fn invalid_regions_are_rejected_before_image_ingestion() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        for region in [
            json!([0, 0, 0, 10]),
            json!([0, 0, 10, 0]),
            json!([2, 0, 1, 10]),
            json!([0, 2, 10, 1]),
            json!([-1, 0, 10, 10]),
            json!([0, 0, 10]),
            json!([0, 0, 10, 10, 10]),
            json!([0, 0, 1.5, 10]),
            json!([0, 0, "10", 10]),
            json!("0,0,10,10"),
        ] {
            let error = tool
                .execute(
                    json!({"image_url": "unused", "question": "Inspect", "region": region}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{region}");
        }
    }

    const MP4_BYTES: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";
    const MOV_BYTES: &[u8] = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00";
    const WEBM_BYTES: &[u8] = b"\x1a\x45\xdf\xa3\x01\x00\x00\x00";
    const AVI_BYTES: &[u8] = b"RIFF\x00\x00\x00\x00AVI LIST";
    const MPEG_BYTES: &[u8] = b"\x00\x00\x01\xba\x44\x00\x04\x00";

    /// Two consecutive 188-byte MPEG-TS packets: the packet rhythm, not a
    /// lone sync byte, proves the container.
    fn mpeg_ts_bytes() -> Vec<u8> {
        let mut bytes = vec![0_u8; 376];
        bytes[0] = 0x47;
        bytes[188] = 0x47;
        bytes
    }

    #[test]
    fn video_sniffing_requires_mpeg_stream_structure_not_a_lone_sync_byte() {
        assert_eq!(sniff_video_media_type(MPEG_BYTES), Some("video/mpeg"));
        assert_eq!(
            sniff_video_media_type(b"\x00\x00\x01\xb3\x44\x00\x04\x00"),
            Some("video/mpeg")
        );
        assert_eq!(sniff_video_media_type(&mpeg_ts_bytes()), Some("video/mpeg"));
        let mut m2ts = vec![0_u8; 384];
        m2ts[4] = 0x47;
        m2ts[196] = 0x47;
        assert_eq!(sniff_video_media_type(&m2ts), Some("video/mpeg"));

        assert_eq!(sniff_video_media_type(b"G"), None);
        assert_eq!(sniff_video_media_type(b"\x47\x13\x00\x10\x00"), None);
        let short_ts = vec![0x47_u8; 375];
        assert_eq!(sniff_video_media_type(&short_ts), None);
        let unsynced = {
            let mut bytes = vec![0_u8; 376];
            bytes[0] = 0x47;
            bytes
        };
        assert_eq!(sniff_video_media_type(&unsynced), None);
        assert!(video_from_bytes(b"G", None).is_err());
        assert!(video_from_bytes(&mpeg_ts_bytes(), None).is_ok());
    }

    #[tokio::test]
    async fn video_tool_schema_and_extension_mime_map() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(tool.name(), "video_analyze");
        assert_eq!(tool.toolset(), "video");
        assert_eq!(schema["required"], json!(["video_url", "question"]));
        assert_eq!(schema["properties"]["video_url"]["type"], json!("string"));
        assert_eq!(schema["properties"]["question"]["type"], json!("string"));
        assert_eq!(schema["additionalProperties"], json!(false));

        let ts_bytes = mpeg_ts_bytes();
        let cases = [
            ("clip.mp4", "video/mp4", MP4_BYTES),
            ("clip.webm", "video/webm", WEBM_BYTES),
            ("clip.mov", "video/mov", MOV_BYTES),
            ("clip.avi", "video/mp4", AVI_BYTES),
            ("clip.mkv", "video/mp4", WEBM_BYTES),
            ("clip.mpeg", "video/mpeg", MPEG_BYTES),
            ("clip.mpg", "video/mpeg", ts_bytes.as_slice()),
            ("clip.MP4", "video/mp4", MP4_BYTES),
        ];
        for (file_name, media_type, bytes) in cases {
            std::fs::write(directory.path().join(file_name), bytes).unwrap();
            let video = ingest_video(file_name, &ctx).await.unwrap();
            assert_eq!(video.media_type, media_type, "{file_name}");
            assert_eq!(video.decoded_len(), bytes.len(), "{file_name}");
            assert_eq!(
                detect_video_mime_type(std::path::Path::new(file_name)),
                Some(media_type),
                "{file_name}"
            );
        }
        assert_eq!(
            VIDEO_MIME_TYPES,
            &[
                (".mp4", "video/mp4"),
                (".webm", "video/webm"),
                (".mov", "video/mov"),
                (".avi", "video/mp4"),
                (".mkv", "video/mp4"),
                (".mpeg", "video/mpeg"),
                (".mpg", "video/mpeg"),
            ]
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("clip.gif")),
            None
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("clip.txt")),
            None
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("no-extension")),
            None
        );
    }

    #[tokio::test]
    async fn video_tool_rejects_unsupported_extensions_before_file_access() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        for source in ["clip.gif", "clip.txt", "clip", "clip.flv"] {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{source}");
            assert!(
                error.to_string().contains("Unsupported video format"),
                "{source}: {error}"
            );
        }
        let error = tool
            .execute(
                json!({"video_url": "data:video/mp4;base64,AAAA", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(
            error
                .to_string()
                .contains("video data URLs are not supported"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn video_tool_rejects_oversized_arguments() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        let error = tool
            .execute(
                json!({
                    "video_url": "clip.mp4",
                    "question": "x".repeat(MAX_QUESTION_BYTES + 1)
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));

        let error = tool
            .execute(
                json!({
                    "video_url": format!("{}.mp4", "a".repeat(MAX_VIDEO_URL_BYTES)),
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(error.to_string().contains("'video_url' exceeds"), "{error}");

        for missing in [
            json!({"question": "Inspect"}),
            json!({"video_url": "clip.mp4"}),
            json!({}),
        ] {
            let error = tool.execute(missing, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)));
        }
    }

    #[tokio::test]
    async fn video_tool_offline_execution_returns_a_structured_error() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let result = VideoAnalyzeTool::new()
            .execute(
                json!({"video_url": "clip.mp4", "question": "What is shown?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["success"], false);
        assert!(
            result.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
        let decoded: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(decoded, result.metadata);
    }

    #[tokio::test]
    async fn video_tool_confined_file_analysis_sends_the_exact_video_message() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let mut ctx = context(directory.path());
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_VIDEO_SECRET", "fixture-scoped-sensitive-value")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        let response = ChatResponse {
            message: Message::assistant(
                "A safe description with fixture-scoped-sensitive-value and api_key = \"visible123\".",
                None,
                Vec::new(),
            ),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "video-test".to_owned(),
        };
        let provider = Arc::new(MockProvider::new(vec![response]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let tool = VideoAnalyzeTool::with_provider(backend, "video-test");
        let result = tool
            .execute(
                json!({"video_url": "clip.mp4", "question": "Describe the action"}),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["success"], true);
        assert_eq!(result.metadata["media_type"], "video/mp4");
        assert_eq!(result.metadata["bytes"], MP4_BYTES.len());
        assert!(!result.output.contains("fixture-scoped-sensitive-value"));
        assert!(!result.output.contains("visible123"));
        assert!(result.output.contains("[REDACTED]"));

        let requests = provider.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "video-test");
        assert!(!requests[0].stream);
        assert_eq!(requests[0].tools.len(), 0);
        assert_eq!(requests[0].messages.len(), 1);
        let message = &requests[0].messages[0];
        assert_eq!(message.role, Role::User);
        assert_eq!(
            message.content,
            "Fully describe and explain everything happening in this video, including visual \
content, motion, audio cues, text overlays, and scene transitions. Then answer the \
following question:\n\nDescribe the action"
        );
        assert_eq!(message.images.len(), 0);
        assert_eq!(message.videos.len(), 1);
        assert_eq!(message.videos[0].media_type, "video/mp4");
        assert_eq!(message.videos[0].decoded_len(), MP4_BYTES.len());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn video_local_inputs_reject_symlinks_external_paths_credentials_and_oversized() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ctx = context(workspace.path());
        let tool = VideoAnalyzeTool::new();
        let outside_video = outside.path().join("outside.mp4");
        std::fs::write(&outside_video, MP4_BYTES).unwrap();
        std::os::unix::fs::symlink(&outside_video, workspace.path().join("linked.mp4")).unwrap();
        std::fs::write(workspace.path().join(".env"), MP4_BYTES).unwrap();
        std::fs::create_dir(workspace.path().join("directory.mp4")).unwrap();
        std::fs::create_dir(workspace.path().join("nested")).unwrap();
        std::fs::write(workspace.path().join("inside.mp4"), MP4_BYTES).unwrap();
        let oversized = workspace.path().join("oversized.mp4");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_VIDEO_BYTES_U64 + 1)
            .unwrap();

        let mut sources = vec![
            "linked.mp4".to_owned(),
            ".env".to_owned(),
            "directory.mp4".to_owned(),
            "nested/../inside.mp4".to_owned(),
            outside_video.display().to_string(),
            "../outside.mp4".to_owned(),
        ];
        for source in sources.drain(..) {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Io(_)),
                "{source}: {error}"
            );
        }
        let error = tool
            .execute(
                json!({"video_url": "oversized.mp4", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn video_remote_inputs_reject_plain_http_private_loopback_metadata_and_userinfo() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        for source in [
            "http://example.com/clip.mp4",
            "https://127.0.0.1/clip.mp4",
            "https://[::1]/clip.mp4",
            "https://10.0.0.8/clip.mp4",
            "https://169.254.169.254/latest/meta-data?token=hidden-token",
            "https://user:pass@example.com/clip.mp4?api_key=hidden-key",
        ] {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{source}: {error}"
            );
            let rendered = error.to_string();
            assert!(!rendered.contains("hidden-token"), "{rendered}");
            assert!(!rendered.contains("hidden-key"), "{rendered}");
            assert!(!rendered.contains("user:pass"), "{rendered}");
        }
    }

    #[tokio::test]
    async fn video_tool_rejects_mislabeled_magic_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("clip.mp4"), b"not-a-video-file").unwrap();
        let error = VideoAnalyzeTool::new()
            .execute(
                json!({"video_url": "clip.mp4", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(error.to_string().contains("magic bytes"), "{error}");
    }
}
