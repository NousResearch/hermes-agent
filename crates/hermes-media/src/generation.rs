//! Image and video generation provider contracts plus hardened OpenAI and FAL
//! implementations.
//!
//! Remote generation responses are bounded before decoding: base64 image payloads
//! are size-checked before allocation, server-provided result URLs are revalidated
//! with [`hermes_security::SsrfPolicy`] (defeating queue-API SSRF pivots), and FAL job
//! polling has a fixed attempt budget. [`write_generated_image`] confines optional
//! workspace writes through a [`hermes_security::PathPolicy`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::http::{
    build_pinned_client, ensure_same_origin, join_endpoint, parse_json_response,
    read_bounded_response_with_secret, read_error_body, resolve_media_endpoint, resolve_server_url,
    sanitize_secret_text, status_error, transport_error_with_secret, validate_media_endpoint,
};

/// Hard upper bound for one generated image (20 MiB).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Hard upper bound for cumulative image bytes accepted across one response (40 MiB).
const MAX_TOTAL_IMAGE_BYTES: usize = MAX_IMAGE_BYTES.saturating_mul(2);

/// Safe raster MIME types permitted when magic bytes are not recognized.
const ALLOWED_RASTER_IMAGE_MIMES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "image/avif",
];

/// Upper bound for a JSON image-generation response containing base64 payloads.
pub const MAX_IMAGE_RESPONSE_BYTES: usize = MAX_IMAGE_BYTES * 4 / 3 + 2 * 1024 * 1024;

/// Upper bound for queue, status, and job metadata responses (1 MiB).
pub const MAX_JOB_METADATA_BYTES: usize = 1024 * 1024;

/// Maximum Unicode scalar values accepted in a generation prompt.
pub const MAX_GENERATION_PROMPT_CHARS: usize = 32_000;

/// Maximum images accepted from one provider response.
const MAX_IMAGES_PER_RESPONSE: usize = 8;

/// Image provider request deadline.
const IMAGE_TIMEOUT: Duration = Duration::from_secs(180);

/// Queue submit/poll deadline for video providers.
const VIDEO_TIMEOUT: Duration = Duration::from_secs(120);

/// Default OpenAI image model.
const OPENAI_DEFAULT_IMAGE_MODEL: &str = "dall-e-3";

/// Default FAL image model.
const FAL_DEFAULT_IMAGE_MODEL: &str = "fal-ai/flux/schnell";

/// Default FAL video model.
const FAL_DEFAULT_VIDEO_MODEL: &str = "fal-ai/veo3";

/// Image generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenRequest {
    /// Natural-language image prompt.
    pub prompt: String,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Optional size hint such as `1024x1024`.
    pub size: Option<String>,
    /// Optional quality hint such as `standard` or `hd`.
    pub quality: Option<String>,
    /// Number of images requested (`1..=8`).
    pub count: u8,
}

impl ImageGenRequest {
    /// Build a request for one image with provider defaults.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            model: None,
            size: None,
            quality: None,
            count: 1,
        }
    }

    /// Validate prompt bounds, counts, and optional metadata.
    pub fn validate(&self) -> HermesResult<()> {
        validate_prompt("image", &self.prompt)?;
        if !(1..=8).contains(&self.count) {
            return Err(HermesError::Validation(
                "image count must be between 1 and 8".to_owned(),
            ));
        }
        validate_optional_label("image model", self.model.as_deref())?;
        validate_optional_label("image size", self.size.as_deref())?;
        validate_optional_label("image quality", self.quality.as_deref())?;
        Ok(())
    }
}

impl Default for ImageGenRequest {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// One decoded image and the metadata supplied with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedImage {
    /// Encoded image bytes, bounded by [`MAX_IMAGE_BYTES`].
    pub bytes: Vec<u8>,
    /// Detected or provider-declared MIME type.
    pub mime_type: String,
    /// Provider-revised prompt when returned.
    pub revised_prompt: Option<String>,
}

/// Decoded image-generation response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenResponse {
    /// Generated images; never empty on success.
    pub images: Vec<GeneratedImage>,
    /// Stable provider identifier.
    pub provider: String,
    /// Model requested or reported by the provider.
    pub model: Option<String>,
}

/// Asynchronous image generation provider contract.
#[async_trait]
pub trait ImageGenProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Generate one or more images for `request`.
    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse>;
}

/// Validate a generation prompt shared by image and video requests.
fn validate_prompt(kind: &str, prompt: &str) -> HermesResult<()> {
    if prompt.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{kind} prompt must not be empty"
        )));
    }
    if prompt.contains('\0') {
        return Err(HermesError::Validation(format!(
            "{kind} prompt must not contain NUL bytes"
        )));
    }
    let characters = prompt.chars().count();
    if characters > MAX_GENERATION_PROMPT_CHARS {
        return Err(HermesError::Validation(format!(
            "{kind} prompt of {characters} characters exceeds the {MAX_GENERATION_PROMPT_CHARS}-character limit"
        )));
    }
    Ok(())
}

/// Reject empty or control-bearing optional labels.
fn validate_optional_label(label: &str, value: Option<&str>) -> HermesResult<()> {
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

/// Validate a FAL model path such as `fal-ai/flux/schnell`.
fn validate_model_path(model: &str) -> HermesResult<()> {
    let valid = !model.is_empty()
        && model.len() <= 256
        && !model.starts_with('/')
        && !model.ends_with('/')
        && !model.split('/').any(|segment| {
            segment.is_empty()
                || segment == "."
                || segment == ".."
                || !segment.chars().all(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
                })
        });
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "model path '{model}' is not a safe FAL model identifier"
        )))
    }
}

/// Decode a standard or data-URI base64 image while enforcing the image byte cap.
fn decode_base64_image(encoded: &str) -> HermesResult<Vec<u8>> {
    let payload = encoded
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(',').map(|(_, data)| data))
        .unwrap_or(encoded)
        .trim();
    if payload.is_empty() {
        return Err(HermesError::Provider(
            "provider returned an empty base64 image".to_owned(),
        ));
    }
    if payload.len() > MAX_IMAGE_RESPONSE_BYTES {
        return Err(HermesError::Provider(format!(
            "base64 image payload of {} bytes exceeds the response limit",
            payload.len()
        )));
    }
    let bytes = BASE64.decode(payload).map_err(|error| {
        HermesError::Provider(format!(
            "provider returned invalid base64 image data: {error}"
        ))
    })?;
    validate_image_bytes(&bytes, "generated image")?;
    Ok(bytes)
}

/// Enforce non-empty and size-bounded image bytes.
fn validate_image_bytes(bytes: &[u8], label: &str) -> HermesResult<()> {
    if bytes.is_empty() {
        return Err(HermesError::Provider(format!("{label} is empty")));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(HermesError::Provider(format!(
            "{label} of {} bytes exceeds the {MAX_IMAGE_BYTES}-byte limit",
            bytes.len()
        )));
    }
    Ok(())
}

/// Detect common image signatures, returning `None` for unknown formats.
fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    None
}

/// Return the remaining byte budget for the next image in a multi-image response.
fn remaining_image_budget(total_bytes: usize, label: &str) -> HermesResult<usize> {
    let remaining = MAX_TOTAL_IMAGE_BYTES.saturating_sub(total_bytes);
    if remaining == 0 {
        return Err(HermesError::Provider(format!(
            "{label} exceeded the {MAX_TOTAL_IMAGE_BYTES}-byte total image limit"
        )));
    }
    Ok(remaining.min(MAX_IMAGE_BYTES))
}

/// Record `added` image bytes against `MAX_TOTAL_IMAGE_BYTES`.
fn record_image_bytes(total_bytes: &mut usize, added: usize, label: &str) -> HermesResult<()> {
    let updated = total_bytes.saturating_add(added);
    if updated > MAX_TOTAL_IMAGE_BYTES {
        return Err(HermesError::Provider(format!(
            "{label} of {updated} cumulative bytes exceeds the {MAX_TOTAL_IMAGE_BYTES}-byte total image limit"
        )));
    }
    *total_bytes = updated;
    Ok(())
}

/// Sanitize a provider-supplied MIME type into an allowlisted raster `image/*` label.
fn sanitize_image_mime(declared: Option<&str>, bytes: &[u8]) -> String {
    if let Some(detected) = detect_image_mime(bytes) {
        return detected.to_owned();
    }
    if let Some(declared) = declared {
        let normalized = declared.trim().to_ascii_lowercase();
        if ALLOWED_RASTER_IMAGE_MIMES.contains(&normalized.as_str()) {
            return normalized;
        }
    }
    "application/octet-stream".to_owned()
}

/// Safely write one generated image to a `PathPolicy`-confined workspace path.
pub fn write_generated_image(
    path_policy: &PathPolicy,
    relative_path: &Path,
    image: &GeneratedImage,
) -> HermesResult<PathBuf> {
    validate_image_bytes(&image.bytes, "generated image")?;
    let outcome = path_policy.write_atomic_with_status(relative_path, &image.bytes, true)?;
    Ok(outcome.path)
}

/// OpenAI image provider (`POST /v1/images/generations`).
pub struct OpenAiImageProvider {
    api_key: Zeroizing<String>,
    endpoint: Url,
    allow_loopback: bool,
}

impl std::fmt::Debug for OpenAiImageProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiImageProvider")
            .field("endpoint", &self.endpoint.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl OpenAiImageProvider {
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
                "OpenAI image API key is not configured".to_owned(),
            ));
        }
        let base = validate_media_endpoint(base_url, allow_loopback)?;
        let endpoint = join_endpoint(&base, "v1/images/generations")?;
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            endpoint,
            allow_loopback,
        })
    }

    /// Fully resolved generation endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }

    /// Fetch a provider-returned image URL after SSRF revalidation.
    async fn fetch_image_url(
        &self,
        url: &str,
        revised_prompt: Option<String>,
        max_bytes: usize,
    ) -> HermesResult<GeneratedImage> {
        let (validated, client) =
            build_pinned_client(url, self.allow_loopback, IMAGE_TIMEOUT).await?;
        // Provider credentials are scoped to the API origin only; CDN downloads are
        // unauthenticated and still DNS-pinned and SSRF-checked.
        let response = client.get(validated).send().await.map_err(|error| {
            transport_error_with_secret("OpenAI image download", error, Some(self.api_key.as_str()))
        })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "OpenAI image download",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let declared = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = read_bounded_response_with_secret(
            response,
            max_bytes,
            "OpenAI image download",
            Some(self.api_key.as_str()),
        )
        .await?;
        validate_image_bytes(&bytes, "downloaded image")?;
        Ok(GeneratedImage {
            mime_type: sanitize_image_mime(declared.as_deref(), &bytes),
            bytes,
            revised_prompt,
        })
    }
}

#[async_trait]
impl ImageGenProvider for OpenAiImageProvider {
    fn name(&self) -> &str {
        "openai-image"
    }

    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse> {
        request.validate()?;
        let model = request
            .model
            .as_deref()
            .unwrap_or(OPENAI_DEFAULT_IMAGE_MODEL);
        let mut body = Map::new();
        body.insert("model".to_owned(), json!(model));
        body.insert("prompt".to_owned(), json!(request.prompt));
        body.insert("n".to_owned(), json!(request.count));
        body.insert("response_format".to_owned(), json!("b64_json"));
        if let Some(size) = request.size.as_deref() {
            body.insert("size".to_owned(), json!(size));
        }
        if let Some(quality) = request.quality.as_deref() {
            body.insert("quality".to_owned(), json!(quality));
        }
        let (endpoint, client) =
            build_pinned_client(self.endpoint.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let response = client
            .post(endpoint)
            .bearer_auth(self.api_key.as_str())
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("OpenAI image", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "OpenAI image",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_IMAGE_RESPONSE_BYTES,
            "OpenAI image",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "OpenAI image")?;
        let entries = value.get("data").and_then(Value::as_array).ok_or_else(|| {
            HermesError::Provider("OpenAI image response is missing the data array".to_owned())
        })?;
        if entries.is_empty() {
            return Err(HermesError::Provider(
                "OpenAI image response contained no images".to_owned(),
            ));
        }
        let max_images = usize::from(request.count).clamp(1, MAX_IMAGES_PER_RESPONSE);
        let mut images = Vec::new();
        let mut total_bytes = 0usize;
        for entry in entries.iter().take(max_images) {
            let budget = remaining_image_budget(total_bytes, "OpenAI image response")?;
            let revised = entry
                .get("revised_prompt")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let image = if let Some(encoded) = entry.get("b64_json").and_then(Value::as_str) {
                let bytes = decode_base64_image(encoded)?;
                GeneratedImage {
                    mime_type: sanitize_image_mime(None, &bytes),
                    bytes,
                    revised_prompt: revised,
                }
            } else if let Some(url) = entry.get("url").and_then(Value::as_str) {
                self.fetch_image_url(url, revised, budget).await?
            } else {
                return Err(HermesError::Provider(
                    "OpenAI image entry has neither b64_json nor url".to_owned(),
                ));
            };
            record_image_bytes(&mut total_bytes, image.bytes.len(), "OpenAI image response")?;
            images.push(image);
        }
        Ok(ImageGenResponse {
            images,
            provider: self.name().to_owned(),
            model: Some(model.to_owned()),
        })
    }
}

/// Polling policy for FAL queue jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollConfig {
    /// Maximum number of status polls before the job is declared timed out.
    pub max_attempts: usize,
    /// Delay between status polls.
    pub interval: Duration,
}

impl Default for PollConfig {
    fn default() -> Self {
        Self {
            max_attempts: 60,
            interval: Duration::from_secs(1),
        }
    }
}

impl PollConfig {
    /// Validate the polling budget.
    pub fn validate(&self) -> HermesResult<()> {
        if self.max_attempts == 0 {
            return Err(HermesError::Validation(
                "polling requires at least one attempt".to_owned(),
            ));
        }
        if self.interval.is_zero() {
            tracing::debug!("polling interval of zero accepted for tests");
        }
        Ok(())
    }
}

/// FAL queue image provider.
pub struct FalImageProvider {
    api_key: Zeroizing<String>,
    base: Url,
    allow_loopback: bool,
    poll: PollConfig,
}

impl std::fmt::Debug for FalImageProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FalImageProvider")
            .field("base", &self.base.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("poll", &self.poll)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl FalImageProvider {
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
                "FAL API key is not configured".to_owned(),
            ));
        }
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            base: validate_media_endpoint(base_url, allow_loopback)?,
            allow_loopback,
            poll: PollConfig::default(),
        })
    }

    /// Override the polling policy.
    #[must_use]
    pub fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Submit a queue request and return the job response.
    async fn submit(
        &self,
        request: &ImageGenRequest,
        model: &str,
    ) -> HermesResult<VideoGenResponse> {
        let submit_url = join_endpoint(&self.base, model)?;
        let mut body = Map::new();
        body.insert("prompt".to_owned(), json!(request.prompt));
        body.insert("num_images".to_owned(), json!(request.count));
        if let Some(size) = request.size.as_deref() {
            body.insert("image_size".to_owned(), json!(size));
        }
        let (submit_url, client) =
            build_pinned_client(submit_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let response = client
            .post(submit_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL image submit", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "FAL image submit",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL image submit",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL image submit")?;
        let request_id = required_string(&value, "request_id")?;
        let status_url = resolve_server_url(
            &self.base,
            &required_string(&value, "status_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &status_url, "FAL image status URL")?;
        let response_url = resolve_server_url(
            &self.base,
            &required_string(&value, "response_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &response_url, "FAL image response URL")?;
        Ok(VideoGenResponse {
            request_id,
            status_url: status_url.to_string(),
            response_url: response_url.to_string(),
            model: Some(model.to_owned()),
            provider: self.name().to_owned(),
        })
    }

    /// Poll one status endpoint and collect the result once complete.
    async fn poll_once(
        &self,
        job: &VideoGenResponse,
        max_images: usize,
    ) -> HermesResult<FalImagePoll> {
        let status_url = validate_media_endpoint(&job.status_url, self.allow_loopback)?;
        ensure_same_origin(&self.base, &status_url, "FAL image status URL")?;
        let (status_url, client) =
            build_pinned_client(status_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let response = client
            .get(status_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL image status", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "FAL image status",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL image status",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL image status")?;
        let state = job_state(&value)?;
        if state == VideoJobStatus::Completed {
            let response_url = validate_media_endpoint(&job.response_url, self.allow_loopback)?;
            ensure_same_origin(&self.base, &response_url, "FAL image response URL")?;
            let (response_url, result_client) =
                build_pinned_client(response_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT)
                    .await?;
            let result_response = result_client
                .get(response_url)
                .header("authorization", format!("Key {}", self.api_key.as_str()))
                .send()
                .await
                .map_err(|error| {
                    transport_error_with_secret(
                        "FAL image result",
                        error,
                        Some(self.api_key.as_str()),
                    )
                })?;
            let result_status = result_response.status();
            if !result_status.is_success() {
                let body = read_error_body(result_response).await;
                return Err(status_error(
                    "FAL image result",
                    result_status,
                    &body,
                    Some(self.api_key.as_str()),
                ));
            }
            let result_payload = read_bounded_response_with_secret(
                result_response,
                MAX_IMAGE_RESPONSE_BYTES,
                "FAL image result",
                Some(self.api_key.as_str()),
            )
            .await?;
            let result_value = parse_json_response(&result_payload, "FAL image result")?;
            let images = self.collect_images(&result_value, max_images).await?;
            return Ok(FalImagePoll {
                state,
                images,
                error: None,
            });
        }
        Ok(FalImagePoll {
            state,
            images: Vec::new(),
            error: video_error_text(&value, self.api_key.as_str()),
        })
    }

    /// Extract and download up to `max_images` references in a FAL result payload.
    async fn collect_images(
        &self,
        value: &Value,
        max_images: usize,
    ) -> HermesResult<Vec<GeneratedImage>> {
        let entries = value
            .get("images")
            .and_then(Value::as_array)
            .or_else(|| value.get("output").and_then(Value::as_array))
            .cloned()
            .or_else(|| value.get("image").cloned().map(|image| vec![image]))
            .unwrap_or_default();
        if entries.is_empty() {
            return Err(HermesError::Provider(
                "FAL image result contained no images".to_owned(),
            ));
        }
        let limit = max_images.clamp(1, MAX_IMAGES_PER_RESPONSE);
        let mut images = Vec::new();
        let mut total_bytes = 0usize;
        for entry in entries.iter().take(limit) {
            let budget = remaining_image_budget(total_bytes, "FAL image result")?;
            let revised = entry
                .get("revised_prompt")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let image = if let Some(encoded) = entry.get("b64_json").and_then(Value::as_str) {
                let bytes = decode_base64_image(encoded)?;
                GeneratedImage {
                    mime_type: sanitize_image_mime(None, &bytes),
                    bytes,
                    revised_prompt: revised,
                }
            } else {
                let Some(url) = entry.get("url").and_then(Value::as_str) else {
                    return Err(HermesError::Provider(
                        "FAL image entry has neither b64_json nor url".to_owned(),
                    ));
                };
                if url.starts_with("data:") {
                    let bytes = decode_base64_image(url)?;
                    GeneratedImage {
                        mime_type: sanitize_image_mime(None, &bytes),
                        bytes,
                        revised_prompt: revised,
                    }
                } else {
                    let declared = entry.get("content_type").and_then(Value::as_str);
                    self.download_image(url, declared, revised, budget).await?
                }
            };
            record_image_bytes(&mut total_bytes, image.bytes.len(), "FAL image result")?;
            images.push(image);
        }
        Ok(images)
    }

    /// Download a FAL image URL with SSRF revalidation and bounded bytes.
    async fn download_image(
        &self,
        url: &str,
        declared: Option<&str>,
        revised: Option<String>,
        max_bytes: usize,
    ) -> HermesResult<GeneratedImage> {
        let (validated, client) =
            build_pinned_client(url, self.allow_loopback, IMAGE_TIMEOUT).await?;
        // Media CDN URLs are unauthenticated by design: the FAL key never leaves the
        // provider origin, while the download remains DNS-pinned and SSRF-checked.
        let response = client.get(validated).send().await.map_err(|error| {
            transport_error_with_secret("FAL image download", error, Some(self.api_key.as_str()))
        })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "FAL image download",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let bytes = read_bounded_response_with_secret(
            response,
            max_bytes,
            "FAL image download",
            Some(self.api_key.as_str()),
        )
        .await?;
        validate_image_bytes(&bytes, "downloaded image")?;
        Ok(GeneratedImage {
            mime_type: sanitize_image_mime(declared, &bytes),
            bytes,
            revised_prompt: revised,
        })
    }
}

#[async_trait]
impl ImageGenProvider for FalImageProvider {
    fn name(&self) -> &str {
        "fal-image"
    }

    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse> {
        request.validate()?;
        self.poll.validate()?;
        let max_images = usize::from(request.count).clamp(1, MAX_IMAGES_PER_RESPONSE);
        let model = request.model.as_deref().unwrap_or(FAL_DEFAULT_IMAGE_MODEL);
        validate_model_path(model)?;
        let job = self.submit(request, model).await?;
        for attempt in 0..self.poll.max_attempts {
            let polled = self.poll_once(&job, max_images).await?;
            if polled.state == VideoJobStatus::Completed {
                return Ok(ImageGenResponse {
                    images: polled.images,
                    provider: self.name().to_owned(),
                    model: job.model.clone(),
                });
            }
            if polled.state == VideoJobStatus::Failed {
                return Err(HermesError::Provider(format!(
                    "FAL image job {} failed: {}",
                    job.request_id,
                    polled
                        .error
                        .unwrap_or_else(|| "no failure detail".to_owned())
                )));
            }
            if attempt + 1 < self.poll.max_attempts {
                tokio::time::sleep(self.poll.interval).await;
            }
        }
        Err(HermesError::Timeout(format!(
            "FAL image job {} did not complete within {} polls",
            job.request_id, self.poll.max_attempts
        )))
    }
}

/// Minimal state returned by one FAL image poll.
struct FalImagePoll {
    /// Normalized job state.
    state: VideoJobStatus,
    /// Downloaded images when complete.
    images: Vec<GeneratedImage>,
    /// Sanitized error text when failed.
    error: Option<String>,
}

/// Video generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoGenRequest {
    /// Natural-language video prompt.
    pub prompt: String,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Optional public reference-image URL.
    pub image_url: Option<String>,
    /// Optional requested duration in seconds (`1..=60`).
    pub duration_seconds: Option<u32>,
    /// Optional aspect ratio such as `16:9`.
    pub aspect_ratio: Option<String>,
}

impl VideoGenRequest {
    /// Build a request with provider defaults.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            model: None,
            image_url: None,
            duration_seconds: None,
            aspect_ratio: None,
        }
    }

    /// Validate prompt, duration, and optional labels.
    pub fn validate(&self) -> HermesResult<()> {
        validate_prompt("video", &self.prompt)?;
        if let Some(duration) = self.duration_seconds
            && !(1..=60).contains(&duration)
        {
            return Err(HermesError::Validation(
                "video duration must be between 1 and 60 seconds".to_owned(),
            ));
        }
        validate_optional_label("video model", self.model.as_deref())?;
        if let Some(aspect_ratio) = self.aspect_ratio.as_deref()
            && (aspect_ratio.len() > 16
                || !aspect_ratio
                    .chars()
                    .all(|character| character.is_ascii_digit() || matches!(character, ':' | 'x')))
        {
            return Err(HermesError::Validation(
                "video aspect ratio must look like 16:9".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for VideoGenRequest {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// Lifecycle state of an asynchronous generation job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoJobStatus {
    /// Job accepted but not yet started.
    Queued,
    /// Job is executing.
    Running,
    /// Job finished successfully.
    Completed,
    /// Job failed or was cancelled.
    Failed,
}

/// Queue submission response for an asynchronous video job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoGenResponse {
    /// Provider job identifier.
    pub request_id: String,
    /// Validated status polling URL.
    pub status_url: String,
    /// Validated result URL.
    pub response_url: String,
    /// Model submitted or reported by the provider.
    pub model: Option<String>,
    /// Stable provider identifier.
    pub provider: String,
}

/// One normalized poll of a video generation job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoGenPoll {
    /// Provider job identifier.
    pub request_id: String,
    /// Current lifecycle state.
    pub status: VideoJobStatus,
    /// Final video URL when completed.
    pub video_url: Option<String>,
    /// Sanitized failure detail when failed.
    pub error: Option<String>,
}

/// Asynchronous video generation provider contract.
#[async_trait]
pub trait VideoGenProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Submit a generation job and return its queue handles.
    async fn submit(&self, request: &VideoGenRequest) -> HermesResult<VideoGenResponse>;

    /// Perform one status poll.
    async fn poll(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll>;

    /// Poll until completion, failure, or the provider's attempt budget is exhausted.
    async fn wait(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll>;
}

/// FAL-compatible queue video provider.
pub struct FalVideoProvider {
    api_key: Zeroizing<String>,
    base: Url,
    allow_loopback: bool,
    poll: PollConfig,
}

impl std::fmt::Debug for FalVideoProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FalVideoProvider")
            .field("base", &self.base.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("poll", &self.poll)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl FalVideoProvider {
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
                "FAL API key is not configured".to_owned(),
            ));
        }
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            base: validate_media_endpoint(base_url, allow_loopback)?,
            allow_loopback,
            poll: PollConfig::default(),
        })
    }

    /// Override the polling policy.
    #[must_use]
    pub fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Fetch a JSON job endpoint with bounded reads and sanitized errors.
    ///
    /// The FAL key is only ever attached to requests whose URL is on the configured
    /// provider origin. Any server-returned URL that points elsewhere is refused
    /// before a client or request is created.
    async fn fetch_job_json(&self, url: &Url, label: &str) -> HermesResult<Value> {
        ensure_same_origin(&self.base, url, label)?;
        let (url, client) =
            build_pinned_client(url.as_str(), self.allow_loopback, VIDEO_TIMEOUT).await?;
        let response = client
            .get(url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret(label, error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                label,
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            label,
            Some(self.api_key.as_str()),
        )
        .await?;
        parse_json_response(&payload, label)
    }
}

#[async_trait]
impl VideoGenProvider for FalVideoProvider {
    fn name(&self) -> &str {
        "fal-video"
    }

    async fn submit(&self, request: &VideoGenRequest) -> HermesResult<VideoGenResponse> {
        request.validate()?;
        let model = request.model.as_deref().unwrap_or(FAL_DEFAULT_VIDEO_MODEL);
        validate_model_path(model)?;
        let submit_url = join_endpoint(&self.base, model)?;
        let mut body = Map::new();
        body.insert("prompt".to_owned(), json!(request.prompt));
        if let Some(image_url) = request.image_url.as_deref() {
            validate_media_endpoint(image_url, self.allow_loopback)?;
            body.insert("image_url".to_owned(), json!(image_url));
        }
        if let Some(duration) = request.duration_seconds {
            body.insert("duration".to_owned(), json!(duration));
        }
        if let Some(aspect_ratio) = request.aspect_ratio.as_deref() {
            body.insert("aspect_ratio".to_owned(), json!(aspect_ratio));
        }
        let (submit_url, client) =
            build_pinned_client(submit_url.as_str(), self.allow_loopback, VIDEO_TIMEOUT).await?;
        let response = client
            .post(submit_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL video submit", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "FAL video submit",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL video submit",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL video submit")?;
        let request_id = required_string(&value, "request_id")?;
        let status_url = resolve_server_url(
            &self.base,
            &required_string(&value, "status_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &status_url, "FAL video status URL")?;
        let response_url = resolve_server_url(
            &self.base,
            &required_string(&value, "response_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &response_url, "FAL video response URL")?;
        Ok(VideoGenResponse {
            request_id,
            status_url: status_url.to_string(),
            response_url: response_url.to_string(),
            model: Some(model.to_owned()),
            provider: self.name().to_owned(),
        })
    }

    async fn poll(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll> {
        let status_url = validate_media_endpoint(&job.status_url, self.allow_loopback)?;
        let value = self.fetch_job_json(&status_url, "FAL video status").await?;
        let state = job_state(&value)?;
        let mut video_url = extract_video_url(&value);
        let mut error = video_error_text(&value, self.api_key.as_str());
        if state == VideoJobStatus::Completed && video_url.is_none() {
            let response_url = validate_media_endpoint(&job.response_url, self.allow_loopback)?;
            let result = self
                .fetch_job_json(&response_url, "FAL video result")
                .await?;
            video_url = extract_video_url(&result);
            if error.is_none() {
                error = video_error_text(&result, self.api_key.as_str());
            }
        }
        if let Some(url) = video_url.as_deref() {
            // The final media URL may legitimately live on a CDN, so it is not
            // constrained to the provider origin, but it still gets full DNS-pinned
            // SSRF validation. No provider credential is attached to it.
            resolve_media_endpoint(url, self.allow_loopback).await?;
        }
        if state == VideoJobStatus::Completed && video_url.is_none() {
            return Err(HermesError::Provider(format!(
                "FAL video job {} completed without a video URL",
                job.request_id
            )));
        }
        Ok(VideoGenPoll {
            request_id: job.request_id.clone(),
            status: state,
            video_url,
            error,
        })
    }

    async fn wait(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll> {
        self.poll.validate()?;
        for attempt in 0..self.poll.max_attempts {
            let poll = self.poll(job).await?;
            if matches!(
                poll.status,
                VideoJobStatus::Completed | VideoJobStatus::Failed
            ) {
                return Ok(poll);
            }
            if attempt + 1 < self.poll.max_attempts {
                tokio::time::sleep(self.poll.interval).await;
            }
        }
        Err(HermesError::Timeout(format!(
            "FAL video job {} did not complete within {} polls",
            job.request_id, self.poll.max_attempts
        )))
    }
}

/// Read a required non-empty string field from a JSON object.
fn required_string(value: &Value, field: &str) -> HermesResult<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Provider(format!("provider response is missing '{field}'")))
}

/// Normalize a provider status string into [`VideoJobStatus`].
fn job_state(value: &Value) -> HermesResult<VideoJobStatus> {
    let raw = value
        .get("status")
        .and_then(Value::as_str)
        .or_else(|| value.get("request_status").and_then(Value::as_str))
        .ok_or_else(|| {
            HermesError::Provider("provider response is missing a job status".to_owned())
        })?;
    let status = match raw.trim().to_ascii_uppercase().as_str() {
        "COMPLETED" | "SUCCESS" | "SUCCEEDED" | "OK" => VideoJobStatus::Completed,
        "FAILED" | "ERROR" | "CANCELLED" | "CANCELED" => VideoJobStatus::Failed,
        "IN_QUEUE" | "QUEUED" | "PENDING" | "WAITING" => VideoJobStatus::Queued,
        "IN_PROGRESS" | "RUNNING" | "PROCESSING" | "STARTED" => VideoJobStatus::Running,
        other => {
            return Err(HermesError::Provider(format!(
                "provider returned unknown job status '{other}'"
            )));
        }
    };
    Ok(status)
}

/// Extract a safe, redacted failure message from a status payload.
fn video_error_text(value: &Value, api_key: &str) -> Option<String> {
    let raw = value
        .get("error")
        .and_then(Value::as_str)
        .or_else(|| value.get("detail").and_then(Value::as_str))
        .or_else(|| value.get("message").and_then(Value::as_str))?;
    let sanitized = sanitize_secret_text(raw.trim(), Some(api_key));
    (!sanitized.is_empty()).then_some(sanitized)
}

/// Extract the first video URL exposed by known FAL result shapes.
fn extract_video_url(value: &Value) -> Option<String> {
    const POINTERS: &[&str] = &[
        "/video/url",
        "/video_url",
        "/output/video/url",
        "/output/video_url",
        "/output/url",
        "/result/video/url",
        "/result/video_url",
    ];
    POINTERS
        .iter()
        .find_map(|pointer| value.pointer(pointer).and_then(Value::as_str))
        .map(str::to_owned)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn generated_image() -> GeneratedImage {
        GeneratedImage {
            bytes: b"generated image".to_vec(),
            mime_type: "image/png".to_owned(),
            revised_prompt: None,
        }
    }

    #[test]
    fn generated_image_write_creates_nested_parents() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let target = write_generated_image(
            &policy,
            Path::new("nested/images/output.png"),
            &generated_image(),
        )
        .unwrap();
        assert_eq!(target, policy.root().join("nested/images/output.png"));
        assert_eq!(std::fs::read(target).unwrap(), b"generated image");
    }

    #[cfg(unix)]
    #[test]
    fn generated_image_write_rejects_symlink_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        std::fs::write(directory.path().join("original.png"), b"original").unwrap();
        symlink("original.png", directory.path().join("linked.png")).unwrap();
        symlink("missing.png", directory.path().join("dangling.png")).unwrap();

        for path in ["linked.png", "dangling.png"] {
            let error =
                write_generated_image(&policy, Path::new(path), &generated_image()).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        assert_eq!(
            std::fs::read(directory.path().join("original.png")).unwrap(),
            b"original"
        );
        assert!(!directory.path().join("missing.png").exists());
    }

    #[test]
    fn sanitize_image_mime_allows_only_safe_raster_types() {
        let png = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        assert_eq!(
            sanitize_image_mime(Some("image/svg+xml"), &png),
            "image/png"
        );
        assert_eq!(
            sanitize_image_mime(Some("image/svg+xml"), b"<svg/>"),
            "application/octet-stream"
        );
        assert_eq!(
            sanitize_image_mime(Some("image/png; charset=utf-8"), b"unknown"),
            "application/octet-stream"
        );
        assert_eq!(
            sanitize_image_mime(Some("image/x-custom"), b"unknown"),
            "application/octet-stream"
        );
        for allowed in [
            "image/png",
            "IMAGE/JPEG",
            "image/gif",
            "image/webp",
            "image/bmp",
            " image/avif ",
        ] {
            assert_eq!(
                sanitize_image_mime(Some(allowed), b"unknown"),
                allowed.trim().to_ascii_lowercase()
            );
        }
    }

    #[test]
    fn image_byte_budget_enforces_cumulative_cap() {
        let mut total = 0;
        assert_eq!(
            remaining_image_budget(total, "test").unwrap(),
            MAX_IMAGE_BYTES
        );
        record_image_bytes(&mut total, MAX_IMAGE_BYTES, "test").unwrap();
        assert_eq!(
            remaining_image_budget(total, "test").unwrap(),
            MAX_TOTAL_IMAGE_BYTES - MAX_IMAGE_BYTES
        );
        record_image_bytes(&mut total, MAX_TOTAL_IMAGE_BYTES - MAX_IMAGE_BYTES, "test").unwrap();
        assert!(remaining_image_budget(total, "test").is_err());
        assert!(record_image_bytes(&mut total, 1, "test").is_err());
    }

    #[tokio::test]
    async fn openai_and_fal_cap_image_downloads_to_requested_count() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::{get, post};

        let downloads = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let img_url = format!("http://{addr}/img.png");
        let img_url_for_post = img_url.clone();
        let downloads_for_get = Arc::clone(&downloads);
        let app = Router::new()
            .route(
                "/v1/images/generations",
                post(move || {
                    let u = img_url_for_post.clone();
                    async move {
                        axum::Json(json!({
                            "data": [{"url": u}, {"url": u}, {"url": u}, {"url": u}, {"url": u}]
                        }))
                    }
                }),
            )
            .route(
                "/img.png",
                get(move || {
                    let counter = Arc::clone(&downloads_for_get);
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        (
                            [("content-type", "image/png")],
                            vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
                        )
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let openai =
            OpenAiImageProvider::new_with_loopback("sk-test-key", &format!("http://{addr}"))
                .unwrap();
        let mut req = ImageGenRequest::new("sunset");
        req.count = 1;
        let resp = openai.generate(&req).await.unwrap();
        assert_eq!(resp.images.len(), 1);
        assert_eq!(downloads.load(Ordering::SeqCst), 1);

        let fal =
            FalImageProvider::new_with_loopback("fal-test-key", &format!("http://{addr}")).unwrap();
        let fal_payload = json!({
            "images": [{"url": img_url}, {"url": img_url}, {"url": img_url}, {"url": img_url}]
        });
        let fal_images = fal.collect_images(&fal_payload, 2).await.unwrap();
        handle.abort();
        assert_eq!(fal_images.len(), 2);
        assert_eq!(downloads.load(Ordering::SeqCst), 3);
    }
}
