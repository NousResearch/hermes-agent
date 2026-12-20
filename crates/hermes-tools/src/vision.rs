//! Hardened raster-image analysis through an optional multimodal provider.

#![forbid(unsafe_code)]

use std::io::Read;
use std::path::{Component, Path};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
#[cfg(test)]
use hermes_core::MAX_IMAGE_BASE64_BYTES;
use hermes_core::{HermesError, HermesResult, ImageInput, MAX_IMAGE_BYTES, Message, SecretScope};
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
const MAX_QUESTION_BYTES: usize = 64 * 1024;
const MAX_ANALYSIS_BYTES: usize = 256 * 1024;
const MAX_ERROR_CHARS: usize = 8 * 1024;
const VISION_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
struct VisionBackend {
    provider: Arc<dyn LlmProvider>,
    model: String,
}

/// Analyze one image from a confined file, public HTTPS URL, or inline data URL.
#[derive(Clone, Default)]
pub struct VisionAnalyzeTool {
    backend: Option<VisionBackend>,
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
            Some(VisionBackend { provider, model })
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
                return Ok(structured_failure(message, ctx.secrets.as_ref()));
            }
        };
        let analysis =
            Redactor::redact_text(response.message.content.trim(), Some(ctx.secrets.as_ref()));
        if analysis.is_empty() {
            return Ok(structured_failure(
                "vision provider returned an empty analysis",
                ctx.secrets.as_ref(),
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

fn structured_failure(message: impl Into<String>, secrets: &SecretScope) -> ToolResult {
    let message = Redactor::redact_text(&message.into(), Some(secrets));
    let message: String = message.chars().take(MAX_ERROR_CHARS).collect();
    let metadata = json!({"success": false, "error": message});
    let output = match serde_json::to_string(&metadata) {
        Ok(output) => output,
        Err(_) => "{\"success\":false,\"error\":\"vision analysis failed\"}".to_owned(),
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
}
