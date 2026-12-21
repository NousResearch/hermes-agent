//! Anthropic Messages API transport.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, Message, Role, TokenUsage, ToolCall};
use reqwest::{Client, StatusCode};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::credential_reload::{
    CredentialReload, ensure_not_cancelled, reload_rotated_credential, sleep_or_cancel,
};
use crate::diagnostics::{ApiAttemptTiming, FirstOutputKind};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::prompt_caching::{
    CacheTtl, apply_trailing_message_marker, build_cache_marker, mark_cache_control,
};
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderError, StreamChunk, ToolChoice,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT, PROVIDER_STREAM_MAX_DURATION,
    StreamBudget, build_hardened_client, build_hardened_streaming_client, charge_sse_line,
    exhausted_pool_error, next_sse_chunk_with_limits, protocol_error, read_bounded_json,
    read_error_body, resolve_and_pin_provider_client, send_request_with_timeout, send_stream_chunk,
    transport_error, validate_provider_base_url,
};

/// A provider implementing Anthropic's `/messages` JSON and SSE protocols.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    cache_ttl: CacheTtl,
    credential_reload: Option<Arc<dyn CredentialReload>>,
}

impl AnthropicProvider {
    /// Construct a provider after validating `base_url` against the SSRF policy.
    pub fn new(
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        if validated.query().is_some() || validated.fragment().is_some() {
            return Err(HermesError::Validation(
                "provider base_url must not contain a query string or fragment".to_owned(),
            ));
        }
        let mut endpoint = validated;
        let already_messages = endpoint
            .path_segments()
            .and_then(|segments| segments.rev().find(|segment| !segment.is_empty()))
            .is_some_and(|segment| segment == "messages");
        let trailing_slashes = endpoint
            .path()
            .len()
            .saturating_sub(endpoint.path().trim_end_matches('/').len());
        {
            let mut segments = endpoint.path_segments_mut().map_err(|()| {
                HermesError::Validation("provider base_url must be hierarchical".to_owned())
            })?;
            for _ in 0..trailing_slashes {
                segments.pop_if_empty();
            }
            if !already_messages {
                segments.push("messages");
            }
        }
        let endpoint = endpoint.to_string();
        Ok(Self {
            endpoint,
            allow_private,
            client: build_hardened_client()?,
            streaming_client: build_hardened_streaming_client()?,
            pool: Arc::new(pool),
            retry,
            cache_ttl: CacheTtl::Default,
            credential_reload: None,
        })
    }

    /// Fully resolved Messages endpoint.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Select the ephemeral cache TTL tier used by produced requests.
    #[must_use]
    pub fn with_cache_ttl(mut self, cache_ttl: CacheTtl) -> Self {
        self.cache_ttl = cache_ttl;
        self
    }

    /// Enable live credential lookup without permitting route changes.
    pub fn with_credential_reload(mut self, reload: Arc<dyn CredentialReload>) -> Self {
        self.credential_reload = Some(reload);
        self
    }

    async fn send_once(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        auth_after_rotation: bool,
    ) -> Result<ChatResponse, ProviderError> {
        let timing = ApiAttemptTiming::new(
            "anthropic",
            model,
            body.get("stream").and_then(Value::as_bool) == Some(true),
        );
        let result = self
            .send_once_inner(model, body, credential, stream_tx, &timing)
            .await;
        match &result {
            Ok(_) => timing.record_refusal_if_present(),
            Err(error) => {
                if auth_after_rotation && provider_status(error) == Some(StatusCode::UNAUTHORIZED) {
                    timing.failure_as(
                        error,
                        crate::diagnostics::ProviderFailureClass::AuthPermanent,
                    );
                } else {
                    timing.failure(error);
                }
            }
        }
        drop(timing);
        result
    }

    async fn send_once_inner(
        &self,
        model: &str,
        body: &Value,
        credential: Option<&str>,
        stream_tx: Option<ChunkSender>,
        timing: &ApiAttemptTiming,
    ) -> Result<ChatResponse, ProviderError> {
        let active_credential = credential.filter(|value| !value.is_empty());
        let streaming = body.get("stream").and_then(Value::as_bool) == Some(true);
        let (validated_url, client) = resolve_and_pin_provider_client(
            &self.endpoint,
            self.allow_private,
            active_credential.is_some(),
            &self.client,
            &self.streaming_client,
            active_credential,
            streaming,
        )
        .await?;
        let mut request = client
            .post(validated_url)
            .header("anthropic-version", "2023-06-01")
            .json(body);
        if let Some(credential) = active_credential {
            request = request.header("x-api-key", credential);
        }
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("Anthropic request failed: {}", error.without_url()),
                active_credential,
            )
        })
        .await?;
        timing.headers();
        let status = response.status();
        if !status.is_success() {
            if matches!(status.as_u16(), 429 | 503 | 529) {
                timing.advertised_reset(response.headers());
            }
            let retry_after = if status == StatusCode::TOO_MANY_REQUESTS {
                retry_after_delay(response.headers())
            } else {
                None
            };
            let err_body = read_error_body(response, active_credential, timing).await;
            return Err(status_error(status, &err_body, retry_after));
        }
        if streaming {
            parse_stream(model, response, stream_tx, active_credential, timing).await
        } else {
            let value = read_bounded_json(response, "Anthropic", active_credential, timing).await?;
            let parsed = parse_response(model, &value);
            if let Ok(response) = &parsed {
                timing.response_output(response);
            }
            parsed
        }
    }

    async fn chat_inner(
        &self,
        request: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> Result<ChatResponse, ProviderError> {
        let body = request_body_with_ttl(request, self.cache_ttl)?;
        let mut attempt = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut rotated_credential = None;
        let mut slept_for_429_cooldown = false;
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let mut credential = rotated_credential
                .take()
                .or_else(|| self.pool.next_key_for_endpoint(&self.endpoint));
            if credential.is_none()
                && slept_for_429_cooldown
                && let Some(remaining) = self.pool.next_cooldown_remaining(&self.endpoint)
                && remaining <= Duration::from_millis(50)
            {
                sleep_or_cancel(
                    remaining.saturating_add(Duration::from_millis(1)),
                    cancel.as_ref(),
                )
                .await?;
                credential = self.pool.next_key_for_endpoint(&self.endpoint);
            }
            slept_for_429_cooldown = false;
            if credential.is_none() && !self.pool.is_empty() {
                return Err(exhausted_pool_error(&self.pool, &self.endpoint));
            }
            let result = if let Some(cancel) = cancel.as_ref() {
                let mut rx = cancel.clone();
                tokio::select! {
                    biased;
                    Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                        return Err(ProviderError::Cancelled(
                            "provider turn cancelled during request".to_owned(),
                        ));
                    }
                    result = self.send_once(
                        &request.model,
                        &body,
                        credential.as_deref().map(String::as_str),
                        stream_tx.clone(),
                        immediate_401_retry_used,
                    ) => result,
                }
            } else {
                self.send_once(
                    &request.model,
                    &body,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                )
                .await
            };
            let Err(error) = result else {
                return result;
            };
            let Some(status) = provider_status(&error) else {
                return Err(error);
            };
            if status == StatusCode::UNAUTHORIZED && !immediate_401_retry_used {
                immediate_401_retry_used = true;
                if let Some(fresh) = reload_rotated_credential(
                    self.credential_reload.as_ref(),
                    credential.as_ref(),
                    cancel.as_ref(),
                )
                .await?
                {
                    tracing::info!(
                        provider = "anthropic",
                        "retrying HTTP 401 immediately with a rotated credential"
                    );
                    rotated_credential = Some(fresh);
                    continue;
                }
            }
            if !is_retryable_status(status.as_u16()) || attempt >= self.retry.max_retries {
                if self.credential_reload.is_none()
                    && matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN)
                    && let Some(key) = credential.as_deref()
                {
                    let reason =
                        format!("provider rejected credential with HTTP {}", status.as_u16());
                    let relogin_required = status == StatusCode::UNAUTHORIZED;
                    let _ = self.pool.mark_dead_by_key(key, &reason, relogin_required);
                }
                return Err(error);
            }
            let delay = compute_backoff(&self.retry, attempt);
            if status == StatusCode::TOO_MANY_REQUESTS
                && let Some(key) = credential.as_deref()
            {
                let long_first_429 = attempt == 0
                    && error
                        .retry_after()
                        .is_some_and(|reset| reset > LIVE_RETRY_WAIT_CAP);
                if long_first_429 {
                    let cooldown = error.retry_after().unwrap_or(delay);
                    if self
                        .pool
                        .should_rotate_first_429(key, &self.endpoint, error.retry_after())
                    {
                        self.pool.mark_rate_limited(key, cooldown);
                        tracing::warn!(
                            provider = "anthropic",
                            status = status.as_u16(),
                            attempt,
                            cooldown_ms = cooldown.as_millis(),
                            "rotating to a fresh credential after long HTTP 429"
                        );
                        attempt = attempt.saturating_add(1);
                        continue;
                    }
                    self.pool.mark_rate_limited(key, cooldown);
                    return Err(error);
                }
                self.pool.mark_rate_limited(key, delay);
                slept_for_429_cooldown = true;
            }
            tracing::warn!(
                provider = "anthropic",
                status = status.as_u16(),
                attempt,
                delay_ms = delay.as_millis(),
                "retrying provider request"
            );
            sleep_or_cancel(delay, cancel.as_ref()).await?;
            attempt = attempt.saturating_add(1);
        }
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "anthropic"
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        reject_raw_video_parts(req)?;
        self.chat_inner(req, stream_tx, None)
            .await
            .map_err(Into::into)
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        reject_raw_video_parts(req)?;
        self.chat_inner(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }
}

/// Fail closed when a request carries raw video parts.
///
/// This endpoint accepts no raw video wire format, so attachments must never
/// be silently dropped; callers route video analysis through a video-capable
/// provider instead.
fn reject_raw_video_parts(request: &ChatRequest) -> HermesResult<()> {
    if request
        .messages
        .iter()
        .any(|message| !message.videos.is_empty())
    {
        return Err(HermesError::Validation(
            "Anthropic messages API does not support raw video parts; use a video-capable provider"
                .to_owned(),
        ));
    }
    Ok(())
}

fn reject_unsupported_videos(message: &Message) -> Result<(), ProviderError> {
    if message.videos.is_empty() {
        return Ok(());
    }
    Err(ProviderError::Http(
        "Anthropic does not support raw video parts; route video analysis through a video-capable provider"
            .to_owned(),
    ))
}

#[cfg(test)]
pub(crate) fn request_body(request: &ChatRequest) -> Result<Value, ProviderError> {
    request_body_with_ttl(request, CacheTtl::Default)
}

pub(crate) fn request_body_with_ttl(
    request: &ChatRequest,
    cache_ttl: CacheTtl,
) -> Result<Value, ProviderError> {
    let marker = build_cache_marker(cache_ttl);
    let mut system_parts = Vec::new();
    let mut messages = Vec::<WireMessage>::new();
    for message in &request.messages {
        reject_unsupported_videos(message)?;
        if message.role == Role::System {
            reject_unsupported_images(message)?;
            system_parts.push(message.content.as_str());
        } else {
            push_coalesced(&mut messages, message_body(message)?);
        }
    }
    let mut messages = messages
        .into_iter()
        .map(WireMessage::into_json)
        .collect::<Vec<_>>();
    cache_last_message(messages.last_mut(), &marker);

    let thinking_budget = request.thinking_budget.filter(|budget| *budget > 0);
    let max_tokens = match thinking_budget {
        Some(budget) => thinking_max_tokens(request.max_tokens, budget)?,
        None => request.max_tokens.unwrap_or(4_096),
    };
    if thinking_budget.is_some()
        && matches!(
            request.tool_choice,
            Some(ToolChoice::Required | ToolChoice::Tool { .. })
        )
    {
        return Err(ProviderError::Http(
            "Anthropic extended thinking only supports auto or none tool_choice".to_owned(),
        ));
    }
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(request.model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    body.insert("max_tokens".to_owned(), json!(max_tokens));
    if thinking_budget.is_none()
        && let Some(temperature) = request.temperature
    {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(budget) = thinking_budget {
        body.insert(
            "thinking".to_owned(),
            json!({"type": "enabled", "budget_tokens": budget}),
        );
    }
    if !system_parts.is_empty() {
        body.insert(
            "system".to_owned(),
            json!([{
                "type": "text",
                "text": system_parts.join("\n\n"),
                "cache_control": marker.clone(),
            }]),
        );
    }
    if !request.tools.is_empty() {
        let mut tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect::<Vec<_>>();
        if let Some(tool) = tools.last_mut() {
            mark_cache_control(tool, &marker);
        }
        body.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    Ok(Value::Object(body))
}

fn thinking_max_tokens(configured: Option<u32>, budget: u32) -> Result<u32, ProviderError> {
    if budget < 1_024 {
        return Err(ProviderError::Http(
            "Anthropic thinking_budget must be at least 1024 tokens".to_owned(),
        ));
    }
    match configured {
        Some(max_tokens) if max_tokens <= budget => Err(ProviderError::Http(
            "Anthropic max_tokens must be greater than thinking_budget".to_owned(),
        )),
        Some(max_tokens) => Ok(max_tokens),
        None => {
            let minimum = budget.checked_add(1).ok_or_else(|| {
                ProviderError::Http(
                    "Anthropic thinking_budget is too large for an implicit max_tokens".to_owned(),
                )
            })?;
            Ok(minimum.max(4_096))
        }
    }
}

fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Tool { name } => json!({"type": "tool", "name": name}),
    }
}

fn cache_last_message(message: Option<&mut Value>, marker: &Value) {
    if let Some(message) = message {
        apply_trailing_message_marker(message, marker);
    }
}

/// One Anthropic wire message whose content can be a string or block array.
#[derive(Debug)]
struct WireMessage {
    role: &'static str,
    content: WireContent,
}

/// Anthropic accepts either plain text content or an array of content blocks.
#[derive(Debug)]
enum WireContent {
    Text(String),
    Blocks(Vec<Value>),
}

impl WireMessage {
    fn into_json(self) -> Value {
        let content = match self.content {
            WireContent::Text(text) => Value::String(text),
            WireContent::Blocks(blocks) => Value::Array(blocks),
        };
        json!({"role": self.role, "content": content})
    }
}

/// Append a message, merging it into the previous message when the wire roles
/// match so Anthropic's strict user/assistant alternation is preserved.
fn push_coalesced(messages: &mut Vec<WireMessage>, next: WireMessage) {
    if let Some(last) = messages.last_mut()
        && last.role == next.role
    {
        merge_content(&mut last.content, next.content);
        return;
    }
    messages.push(next);
}

fn merge_content(target: &mut WireContent, incoming: WireContent) {
    let existing = std::mem::replace(target, WireContent::Text(String::new()));
    *target = match (existing, incoming) {
        (WireContent::Blocks(mut blocks), WireContent::Blocks(more)) => {
            blocks.extend(more);
            WireContent::Blocks(blocks)
        }
        (WireContent::Blocks(mut blocks), WireContent::Text(text)) => {
            if !text.is_empty() {
                blocks.push(text_block(&text));
            }
            WireContent::Blocks(blocks)
        }
        (WireContent::Text(text), WireContent::Blocks(more)) => {
            let mut blocks = Vec::with_capacity(more.len() + 1);
            if !text.is_empty() {
                blocks.push(text_block(&text));
            }
            blocks.extend(more);
            WireContent::Blocks(blocks)
        }
        (WireContent::Text(text), WireContent::Text(more)) => {
            if text.is_empty() {
                WireContent::Text(more)
            } else if more.is_empty() {
                WireContent::Text(text)
            } else {
                WireContent::Blocks(vec![text_block(&text), text_block(&more)])
            }
        }
    };
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn image_blocks(message: &Message) -> Result<Vec<Value>, ProviderError> {
    message
        .images
        .iter()
        .map(|image| {
            image
                .validate()
                .map_err(|error| ProviderError::Http(error.to_string()))?;
            Ok(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image.media_type,
                    "data": image.data_base64,
                }
            }))
        })
        .collect()
}

fn multimodal_blocks(message: &Message) -> Result<Vec<Value>, ProviderError> {
    let mut blocks = Vec::with_capacity(message.images.len() + 1);
    if !message.content.is_empty() {
        blocks.push(text_block(&message.content));
    }
    blocks.extend(image_blocks(message)?);
    Ok(blocks)
}

fn reject_unsupported_images(message: &Message) -> Result<(), ProviderError> {
    if message.images.is_empty() {
        return Ok(());
    }
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    Err(ProviderError::Http(format!(
        "Anthropic does not support images on {role} messages"
    )))
}

fn message_body(message: &Message) -> Result<WireMessage, ProviderError> {
    match message.role {
        Role::System => {
            reject_unsupported_images(message)?;
            Err(ProviderError::Http(
                "Anthropic system messages must be serialized through the system field".to_owned(),
            ))
        }
        Role::User => Ok(WireMessage {
            role: "user",
            content: if message.images.is_empty() {
                WireContent::Text(message.content.clone())
            } else {
                WireContent::Blocks(multimodal_blocks(message)?)
            },
        }),
        // Anthropic supports image blocks inside `tool_result` content, so tool
        // outputs keep their images rather than failing closed.
        Role::Tool => {
            let mut result = Map::new();
            result.insert("type".to_owned(), json!("tool_result"));
            result.insert(
                "tool_use_id".to_owned(),
                json!(message.tool_call_id.clone().unwrap_or_default()),
            );
            let content = if message.images.is_empty() {
                json!(message.content)
            } else {
                Value::Array(multimodal_blocks(message)?)
            };
            result.insert("content".to_owned(), content);
            Ok(WireMessage {
                role: "user",
                content: WireContent::Blocks(vec![Value::Object(result)]),
            })
        }
        Role::Assistant => {
            reject_unsupported_images(message)?;
            if message.tool_calls.is_empty() {
                Ok(WireMessage {
                    role: "assistant",
                    content: WireContent::Text(message.content.clone()),
                })
            } else {
                let mut content = multimodal_blocks(message)?;
                content.extend(message.tool_calls.iter().map(|call| {
                    json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    })
                }));
                Ok(WireMessage {
                    role: "assistant",
                    content: WireContent::Blocks(content),
                })
            }
        }
    }
}

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    let content = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("Anthropic response has no content array", None))?;
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for block in content {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(delta) = block.get("text").and_then(Value::as_str) {
                    text.push_str(delta);
                }
            }
            Some("thinking") => {
                if let Some(delta) = block.get("thinking").and_then(Value::as_str) {
                    reasoning.push_str(delta);
                }
            }
            Some("redacted_thinking") => {
                if let Some(delta) = block
                    .get("data")
                    .or_else(|| block.get("thinking"))
                    .and_then(Value::as_str)
                {
                    reasoning.push_str(delta);
                }
            }
            Some("tool_use") => {
                if tool_calls.len() >= MAX_PENDING_TOOL_CALLS {
                    return Err(ProviderError::Protocol(format!(
                        "Anthropic response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
                    )));
                }
                tool_calls.push(ToolCall {
                    id: block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                });
            }
            _ => {}
        }
    }
    let reasoning_opt = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    let finish_reason = value
        .get("stop_reason")
        .and_then(Value::as_str)
        .unwrap_or("end_turn")
        .to_owned();
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    Ok(ChatResponse {
        message: Message::assistant(text, reasoning_opt, tool_calls),
        usage: parse_anthropic_usage(value.get("usage")),
        finish_reason,
        model,
    })
}

fn parse_anthropic_usage(usage: Option<&Value>) -> TokenUsage {
    let Some(usage) = usage else {
        return TokenUsage::default();
    };
    TokenUsage {
        input_tokens: usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: usage
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        reasoning_tokens: 0,
    }
}

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Text,
    Thinking,
    ToolUse,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct BlockState {
    kind: BlockKind,
    closed: bool,
    has_initial_input: bool,
}

impl BlockState {
    const fn new(kind: BlockKind) -> Self {
        Self {
            kind,
            closed: false,
            has_initial_input: false,
        }
    }
}

#[derive(Default)]
struct AnthropicStreamState {
    content: String,
    reasoning: String,
    pending: BTreeMap<u64, PendingToolCall>,
    blocks: BTreeMap<u64, BlockState>,
    usage: TokenUsage,
    finish_reason: Option<String>,
    model: Option<String>,
    stopped: bool,
    saw_terminal_event: bool,
}

struct AnthropicStreamContext<'a> {
    sender: Option<&'a ChunkSender>,
    credential: Option<&'a str>,
    timing: &'a ApiAttemptTiming,
    budget: StreamBudget,
}

async fn parse_stream(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
) -> Result<ChatResponse, ProviderError> {
    parse_stream_with_limits(
        default_model,
        response,
        stream_tx,
        credential,
        timing,
        PROVIDER_STREAM_MAX_DURATION,
        MAX_SSE_LINES_PER_STREAM,
    )
    .await
}

async fn parse_stream_with_limits(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    max_duration: Duration,
    max_lines: usize,
) -> Result<ChatResponse, ProviderError> {
    let mut bytes = response.bytes_stream();
    let stream_deadline = tokio::time::Instant::now() + max_duration;
    let mut line_count = 0_usize;
    let mut buffer = Vec::<u8>::new();
    let mut cursor = 0_usize;
    let mut state = AnthropicStreamState::default();
    let mut context = AnthropicStreamContext {
        sender: stream_tx.as_ref(),
        credential,
        timing,
        budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
    };
    while let Some(item) =
        next_sse_chunk_with_limits(&mut bytes, PROVIDER_STREAM_IDLE_TIMEOUT, stream_deadline)
            .await?
    {
        let incoming = item.map_err(|error| {
            transport_error(
                &format!("Anthropic stream failed: {}", error.without_url()),
                credential,
            )
        })?;
        if !incoming.is_empty() {
            timing.first_chunk();
        }
        if buffer
            .len()
            .saturating_sub(cursor)
            .saturating_add(incoming.len())
            > MAX_SSE_BUFFER_BYTES
        {
            return Err(sse_buffer_limit_error());
        }
        buffer.extend_from_slice(&incoming);
        while let Some(relative) = buffer[cursor..].iter().position(|byte| *byte == b'\n') {
            let line_end = cursor + relative;
            let mut slice = &buffer[cursor..line_end];
            cursor = line_end + 1;
            charge_sse_line(&mut line_count, max_lines)?;
            if slice.last() == Some(&b'\r') {
                slice = &slice[..slice.len() - 1];
            }
            let line = std::str::from_utf8(slice).map_err(|error| {
                protocol_error(
                    format!("Anthropic stream was not UTF-8: {error}"),
                    credential,
                )
            })?;
            handle_stream_line(line, &mut state, &mut context).await?;
            if state.stopped {
                break;
            }
        }
        if cursor > 0 {
            if cursor == buffer.len() {
                buffer.clear();
            } else {
                buffer.drain(..cursor);
            }
            cursor = 0;
        }
        if state.stopped {
            break;
        }
    }
    if !state.stopped && !buffer[cursor..].is_empty() {
        charge_sse_line(&mut line_count, max_lines)?;
        handle_trailing_line(&buffer[cursor..], &context)?;
    }
    if !state.saw_terminal_event {
        return Err(ProviderError::Protocol(
            "provider SSE stream ended unexpectedly before terminal event".to_owned(),
        ));
    }
    finish_stream(default_model, state, stream_tx.as_ref(), timing).await
}

async fn handle_stream_line(
    line: &str,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        state.stopped = true;
        return Ok(());
    }
    let event: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid Anthropic SSE JSON: {error}"),
            context.credential,
        )
    })?;
    handle_stream_event(&event, state, context).await
}

async fn handle_stream_event(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    match event.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            if let Some(model) = event
                .pointer("/message/model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
            {
                state.model = Some(model.to_owned());
            }
            if let Some(initial) = event.pointer("/message/usage") {
                state.usage = merge_usage(state.usage, parse_anthropic_usage(Some(initial)));
            }
            if let Some(reason) = event
                .pointer("/message/stop_reason")
                .and_then(Value::as_str)
            {
                if !reason.is_empty() {
                    state.finish_reason = Some(reason.to_owned());
                }
                context.timing.refusal_finish(reason);
            }
        }
        Some("content_block_start") => handle_content_block_start(event, state, context).await?,
        Some("content_block_delta") => handle_content_block_delta(event, state, context).await?,
        Some("content_block_stop") => handle_content_block_stop(event, state)?,
        Some("message_delta") => {
            if let Some(update) = event.get("usage") {
                state.usage = merge_usage(state.usage, parse_anthropic_usage(Some(update)));
            }
            if let Some(reason) = event.pointer("/delta/stop_reason").and_then(Value::as_str) {
                state.saw_terminal_event = true;
                if !reason.is_empty() {
                    state.finish_reason = Some(reason.to_owned());
                }
                context.timing.refusal_finish(reason);
            }
        }
        Some("message_stop") => {
            state.saw_terminal_event = true;
            state.stopped = true;
        }
        Some("error") => {
            let detail = event.get("error").unwrap_or(event);
            return Err(protocol_error(detail.to_string(), context.credential));
        }
        _ => {}
    }
    Ok(())
}

fn protocol_violation(message: impl Into<String>) -> ProviderError {
    ProviderError::Protocol(message.into())
}

fn required_stream_index(event: &Value) -> Result<u64, ProviderError> {
    event
        .get("index")
        .and_then(Value::as_u64)
        .ok_or_else(|| protocol_violation("event missing numeric content block index"))
}

fn check_open_delta_block(
    state: &AnthropicStreamState,
    index: u64,
    expected: BlockKind,
) -> Result<(), ProviderError> {
    let Some(block) = state.blocks.get(&index) else {
        return Err(protocol_violation(format!(
            "content block delta for unopened block {index}"
        )));
    };
    if block.closed {
        return Err(protocol_violation(format!(
            "content block delta for closed block {index}"
        )));
    }
    if block.kind != expected {
        return Err(protocol_violation(format!(
            "content block delta for mismatched block {index}"
        )));
    }
    Ok(())
}

#[allow(clippy::assigning_clones)]
async fn handle_content_block_start(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    if state.blocks.contains_key(&index) {
        return Err(protocol_violation(format!(
            "duplicate content block index {index}"
        )));
    }
    let Some(block) = event.get("content_block") else {
        return Ok(());
    };
    match block.get("type").and_then(Value::as_str) {
        Some("tool_use") => {
            context.timing.first_output(FirstOutputKind::Tool);
            context
                .budget
                .check_tool_call_count(state.pending.len(), !state.pending.contains_key(&index))?;
            let new_id = block
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let new_name = block
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let initial_input = block
                .get("input")
                .filter(|input| !input.is_null() && **input != json!({}));
            let has_initial_input = initial_input.is_some();
            let new_args = initial_input.map(Value::to_string);
            let call = state.pending.entry(index).or_default();
            context.budget.replace(call.id.len(), new_id.len())?;
            call.id = new_id;
            context.budget.replace(call.name.len(), new_name.len())?;
            call.name = new_name;
            if let Some(args) = new_args {
                context.budget.replace(call.arguments.len(), args.len())?;
                call.arguments = args;
            }
            state.blocks.insert(
                index,
                BlockState {
                    has_initial_input,
                    ..BlockState::new(BlockKind::ToolUse)
                },
            );
        }
        Some("text") => {
            state.blocks.insert(index, BlockState::new(BlockKind::Text));
            if let Some(text) = block.get("text").and_then(Value::as_str)
                && !text.is_empty()
            {
                context.budget.charge(text.len())?;
                state.content.push_str(text);
                emit_chunk(context.sender, context.timing, text, None, false, None).await?;
            }
        }
        Some("thinking") => {
            state
                .blocks
                .insert(index, BlockState::new(BlockKind::Thinking));
            if let Some(text) = block.get("thinking").and_then(Value::as_str)
                && !text.is_empty()
            {
                context.budget.charge(text.len())?;
                state.reasoning.push_str(text);
                emit_chunk(context.sender, context.timing, "", Some(text), false, None).await?;
            }
        }
        _ => {
            state
                .blocks
                .insert(index, BlockState::new(BlockKind::Other));
        }
    }
    Ok(())
}

async fn handle_content_block_delta(
    event: &Value,
    state: &mut AnthropicStreamState,
    context: &mut AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    let Some(delta) = event.get("delta") else {
        return Ok(());
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => {
            check_open_delta_block(state, index, BlockKind::Text)?;
            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                context.budget.charge(text.len())?;
                state.content.push_str(text);
                emit_chunk(context.sender, context.timing, text, None, false, None).await?;
            }
        }
        Some("thinking_delta") => {
            check_open_delta_block(state, index, BlockKind::Thinking)?;
            if let Some(text) = delta.get("thinking").and_then(Value::as_str) {
                context.budget.charge(text.len())?;
                state.reasoning.push_str(text);
                emit_chunk(context.sender, context.timing, "", Some(text), false, None).await?;
            }
        }
        Some("signature_delta") => {
            check_open_delta_block(state, index, BlockKind::Thinking)?;
        }
        Some("input_json_delta") => {
            check_open_delta_block(state, index, BlockKind::ToolUse)?;
            let has_initial_input = state
                .blocks
                .get(&index)
                .is_some_and(|block| block.has_initial_input);
            if has_initial_input {
                return Err(protocol_violation(
                    "input_json_delta requires an open tool_use block without initial input",
                ));
            }
            if let Some(fragment) = delta.get("partial_json").and_then(Value::as_str) {
                if !fragment.is_empty() {
                    context.timing.first_output(FirstOutputKind::Tool);
                }
                context.budget.check_tool_call_count(
                    state.pending.len(),
                    !state.pending.contains_key(&index),
                )?;
                context.budget.charge(fragment.len())?;
                state
                    .pending
                    .entry(index)
                    .or_default()
                    .arguments
                    .push_str(fragment);
            }
        }
        _ => {}
    }
    Ok(())
}

fn handle_content_block_stop(
    event: &Value,
    state: &mut AnthropicStreamState,
) -> Result<(), ProviderError> {
    let index = required_stream_index(event)?;
    let Some(block) = state.blocks.get_mut(&index) else {
        return Err(protocol_violation("content_block_stop for unknown block"));
    };
    if block.closed {
        return Err(protocol_violation("content_block_stop repeated for block"));
    }
    block.closed = true;
    Ok(())
}

fn handle_trailing_line(
    trailing_bytes: &[u8],
    context: &AnthropicStreamContext<'_>,
) -> Result<(), ProviderError> {
    let trailing = std::str::from_utf8(trailing_bytes).map_err(|error| {
        protocol_error(
            format!("Anthropic stream was not UTF-8: {error}"),
            context.credential,
        )
    })?;
    if !trailing.trim().is_empty() && trailing.trim() != "data: [DONE]" {
        return Err(protocol_error(
            "Anthropic stream ended with a truncated event",
            context.credential,
        ));
    }
    Ok(())
}

async fn finish_stream(
    default_model: &str,
    state: AnthropicStreamState,
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
) -> Result<ChatResponse, ProviderError> {
    if let Some((index, _)) = state.blocks.iter().find(|(_, block)| !block.closed) {
        return Err(protocol_violation(format!(
            "content block {index} was not closed before stream completion"
        )));
    }
    let finish_reason = state
        .finish_reason
        .clone()
        .or_else(|| timing.refusal_reason())
        .unwrap_or_else(|| "end_turn".to_owned());
    let tool_calls = state
        .pending
        .into_iter()
        .map(|(index, call)| {
            let arguments = if call.arguments.trim().is_empty() {
                json!({})
            } else {
                let parsed: Value = serde_json::from_str(&call.arguments).map_err(|error| {
                    protocol_violation(format!("invalid tool_use JSON arguments: {error}"))
                })?;
                if !parsed.is_object() {
                    return Err(protocol_violation(
                        "tool_use arguments must be a JSON object",
                    ));
                }
                parsed
            };
            Ok(ToolCall {
                id: if call.id.is_empty() {
                    format!("call_{index}")
                } else {
                    call.id
                },
                name: call.name,
                arguments,
            })
        })
        .collect::<Result<Vec<_>, ProviderError>>()?;
    emit_chunk(
        sender,
        timing,
        "",
        None,
        true,
        state.finish_reason.as_deref(),
    )
    .await?;
    let reasoning_opt = if state.reasoning.is_empty() {
        None
    } else {
        Some(state.reasoning)
    };
    Ok(ChatResponse {
        message: Message::assistant(state.content, reasoning_opt, tool_calls),
        usage: state.usage,
        finish_reason,
        model: state.model.unwrap_or_else(|| default_model.to_owned()),
    })
}

fn merge_usage(mut current: TokenUsage, update: TokenUsage) -> TokenUsage {
    if update.input_tokens != 0 {
        current.input_tokens = update.input_tokens;
    }
    if update.output_tokens != 0 {
        current.output_tokens = update.output_tokens;
    }
    if update.cache_read_tokens != 0 {
        current.cache_read_tokens = update.cache_read_tokens;
    }
    if update.cache_write_tokens != 0 {
        current.cache_write_tokens = update.cache_write_tokens;
    }
    current
}

async fn emit_chunk(
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
    delta: &str,
    reasoning: Option<&str>,
    done: bool,
    finish_reason: Option<&str>,
) -> Result<(), ProviderError> {
    if !delta.is_empty() {
        timing.first_output(FirstOutputKind::Text);
        send_stream_chunk(sender, StreamChunk::TextDelta(delta.to_owned())).await?;
    }
    if let Some(text) = reasoning
        && !text.is_empty()
    {
        timing.first_output(FirstOutputKind::Reasoning);
        send_stream_chunk(sender, StreamChunk::ReasoningDelta(text.to_owned())).await?;
    }
    if done {
        let finish_reason = finish_reason
            .map(str::to_owned)
            .or_else(|| timing.refusal_reason())
            .unwrap_or_else(|| "end_turn".to_owned());
        send_stream_chunk(sender, StreamChunk::Done { finish_reason }).await?;
    }
    Ok(())
}

fn status_error(
    status: StatusCode,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderError {
    let code = status.as_u16();
    let msg = format!("HTTP {code}: {body}");
    if status == StatusCode::TOO_MANY_REQUESTS {
        ProviderError::RateLimited {
            message: msg,
            retry_after,
        }
    } else if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        ProviderError::Auth(msg)
    } else {
        ProviderError::Http(msg)
    }
}

fn provider_status(error: &ProviderError) -> Option<StatusCode> {
    let msg = match error {
        ProviderError::Http(msg) | ProviderError::Auth(msg) => msg,
        ProviderError::RateLimited { message, .. } => message,
        _ => return None,
    };
    let rest = msg.strip_prefix("HTTP ")?;
    let code_str = rest.split(':').next()?.trim();
    let code = code_str.parse::<u16>().ok()?;
    StatusCode::from_u16(code).ok()
}

fn sse_buffer_limit_error() -> ProviderError {
    ProviderError::Protocol("SSE stream frame exceeded maximum buffer size".to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{Router, extract::State, http::HeaderMap, response::IntoResponse, routing::post};
    use tokio::sync::Notify;
    use zeroize::Zeroizing;

    use crate::credential_reload::FileCredentialReload;

    use super::*;

    const MESSAGE_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"content\":[",
        "{\"type\":\"text\",\"text\":\"ok\"}],",
        "\"stop_reason\":\"end_turn\"}"
    );

    #[derive(Clone)]
    struct MockPool {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        requests: Arc<AtomicUsize>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    async fn pool_handler(State(mock): State<MockPool>, headers: HeaderMap) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        let key = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        mock.keys.lock().unwrap().push(key);
        let status = mock
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = if status == StatusCode::OK {
            MESSAGE_BODY
        } else {
            "rejected"
        };
        (status, [("content-type", "application/json")], body)
    }

    async fn mock_pool(replies: Vec<StatusCode>) -> (MockPool, String) {
        let mock = MockPool {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/messages", post(pool_handler))
            .with_state(mock.clone());
        (mock, spawn_server(app).await)
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> AnthropicProvider {
        let pool = CredentialPool::new(
            keys.iter()
                .map(|key| Zeroizing::new((*key).to_owned()))
                .collect(),
        );
        let retry = RetryConfig {
            max_retries: 0,
            base_delay_ms: 1,
            max_delay_ms: 1,
        };
        AnthropicProvider::new(base_url, true, pool, retry).unwrap()
    }

    async fn chat(provider: &AnthropicProvider) -> Result<ChatResponse, ProviderError> {
        provider.chat_inner(&request(false), None, None).await
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: None,
            stream,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        }
    }

    fn provider(base_url: &str) -> AnthropicProvider {
        AnthropicProvider::new(
            base_url,
            true,
            CredentialPool::new(Vec::new()),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap()
    }

    async fn spawn_server(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}/v1")
    }

    fn test_response<S>(stream: S) -> reqwest::Response
    where
        S: futures_util::Stream<Item = Result<Vec<u8>, std::convert::Infallible>> + Send + 'static,
    {
        axum::http::Response::new(reqwest::Body::wrap_stream(stream)).into()
    }

    #[tokio::test]
    async fn stream_rejects_keepalive_and_empty_line_flood() {
        let body = ": keepalive\n\n".repeat(3).into_bytes();
        let response = test_response(futures_util::stream::iter([Ok::<
            Vec<u8>,
            std::convert::Infallible,
        >(body)]));
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            response,
            None,
            None,
            &timing,
            Duration::from_secs(5),
            4,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.as_str()
                == "provider SSE stream exceeded maximum line limit"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn stream_rejects_keepalive_drips_at_total_deadline() {
        let stream = futures_util::stream::unfold((), |()| async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            Some((
                Ok::<Vec<u8>, std::convert::Infallible>(b": keepalive\n\n".to_vec()),
                (),
            ))
        });
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            None,
            None,
            &timing,
            Duration::from_millis(50),
            usize::MAX,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.as_str()
                == "provider stream exceeded maximum total duration"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn dropped_receiver_stops_upstream_consumption() {
        let chunks = Arc::new([
            concat!(
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"first\"}}\n\n"
            )
            .as_bytes()
            .to_vec(),
            b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"second\"}}\n\n".to_vec(),
            b"data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"third\"}}\n\n".to_vec(),
        ]);
        let release_second = Arc::new(Notify::new());
        let poll_count = Arc::new(AtomicUsize::new(0));
        let stream = futures_util::stream::unfold(0_usize, {
            let chunks = Arc::clone(&chunks);
            let release_second = Arc::clone(&release_second);
            let poll_count = Arc::clone(&poll_count);
            move |index| {
                let chunks = Arc::clone(&chunks);
                let release_second = Arc::clone(&release_second);
                let poll_count = Arc::clone(&poll_count);
                async move {
                    if index >= chunks.len() {
                        return None;
                    }
                    if index == 1 {
                        release_second.notified().await;
                    }
                    poll_count.fetch_add(1, Ordering::SeqCst);
                    Some((
                        Ok::<Vec<u8>, std::convert::Infallible>(chunks[index].clone()),
                        index + 1,
                    ))
                }
            }
        });
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let task = tokio::spawn(async move {
            let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
            parse_stream_with_limits(
                "test-model",
                test_response(stream),
                Some(sender),
                None,
                &timing,
                Duration::from_secs(5),
                100,
            )
            .await
        });
        let first = receiver.recv().await.unwrap();
        assert_eq!(first, StreamChunk::TextDelta("first".to_owned()));
        drop(receiver);
        release_second.notify_one();
        let result = tokio::time::timeout(Duration::from_millis(90), task)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(&result, Err(ProviderError::Cancelled(message)) if message.as_str()
                == "provider stream receiver closed"),
            "{result:?}"
        );
        assert_eq!(poll_count.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn parse_stream_rejects_abrupt_eof_after_partial_delta() {
        let body = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,",
            "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,",
            "\"delta\":{\"type\":\"text_delta\",\"text\":\"truncated\"}}\n\n"
        );
        let app = Router::new().route(
            "/v1/messages",
            post(move || async move { ([("content-type", "text/event-stream")], body) }),
        );
        let provider = provider(&spawn_server(app).await);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);

        let error = provider
            .chat_inner(&request(true), None, Some(cancel_rx))
            .await
            .unwrap_err();

        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains(
                "provider SSE stream ended unexpectedly before terminal event"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn chat_inner_cancels_in_flight_request_promptly() {
        let started = Arc::new(Notify::new());
        let request_started = Arc::clone(&started);
        let app = Router::new().route(
            "/v1/messages",
            post(move || {
                let started = Arc::clone(&request_started);
                async move {
                    started.notify_one();
                    std::future::pending::<()>().await;
                }
            }),
        );
        let provider = provider(&spawn_server(app).await);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let task = tokio::spawn(async move {
            provider
                .chat_inner(&request(false), None, Some(cancel_rx))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();

        cancel_tx.send(true).unwrap();
        let result = tokio::time::timeout(Duration::from_millis(500), task)
            .await
            .expect("in-flight request was not cancelled promptly")
            .unwrap();

        assert!(
            matches!(&result, Err(ProviderError::Cancelled(_))),
            "{result:?}"
        );
    }

    #[test]
    fn request_body_uses_only_three_cache_breakpoints() {
        use crate::types::ToolDefinition;

        fn cache_control_count(value: &Value) -> usize {
            let own = usize::from(value.get("cache_control").is_some());
            own + match value {
                Value::Array(values) => values.iter().map(cache_control_count).sum(),
                Value::Object(values) => values.values().map(cache_control_count).sum(),
                _ => 0,
            }
        }

        let mut req = request(false);
        req.messages = vec![
            Message::system("stable instructions"),
            Message::user("hello"),
        ];
        req.tools = vec![
            ToolDefinition {
                name: "first".to_owned(),
                description: "First tool".to_owned(),
                parameters: json!({"type": "object"}),
            },
            ToolDefinition {
                name: "last".to_owned(),
                description: "Last tool".to_owned(),
                parameters: json!({"type": "object"}),
            },
        ];

        let body = request_body(&req).unwrap();
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(body["tools"][0].get("cache_control").is_none());
        assert_eq!(
            body["tools"][1]["cache_control"],
            json!({"type": "ephemeral"})
        );
        let text = &body["messages"][0]["content"][0];
        assert_eq!(text["text"], "hello");
        assert_eq!(text["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(cache_control_count(&body), 3);

        req.messages.push(Message::assistant(
            "checking",
            None,
            vec![ToolCall {
                id: "toolu_1".to_owned(),
                name: "last".to_owned(),
                arguments: json!({}),
            }],
        ));
        let body = request_body(&req).unwrap();
        let messages = body["messages"].as_array().unwrap();
        let blocks = messages[1]["content"].as_array().unwrap();
        assert!(blocks[0].get("cache_control").is_none());
        assert_eq!(blocks[1]["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(cache_control_count(&body), 3);
    }

    #[test]
    fn request_body_with_one_hour_ttl_marks_system_tool_and_trailing_message() {
        use crate::types::ToolDefinition;

        let mut req = request(false);
        req.messages = vec![
            Message::system("stable instructions"),
            Message::user("hello"),
        ];
        req.tools = vec![ToolDefinition {
            name: "last".to_owned(),
            description: "Last tool".to_owned(),
            parameters: json!({"type": "object"}),
        }];

        let default_body = request_body(&req).unwrap();
        assert_eq!(
            default_body,
            request_body_with_ttl(&req, CacheTtl::Default).unwrap()
        );

        let body = request_body_with_ttl(&req, CacheTtl::OneHour).unwrap();
        let marker = json!({"type": "ephemeral", "ttl": "1h"});
        assert_eq!(body["system"][0]["cache_control"], marker);
        assert_eq!(body["tools"][0]["cache_control"], marker);
        assert_eq!(body["messages"][0]["content"][0]["cache_control"], marker);
    }

    #[test]
    fn request_body_skips_cache_control_for_empty_or_whitespace_final_message() {
        for empty in ["", "   \n\t "] {
            let mut req = request(false);
            req.messages = vec![Message::user(empty)];
            let body = request_body(&req).unwrap();
            assert_eq!(body["messages"][0]["content"], json!(empty));
        }

        // Trailing whitespace text block in a coalesced message leaves cache_control on the prior non-empty block.
        let mut req = request(false);
        req.messages = vec![Message::user("hello"), Message::user("   ")];
        let body = request_body(&req).unwrap();
        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["cache_control"], json!({"type": "ephemeral"}));
        assert!(blocks[1].get("cache_control").is_none());

        // All-whitespace text blocks receive no cache_control at all.
        let mut req = request(false);
        req.messages = vec![Message::user("   "), Message::user("\t")];
        let body = request_body(&req).unwrap();
        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks[0].get("cache_control").is_none());
        assert!(blocks[1].get("cache_control").is_none());

        // Non-text block objects (such as tool_result) remain cacheable when followed by whitespace text.
        let mut message = json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": ""},
                {"type": "text", "text": "  "},
            ],
        });
        cache_last_message(Some(&mut message), &build_cache_marker(CacheTtl::Default));
        assert_eq!(
            message["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
        assert!(message["content"][1].get("cache_control").is_none());
    }

    #[test]
    fn request_body_serializes_multimodal_content_and_preserves_plain_text() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("first"),
            Message::assistant("ack", None, Vec::new()),
            Message::user("hello"),
        ];
        let plain = request_body(&req).unwrap();
        assert_eq!(plain["messages"][0]["content"], json!("first"));
        assert_eq!(
            plain["messages"][2]["content"],
            json!([{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}])
        );

        let mut image = hermes_core::ImageInput::from_bytes(
            "image/png",
            b"\x89PNG\r\n\x1a\n",
            Some("high".to_owned()),
        )
        .unwrap();
        image.detail = None;
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgo="
                    },
                    "cache_control": {"type": "ephemeral"}
                }
            ])
        );
    }

    #[test]
    fn request_body_rejects_images_on_system_and_assistant_messages() {
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();

        let mut system = Message::system("system");
        system.images = vec![image.clone()];
        let mut req = request(false);
        req.messages = vec![system];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(
                &error,
                ProviderError::Http(message)
                    if message.contains("system")
                        && message.contains("does not support images")
            ),
            "{error}"
        );

        let mut assistant = Message::assistant("assistant", None, Vec::new());
        assistant.images = vec![image];
        req.messages = vec![assistant];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(
                &error,
                ProviderError::Http(message)
                    if message.contains("assistant")
                        && message.contains("does not support images")
            ),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_raw_video_parts_on_every_role() {
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        for message in [
            Message::system("system"),
            Message::user("describe"),
            Message::assistant("assistant", None, Vec::new()),
            Message::tool_result("call_1", "lookup", "result"),
        ] {
            let mut message = message;
            message.videos = vec![video.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(
                    &error,
                    ProviderError::Http(text) if text.contains("does not support raw video parts")
                ),
                "{error}"
            );
        }

        let mut req = request(false);
        req.messages = vec![Message::with_videos("describe", vec![video])];
        let error = crate::anthropic::reject_raw_video_parts(&req).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Validation(ref text) if text.contains("raw video parts")),
            "{error}"
        );
    }

    #[test]
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let mut content = vec![json!({"type": "text", "text": "calling tools"})];
            content.extend((0..count).map(|idx| {
                json!({
                    "type": "tool_use",
                    "id": format!("toolu_{idx}"),
                    "name": "lookup",
                    "input": {},
                })
            }));
            json!({
                "model": "test-model",
                "content": content,
                "stop_reason": "tool_use",
            })
        };

        let ok = parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS)).unwrap();
        assert_eq!(ok.message.tool_calls.len(), MAX_PENDING_TOOL_CALLS);

        let err =
            parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS + 1)).unwrap_err();
        assert!(
            matches!(&err, ProviderError::Protocol(message) if message.contains("256 tool calls")),
            "{err}"
        );
    }

    #[test]
    fn request_body_enables_thinking_and_omits_temperature() {
        let mut req = request(false);
        req.max_tokens = Some(4_096);
        req.temperature = Some(0.25);
        req.thinking_budget = Some(1_024);
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1_024})
        );
        assert_eq!(body["max_tokens"], 4_096);
        assert!(body.get("temperature").is_none());

        req.max_tokens = None;
        req.thinking_budget = Some(5_000);
        let body = request_body(&req).unwrap();
        assert_eq!(body["max_tokens"], 5_001);

        req.thinking_budget = Some(0);
        let body = request_body(&req).unwrap();
        assert!(body.get("thinking").is_none());
        assert_eq!(body["temperature"], 0.25);
    }

    #[test]
    fn request_body_rejects_invalid_thinking_limits() {
        let mut req = request(false);
        for (max_tokens, budget) in [
            (Some(16), 1_024),
            (Some(1_024), 1_024),
            (None, 1_023),
            (None, u32::MAX),
        ] {
            req.max_tokens = max_tokens;
            req.thinking_budget = Some(budget);
            let error = request_body(&req).unwrap_err();
            assert!(matches!(error, ProviderError::Http(_)), "{error}");
        }
    }

    #[test]
    fn request_body_serializes_every_tool_choice_only_with_tools() {
        let mut req = request(false);
        req.tools.push(crate::types::ToolDefinition {
            name: "lookup".to_owned(),
            description: "Look up a value".to_owned(),
            parameters: json!({"type": "object"}),
        });
        let cases = [
            (ToolChoice::Auto, json!({"type": "auto"})),
            (ToolChoice::None, json!({"type": "none"})),
            (ToolChoice::Required, json!({"type": "any"})),
            (
                ToolChoice::Tool {
                    name: "lookup".to_owned(),
                },
                json!({"type": "tool", "name": "lookup"}),
            ),
        ];
        for (choice, expected) in cases {
            req.tool_choice = Some(choice);
            let body = request_body(&req).unwrap();
            assert_eq!(body["tool_choice"], expected);
        }

        req.tools.clear();
        req.tool_choice = Some(ToolChoice::Required);
        let body = request_body(&req).unwrap();
        assert!(body.get("tool_choice").is_none());
    }

    #[test]
    fn request_body_rejects_forced_tool_choice_with_extended_thinking() {
        let mut req = request(false);
        req.max_tokens = Some(4_096);
        req.thinking_budget = Some(1_024);
        for forced in [
            ToolChoice::Required,
            ToolChoice::Tool {
                name: "lookup".to_owned(),
            },
        ] {
            req.tool_choice = Some(forced);
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(error, ProviderError::Http(ref message) if message.contains("tool_choice")),
                "{error}"
            );
        }
        for allowed in [ToolChoice::Auto, ToolChoice::None] {
            req.tool_choice = Some(allowed);
            assert!(request_body(&req).is_ok());
        }
        req.thinking_budget = Some(0);
        req.tool_choice = Some(ToolChoice::Required);
        assert!(request_body(&req).is_ok());
    }

    #[tokio::test]
    async fn static_pool_marks_rejected_keys_dead_and_skips_them() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) = mock_pool(vec![
            StatusCode::UNAUTHORIZED,
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
        ])
        .await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 1);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);
        assert!(
            provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );

        assert_eq!(chat(&provider).await.unwrap().message.content, "ok");

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 2);
        assert!(summary.relogin_required);

        let error = chat(&provider).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Auth(message) if message.contains("re-login")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 3);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], FIRST_KEY);
        assert_eq!(keys[1], SECOND_KEY);
        assert_eq!(keys[2], SECOND_KEY);
    }

    #[tokio::test]
    async fn forbidden_static_credential_is_dead_without_relogin() {
        let (server, base_url) = mock_pool(vec![StatusCode::FORBIDDEN]).await;
        let provider = pool_provider(&base_url, &["key-1"]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 1);
        assert!(!summary.relogin_required);
        assert!(
            !provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );

        let error = chat(&provider).await.unwrap_err();
        assert!(
            matches!(
                &error,
                ProviderError::Auth(message) if message.contains("disabled or revoked")
            ),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reloadable_pool_keeps_rejected_key_selectable() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("anthropic-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "ANTHROPIC_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.summary().dead, 0);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    async fn parse_sse_events(
        events: &[Value],
        sender: Option<ChunkSender>,
    ) -> Result<ChatResponse, ProviderError> {
        let mut body = String::new();
        for event in events {
            body.push_str("data: ");
            body.push_str(&event.to_string());
            body.push_str("\n\n");
        }
        let response = test_response(futures_util::stream::iter([Ok::<
            Vec<u8>,
            std::convert::Infallible,
        >(body.into_bytes())]));
        let timing = ApiAttemptTiming::new("anthropic", "test-model", true);
        parse_stream_with_limits(
            "test-model",
            response,
            sender,
            None,
            &timing,
            Duration::from_secs(5),
            200,
        )
        .await
    }

    fn block_start(index: u64, content_block: Value) -> Value {
        let mut event = json!({"type": "content_block_start", "index": index});
        event["content_block"] = content_block;
        event
    }

    fn block_delta(delta: Value, index: Option<u64>) -> Value {
        let mut event = json!({"type": "content_block_delta"});
        event["delta"] = delta;
        if let Some(index) = index {
            event["index"] = json!(index);
        }
        event
    }

    #[tokio::test]
    async fn stream_preserves_tool_use_and_max_tokens_finish_reasons() {
        for stop_reason in ["tool_use", "max_tokens"] {
            let events = [
                json!({"type": "message_start", "message": {"model": "claude-stream-model", "usage": {"input_tokens": 4}}}),
                json!({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 3}}),
                json!({"type": "message_stop"}),
            ];
            let (tx, mut rx) = tokio::sync::mpsc::channel(4);
            let response = parse_sse_events(&events, Some(tx)).await.unwrap();
            assert_eq!(response.finish_reason, stop_reason);
            assert_eq!(response.model, "claude-stream-model");
            let mut done = None;
            while let Ok(chunk) = rx.try_recv() {
                if let StreamChunk::Done { finish_reason } = chunk {
                    done = Some(finish_reason);
                }
            }
            assert_eq!(done.as_deref(), Some(stop_reason));
        }
    }

    #[tokio::test]
    async fn stream_rejects_duplicate_content_block_start_index() {
        let start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}});
        let duplicate = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "run", "input": {}}});
        let error = parse_sse_events(&[start, duplicate, json!({"type": "message_stop"})], None)
            .await
            .unwrap_err();
        assert!(matches!(&error, ProviderError::Protocol(_)), "{error}");
    }

    #[tokio::test]
    async fn stream_rejects_orphan_and_misplaced_input_json_deltas() {
        let tool_start = |input: Value| json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": input}});
        let delta = |index: Option<u64>| {
            let mut event = json!({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{}"}});
            if let Some(index) = index {
                event["index"] = json!(index);
            }
            event
        };
        let stop = json!({"type": "message_stop"});
        let cases = [
            ("unopened", vec![delta(Some(0)), stop.clone()]),
            (
                "missing start index",
                vec![
                    json!({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}}),
                    stop.clone(),
                ],
            ),
            (
                "missing delta index",
                vec![tool_start(json!({})), delta(None), stop.clone()],
            ),
            (
                "non-tool block",
                vec![
                    json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    delta(Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "initial input",
                vec![tool_start(json!({"q": "rust"})), delta(Some(0)), stop],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(_)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_truncated_and_non_object_tool_arguments() {
        for (fragment, needle) in [
            ("{\"cmd\":", "invalid tool_use JSON"),
            ("[1, 2]", "JSON object"),
            ("\"text\"", "JSON object"),
        ] {
            let events = [
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "run", "input": {}}}),
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}),
                json!({"type": "content_block_stop", "index": 0}),
                json!({"type": "message_stop"}),
            ];
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{fragment}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_orphan_and_indexless_deltas() {
        let stop = json!({"type": "message_stop"});
        let cases = [
            (
                "orphan text_delta",
                vec![
                    block_delta(json!({"type": "text_delta", "text": "orphan"}), Some(7)),
                    stop.clone(),
                ],
                "content block delta for unopened block 7",
            ),
            (
                "orphan thinking_delta",
                vec![
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "orphan"}),
                        Some(5),
                    ),
                    stop.clone(),
                ],
                "content block delta for unopened block 5",
            ),
            (
                "orphan signature_delta",
                vec![
                    block_delta(
                        json!({"type": "signature_delta", "signature": "orphan"}),
                        Some(6),
                    ),
                    stop.clone(),
                ],
                "content block delta for unopened block 6",
            ),
            (
                "indexless text_delta",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    block_delta(json!({"type": "text_delta", "text": "missing"}), None),
                    stop.clone(),
                ],
                "event missing numeric content block index",
            ),
            (
                "indexless thinking_delta",
                vec![
                    block_start(0, json!({"type": "thinking", "thinking": ""})),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "missing"}),
                        None,
                    ),
                    stop.clone(),
                ],
                "event missing numeric content block index",
            ),
            (
                "indexless signature_delta",
                vec![
                    block_start(0, json!({"type": "thinking", "thinking": ""})),
                    block_delta(
                        json!({"type": "signature_delta", "signature": "missing"}),
                        None,
                    ),
                    stop,
                ],
                "event missing numeric content block index",
            ),
        ];
        for (label, events, needle) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_mismatched_delta_block_kinds() {
        let stop = json!({"type": "message_stop"});
        let text_start = || block_start(0, json!({"type": "text", "text": ""}));
        let tool_start = || {
            block_start(
                0,
                json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}),
            )
        };
        let cases = [
            (
                "text_delta on tool_use block",
                vec![
                    tool_start(),
                    block_delta(json!({"type": "text_delta", "text": "bad"}), Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "thinking_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "bad"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "signature_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "signature_delta", "signature": "bad"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "input_json_delta on text block",
                vec![
                    text_start(),
                    block_delta(
                        json!({"type": "input_json_delta", "partial_json": "{}"}),
                        Some(0),
                    ),
                    stop,
                ],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("mismatched block 0")),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_deltas_after_block_stop() {
        let stop = json!({"type": "message_stop"});
        let close = json!({"type": "content_block_stop", "index": 0});
        let text_start = || block_start(0, json!({"type": "text", "text": ""}));
        let thinking_start = || block_start(0, json!({"type": "thinking", "thinking": ""}));
        let cases = [
            (
                "text_delta after stop",
                vec![
                    text_start(),
                    close.clone(),
                    block_delta(json!({"type": "text_delta", "text": "late"}), Some(0)),
                    stop.clone(),
                ],
            ),
            (
                "thinking_delta after stop",
                vec![
                    thinking_start(),
                    close.clone(),
                    block_delta(
                        json!({"type": "thinking_delta", "thinking": "late"}),
                        Some(0),
                    ),
                    stop.clone(),
                ],
            ),
            (
                "signature_delta after stop",
                vec![
                    thinking_start(),
                    close,
                    block_delta(
                        json!({"type": "signature_delta", "signature": "late"}),
                        Some(0),
                    ),
                    stop,
                ],
            ),
        ];
        for (label, events) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("closed block 0")),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_rejects_unclosed_blocks_at_completion() {
        let cases = [
            (
                "unclosed text block",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    json!({"type": "message_stop"}),
                ],
                "content block 0 was not closed before stream completion",
            ),
            (
                "unclosed tool block after closed text block",
                vec![
                    block_start(0, json!({"type": "text", "text": ""})),
                    json!({"type": "content_block_stop", "index": 0}),
                    block_start(
                        1,
                        json!({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}),
                    ),
                    json!({"type": "message_stop"}),
                ],
                "content block 1 was not closed before stream completion",
            ),
        ];
        for (label, events, needle) in cases {
            let error = parse_sse_events(&events, None).await.unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains(needle)),
                "{label}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn stream_accepts_signature_delta_on_open_thinking_block() {
        let events = [
            block_start(0, json!({"type": "thinking", "thinking": ""})),
            block_delta(
                json!({"type": "thinking_delta", "thinking": "plan"}),
                Some(0),
            ),
            block_delta(
                json!({"type": "signature_delta", "signature": "sig"}),
                Some(0),
            ),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_stop"}),
        ];
        let response = parse_sse_events(&events, None).await.unwrap();
        assert_eq!(response.message.reasoning.as_deref(), Some("plan"));
    }

    #[derive(Clone)]
    struct Long429State {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    async fn long_429_handler(
        State(state): State<Long429State>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        let key = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        state.keys.lock().unwrap().push(key.to_owned());
        let mut replies = state.replies.lock().unwrap();
        let status = replies
            .pop_front()
            .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, [("retry-after", "600")], MESSAGE_BODY)
    }

    async fn spawn_long_429_server(replies: Vec<StatusCode>) -> (Arc<Mutex<Vec<String>>>, String) {
        let keys: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let state = Long429State {
            replies: Arc::new(Mutex::new(replies.into())),
            keys: Arc::clone(&keys),
        };
        let app = Router::new()
            .route("/v1/messages", post(long_429_handler))
            .with_state(state);
        (keys, spawn_server(app).await)
    }

    #[tokio::test]
    async fn long_first_429_rotates_immediately_or_fails_closed_without_backoff() {
        let retry = RetryConfig {
            max_retries: 1,
            base_delay_ms: 30_000,
            max_delay_ms: 30_000,
        };
        let (keys, base_url) =
            spawn_long_429_server(vec![StatusCode::TOO_MANY_REQUESTS, StatusCode::OK]).await;
        let pool = CredentialPool::new(vec![
            Zeroizing::new("first-key".to_owned()),
            Zeroizing::new("second-key".to_owned()),
        ]);
        let provider = AnthropicProvider::new(&base_url, true, pool, retry).unwrap();
        let response = tokio::time::timeout(Duration::from_secs(1), chat(&provider))
            .await
            .expect("rotation must skip backoff sleep")
            .unwrap();
        assert_eq!(response.message.content, "ok");
        {
            let seen = keys.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[0], "first-key");
            assert_eq!(seen[1], "second-key");
        }

        let (keys, base_url) =
            spawn_long_429_server(vec![StatusCode::TOO_MANY_REQUESTS, StatusCode::OK]).await;
        let pool = CredentialPool::new(vec![Zeroizing::new("only-key".to_owned())]);
        let provider = AnthropicProvider::new(&base_url, true, pool, retry).unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), chat(&provider))
            .await
            .expect("single-key long 429 must fail without backoff sleep")
            .unwrap_err();
        assert!(
            matches!(&error, ProviderError::RateLimited { .. }),
            "{error}"
        );
        let seen = keys.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0], "only-key");
    }

    #[test]
    fn new_builds_messages_endpoint_with_path_segments_and_rejects_query_or_fragment() {
        for (base, expected) in [
            (
                "https://api.example.com/v1/",
                "https://api.example.com/v1/messages",
            ),
            (
                "https://api.example.com/v1/messages/",
                "https://api.example.com/v1/messages",
            ),
            (
                "https://api.example.com",
                "https://api.example.com/messages",
            ),
        ] {
            assert_eq!(provider(base).endpoint(), expected);
        }
        for bad in [
            "https://api.example.com/v1?token=leak",
            "https://api.example.com/v1#frag",
        ] {
            let error = AnthropicProvider::new(
                bad,
                true,
                CredentialPool::new(Vec::new()),
                RetryConfig::default(),
            )
            .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
            assert!(!error.to_string().contains("leak"), "{bad}: {error}");
        }
    }

    #[test]
    fn parse_response_reads_redacted_thinking_data_with_thinking_fallback() {
        let response = json!({
            "model": "test-model",
            "content": [
                {"type": "thinking", "thinking": "visible plan"},
                {"type": "redacted_thinking", "data": "opaque-data"},
                {"type": "redacted_thinking", "thinking": "fallback-thinking"},
                {"type": "text", "text": "answer"}
            ],
            "stop_reason": "end_turn"
        });
        let parsed = parse_response("test-model", &response).unwrap();
        assert_eq!(
            parsed.message.reasoning.as_deref(),
            Some("visible planopaque-datafallback-thinking")
        );
        assert_eq!(parsed.message.content, "answer");
    }
}
