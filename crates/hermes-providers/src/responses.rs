//! OpenAI Responses API transport.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
use crate::openai::{provider_status, status_error};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderError, StreamChunk, ToolChoice,
    ToolDefinition, normalized_reasoning_effort,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT, PROVIDER_STREAM_MAX_DURATION,
    StreamBudget, build_hardened_client, build_hardened_streaming_client, charge_sse_line,
    exhausted_pool_error, next_sse_chunk_with_limits, protocol_error, read_bounded_json,
    read_error_body, resolve_and_pin_provider_client, send_request_with_timeout, send_stream_chunk,
    transport_error, validate_provider_base_url,
};

/// A provider implementing OpenAI-compatible `/responses` JSON and SSE protocols.
#[derive(Debug, Clone)]
pub struct OpenAiResponsesProvider {
    name: String,
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    credential_reload: Option<Arc<dyn CredentialReload>>,
}

impl OpenAiResponsesProvider {
    /// Construct a Responses provider after validating `base_url` against the SSRF policy.
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/responses") {
            base.to_owned()
        } else {
            format!("{base}/responses")
        };
        Ok(Self {
            name: name.into(),
            endpoint,
            allow_private,
            client: build_hardened_client()?,
            streaming_client: build_hardened_streaming_client()?,
            pool: Arc::new(pool),
            retry,
            credential_reload: None,
        })
    }

    /// Provider identifier supplied at construction time.
    pub fn provider_name(&self) -> &str {
        &self.name
    }

    /// Fully resolved Responses endpoint.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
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
        emitted_any_chunk: &AtomicBool,
    ) -> Result<ChatResponse, ProviderError> {
        let timing = ApiAttemptTiming::new(
            &self.name,
            model,
            body.get("stream").and_then(Value::as_bool) == Some(true),
        );
        let result = self
            .send_once_inner(
                model,
                body,
                credential,
                stream_tx,
                &timing,
                emitted_any_chunk,
            )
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
        emitted_any_chunk: &AtomicBool,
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
        let mut request = client.post(validated_url).json(body);
        if let Some(credential) = active_credential {
            request = request.bearer_auth(credential);
        }
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("OpenAI Responses request failed: {}", error.without_url()),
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
            parse_stream(
                model,
                response,
                stream_tx,
                active_credential,
                timing,
                emitted_any_chunk,
            )
            .await
        } else {
            let value =
                read_bounded_json(response, "OpenAI Responses", active_credential, timing).await?;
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
        let body = request_body(request)?;
        let mut attempt = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut rotated_credential = None;
        let mut slept_for_429_cooldown = false;
        let emitted_any_chunk = AtomicBool::new(false);
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let mut credential = rotated_credential
                .take()
                .or_else(|| self.pool.next_key_for_endpoint(&self.endpoint));
            if credential.is_none()
                && slept_for_429_cooldown
                && let Some(remaining) = self.pool.next_cooldown_remaining(&self.endpoint)
                && remaining <= Duration::from_millis(5)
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
                        &emitted_any_chunk,
                    ) => result,
                }
            } else {
                self.send_once(
                    &request.model,
                    &body,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                    &emitted_any_chunk,
                )
                .await
            };
            let Err(error) = result else {
                return result;
            };
            // A retry would splice attempt 2's deltas onto attempt 1's partial
            // output already delivered on the stream channel.
            if emitted_any_chunk.load(Ordering::SeqCst) {
                return Err(error);
            }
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
                        provider = %self.name,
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
                    if self
                        .pool
                        .should_rotate_first_429(key, &self.endpoint, error.retry_after())
                    {
                        self.pool
                            .mark_rate_limited(key, error.retry_after().unwrap_or(delay));
                    } else {
                        rotated_credential = credential.clone();
                    }
                } else {
                    self.pool.mark_rate_limited(key, delay);
                    slept_for_429_cooldown = true;
                }
            }
            tracing::warn!(
                provider = %self.name,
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
impl LlmProvider for OpenAiResponsesProvider {
    fn name(&self) -> &str {
        &self.name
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
            "OpenAI Responses does not support raw video parts; route video analysis through a video-capable provider"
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
        "OpenAI Responses does not support raw video parts; route video analysis through a video-capable provider"
            .to_owned(),
    ))
}

fn request_body(request: &ChatRequest) -> Result<Value, ProviderError> {
    let instructions = request
        .messages
        .iter()
        .filter(|message| message.role == Role::System && !message.content.trim().is_empty())
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(request.model));
    if !instructions.is_empty() {
        body.insert("instructions".to_owned(), json!(instructions));
    }
    body.insert("input".to_owned(), Value::Array(input_items(request)?));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    if let Some(max_tokens) = request.max_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(temperature) = request.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(effort) = normalized_reasoning_effort(request.reasoning_effort.as_deref()) {
        body.insert("reasoning".to_owned(), json!({"effort": effort}));
    }
    if !request.tools.is_empty() {
        body.insert(
            "tools".to_owned(),
            Value::Array(request.tools.iter().map(responses_tool).collect()),
        );
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    Ok(Value::Object(body))
}

fn input_items(request: &ChatRequest) -> Result<Vec<Value>, ProviderError> {
    let mut input = Vec::new();
    for message in &request.messages {
        reject_unsupported_videos(message)?;
        match message.role {
            Role::System => reject_unsupported_images(message)?,
            Role::User => {
                if message.images.is_empty() {
                    input.push(json!({"role": "user", "content": message.content}));
                } else {
                    input.push(json!({
                        "role": "user",
                        "content": Value::Array(user_content_parts(message)?),
                    }));
                }
            }
            Role::Assistant => {
                reject_unsupported_images(message)?;
                if !message.content.is_empty() || message.tool_calls.is_empty() {
                    input.push(json!({"role": "assistant", "content": message.content}));
                }
                input.extend(message.tool_calls.iter().map(function_call_item));
            }
            Role::Tool => {
                reject_unsupported_images(message)?;
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": message.tool_call_id.clone().unwrap_or_default(),
                    "output": message.content,
                }));
            }
        }
    }
    Ok(input)
}

fn user_content_parts(message: &Message) -> Result<Vec<Value>, ProviderError> {
    let mut parts =
        Vec::with_capacity(message.images.len() + usize::from(!message.content.is_empty()));
    if !message.content.is_empty() {
        parts.push(json!({"type": "input_text", "text": message.content}));
    }
    for image in &message.images {
        let detail = image_detail(image.detail.as_deref())?;
        image
            .validate()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        parts.push(json!({
            "type": "input_image",
            "image_url": format!(
                "data:{};base64,{}",
                image.media_type, image.data_base64
            ),
            "detail": detail,
        }));
    }
    Ok(parts)
}

/// Resolve the wire `detail` hint for an image, allowing only the values the
/// Responses API defines and defaulting to `auto`.
fn image_detail(detail: Option<&str>) -> Result<&'static str, ProviderError> {
    match detail {
        None | Some("auto") => Ok("auto"),
        Some("low") => Ok("low"),
        Some("high") => Ok("high"),
        Some(_) => Err(ProviderError::Http(
            "image detail must be 'auto', 'low', or 'high'".to_owned(),
        )),
    }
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
        "OpenAI Responses does not support images on {role} messages"
    )))
}

fn function_call_item(call: &ToolCall) -> Value {
    json!({
        "type": "function_call",
        "call_id": call.id,
        "name": call.name,
        "arguments": arguments_string(&call.arguments),
    })
}

fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}

fn responses_tool(tool: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    })
}

fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool { name } => json!({"type": "function", "name": name}),
    }
}

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    let status = value
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("completed");
    if status == "failed" {
        return Err(protocol_error(
            "OpenAI Responses request returned failed status",
            None,
        ));
    }
    let output = value
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("OpenAI Responses response has no output array", None))?;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for item in output {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => append_message_text(item, &mut content),
            Some("reasoning") => append_reasoning_text(item, &mut reasoning),
            Some("function_call") => {
                if tool_calls.len() >= MAX_PENDING_TOOL_CALLS {
                    return Err(ProviderError::Protocol(format!(
                        "OpenAI Responses response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
                    )));
                }
                tool_calls.push(function_call(item)?);
            }
            _ => {}
        }
    }
    let reasoning = (!reasoning.is_empty()).then_some(reasoning);
    let finish_reason = response_finish_reason(value, status, !tool_calls.is_empty());
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    Ok(ChatResponse {
        message: Message::assistant(content, reasoning, tool_calls),
        usage: parse_usage(value.get("usage")),
        finish_reason,
        model,
    })
}

fn append_message_text(item: &Value, content: &mut String) {
    let before = content.len();
    match item.get("content") {
        Some(Value::String(text)) => content.push_str(text),
        Some(Value::Array(blocks)) => {
            for block in blocks {
                if matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("output_text" | "text")
                ) && let Some(text) = block.get("text").and_then(Value::as_str)
                {
                    content.push_str(text);
                }
            }
        }
        _ => {}
    }
    if content.len() == before
        && let Some(text) = item.get("output_text").and_then(Value::as_str)
    {
        content.push_str(text);
    }
}

fn append_reasoning_text(item: &Value, reasoning: &mut String) {
    for key in ["summary", "content"] {
        let Some(blocks) = item.get(key).and_then(Value::as_array) else {
            continue;
        };
        for block in blocks {
            if matches!(
                block.get("type").and_then(Value::as_str),
                Some("summary_text" | "reasoning_text" | "text")
            ) && let Some(text) = block.get("text").and_then(Value::as_str)
            {
                reasoning.push_str(text);
            }
        }
    }
}

fn function_call(item: &Value) -> Result<ToolCall, ProviderError> {
    let id = item
        .get("call_id")
        .or_else(|| item.get("id"))
        .or_else(|| item.get("item_id"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    Ok(ToolCall {
        id,
        name,
        arguments: arguments_value(item.get("arguments"))?,
    })
}

fn arguments_value(arguments: Option<&Value>) -> Result<Value, ProviderError> {
    match arguments {
        None => Ok(json!({})),
        Some(Value::String(raw)) => parse_tool_arguments(raw),
        Some(value) if value.is_object() => Ok(value.clone()),
        Some(_) => Err(malformed_tool_arguments_error()),
    }
}

/// Parse a completed tool call's arguments, requiring a JSON object.
fn parse_tool_arguments(raw: &str) -> Result<Value, ProviderError> {
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    let value: Value = serde_json::from_str(raw).map_err(|_| malformed_tool_arguments_error())?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(malformed_tool_arguments_error())
    }
}

fn malformed_tool_arguments_error() -> ProviderError {
    ProviderError::Protocol("OpenAI Responses tool call arguments must be a JSON object".to_owned())
}

fn response_finish_reason(value: &Value, status: &str, has_tool_calls: bool) -> String {
    match status {
        "completed" if has_tool_calls => "tool_calls".to_owned(),
        "completed" => "stop".to_owned(),
        "incomplete" => {
            let reason = value
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str);
            if reason == Some("max_output_tokens") {
                "length".to_owned()
            } else {
                "incomplete".to_owned()
            }
        }
        other => other.to_owned(),
    }
}

fn parse_usage(usage: Option<&Value>) -> TokenUsage {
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
            .pointer("/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: 0,
        reasoning_tokens: usage
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

const MAX_ITEM_INDEX_ENTRIES: usize = MAX_PENDING_TOOL_CALLS * 2;

const MAX_EVENT_NAME_BYTES: usize = 128;

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

struct ResponsesStreamState {
    content: String,
    reasoning: String,
    pending: BTreeMap<usize, PendingToolCall>,
    item_indices: BTreeMap<String, usize>,
    output_index_slots: BTreeMap<usize, usize>,
    next_slot_index: usize,
    usage: TokenUsage,
    model: String,
    finish_reason: String,
    terminal: bool,
    incomplete: bool,
    terminal_message: Option<Message>,
}

impl ResponsesStreamState {
    fn new(default_model: &str) -> Self {
        Self {
            content: String::new(),
            reasoning: String::new(),
            pending: BTreeMap::new(),
            item_indices: BTreeMap::new(),
            output_index_slots: BTreeMap::new(),
            next_slot_index: 0,
            usage: TokenUsage::default(),
            model: default_model.to_owned(),
            finish_reason: String::new(),
            terminal: false,
            incomplete: false,
            terminal_message: None,
        }
    }

    fn resolve_tool_slot(
        &mut self,
        event: &Value,
        item: Option<&Value>,
        budget: &mut StreamBudget,
    ) -> Result<usize, ProviderError> {
        let event_item_id = event
            .get("item_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let item_id = item
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let known = event_item_id
            .and_then(|id| self.item_indices.get(id))
            .or_else(|| item_id.and_then(|id| self.item_indices.get(id)))
            .copied();
        let explicit = event
            .get("output_index")
            .and_then(Value::as_u64)
            .map(|index| {
                usize::try_from(index).map_err(|_| {
                    ProviderError::Protocol(
                        "OpenAI Responses output_index does not fit this platform".to_owned(),
                    )
                })
            })
            .transpose()?;
        let explicit_slot = explicit.and_then(|index| self.output_index_slots.get(&index).copied());
        let (slot, is_new_slot) = known
            .or(explicit_slot)
            .map_or((self.next_slot_index, true), |slot| (slot, false));
        budget.check_tool_call_count(self.pending.len(), !self.pending.contains_key(&slot))?;
        if is_new_slot && slot >= MAX_PENDING_TOOL_CALLS {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
            )));
        }
        let mut new_ids = Vec::with_capacity(2);
        for id in [event_item_id, item_id].into_iter().flatten() {
            if !self.item_indices.contains_key(id) && !new_ids.contains(&id) {
                new_ids.push(id);
            }
        }
        if self.item_indices.len().saturating_add(new_ids.len()) > MAX_ITEM_INDEX_ENTRIES {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_ITEM_INDEX_ENTRIES} tool call item IDs"
            )));
        }
        let new_output_index =
            explicit.filter(|index| !self.output_index_slots.contains_key(index));
        if new_output_index.is_some() && self.output_index_slots.len() >= MAX_ITEM_INDEX_ENTRIES {
            return Err(ProviderError::Protocol(format!(
                "OpenAI Responses stream exceeded maximum of {MAX_ITEM_INDEX_ENTRIES} tool call output indices"
            )));
        }
        let id_bytes = new_ids
            .iter()
            .fold(0_usize, |acc, id| acc.saturating_add(id.len()));
        budget.charge(id_bytes)?;
        if is_new_slot {
            self.next_slot_index = slot.saturating_add(1);
        }
        if let Some(out_index) = new_output_index {
            self.output_index_slots.insert(out_index, slot);
        }
        for id in new_ids {
            self.item_indices.insert(id.to_owned(), slot);
        }
        Ok(slot)
    }
}

struct StreamContext<'a> {
    sender: Option<&'a ChunkSender>,
    credential: Option<&'a str>,
    timing: &'a ApiAttemptTiming,
    budget: StreamBudget,
    emitted_any_chunk: &'a AtomicBool,
}

impl StreamContext<'_> {
    /// Deliver one chunk to the live caller, if any, and mark the attempt as
    /// having emitted output so `chat_inner` never retries it.
    async fn emit(&self, chunk: StreamChunk) -> Result<(), ProviderError> {
        if let Some(sender) = self.sender {
            send_stream_chunk(Some(sender), chunk).await?;
            self.emitted_any_chunk.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

async fn parse_stream(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    emitted_any_chunk: &AtomicBool,
) -> Result<ChatResponse, ProviderError> {
    parse_stream_with_limits(
        default_model,
        response,
        stream_tx,
        credential,
        timing,
        emitted_any_chunk,
        PROVIDER_STREAM_MAX_DURATION,
        MAX_SSE_LINES_PER_STREAM,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn parse_stream_with_limits(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    credential: Option<&str>,
    timing: &ApiAttemptTiming,
    emitted_any_chunk: &AtomicBool,
    max_duration: Duration,
    max_lines: usize,
) -> Result<ChatResponse, ProviderError> {
    let mut bytes = response.bytes_stream();
    let stream_deadline = tokio::time::Instant::now() + max_duration;
    let mut line_count = 0_usize;
    let mut buffer = Vec::<u8>::new();
    let mut cursor = 0_usize;
    let mut state = ResponsesStreamState::new(default_model);
    let mut context = StreamContext {
        sender: stream_tx.as_ref(),
        credential,
        timing,
        budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
        emitted_any_chunk,
    };
    let mut declared_event = None;
    while let Some(item) =
        next_sse_chunk_with_limits(&mut bytes, PROVIDER_STREAM_IDLE_TIMEOUT, stream_deadline)
            .await?
    {
        let incoming = item.map_err(|error| {
            transport_error(
                &format!("OpenAI Responses stream failed: {}", error.without_url()),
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
                    format!("OpenAI Responses stream was not UTF-8: {error}"),
                    credential,
                )
            })?;
            handle_stream_line(line, &mut declared_event, &mut state, &mut context).await?;
            if state.terminal {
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
        if state.terminal {
            break;
        }
    }
    if !state.terminal && !buffer[cursor..].is_empty() {
        charge_sse_line(&mut line_count, max_lines)?;
    }
    let trailing = std::str::from_utf8(&buffer[cursor..]).map_err(|error| {
        protocol_error(
            format!("OpenAI Responses stream was not UTF-8: {error}"),
            credential,
        )
    })?;
    if !state.terminal && !trailing.trim().is_empty() {
        handle_stream_line(
            trailing.trim(),
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await?;
    }
    if !state.terminal {
        return Err(ProviderError::Protocol(
            "provider SSE stream ended unexpectedly before terminal event".to_owned(),
        ));
    }
    finish_stream(state, context.sender).await
}

async fn handle_stream_line(
    line: &str,
    declared_event: &mut Option<String>,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    if line.is_empty() {
        // WHATWG SSE dispatches the buffered event on empty lines, clearing it.
        *declared_event = None;
        return Ok(());
    }
    if let Some(kind) = line.strip_prefix("event:") {
        let kind = kind.trim();
        if kind.len() <= MAX_EVENT_NAME_BYTES {
            *declared_event = Some(kind.to_owned());
        } else {
            *declared_event = None;
        }
        return Ok(());
    }
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(());
    }
    let mut event: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid OpenAI Responses SSE JSON: {error}"),
            context.credential,
        )
    })?;
    let declared_kind = declared_event.take();
    if event.get("type").is_none()
        && let Some(kind) = declared_kind
        && let Some(object) = event.as_object_mut()
    {
        object.insert("type".to_owned(), json!(kind));
    }
    handle_stream_event(&event, state, context).await
}

async fn handle_stream_event(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    match event.get("type").and_then(Value::as_str) {
        Some("response.output_text.delta") => {
            if let Some(text) = event.get("delta").and_then(Value::as_str) {
                append_stream_text(state, text, false, context).await?;
            }
        }
        Some("response.reasoning_summary_text.delta" | "response.reasoning_text.delta") => {
            if let Some(text) = event.get("delta").and_then(Value::as_str) {
                append_stream_text(state, text, true, context).await?;
            }
        }
        Some("response.output_item.added") => {
            if event.pointer("/item/type").and_then(Value::as_str) == Some("function_call") {
                handle_tool_added(event, state, context).await?;
            }
        }
        Some("response.function_call_arguments.delta") => {
            handle_tool_arguments(event, state, context).await?;
        }
        Some("response.completed" | "response.incomplete") => {
            finish_stream_event(event, state, context)?;
        }
        Some("response.failed" | "error") => {
            let detail = event
                .get("error")
                .or_else(|| event.pointer("/response/error"))
                .unwrap_or(event);
            return Err(protocol_error(detail.to_string(), context.credential));
        }
        _ => {}
    }
    Ok(())
}

async fn append_stream_text(
    state: &mut ResponsesStreamState,
    text: &str,
    is_reasoning: bool,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    if text.is_empty() {
        return Ok(());
    }
    context.budget.charge(text.len())?;
    let chunk = if is_reasoning {
        context.timing.first_output(FirstOutputKind::Reasoning);
        state.reasoning.push_str(text);
        StreamChunk::ReasoningDelta(text.to_owned())
    } else {
        context.timing.first_output(FirstOutputKind::Text);
        state.content.push_str(text);
        StreamChunk::TextDelta(text.to_owned())
    };
    context.emit(chunk).await?;
    Ok(())
}

async fn handle_tool_added(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(item) = event.get("item") else {
        return Ok(());
    };
    let index = state.resolve_tool_slot(event, Some(item), &mut context.budget)?;
    let id = item
        .get("call_id")
        .or_else(|| item.get("id"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let call = state.pending.entry(index).or_default();
    let replace_arguments = !arguments.is_empty() || call.arguments.is_empty();
    context.budget.replace(call.id.len(), id.len())?;
    context.budget.replace(call.name.len(), name.len())?;
    if replace_arguments {
        context
            .budget
            .replace(call.arguments.len(), arguments.len())?;
    }
    id.clone_into(&mut call.id);
    name.clone_into(&mut call.name);
    if replace_arguments {
        arguments.clone_into(&mut call.arguments);
    }
    if !id.is_empty() || !name.is_empty() || !arguments.is_empty() {
        context.timing.first_output(FirstOutputKind::Tool);
    }
    context
        .emit(StreamChunk::ToolCallDelta {
            index,
            id: (!id.is_empty()).then(|| id.to_owned()),
            name: (!name.is_empty()).then(|| name.to_owned()),
            arguments_delta: arguments.to_owned(),
        })
        .await?;
    Ok(())
}

async fn handle_tool_arguments(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let fragment = event
        .get("delta")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let index = state.resolve_tool_slot(event, None, &mut context.budget)?;
    context.budget.charge(fragment.len())?;
    state
        .pending
        .entry(index)
        .or_default()
        .arguments
        .push_str(fragment);
    if !fragment.is_empty() {
        context.timing.first_output(FirstOutputKind::Tool);
    }
    context
        .emit(StreamChunk::ToolCallDelta {
            index,
            id: None,
            name: None,
            arguments_delta: fragment.to_owned(),
        })
        .await?;
    Ok(())
}

fn finish_stream_event(
    event: &Value,
    state: &mut ResponsesStreamState,
    context: &mut StreamContext<'_>,
) -> Result<(), ProviderError> {
    let credential = context.credential;
    let response = event.get("response").ok_or_else(|| {
        protocol_error(
            "OpenAI Responses terminal event has no response object",
            credential,
        )
    })?;
    let default_status = if event.get("type").and_then(Value::as_str) == Some("response.incomplete")
    {
        "incomplete"
    } else {
        "completed"
    };
    let explicit_status = response.get("status").and_then(Value::as_str);
    let status = explicit_status.unwrap_or(default_status);
    if status == "failed" {
        let detail = response.get("error").map_or_else(
            || "OpenAI Responses stream returned failed status".to_owned(),
            Value::to_string,
        );
        return Err(protocol_error(detail, credential));
    }
    if response.get("output").and_then(Value::as_array).is_some() {
        let parsed = parse_response(&state.model, response)?;
        charge_terminal_output(state, &parsed, &mut context.budget)?;
        let has_tool_calls = !parsed.message.tool_calls.is_empty();
        state.terminal_message = Some(parsed.message);
        state.usage = parsed.usage;
        state.model = parsed.model;
        state.finish_reason = if explicit_status.is_some() {
            parsed.finish_reason
        } else {
            response_finish_reason(response, status, has_tool_calls)
        };
    } else {
        state.usage = parse_usage(response.get("usage"));
        if let Some(model) = response.get("model").and_then(Value::as_str) {
            model.clone_into(&mut state.model);
        }
        state.finish_reason =
            response_finish_reason(response, status, has_pending_tool_calls(&state.pending));
    }
    if has_pending_tool_calls(&state.pending) && state.finish_reason == "stop" {
        "tool_calls".clone_into(&mut state.finish_reason);
    }
    state.incomplete = status == "incomplete";
    state.terminal = true;
    Ok(())
}

/// Charge a terminal response snapshot against the stream budget, crediting
/// output already accumulated (and charged) through streamed deltas so the
/// same bytes are never charged twice.
fn charge_terminal_output(
    state: &ResponsesStreamState,
    parsed: &ChatResponse,
    budget: &mut StreamBudget,
) -> Result<(), ProviderError> {
    budget.charge(
        parsed
            .message
            .content
            .len()
            .saturating_sub(state.content.len()),
    )?;
    let reasoning_len = parsed.message.reasoning.as_deref().map_or(0, str::len);
    budget.charge(reasoning_len.saturating_sub(state.reasoning.len()))?;
    let credited = state
        .pending
        .values()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.len())
        })
        .fold(0_usize, usize::saturating_add);
    let terminal = parsed
        .message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    budget.charge(terminal.saturating_sub(credited))
}

async fn finish_stream(
    mut state: ResponsesStreamState,
    sender: Option<&ChunkSender>,
) -> Result<ChatResponse, ProviderError> {
    let tool_calls = finish_tool_calls(state.pending, state.incomplete)?;
    let mut message = state
        .terminal_message
        .take()
        .unwrap_or_else(|| Message::assistant(String::new(), None, Vec::<ToolCall>::new()));
    if !state.content.is_empty() {
        message.content = state.content;
    }
    if !state.reasoning.is_empty() {
        message.reasoning = Some(state.reasoning);
    }
    if !tool_calls.is_empty() {
        message.tool_calls = tool_calls;
    }
    if state.finish_reason.is_empty() {
        state
            .finish_reason
            .push_str(if message.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            });
    }
    send_stream_chunk(
        sender,
        StreamChunk::Done {
            finish_reason: state.finish_reason.clone(),
        },
    )
    .await?;
    Ok(ChatResponse {
        message,
        usage: state.usage,
        finish_reason: state.finish_reason,
        model: state.model,
    })
}

/// Whether any delta-assembled tool call carries a usable id or name; used to
/// compute `finish_reason` only after empty entries have been filtered.
fn has_pending_tool_calls(pending: &BTreeMap<usize, PendingToolCall>) -> bool {
    pending
        .values()
        .any(|call| !call.id.is_empty() || !call.name.is_empty())
}

/// Assemble final tool calls from streamed deltas. An incomplete stream may
/// have been cut mid-tool-call, so its pending entries are dropped instead of
/// emitted with unverifiable arguments.
fn finish_tool_calls(
    pending: BTreeMap<usize, PendingToolCall>,
    incomplete: bool,
) -> Result<Vec<ToolCall>, ProviderError> {
    if incomplete {
        return Ok(Vec::new());
    }
    pending
        .into_iter()
        .filter(|(_, call)| !call.id.is_empty() || !call.name.is_empty())
        .map(|(index, call)| {
            Ok(ToolCall {
                id: if call.id.is_empty() {
                    format!("call_{index}")
                } else {
                    call.id
                },
                name: call.name,
                arguments: parse_tool_arguments(&call.arguments)?,
            })
        })
        .collect()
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
    use std::time::Instant;

    use axum::{Router, extract::State, http::HeaderMap, response::IntoResponse, routing::post};
    use hermes_core::{ImageInput, VideoInput};
    use zeroize::Zeroizing;

    use crate::credential_reload::FileCredentialReload;
    use crate::pool::CredentialState;

    use super::*;

    const RESPONSES_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"status\":\"completed\",\"output\":[",
        "{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"ok\"}]}]}"
    );

    #[derive(Clone)]
    struct MockResponses {
        replies: Arc<Mutex<VecDeque<StatusCode>>>,
        requests: Arc<AtomicUsize>,
        keys: Arc<Mutex<Vec<String>>>,
    }

    async fn responses_handler(
        State(mock): State<MockResponses>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        mock.requests.fetch_add(1, Ordering::SeqCst);
        let key = headers
            .get("authorization")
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
            RESPONSES_BODY
        } else {
            "rejected"
        };
        (status, [("content-type", "application/json")], body)
    }

    async fn mock_responses(replies: Vec<StatusCode>) -> (MockResponses, String) {
        let mock = MockResponses {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::new(AtomicUsize::new(0)),
            keys: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/responses", post(responses_handler))
            .with_state(mock.clone());
        (mock, spawn_app(app).await)
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> OpenAiResponsesProvider {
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
        OpenAiResponsesProvider::new("openai-responses-test", base_url, true, pool, retry).unwrap()
    }

    async fn chat(provider: &OpenAiResponsesProvider) -> Result<ChatResponse, ProviderError> {
        provider.chat_inner(&request(false), None, None).await
    }

    #[derive(Debug)]
    struct RotatedCredential;

    #[async_trait::async_trait]
    impl CredentialReload for RotatedCredential {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new("key-2".to_owned())))
        }
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(256),
            temperature: None,
            stream,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        }
    }

    fn provider(base_url: &str) -> OpenAiResponsesProvider {
        OpenAiResponsesProvider::new(
            "openai-responses-test",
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

    async fn spawn_app(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}/v1")
    }

    async fn spawn_server(body: &'static str) -> String {
        let app = Router::new().route(
            "/v1/responses",
            post(move || async move { ([("content-type", "text/event-stream")], body) }),
        );
        spawn_app(app).await
    }

    fn stream_state_and_context<'a>(
        timing: &'a ApiAttemptTiming,
        emitted_any_chunk: &'a AtomicBool,
        max_budget_bytes: usize,
    ) -> (ResponsesStreamState, StreamContext<'a>) {
        (
            ResponsesStreamState::new("test-model"),
            StreamContext {
                sender: None,
                credential: None,
                timing,
                budget: StreamBudget::new(max_budget_bytes, MAX_PENDING_TOOL_CALLS),
                emitted_any_chunk,
            },
        )
    }

    async fn feed_lines(
        lines: &[&str],
        declared_event: &mut Option<String>,
        state: &mut ResponsesStreamState,
        context: &mut StreamContext<'_>,
    ) -> Result<(), ProviderError> {
        for line in lines {
            handle_stream_line(line, declared_event, state, context).await?;
        }
        Ok(())
    }

    #[test]
    fn request_body_translates_messages_controls_and_tools() {
        let mut req = request(false);
        req.messages = vec![
            Message::system("first"),
            Message::system(" "),
            Message::system("second"),
            Message::user("question"),
            Message::assistant(
                "checking",
                None,
                vec![ToolCall {
                    id: "call_1".to_owned(),
                    name: "lookup".to_owned(),
                    arguments: json!({"q": "rust"}),
                }],
            ),
            Message::tool_result("call_1", "lookup", "answer"),
        ];
        req.tools.push(ToolDefinition {
            name: "lookup".to_owned(),
            description: "Look up a value".to_owned(),
            parameters: json!({"type": "object"}),
        });
        req.reasoning_effort = Some(" XHIGH ".to_owned());
        req.tool_choice = Some(ToolChoice::Tool {
            name: "lookup".to_owned(),
        });
        req.temperature = Some(0.4);
        req.stream = true;
        let body = request_body(&req).unwrap();
        assert_eq!(body["instructions"], "first\n\nsecond");
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_output_tokens"], 256);
        assert_eq!(body["reasoning"], json!({"effort": "xhigh"}));
        assert_eq!(
            body["tool_choice"],
            json!({"type": "function", "name": "lookup"})
        );
        assert_eq!(body["tools"][0]["name"], "lookup");
        assert!(body["tools"][0].get("function").is_none());
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[0], json!({"role": "user", "content": "question"}));
        assert_eq!(
            input[1],
            json!({"role": "assistant", "content": "checking"})
        );
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["arguments"], "{\"q\":\"rust\"}");
        assert_eq!(input[3]["type"], "function_call_output");
        assert_eq!(input[3]["call_id"], "call_1");
        assert_eq!(input[3]["output"], "answer");

        for (choice, expected) in [
            (ToolChoice::Auto, json!("auto")),
            (ToolChoice::None, json!("none")),
            (ToolChoice::Required, json!("required")),
        ] {
            req.tool_choice = Some(choice);
            let body = request_body(&req).unwrap();
            assert_eq!(body["tool_choice"], expected);
        }
        req.tools.clear();
        req.stream = false;
        let body = request_body(&req).unwrap();
        assert!(body.get("tool_choice").is_none());
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn request_body_preserves_plain_user_message_wire_shape() {
        let body = request_body(&request(false)).unwrap();
        assert_eq!(body["input"], json!([{"role": "user", "content": "hello"}]));
    }

    #[test]
    fn request_body_serializes_user_images_as_responses_input_parts() {
        let image =
            ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", Some("high".to_owned()))
                .unwrap();
        let mut req = request(false);
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"],
            json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe"},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,iVBORw0KGgo=",
                        "detail": "high"
                    }
                ]
            }])
        );

        let image = ImageInput::from_bytes("image/jpeg", b"\xff\xd8\xff", None).unwrap();
        req.messages = vec![Message::with_images("", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["input"][0]["content"],
            json!([{
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,/9j/",
                "detail": "auto"
            }])
        );
    }

    #[test]
    fn request_body_rejects_invalid_user_images() {
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("base64")),
            "{error}"
        );

        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "/9j/".to_owned(),
                detail: None,
            }],
        )];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("magic bytes")),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_unknown_image_detail_values() {
        let image_with_detail = |detail: Option<&str>| {
            Message::with_images(
                "describe",
                vec![ImageInput {
                    media_type: "image/png".to_owned(),
                    data_base64: "iVBORw0KGgo=".to_owned(),
                    detail: detail.map(str::to_owned),
                }],
            )
        };

        let mut req = request(false);
        req.messages = vec![image_with_detail(Some("ultra"))];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("detail")),
            "{error}"
        );

        for (detail, expected) in [
            (Some("auto"), json!("auto")),
            (Some("low"), json!("low")),
            (Some("high"), json!("high")),
            (None, json!("auto")),
        ] {
            let mut req = request(false);
            req.messages = vec![image_with_detail(detail)];
            let body = request_body(&req).unwrap();
            assert_eq!(body["input"][0]["content"][1]["detail"], expected);
        }
    }

    #[test]
    fn request_body_rejects_raw_video_parts_on_every_role() {
        let video =
            VideoInput::from_bytes("video/mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")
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
        let error = reject_raw_video_parts(&req).unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Validation(ref text) if text.contains("raw video parts")),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_images_on_non_user_messages() {
        let image = ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        for (mut message, role) in [
            (Message::system("system"), "system"),
            (
                Message::assistant("assistant", None, Vec::new()),
                "assistant",
            ),
            (Message::tool_result("call_1", "lookup", "result"), "tool"),
        ] {
            message.images = vec![image.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(
                    &error,
                    ProviderError::Http(text)
                        if text.contains(role) && text.contains("does not support images")
                ),
                "{role}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn invalid_user_image_fails_closed_before_sending() {
        let (server, base_url) = mock_responses(vec![StatusCode::OK]).await;
        let provider = pool_provider(&base_url, &[]);
        let mut req = request(false);
        req.messages = vec![Message::with_images(
            "describe",
            vec![ImageInput {
                media_type: "image/png".to_owned(),
                data_base64: "not-base64".to_owned(),
                detail: None,
            }],
        )];
        let error = provider.chat_inner(&req, None, None).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(message) if message.contains("base64")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn constructor_appends_responses_without_duplicating_it() {
        let base = provider("https://example.com/v1/");
        assert_eq!(base.endpoint(), "https://example.com/v1/responses");
        let full = provider("https://example.com/v1/responses");
        assert_eq!(full.endpoint(), "https://example.com/v1/responses");
    }

    #[test]
    fn parse_response_extracts_text_reasoning_tools_usage_and_status() {
        let value = json!({
            "model": "response-model",
            "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "answer"},
                    {"type": "output_text", "text": "!"}
                ]},
                {"type": "reasoning", "summary": [
                    {"type": "summary_text", "text": "plan"}
                ], "content": [
                    {"type": "reasoning_text", "text": " more"}
                ]},
                {"type": "function_call", "call_id": "call_1", "name": "lookup",
                 "arguments": "{\"q\":\"rust\"}"}
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 8,
                "input_tokens_details": {"cached_tokens": 5},
                "output_tokens_details": {"reasoning_tokens": 3}
            }
        });
        let response = parse_response("fallback", &value).unwrap();
        assert_eq!(response.message.content, "answer!");
        assert_eq!(response.message.reasoning.as_deref(), Some("plan more"));
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(response.model, "response-model");
        assert_eq!(response.usage.input_tokens, 20);
        assert_eq!(response.usage.output_tokens, 8);
        assert_eq!(response.usage.cache_read_tokens, 5);
        assert_eq!(response.usage.reasoning_tokens, 3);

        let incomplete = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": []
        });
        assert_eq!(
            parse_response("fallback", &incomplete)
                .unwrap()
                .finish_reason,
            "length"
        );
    }

    #[test]
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let output = (0..count)
                .map(|index| {
                    json!({
                        "type": "function_call",
                        "call_id": format!("call_{index}"),
                        "name": "lookup",
                        "arguments": "{}"
                    })
                })
                .collect::<Vec<_>>();
            json!({"status": "completed", "output": output})
        };
        let ok = parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS)).unwrap();
        assert_eq!(ok.message.tool_calls.len(), MAX_PENDING_TOOL_CALLS);
        let error =
            parse_response("test-model", &make_response(MAX_PENDING_TOOL_CALLS + 1)).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Protocol(message) if message.contains("256 tool calls")),
            "{error}"
        );
    }

    #[test]
    fn parse_response_reads_output_text_only_when_content_yields_no_text() {
        for item in [
            json!({"type": "message", "output_text": "Hello", "content": [
                {"type": "output_text", "text": "Hello"}
            ]}),
            json!({"type": "message", "output_text": "Hello"}),
            json!({"type": "message", "output_text": "Hello", "content": []}),
        ] {
            let value = json!({"status": "completed", "output": [item]});
            assert_eq!(
                parse_response("test-model", &value)
                    .unwrap()
                    .message
                    .content,
                "Hello"
            );
        }
    }

    #[test]
    fn parse_response_rejects_malformed_tool_call_arguments() {
        let response_with = |arguments: Value| {
            json!({
                "status": "completed",
                "output": [
                    {"type": "function_call", "call_id": "call_1", "name": "lookup",
                     "arguments": arguments}
                ]
            })
        };
        for arguments in [json!("{\"q\":"), json!("[1, 2]")] {
            let error = parse_response("test-model", &response_with(arguments)).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("JSON object")),
                "{error}"
            );
        }
        for (arguments, expected) in [
            (json!("{\"q\":\"rust\"}"), json!({"q": "rust"})),
            (json!({"q": "rust"}), json!({"q": "rust"})),
            (json!(""), json!({})),
        ] {
            assert_eq!(
                parse_response("test-model", &response_with(arguments))
                    .unwrap()
                    .message
                    .tool_calls[0]
                    .arguments,
                expected
            );
        }
    }

    #[tokio::test]
    async fn streaming_deltas_and_tool_calls_assemble_until_completed() {
        let body = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"plan\"}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"{\\\"q\\\":\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"\\\"rust\\\"}\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"model\":\"response-model\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":7,\"output_tokens\":3}}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(32);
        let response = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.content, "Hello");
        assert_eq!(response.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(response.message.tool_calls.len(), 1);
        assert_eq!(response.message.tool_calls[0].id, "call_1");
        assert_eq!(response.message.tool_calls[0].name, "lookup");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.usage.input_tokens, 7);
        assert_eq!(response.usage.output_tokens, 3);
        assert_eq!(response.model, "response-model");

        let mut text = String::new();
        let mut reasoning = String::new();
        let mut arguments = String::new();
        let mut saw_done = false;
        while let Ok(chunk) = receiver.try_recv() {
            match chunk {
                StreamChunk::TextDelta(delta) => text.push_str(&delta),
                StreamChunk::ReasoningDelta(delta) => reasoning.push_str(&delta),
                StreamChunk::ToolCallDelta {
                    arguments_delta, ..
                } => arguments.push_str(&arguments_delta),
                StreamChunk::Done { .. } => saw_done = true,
                StreamChunk::Usage(_) => {}
            }
        }
        assert_eq!(text, "Hello");
        assert_eq!(reasoning, "plan");
        assert_eq!(arguments, "{\"q\":\"rust\"}");
        assert!(saw_done);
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
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            response,
            None,
            None,
            &timing,
            &AtomicBool::new(false),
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
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let error = parse_stream_with_limits(
            "test-model",
            test_response(stream),
            None,
            None,
            &timing,
            &AtomicBool::new(false),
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
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"first\"}\n\n".to_vec(),
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"second\"}\n\n".to_vec(),
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"third\"}\n\n".to_vec(),
        ]);
        let release_second = Arc::new(tokio::sync::Notify::new());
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
            let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
            parse_stream_with_limits(
                "test-model",
                test_response(stream),
                Some(sender),
                None,
                &timing,
                &AtomicBool::new(false),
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
    async fn streaming_rejects_abrupt_eof_without_terminal_event() {
        let body = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"truncated\"}\n\n";
        let provider = provider(&spawn_server(body).await);
        let (sender, _receiver) = tokio::sync::mpsc::channel(8);
        let error = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Protocol(message) if message.contains(
                "provider SSE stream ended unexpectedly before terminal event"
            )),
            "{error}"
        );
    }

    #[tokio::test]
    async fn streaming_caps_item_indices_and_charges_budget_before_insert() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        for index in 0..MAX_ITEM_INDEX_ENTRIES {
            let event = json!({
                "type": "response.function_call_arguments.delta",
                "item_id": format!("item_{index}"),
                "output_index": 0,
                "delta": ""
            });
            handle_stream_event(&event, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.item_indices.len(), MAX_ITEM_INDEX_ENTRIES);
        let overflow = json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "item_overflow",
            "output_index": 0,
            "delta": ""
        });
        let error = handle_stream_event(&overflow, &mut state, &mut context)
            .await
            .unwrap_err();
        assert!(matches!(error, ProviderError::Protocol(_)), "{error}");
        assert_eq!(state.item_indices.len(), MAX_ITEM_INDEX_ENTRIES);

        let (mut full_state, mut full_context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        for index in 0..MAX_PENDING_TOOL_CALLS {
            let event = json!({
                "type": "response.function_call_arguments.delta",
                "item_id": format!("call_{index}"),
                "delta": ""
            });
            handle_stream_event(&event, &mut full_state, &mut full_context)
                .await
                .unwrap();
        }
        let extra = json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "call_too_many",
            "delta": ""
        });
        assert!(
            handle_stream_event(&extra, &mut full_state, &mut full_context)
                .await
                .is_err()
        );
        assert!(!full_state.item_indices.contains_key("call_too_many"));

        let (mut tight_state, mut tight_context) = stream_state_and_context(&timing, &emitted, 8);
        let huge_id = json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "item_exceeding_budget",
            "delta": ""
        });
        let budget_err = handle_stream_event(&huge_id, &mut tight_state, &mut tight_context)
            .await
            .unwrap_err();
        assert!(
            matches!(budget_err, ProviderError::Protocol(_)),
            "{budget_err}"
        );
        assert_eq!(tight_state.item_indices.len(), 0);
    }

    #[tokio::test]
    async fn streaming_handles_out_of_order_tool_delta_and_usize_max_output_index() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let events = [
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "late_item",
                "delta": "{\"q\":"
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": usize::MAX,
                "item": {
                    "type": "function_call",
                    "id": "max_item",
                    "call_id": "call_max",
                    "name": "ping",
                    "arguments": "{}"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "late_item",
                    "call_id": "call_late",
                    "name": "lookup",
                    "arguments": ""
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "late_item",
                "output_index": 0,
                "delta": "\"rust\"}"
            }),
            json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": "anon_item",
                    "call_id": "call_anon",
                    "name": "status",
                    "arguments": "{\"ok\":true}"
                }
            }),
            json!({
                "type": "response.completed",
                "response": {"status": "completed", "output": []}
            }),
        ];
        for event in &events {
            handle_stream_event(event, &mut state, &mut context)
                .await
                .unwrap();
        }
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(response.finish_reason, "tool_calls");
        assert_eq!(response.message.tool_calls.len(), 3);
        assert_eq!(response.message.tool_calls[0].id, "call_late");
        assert_eq!(
            response.message.tool_calls[0].arguments,
            json!({"q": "rust"})
        );
        assert_eq!(response.message.tool_calls[1].id, "call_max");
        assert_eq!(response.message.tool_calls[2].id, "call_anon");
    }

    #[tokio::test]
    async fn terminal_snapshot_is_charged_against_stream_budget() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);

        // Snapshots that never streamed are charged in full: once for text,
        // once for tool call id, name, and arguments bytes.
        for (max_budget_bytes, snapshot) in [
            (
                8_usize,
                json!({
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [
                        {"type": "message", "content": [
                            {"type": "output_text", "text": "0123456789abcdef"}
                        ]}
                    ]}
                }),
            ),
            (
                4_usize,
                json!({
                    "type": "response.completed",
                    "response": {"status": "completed", "output": [
                        {"type": "function_call", "call_id": "call_1", "name": "lookup",
                         "arguments": "{\"query\":\"value\"}"}
                    ]}
                }),
            ),
        ] {
            let (mut state, mut context) =
                stream_state_and_context(&timing, &emitted, max_budget_bytes);
            let error = finish_stream_event(&snapshot, &mut state, &mut context).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Protocol(message) if message.contains("exceeded maximum size")),
                "{error}"
            );
        }

        // Text already charged through streamed deltas is not charged again.
        let (mut state, mut context) = stream_state_and_context(&timing, &emitted, 8);
        for delta in ["0123", "4567"] {
            handle_stream_event(
                &json!({"type": "response.output_text.delta", "delta": delta}),
                &mut state,
                &mut context,
            )
            .await
            .unwrap();
        }
        let terminal = json!({
            "type": "response.completed",
            "response": {"status": "completed", "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "01234567"}
                ]}
            ]}
        });
        finish_stream_event(&terminal, &mut state, &mut context).unwrap();
        assert!(state.terminal);
    }

    #[tokio::test]
    async fn declared_event_resets_on_empty_lines_and_rejects_oversized_names() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let mut declared_event = None;

        // An event: line aborted by an empty line must not leak into the next
        // type-less data event.
        feed_lines(
            &[
                "event: response.output_text.delta",
                "",
                "data: {\"delta\":\"Hello\"}",
            ],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(state.content, "");

        // A declared event still applies to the following data event.
        feed_lines(
            &[
                "event: response.output_text.delta",
                "data: {\"delta\":\"Hi\"}",
            ],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(state.content, "Hi");

        // An overly long event name is cleared instead of buffered.
        let oversized = format!("event: {}", "x".repeat(MAX_EVENT_NAME_BYTES + 1));
        feed_lines(
            &[oversized.as_str(), "data: {\"delta\":\"X\"}"],
            &mut declared_event,
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(declared_event, None);
        assert_eq!(state.content, "Hi");
    }

    #[tokio::test]
    async fn emitting_stream_chunks_marks_the_attempt_as_having_emitted() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let mut state = ResponsesStreamState::new("test-model");
        let mut context = StreamContext {
            sender: Some(&sender),
            credential: None,
            timing: &timing,
            budget: StreamBudget::new(MAX_SSE_ACCUMULATED_BYTES, MAX_PENDING_TOOL_CALLS),
            emitted_any_chunk: &emitted,
        };
        handle_stream_event(
            &json!({"type": "response.output_text.delta", "delta": "Hi"}),
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert_eq!(
            receiver.try_recv().unwrap(),
            StreamChunk::TextDelta("Hi".to_owned())
        );
        assert!(emitted.load(Ordering::SeqCst));

        // Without a live sender nothing is emitted, so the attempt stays retryable.
        let silent = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &silent, MAX_SSE_ACCUMULATED_BYTES);
        handle_stream_event(
            &json!({"type": "response.output_text.delta", "delta": "Hi"}),
            &mut state,
            &mut context,
        )
        .await
        .unwrap();
        assert!(!silent.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn streaming_incomplete_drops_partial_tool_calls() {
        let body = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"{\\\"q\\\":\"}\n\n",
            "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[]}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(32);
        let response = provider
            .complete(&request(true), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.tool_calls.len(), 0);
        assert_eq!(response.finish_reason, "length");

        let mut done_finish_reason = String::new();
        while let Ok(chunk) = receiver.try_recv() {
            if let StreamChunk::Done { finish_reason } = chunk {
                done_finish_reason = finish_reason;
            }
        }
        assert_eq!(done_finish_reason, "length");
    }

    #[tokio::test]
    async fn streaming_completed_tool_call_requires_json_object_arguments() {
        let body = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"item_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"output_index\":0,\"delta\":\"not-json\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
        );
        let provider = provider(&spawn_server(body).await);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Protocol(message) if message.contains("JSON object")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn streaming_finish_reason_never_claims_tool_calls_without_real_entries() {
        let timing = ApiAttemptTiming::new("openai-responses-test", "test-model", true);
        let emitted = AtomicBool::new(false);
        let (mut state, mut context) =
            stream_state_and_context(&timing, &emitted, MAX_SSE_ACCUMULATED_BYTES);
        let events = [
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "ghost_item",
                "delta": ""
            }),
            json!({
                "type": "response.completed",
                "response": {"status": "completed", "output": []}
            }),
        ];
        for event in &events {
            handle_stream_event(event, &mut state, &mut context)
                .await
                .unwrap();
        }
        assert_eq!(state.pending.len(), 1);
        let response = finish_stream(state, None).await.unwrap();
        assert_eq!(response.message.tool_calls.len(), 0);
        assert_eq!(response.finish_reason, "stop");
    }

    #[tokio::test]
    async fn complete_uses_request_stream_flag_and_rejects_failed_terminal_status() {
        let json_body = r#"{"model":"resp-json","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"plain"}]}]}"#;
        let provider_json = provider(&spawn_server(json_body).await);
        let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
        let response = provider_json
            .complete(&request(false), Some(sender))
            .await
            .unwrap();
        assert_eq!(response.message.content, "plain");
        assert!(receiver.try_recv().is_err());

        let failed_sse = "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"failed\",\"error\":{\"message\":\"boom\"}}}\n\n";
        let provider_failed = provider(&spawn_server(failed_sse).await);
        let error = provider_failed
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, hermes_core::HermesError::Provider(msg) if msg.contains("boom")),
            "{error}"
        );

        let trailing_garbage = concat!(
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"done\"}]}]}}\n",
            "data: {not-valid-json\n"
        );
        let provider_done = provider(&spawn_server(trailing_garbage).await);
        let done = provider_done.complete(&request(true), None).await.unwrap();
        assert_eq!(done.message.content, "done");
    }

    #[tokio::test]
    async fn static_pool_marks_rejected_keys_dead_and_skips_them() {
        const FIRST_KEY: &str = "key-1";
        const SECOND_KEY: &str = "key-2";

        let (server, base_url) = mock_responses(vec![
            StatusCode::UNAUTHORIZED,
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
        ])
        .await;
        let provider = pool_provider(&base_url, &[FIRST_KEY, SECOND_KEY]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );
        assert!(
            provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );
        let summary = provider.pool.summary();
        assert_eq!(summary.dead, 1);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);

        let response = chat(&provider).await.unwrap();
        assert_eq!(response.message.content, "ok");
        assert_eq!(
            provider.pool.state_of(1, Instant::now()),
            Some(CredentialState::Active)
        );

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 2);
        assert!(
            provider
                .pool
                .last_auth_error_of(1)
                .unwrap()
                .relogin_required
        );
        assert!(provider.pool.summary().relogin_required);

        let error = chat(&provider).await.unwrap_err();
        assert!(
            matches!(&error, ProviderError::Auth(message) if message.contains("re-login")),
            "{error}"
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 3);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0], format!("Bearer {FIRST_KEY}"));
        assert_eq!(keys[1], format!("Bearer {SECOND_KEY}"));
        assert_eq!(keys[2], format!("Bearer {SECOND_KEY}"));
    }

    #[tokio::test]
    async fn forbidden_static_credential_is_dead_without_relogin() {
        let (server, base_url) = mock_responses(vec![StatusCode::FORBIDDEN]).await;
        let provider = pool_provider(&base_url, &["key-1"]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );
        assert!(
            !provider
                .pool
                .last_auth_error_of(0)
                .unwrap()
                .relogin_required
        );
        assert_eq!(provider.pool.summary().dead, 1);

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
        let path = directory.path().join("openai-responses-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_responses(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );
        assert!(
            provider
                .pool
                .next_key_for_endpoint(provider.endpoint())
                .is_some()
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reloadable_pool_keeps_fresh_rejected_key_alive() {
        let (server, base_url) =
            mock_responses(vec![StatusCode::UNAUTHORIZED, StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1", "key-2"])
            .with_credential_reload(Arc::new(RotatedCredential));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );
        assert_eq!(
            provider.pool.state_of(1, Instant::now()),
            Some(CredentialState::Active)
        );
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
        let keys = server.keys.lock().unwrap();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0], "Bearer key-1");
        assert_eq!(keys[1], "Bearer key-2");
    }

    #[tokio::test]
    async fn non_auth_terminal_status_keeps_static_key_alive() {
        let (server, base_url) = mock_responses(vec![StatusCode::BAD_REQUEST]).await;
        let provider = pool_provider(&base_url, &["key-1"]);

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Http(_)), "{error}");
        assert_eq!(provider.pool.dead_count(), 0);
        assert_eq!(
            provider.pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );
        assert!(provider.pool.last_auth_error_of(0).is_none());
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }
}
