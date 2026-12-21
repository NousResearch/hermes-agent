//! OpenAI-compatible Chat Completions transport.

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
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderError, StreamChunk, ToolChoice,
    normalized_reasoning_effort,
};
use crate::{
    MAX_PENDING_TOOL_CALLS, MAX_SSE_ACCUMULATED_BYTES, MAX_SSE_BUFFER_BYTES,
    MAX_SSE_EVENT_ERROR_CHARS, MAX_SSE_LINES_PER_STREAM, PROVIDER_STREAM_IDLE_TIMEOUT,
    PROVIDER_STREAM_MAX_DURATION, StreamBudget, build_hardened_client,
    build_hardened_streaming_client, charge_sse_line, exhausted_pool_error,
    next_sse_chunk_with_limits, protocol_error, read_bounded_json, read_error_body,
    resolve_and_pin_provider_client, scrub_and_truncate, send_request_with_timeout,
    send_stream_chunk, transport_error, validate_provider_base_url,
};

/// A provider for OpenAI and APIs implementing OpenAI Chat Completions.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleProvider {
    name: String,
    endpoint: String,
    allow_private: bool,
    client: Client,
    streaming_client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
    credential_reload: Option<Arc<dyn CredentialReload>>,
}

impl OpenAiCompatibleProvider {
    /// Construct a provider after validating `base_url` against the SSRF policy.
    pub fn new(
        name: impl Into<String>,
        base_url: &str,
        allow_private: bool,
        pool: CredentialPool,
        retry: RetryConfig,
    ) -> HermesResult<Self> {
        let validated = validate_provider_base_url(base_url, allow_private, !pool.is_empty())?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/chat/completions") {
            base.to_owned()
        } else {
            format!("{base}/chat/completions")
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

    /// Fully resolved Chat Completions endpoint.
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
    ) -> Result<ChatResponse, ProviderError> {
        let timing = ApiAttemptTiming::new(
            &self.name,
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
        let mut request = client.post(validated_url).json(body);
        if let Some(credential) = active_credential {
            request = request.bearer_auth(credential);
        }
        let response = send_request_with_timeout(request, |error| {
            transport_error(
                &format!("{} request failed: {}", self.name, error.without_url()),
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
            let value = read_bounded_json(response, "OpenAI", active_credential, timing).await?;
            let parsed = parse_response(model, &value);
            if let Ok(response) = &parsed {
                timing.response_output(response);
            }
            if value
                .pointer("/choices/0/message/refusal")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty())
                || value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    == Some("content_filter")
            {
                timing.refusal_finish("refusal");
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
impl LlmProvider for OpenAiCompatibleProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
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
        self.chat_inner(req, stream_tx, Some(cancel))
            .await
            .map_err(Into::into)
    }
}

pub(crate) fn request_body(request: &ChatRequest) -> Result<Value, ProviderError> {
    let messages = request
        .messages
        .iter()
        .map(message_body)
        .collect::<Result<Vec<_>, _>>()?;
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(request.model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    if request.stream {
        body.insert("stream_options".to_owned(), json!({"include_usage": true}));
    }
    if let Some(temperature) = request.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(max_tokens) = request.max_tokens {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(effort) = normalized_reasoning_effort(request.reasoning_effort.as_deref()) {
        body.insert("reasoning_effort".to_owned(), json!(effort));
    }
    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect();
        body.insert("tools".to_owned(), Value::Array(tools));
        if let Some(choice) = request.tool_choice.as_ref() {
            body.insert("tool_choice".to_owned(), tool_choice_body(choice));
        }
    }
    Ok(Value::Object(body))
}

pub(crate) fn tool_choice_body(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool { name } => {
            json!({"type": "function", "function": {"name": name}})
        }
    }
}

fn wire_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn message_content(message: &Message) -> Result<Value, ProviderError> {
    if message.images.is_empty() && message.videos.is_empty() {
        return Ok(json!(message.content));
    }
    if message.role != Role::User {
        return Err(ProviderError::Http(format!(
            "OpenAI chat completions does not support images on {} messages",
            wire_role(message.role)
        )));
    }
    let mut blocks = Vec::with_capacity(message.images.len() + message.videos.len() + 1);
    blocks.push(json!({"type": "text", "text": message.content}));
    for image in &message.images {
        image
            .validate()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        let mut image_url = Map::new();
        image_url.insert(
            "url".to_owned(),
            json!(format!(
                "data:{};base64,{}",
                image.media_type, image.data_base64
            )),
        );
        if let Some(detail) = &image.detail {
            image_url.insert("detail".to_owned(), json!(detail));
        }
        blocks.push(json!({
            "type": "image_url",
            "image_url": Value::Object(image_url),
        }));
    }
    for video in &message.videos {
        video
            .validate()
            .map_err(|error| ProviderError::Http(error.to_string()))?;
        blocks.push(json!({
            "type": "video_url",
            "video_url": {
                "url": format!("data:{};base64,{}", video.media_type, video.data_base64),
            }
        }));
    }
    Ok(Value::Array(blocks))
}

fn message_body(message: &Message) -> Result<Value, ProviderError> {
    let role = wire_role(message.role);
    let mut value = Map::new();
    value.insert("role".to_owned(), json!(role));
    value.insert("content".to_owned(), message_content(message)?);
    if !message.tool_calls.is_empty() {
        let calls = message
            .tool_calls
            .iter()
            .map(|call| {
                Ok(json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": arguments_string(&call.arguments),
                    }
                }))
            })
            .collect::<Result<Vec<_>, ProviderError>>()?;
        value.insert("tool_calls".to_owned(), Value::Array(calls));
    }
    if message.role == Role::Tool {
        if let Some(id) = &message.tool_call_id {
            value.insert("tool_call_id".to_owned(), json!(id));
        }
        if let Some(name) = &message.name {
            value.insert("name".to_owned(), json!(name));
        }
    }
    Ok(Value::Object(value))
}

fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    }
}

#[derive(Debug, Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
}

// Vertex/Google OpenAI-compatible thought deltas flag `content` with
// `extra_content.google.thought: true` (or flat `extra_content.thought: true`).
fn is_google_thought_delta(obj: &Value) -> bool {
    let Some(extra) = obj.get("extra_content").and_then(Value::as_object) else {
        return false;
    };
    if let Some(google) = extra.get("google").and_then(Value::as_object) {
        return google.get("thought") == Some(&Value::Bool(true));
    }
    extra.get("thought") == Some(&Value::Bool(true))
}

fn route_google_thought(
    obj: &Value,
    content: String,
    reasoning: Option<String>,
) -> (String, Option<String>) {
    if !content.is_empty() && is_google_thought_delta(obj) {
        let mut combined = reasoning.unwrap_or_default();
        combined.push_str(&content);
        return (String::new(), Some(combined));
    }
    (content, reasoning)
}

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    let message = value
        .pointer("/choices/0/message")
        .ok_or_else(|| protocol_error("OpenAI response has no choices[0].message", None))?;
    let content = parse_content(message.get("content"));
    let reasoning = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|text| !text.is_empty());
    let (content, reasoning) = route_google_thought(message, content, reasoning);
    let mut pending = BTreeMap::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        if calls.len() > MAX_PENDING_TOOL_CALLS {
            return Err(ProviderError::Protocol(format!(
                "OpenAI response exceeded maximum of {MAX_PENDING_TOOL_CALLS} tool calls"
            )));
        }
        for (position, call) in calls.iter().enumerate() {
            accumulate_tool_call(&mut pending, position as u64, call, None)?;
        }
    }
    let finish_reason = if message
        .get("refusal")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
    {
        "refusal".to_owned()
    } else {
        value
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop")
            .to_owned()
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_owned();
    Ok(ChatResponse {
        message: Message::assistant(content, reasoning, finish_tool_calls(pending)),
        usage: parse_openai_usage(value.get("usage")),
        finish_reason,
        model,
    })
}

fn parse_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|block| {
                block
                    .get("text")
                    .and_then(Value::as_str)
                    .or_else(|| block.as_str())
            })
            .collect(),
        _ => String::new(),
    }
}

fn parse_openai_usage(usage: Option<&Value>) -> TokenUsage {
    let Some(usage) = usage else {
        return TokenUsage::default();
    };
    TokenUsage {
        input_tokens: usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        output_tokens: usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read_tokens: usage
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write_tokens: 0,
        reasoning_tokens: usage
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    }
}

#[derive(Default)]
struct OpenAiStreamState {
    content: String,
    reasoning: String,
    pending: BTreeMap<u64, PendingToolCall>,
    usage: TokenUsage,
    finished: bool,
    saw_terminal_event: bool,
}

struct OpenAiStreamContext<'a> {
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
    let mut state = OpenAiStreamState::default();
    let mut context = OpenAiStreamContext {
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
                &format!("OpenAI stream failed: {}", error.without_url()),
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
                protocol_error(format!("OpenAI stream was not UTF-8: {error}"), credential)
            })?;
            handle_stream_line(line, &mut state, &mut context).await?;
            if state.finished {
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
        if state.finished {
            break;
        }
    }
    if !state.finished && !buffer[cursor..].is_empty() {
        charge_sse_line(&mut line_count, max_lines)?;
        handle_trailing_line(&buffer[cursor..], &mut state, &context)?;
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
    state: &mut OpenAiStreamState,
    context: &mut OpenAiStreamContext<'_>,
) -> Result<(), ProviderError> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let data = data.trim();
    if data.is_empty() {
        return Ok(());
    }
    if data == "[DONE]" {
        state.finished = true;
        state.saw_terminal_event = true;
        return Ok(());
    }
    let value: Value = serde_json::from_str(data).map_err(|error| {
        protocol_error(
            format!("invalid OpenAI SSE JSON: {error}"),
            context.credential,
        )
    })?;
    if let Some(stream_usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        state.usage = parse_openai_usage(Some(stream_usage));
    }
    if let Some(error) = value.get("error") {
        return Err(protocol_error(error.to_string(), context.credential));
    }
    if value
        .pointer("/choices/0/finish_reason")
        .is_some_and(|reason| !reason.is_null())
    {
        state.saw_terminal_event = true;
    }
    let Some(delta) = value.pointer("/choices/0/delta") else {
        stamp_finish_reason(&value, context.timing);
        return Ok(());
    };
    let reasoning_delta = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|text| !text.is_empty());
    let (content_delta, reasoning_delta) =
        route_google_thought(delta, parse_content(delta.get("content")), reasoning_delta);
    if !content_delta.is_empty() {
        context.timing.first_output(FirstOutputKind::Text);
        context.budget.charge(content_delta.len())?;
        state.content.push_str(&content_delta);
        emit_chunk(context.sender, context.timing, &content_delta, None, false).await?;
    }
    if delta
        .get("refusal")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
    {
        context.timing.refusal_finish("refusal");
    }
    if let Some(text) = reasoning_delta.as_deref().filter(|text| !text.is_empty()) {
        context.timing.first_output(FirstOutputKind::Reasoning);
        context.budget.charge(text.len())?;
        state.reasoning.push_str(text);
        emit_chunk(context.sender, context.timing, "", Some(text), false).await?;
    }
    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
        if calls.iter().any(tool_call_delta_has_output) {
            context.timing.first_output(FirstOutputKind::Tool);
        }
        for (position, call) in calls.iter().enumerate() {
            let index = call
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(position as u64);
            accumulate_tool_call(&mut state.pending, index, call, Some(&mut context.budget))?;
        }
    }
    stamp_finish_reason(&value, context.timing);
    Ok(())
}

fn handle_trailing_line(
    trailing_bytes: &[u8],
    state: &mut OpenAiStreamState,
    context: &OpenAiStreamContext<'_>,
) -> Result<(), ProviderError> {
    let line = std::str::from_utf8(trailing_bytes)
        .map_err(|error| {
            protocol_error(
                format!("OpenAI stream was not UTF-8: {error}"),
                context.credential,
            )
        })?
        .trim();
    if let Some(data) = line.strip_prefix("data:") {
        let data = data.trim();
        if data == "[DONE]" {
            state.saw_terminal_event = true;
        } else if !data.is_empty() {
            let value: Value = serde_json::from_str(data).map_err(|error| {
                protocol_error(
                    format!("invalid trailing OpenAI SSE JSON: {error}"),
                    context.credential,
                )
            })?;
            return Err(ProviderError::InvalidResponse(format!(
                "OpenAI stream ended with an unprocessed event: {}",
                scrub_and_truncate(
                    &value.to_string(),
                    context.credential,
                    MAX_SSE_EVENT_ERROR_CHARS,
                )
            )));
        }
    }
    Ok(())
}

async fn finish_stream(
    default_model: &str,
    state: OpenAiStreamState,
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
) -> Result<ChatResponse, ProviderError> {
    emit_chunk(sender, timing, "", None, true).await?;
    let reasoning_opt = if state.reasoning.is_empty() {
        None
    } else {
        Some(state.reasoning)
    };
    Ok(ChatResponse {
        message: Message::assistant(
            state.content,
            reasoning_opt,
            finish_tool_calls(state.pending),
        ),
        usage: state.usage,
        finish_reason: timing.refusal_reason().unwrap_or_else(|| "stop".to_owned()),
        model: default_model.to_owned(),
    })
}

fn accumulate_tool_call(
    pending: &mut BTreeMap<u64, PendingToolCall>,
    index: u64,
    call: &Value,
    mut budget: Option<&mut StreamBudget>,
) -> Result<(), ProviderError> {
    if let Some(budget) = budget.as_deref() {
        budget.check_tool_call_count(pending.len(), !pending.contains_key(&index))?;
    }
    let builder = pending.entry(index).or_default();
    if let Some(id) = call.get("id").and_then(Value::as_str)
        && !id.is_empty()
    {
        if let Some(budget) = budget.as_deref_mut() {
            budget.replace(builder.id.len(), id.len())?;
        }
        id.clone_into(&mut builder.id);
    }
    let function = call.get("function").unwrap_or(call);
    if let Some(name) = function.get("name").and_then(Value::as_str) {
        if let Some(budget) = budget.as_deref_mut() {
            budget.charge(name.len())?;
        }
        builder.name.push_str(name);
    }
    if let Some(arguments) = function.get("arguments") {
        match arguments {
            Value::String(fragment) => {
                if let Some(budget) = budget.as_deref_mut() {
                    budget.charge(fragment.len())?;
                }
                builder.arguments.push_str(fragment);
            }
            Value::Null => {}
            complete => {
                if builder.arguments.is_empty() {
                    let serialized = complete.to_string();
                    if let Some(budget) = budget {
                        budget.charge(serialized.len())?;
                    }
                    builder.arguments = serialized;
                }
            }
        }
    }
    Ok(())
}

fn finish_tool_calls(pending: BTreeMap<u64, PendingToolCall>) -> Vec<ToolCall> {
    pending
        .into_iter()
        .filter(|(_, call)| !call.id.is_empty() || !call.name.is_empty())
        .map(|(index, call)| ToolCall {
            id: if call.id.is_empty() {
                format!("call_{index}")
            } else {
                call.id
            },
            name: call.name,
            arguments: if call.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&call.arguments).unwrap_or(Value::String(call.arguments))
            },
        })
        .collect()
}

async fn emit_chunk(
    sender: Option<&ChunkSender>,
    timing: &ApiAttemptTiming,
    delta: &str,
    reasoning: Option<&str>,
    done: bool,
) -> Result<(), ProviderError> {
    if !delta.is_empty() {
        send_stream_chunk(sender, StreamChunk::TextDelta(delta.to_owned())).await?;
    }
    if let Some(text) = reasoning
        && !text.is_empty()
    {
        send_stream_chunk(sender, StreamChunk::ReasoningDelta(text.to_owned())).await?;
    }
    if done {
        send_stream_chunk(
            sender,
            StreamChunk::Done {
                finish_reason: timing.refusal_reason().unwrap_or_else(|| "stop".to_owned()),
            },
        )
        .await?;
    }
    Ok(())
}

fn stamp_finish_reason(value: &Value, timing: &ApiAttemptTiming) {
    if let Some(reason) = value
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
    {
        timing.refusal_finish(reason);
    }
}

fn tool_call_delta_has_output(call: &Value) -> bool {
    let non_empty_str = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    };
    non_empty_str(call.get("id"))
        || non_empty_str(call.pointer("/function/name"))
        || non_empty_str(call.pointer("/function/arguments"))
        || non_empty_str(call.get("name"))
        || non_empty_str(call.get("arguments"))
}

pub(crate) fn status_error(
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

pub(crate) fn provider_status(error: &ProviderError) -> Option<StatusCode> {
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

#[allow(dead_code)]
fn _timeout_constructible(_: Duration) -> Option<HermesError> {
    None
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

    const CHAT_COMPLETION_BODY: &str = concat!(
        "{\"model\":\"test-model\",\"choices\":[",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
        "\"finish_reason\":\"stop\"}]}"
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
            CHAT_COMPLETION_BODY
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
            .route("/v1/chat/completions", post(pool_handler))
            .with_state(mock.clone());
        (mock, spawn_server(app).await)
    }

    fn pool_provider(base_url: &str, keys: &[&str]) -> OpenAiCompatibleProvider {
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
        OpenAiCompatibleProvider::new("openai-test", base_url, true, pool, retry).unwrap()
    }

    async fn chat(provider: &OpenAiCompatibleProvider) -> Result<ChatResponse, ProviderError> {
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

    fn provider(base_url: &str) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            "openai-test",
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
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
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
        let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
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
            b"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"second\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"third\"}}]}\n\n".to_vec(),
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
            let timing = ApiAttemptTiming::new("openai-test", "test-model", true);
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
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"truncated\"}}]}\n\n";
        let app = Router::new().route(
            "/v1/chat/completions",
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
            "/v1/chat/completions",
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
    fn parse_response_enforces_max_pending_tool_calls() {
        let make_response = |count: usize| {
            let calls: Vec<Value> = (0..count)
                .map(|idx| {
                    json!({
                        "id": format!("call_{idx}"),
                        "type": "function",
                        "function": { "name": "lookup", "arguments": "{}" },
                    })
                })
                .collect();
            json!({
                "model": "test-model",
                "choices": [{
                    "message": { "role": "assistant", "content": "", "tool_calls": calls },
                    "finish_reason": "tool_calls",
                }],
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
    fn request_body_serializes_multimodal_content_and_preserves_plain_text() {
        let mut req = request(false);
        let plain = request_body(&req).unwrap();
        assert_eq!(plain["messages"][0]["content"], json!("hello"));

        let image = hermes_core::ImageInput::from_bytes(
            "image/png",
            b"\x89PNG\r\n\x1a\n",
            Some("high".to_owned()),
        )
        .unwrap();
        req.messages = vec![Message::with_images("describe", vec![image])];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgo=",
                        "detail": "high"
                    }
                }
            ])
        );
    }

    #[test]
    fn request_body_serializes_videos_as_video_url_parts() {
        let mut req = request(false);
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        let expected_video_url = format!("data:video/mp4;base64,{}", video.data_base64);
        let mut message = Message::with_images("describe", vec![image]);
        message.videos = vec![video];
        req.messages = vec![message];
        let body = request_body(&req).unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type": "text", "text": "describe"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}
                },
                {
                    "type": "video_url",
                    "video_url": {
                        "url": expected_video_url
                    }
                }
            ])
        );
    }

    #[test]
    fn request_body_rejects_invalid_videos_on_user_messages() {
        let mut req = request(false);
        let video = hermes_core::VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: "not*base64".to_owned(),
        };
        req.messages = vec![Message::with_videos("describe", vec![video])];
        let error = request_body(&req).unwrap_err();
        assert!(
            matches!(&error, ProviderError::Http(text) if text.contains("base64")),
            "{error}"
        );
    }

    #[test]
    fn request_body_rejects_videos_on_non_user_messages() {
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        for (mut message, role) in [
            (Message::system("system"), "system"),
            (
                Message::assistant("assistant", None, Vec::new()),
                "assistant",
            ),
            (Message::tool_result("call_1", "lookup", "result"), "tool"),
        ] {
            message.videos = vec![video.clone()];
            let mut req = request(false);
            req.messages = vec![message];
            let error = request_body(&req).unwrap_err();
            assert!(
                matches!(&error, ProviderError::Http(text) if text.contains(role)),
                "{role}: {error}"
            );
        }
    }

    #[test]
    fn request_body_rejects_images_on_non_user_messages() {
        let image =
            hermes_core::ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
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

    #[test]
    fn request_body_normalizes_reasoning_effort_and_omits_invalid_values() {
        let mut req = request(false);
        req.reasoning_effort = Some(" \tHiGh\n".to_owned());
        let body = request_body(&req).unwrap();
        assert_eq!(body["reasoning_effort"], "high");

        for invalid in ["", " \t\n", "héllo"] {
            req.reasoning_effort = Some(invalid.to_owned());
            let body = request_body(&req).unwrap();
            assert!(body.get("reasoning_effort").is_none());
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
            (ToolChoice::Auto, json!("auto")),
            (ToolChoice::None, json!("none")),
            (ToolChoice::Required, json!("required")),
            (
                ToolChoice::Tool {
                    name: "lookup".to_owned(),
                },
                json!({"type": "function", "function": {"name": "lookup"}}),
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
        assert_eq!(keys[0], format!("Bearer {FIRST_KEY}"));
        assert_eq!(keys[1], format!("Bearer {SECOND_KEY}"));
        assert_eq!(keys[2], format!("Bearer {SECOND_KEY}"));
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
        let path = directory.path().join("openai-key");
        std::fs::write(&path, "key-1").unwrap();
        let (server, base_url) = mock_pool(vec![StatusCode::UNAUTHORIZED]).await;
        let provider = pool_provider(&base_url, &["key-1"]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
        ));

        let error = chat(&provider).await.unwrap_err();
        assert!(matches!(&error, ProviderError::Auth(_)), "{error}");
        assert_eq!(provider.pool.summary().dead, 0);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }
}
