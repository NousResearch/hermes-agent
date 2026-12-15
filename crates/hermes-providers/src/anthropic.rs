//! Anthropic Messages API transport.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;
use hermes_core::{HermesResult, Message, Role, TokenUsage, ToolCall};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::{Client, StatusCode};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::build_hardened_client;
use crate::credential_reload::{
    CredentialReload, ensure_not_cancelled, reload_rotated_credential, sleep_or_cancel,
};
use crate::diagnostics::{ApiAttemptTiming, FirstOutputKind};
use crate::pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, RetryConfig, compute_backoff, is_retryable_status,
    retry_after_delay,
};
use crate::types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, ProviderError, StreamChunk,
};

/// Maximum buffered bytes permitted for one newline-delimited SSE frame.
const MAX_SSE_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// A provider implementing Anthropic's `/messages` JSON and SSE protocols.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    endpoint: String,
    client: Client,
    pool: Arc<CredentialPool>,
    retry: RetryConfig,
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
        let validated = SsrfPolicy::validate_url(base_url, allow_private)?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/messages") {
            base.to_owned()
        } else {
            format!("{base}/messages")
        };
        Ok(Self {
            endpoint,
            client: build_hardened_client()?,
            pool: Arc::new(pool),
            retry,
            credential_reload: None,
        })
    }

    /// Fully resolved Messages endpoint.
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
        let mut request = self
            .client
            .post(&self.endpoint)
            .header("anthropic-version", "2023-06-01")
            .json(body);
        if let Some(credential) = credential
            && !credential.is_empty()
        {
            request = request.header("x-api-key", credential);
        }
        let response = request
            .send()
            .await
            .map_err(|error| transport_error(&format!("Anthropic request failed: {error}")))?;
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
            let err_body = read_error_body(response, timing).await;
            return Err(status_error(status, &err_body, retry_after));
        }
        if body.get("stream").and_then(Value::as_bool) == Some(true) {
            parse_stream(model, response, stream_tx, timing).await
        } else {
            let value = response.json::<Value>().await.map_err(|error| {
                protocol_error(format!(
                    "invalid Anthropic JSON response: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?;
            timing.first_chunk();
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
        let body = request_body(request);
        let mut attempt = 0_usize;
        let mut immediate_401_retry_used = false;
        let mut rotated_credential = None;
        loop {
            ensure_not_cancelled(cancel.as_ref())?;
            let credential = rotated_credential
                .take()
                .or_else(|| self.pool.next_key_for_endpoint(&self.endpoint));
            let result = self
                .send_once(
                    &request.model,
                    &body,
                    credential.as_deref().map(String::as_str),
                    stream_tx.clone(),
                    immediate_401_retry_used,
                )
                .await;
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
                }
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

pub(crate) fn request_body(request: &ChatRequest) -> Value {
    let mut system_parts = Vec::new();
    let mut messages = Vec::<WireMessage>::new();
    for message in &request.messages {
        if message.role == Role::System {
            system_parts.push(message.content.as_str());
        } else {
            push_coalesced(&mut messages, message_body(message));
        }
    }
    let messages = messages
        .into_iter()
        .map(WireMessage::into_json)
        .collect::<Vec<_>>();

    let mut body = Map::new();
    body.insert("model".to_owned(), json!(request.model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), Value::Bool(request.stream));
    body.insert(
        "max_tokens".to_owned(),
        json!(request.max_tokens.unwrap_or(4_096)),
    );
    if let Some(temperature) = request.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if !system_parts.is_empty() {
        body.insert(
            "system".to_owned(),
            json!([{
                "type": "text",
                "text": system_parts.join("\n\n"),
                "cache_control": {"type": "ephemeral"},
            }]),
        );
    }
    if !request.tools.is_empty() {
        let tools = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        body.insert("tools".to_owned(), Value::Array(tools));
    }
    Value::Object(body)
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

fn message_body(message: &Message) -> WireMessage {
    match message.role {
        Role::User | Role::System => WireMessage {
            role: "user",
            content: WireContent::Text(message.content.clone()),
        },
        Role::Tool => {
            let mut result = Map::new();
            result.insert("type".to_owned(), json!("tool_result"));
            result.insert(
                "tool_use_id".to_owned(),
                json!(message.tool_call_id.clone().unwrap_or_default()),
            );
            result.insert("content".to_owned(), json!(message.content));
            WireMessage {
                role: "user",
                content: WireContent::Blocks(vec![Value::Object(result)]),
            }
        }
        Role::Assistant if message.tool_calls.is_empty() => WireMessage {
            role: "assistant",
            content: WireContent::Text(message.content.clone()),
        },
        Role::Assistant => {
            let mut content = Vec::new();
            if !message.content.is_empty() {
                content.push(text_block(&message.content));
            }
            content.extend(message.tool_calls.iter().map(|call| {
                json!({
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                })
            }));
            WireMessage {
                role: "assistant",
                content: WireContent::Blocks(content),
            }
        }
    }
}

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    let content = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| protocol_error("Anthropic response has no content array"))?;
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
            Some("thinking" | "redacted_thinking") => {
                if let Some(delta) = block.get("thinking").and_then(Value::as_str) {
                    reasoning.push_str(delta);
                }
            }
            Some("tool_use") => {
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

#[allow(clippy::too_many_lines, clippy::assigning_clones)]
async fn parse_stream(
    default_model: &str,
    response: reqwest::Response,
    stream_tx: Option<ChunkSender>,
    timing: &ApiAttemptTiming,
) -> Result<ChatResponse, ProviderError> {
    let mut bytes = response.bytes_stream();
    let mut buffer = Vec::<u8>::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut pending = BTreeMap::<u64, PendingToolCall>::new();
    let mut usage = TokenUsage::default();
    let mut stopped = false;

    while let Some(item) = bytes.next().await {
        let incoming = item.map_err(|error| {
            transport_error(&format!(
                "Anthropic stream failed: {}",
                Redactor::redact_text(&error.to_string(), None)
            ))
        })?;
        if !incoming.is_empty() {
            timing.first_chunk();
        }
        if buffer.len().saturating_add(incoming.len()) > MAX_SSE_BUFFER_BYTES {
            return Err(sse_buffer_limit_error());
        }
        buffer.extend_from_slice(&incoming);
        while let Some(newline) = buffer.iter().position(|byte| *byte == b'\n') {
            let mut line = buffer.drain(..=newline).collect::<Vec<_>>();
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = std::str::from_utf8(&line).map_err(|error| {
                protocol_error(format!("Anthropic stream was not UTF-8: {error}"))
            })?;
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                stopped = true;
                break;
            }
            let event: Value = serde_json::from_str(data).map_err(|error| {
                protocol_error(format!(
                    "invalid Anthropic SSE JSON: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?;
            match event.get("type").and_then(Value::as_str) {
                Some("message_start") => {
                    if let Some(initial) = event.pointer("/message/usage") {
                        usage = merge_usage(usage, parse_anthropic_usage(Some(initial)));
                    }
                    if let Some(reason) = event
                        .pointer("/message/stop_reason")
                        .and_then(Value::as_str)
                    {
                        timing.refusal_finish(reason);
                    }
                }
                Some("content_block_start") => {
                    let index = event.get("index").and_then(Value::as_u64).unwrap_or(0);
                    if let Some(block) = event.get("content_block") {
                        match block.get("type").and_then(Value::as_str) {
                            Some("tool_use") => {
                                timing.first_output(FirstOutputKind::Tool);
                                let call = pending.entry(index).or_default();
                                call.id = block
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned();
                                call.name = block
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned();
                                if let Some(input) = block.get("input")
                                    && input != &json!({})
                                {
                                    call.arguments = input.to_string();
                                }
                            }
                            Some("text") => {
                                if let Some(text) = block.get("text").and_then(Value::as_str)
                                    && !text.is_empty()
                                {
                                    content.push_str(text);
                                    emit_chunk(stream_tx.as_ref(), timing, text, None, false).await;
                                }
                            }
                            Some("thinking") => {
                                if let Some(text) = block.get("thinking").and_then(Value::as_str)
                                    && !text.is_empty()
                                {
                                    reasoning.push_str(text);
                                    emit_chunk(stream_tx.as_ref(), timing, "", Some(text), false)
                                        .await;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Some("content_block_delta") => {
                    let index = event.get("index").and_then(Value::as_u64).unwrap_or(0);
                    let Some(delta) = event.get("delta") else {
                        continue;
                    };
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                                content.push_str(text);
                                emit_chunk(stream_tx.as_ref(), timing, text, None, false).await;
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(text) = delta.get("thinking").and_then(Value::as_str) {
                                reasoning.push_str(text);
                                emit_chunk(stream_tx.as_ref(), timing, "", Some(text), false).await;
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(fragment) =
                                delta.get("partial_json").and_then(Value::as_str)
                            {
                                if !fragment.is_empty() {
                                    timing.first_output(FirstOutputKind::Tool);
                                }
                                pending
                                    .entry(index)
                                    .or_default()
                                    .arguments
                                    .push_str(fragment);
                            }
                        }
                        _ => {}
                    }
                }
                Some("message_delta") => {
                    if let Some(update) = event.get("usage") {
                        usage = merge_usage(usage, parse_anthropic_usage(Some(update)));
                    }
                    if let Some(reason) =
                        event.pointer("/delta/stop_reason").and_then(Value::as_str)
                    {
                        timing.refusal_finish(reason);
                    }
                }
                Some("message_stop") => {
                    stopped = true;
                    break;
                }
                Some("error") => {
                    let detail = event.get("error").unwrap_or(&event);
                    return Err(protocol_error(Redactor::redact_text(
                        &detail.to_string(),
                        None,
                    )));
                }
                _ => {}
            }
        }
        if stopped {
            break;
        }
    }

    if !stopped && !buffer.is_empty() {
        let trailing = std::str::from_utf8(&buffer)
            .map_err(|error| protocol_error(format!("Anthropic stream was not UTF-8: {error}")))?;
        if !trailing.trim().is_empty() && trailing.trim() != "data: [DONE]" {
            return Err(protocol_error(
                "Anthropic stream ended with a truncated event",
            ));
        }
    }

    emit_chunk(stream_tx.as_ref(), timing, "", None, true).await;
    let tool_calls = pending
        .into_iter()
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
        .collect();
    let reasoning_opt = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    Ok(ChatResponse {
        message: Message::assistant(content, reasoning_opt, tool_calls),
        usage,
        finish_reason: timing
            .refusal_reason()
            .unwrap_or_else(|| "end_turn".to_owned()),
        model: default_model.to_owned(),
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
) {
    if !delta.is_empty() {
        timing.first_output(FirstOutputKind::Text);
    }
    if reasoning.is_some_and(|text| !text.is_empty()) {
        timing.first_output(FirstOutputKind::Reasoning);
    }
    if let Some(sender) = sender {
        if !delta.is_empty() {
            let _ = sender.send(StreamChunk::TextDelta(delta.to_owned())).await;
        }
        if let Some(text) = reasoning
            && !text.is_empty()
        {
            let _ = sender
                .send(StreamChunk::ReasoningDelta(text.to_owned()))
                .await;
        }
        if done {
            let _ = sender
                .send(StreamChunk::Done {
                    finish_reason: timing
                        .refusal_reason()
                        .unwrap_or_else(|| "end_turn".to_owned()),
                })
                .await;
        }
    }
}

async fn read_error_body(response: reqwest::Response, timing: &ApiAttemptTiming) -> String {
    match response.text().await {
        Ok(body) => {
            if !body.is_empty() {
                timing.first_chunk();
            }
            let truncated = body.chars().take(8_192).collect::<String>();
            Redactor::redact_text(&truncated, None)
        }
        Err(error) => Redactor::redact_text(&error.to_string(), None),
    }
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

fn transport_error(message: &str) -> ProviderError {
    ProviderError::Http(Redactor::redact_text(message, None))
}

fn protocol_error(message: impl Into<String>) -> ProviderError {
    ProviderError::InvalidResponse(Redactor::redact_text(&message.into(), None))
}

fn sse_buffer_limit_error() -> ProviderError {
    ProviderError::Protocol("SSE stream frame exceeded maximum buffer size".to_owned())
}
