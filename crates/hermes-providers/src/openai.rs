//! OpenAI-compatible Chat Completions transport.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use hermes_core::{HermesError, HermesResult, Message, Role, TokenUsage, ToolCall};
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

/// A provider for OpenAI and APIs implementing OpenAI Chat Completions.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleProvider {
    name: String,
    endpoint: String,
    client: Client,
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
        let validated = SsrfPolicy::validate_url(base_url, allow_private)?;
        let base = validated.as_str().trim_end_matches('/');
        let endpoint = if base.ends_with("/chat/completions") {
            base.to_owned()
        } else {
            format!("{base}/chat/completions")
        };
        Ok(Self {
            name: name.into(),
            endpoint,
            client: build_hardened_client()?,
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
        let mut request = self.client.post(&self.endpoint).json(body);
        if let Some(credential) = credential
            && !credential.is_empty()
        {
            request = request.bearer_auth(credential);
        }
        let response = request
            .send()
            .await
            .map_err(|error| transport_error(&format!("{} request failed: {error}", self.name)))?;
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
                    "invalid OpenAI JSON response: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?;
            timing.first_chunk();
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
                        provider = %self.name,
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
    }
    Ok(Value::Object(body))
}

fn message_body(message: &Message) -> Result<Value, ProviderError> {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut value = Map::new();
    value.insert("role".to_owned(), json!(role));
    value.insert("content".to_owned(), json!(message.content));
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

fn parse_response(default_model: &str, value: &Value) -> Result<ChatResponse, ProviderError> {
    let message = value
        .pointer("/choices/0/message")
        .ok_or_else(|| protocol_error("OpenAI response has no choices[0].message"))?;
    let content = parse_content(message.get("content"));
    let reasoning = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .filter(|text| !text.is_empty());
    let mut pending = BTreeMap::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for (position, call) in calls.iter().enumerate() {
            accumulate_tool_call(&mut pending, position as u64, call);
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
    let mut pending = BTreeMap::new();
    let mut usage = TokenUsage::default();
    let mut finished = false;

    while let Some(item) = bytes.next().await {
        let incoming = item.map_err(|error| {
            transport_error(&format!(
                "OpenAI stream failed: {}",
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
            let line = std::str::from_utf8(&line)
                .map_err(|error| protocol_error(format!("OpenAI stream was not UTF-8: {error}")))?;
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                finished = true;
                break;
            }
            let value: Value = serde_json::from_str(data).map_err(|error| {
                protocol_error(format!(
                    "invalid OpenAI SSE JSON: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?;
            if let Some(stream_usage) = value.get("usage").filter(|usage| !usage.is_null()) {
                usage = parse_openai_usage(Some(stream_usage));
            }
            if let Some(error) = value.get("error") {
                return Err(protocol_error(redacted_json(error)));
            }
            let Some(delta) = value.pointer("/choices/0/delta") else {
                stamp_finish_reason(&value, timing);
                continue;
            };
            if let Some(text) = delta.get("content").and_then(Value::as_str)
                && !text.is_empty()
            {
                timing.first_output(FirstOutputKind::Text);
                content.push_str(text);
                emit_chunk(stream_tx.as_ref(), timing, text, None, false).await;
            }
            if delta
                .get("refusal")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.is_empty())
            {
                timing.refusal_finish("refusal");
            }
            let reasoning_delta = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str);
            if let Some(text) = reasoning_delta
                && !text.is_empty()
            {
                timing.first_output(FirstOutputKind::Reasoning);
                reasoning.push_str(text);
                emit_chunk(stream_tx.as_ref(), timing, "", Some(text), false).await;
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                if calls.iter().any(tool_call_delta_has_output) {
                    timing.first_output(FirstOutputKind::Tool);
                }
                for (position, call) in calls.iter().enumerate() {
                    let index = call
                        .get("index")
                        .and_then(Value::as_u64)
                        .unwrap_or(position as u64);
                    accumulate_tool_call(&mut pending, index, call);
                }
            }
            stamp_finish_reason(&value, timing);
        }
        if finished {
            break;
        }
    }

    if !finished && !buffer.is_empty() {
        let line = std::str::from_utf8(&buffer)
            .map_err(|error| protocol_error(format!("OpenAI stream was not UTF-8: {error}")))?
            .trim();
        if let Some(data) = line.strip_prefix("data:") {
            let data = data.trim();
            if !data.is_empty() && data != "[DONE]" {
                let value: Value = serde_json::from_str(data).map_err(|error| {
                    protocol_error(format!("invalid trailing OpenAI SSE JSON: {error}"))
                })?;
                return Err(protocol_error(format!(
                    "OpenAI stream ended with an unprocessed event: {}",
                    redacted_json(&value)
                )));
            }
        }
    }

    emit_chunk(stream_tx.as_ref(), timing, "", None, true).await;
    let reasoning_opt = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    Ok(ChatResponse {
        message: Message::assistant(content, reasoning_opt, finish_tool_calls(pending)),
        usage,
        finish_reason: timing.refusal_reason().unwrap_or_else(|| "stop".to_owned()),
        model: default_model.to_owned(),
    })
}

fn accumulate_tool_call(pending: &mut BTreeMap<u64, PendingToolCall>, index: u64, call: &Value) {
    let builder = pending.entry(index).or_default();
    if let Some(id) = call.get("id").and_then(Value::as_str)
        && !id.is_empty()
    {
        id.clone_into(&mut builder.id);
    }
    let function = call.get("function").unwrap_or(call);
    if let Some(name) = function.get("name").and_then(Value::as_str) {
        builder.name.push_str(name);
    }
    if let Some(arguments) = function.get("arguments") {
        match arguments {
            Value::String(fragment) => builder.arguments.push_str(fragment),
            Value::Null => {}
            complete => {
                if builder.arguments.is_empty() {
                    builder.arguments = complete.to_string();
                }
            }
        }
    }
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
) {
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
                    finish_reason: timing.refusal_reason().unwrap_or_else(|| "stop".to_owned()),
                })
                .await;
        }
    }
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

fn redacted_json(value: &Value) -> String {
    Redactor::redact_text(&value.to_string(), None)
}

#[allow(dead_code)]
fn _timeout_constructible(_: Duration) -> Option<HermesError> {
    None
}
