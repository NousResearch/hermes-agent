//! Agent Client Protocol (ACP) transport.
//!
//! ACP uses one JSON-RPC 2.0 object per line. Prompt execution happens in a
//! separate task, which keeps the reader available for `session/cancel` while a
//! model turn is running. No process-global stdin, stdout, or sockets are used,
//! so the transport can be exercised with `tokio::io::duplex`.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, HermesError, HermesResult, SecretScope, SessionId};
use hermes_security::Redactor;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufWriter};
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use crate::server::{
    GatewayAgent, TurnControls, cancel_session, redact_json_value, run_controlled_turn_prebooked,
};
use crate::stream::ReplySegmentTracker;

/// Maximum bytes buffered for a single newline-delimited ACP JSON-RPC frame (1 MiB).
const MAX_ACP_LINE_BYTES: usize = 1024 * 1024;
/// Maximum concatenated UTF-8 bytes accepted for one `session/prompt` request (256 KiB).
const MAX_ACP_PROMPT_BYTES: usize = 256 * 1024;
/// Maximum number of sessions created on a single ACP connection.
const MAX_ACP_SESSIONS: usize = 128;
/// Bounded capacity of the outgoing ACP JSON-RPC writer channel.
const ACP_OUTGOING_CHANNEL_CAPACITY: usize = 256;
/// Maximum time an ACP prompt task or writer waits on a stalled output stream.
const ACP_SEND_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum time waited for active-session cancellation tasks on EOF/error teardown.
const ACP_EOF_CANCEL_TIMEOUT: Duration = Duration::from_secs(2);

/// Serve Agent Client Protocol JSON-RPC over arbitrary asynchronous I/O.
///
/// Supported methods are `initialize`, `session/new`, `session/prompt`, and
/// `session/cancel`. Assistant text is emitted as `session/update`
/// notifications carrying `agent_message_chunk` updates. Invalid JSON receives
/// a JSON-RPC parse-error response, and EOF closes the transport cleanly.
///
/// # Errors
///
/// Returns an error when the underlying reader or writer fails.
pub async fn serve_acp_io<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<AIAgent>,
) -> HermesResult<()> {
    serve_acp_io_with_secrets(reader, writer, agent, None).await
}

/// Serve Agent Client Protocol JSON-RPC over arbitrary asynchronous I/O with an
/// explicit [`SecretScope`] used to scrub configured secrets from error frames.
///
/// # Errors
///
/// Returns an error when the underlying reader or writer fails.
pub async fn serve_acp_io_with_secrets<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<AIAgent>,
    secrets: Option<Arc<SecretScope>>,
) -> HermesResult<()> {
    serve_acp_io_inner(reader, writer, agent, secrets).await
}

/// Internal transport entry point which allows a deterministic test agent.
#[cfg(test)]
pub(crate) async fn serve_acp_io_with_agent<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<dyn GatewayAgent>,
) -> HermesResult<()> {
    serve_acp_io_inner(reader, writer, agent, None).await
}

async fn serve_acp_io_inner<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    mut reader: R,
    writer: W,
    agent: Arc<dyn GatewayAgent>,
    secrets: Option<Arc<SecretScope>>,
) -> HermesResult<()> {
    let mut line_buf = Vec::new();
    let mut writer = BufWriter::new(writer);
    let (outgoing_tx, mut outgoing_rx) = mpsc::channel::<Value>(ACP_OUTGOING_CHANNEL_CAPACITY);
    let sessions = Arc::new(Mutex::new(HashSet::<SessionId>::new()));
    let active_sessions: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
    let controls = Arc::new(TurnControls::default());
    let mut tasks = JoinSet::new();
    let mut initialized = false;
    let mut loop_error: Option<HermesError> = None;

    loop {
        tokio::select! {
            line = read_bounded_line(&mut reader, &mut line_buf, MAX_ACP_LINE_BYTES) => {
                let line = match line {
                    Ok(BoundedLine::Line(line)) => line,
                    Ok(BoundedLine::TooLong) => {
                        let response = rpc_error(
                            Value::Null,
                            -32600,
                            "Invalid Request",
                            Some(json!(format!(
                                "ACP frame exceeds maximum size of {MAX_ACP_LINE_BYTES} bytes"
                            ))),
                            secrets.as_deref(),
                        );
                        let _ = write_json_line(&mut writer, &response).await;
                        break;
                    }
                    Ok(BoundedLine::Eof) => break,
                    Err(error) => {
                        loop_error = Some(error);
                        break;
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                let response = match serde_json::from_str::<Value>(&line) {
                    Ok(value) => handle_request(
                        &value,
                        &agent,
                        &sessions,
                        &active_sessions,
                        &controls,
                        &outgoing_tx,
                        secrets.as_ref(),
                        &mut tasks,
                        &mut initialized,
                    )
                    .await,
                    Err(error) => Some(rpc_error(
                        Value::Null,
                        -32700,
                        "Parse error",
                        Some(json!(error.to_string())),
                        secrets.as_deref(),
                    )),
                };
                if let Some(response) = response
                    && let Err(error) = write_json_line(&mut writer, &response).await
                {
                    loop_error = Some(error);
                    break;
                }
            }
            outgoing = outgoing_rx.recv() => {
                if let Some(outgoing) = outgoing
                    && let Err(error) = write_json_line(&mut writer, &outgoing).await
                {
                    loop_error = Some(error);
                    break;
                }
            }
            completed = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(error)) = completed
                    && !error.is_cancelled()
                {
                    tracing::warn!(%error, "ACP prompt task failed");
                }
            }
        }
    }

    // Snapshot active sessions before dropping `outgoing_rx` so a prompt task
    // waking on `SendError` cannot drop its guard and hide an in-flight turn.
    let pending = drain_active_sessions(&active_sessions);
    drop(outgoing_rx);
    cancel_active_sessions_on_shutdown(&agent, &controls, pending).await;
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    if let Some(error) = loop_error {
        let _ = tokio::time::timeout(ACP_SEND_TIMEOUT, writer.shutdown()).await;
        return Err(error);
    }
    match tokio::time::timeout(ACP_SEND_TIMEOUT, writer.shutdown()).await {
        Ok(result) => result?,
        Err(_) => {
            return Err(HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "ACP writer shutdown timed out",
            )));
        }
    }
    Ok(())
}

enum BoundedLine {
    Line(String),
    TooLong,
    Eof,
}

/// Read one `\n`-terminated UTF-8 line without buffering more than `max_bytes`.
///
/// Callers must pass a persistent `buf` across `tokio::select!` polls so a
/// cancelled poll retains any bytes already consumed from `reader`.
async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> HermesResult<BoundedLine> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            return decode_line_buffer(buf).map(BoundedLine::Line);
        }
        if let Some(newline_idx) = available.iter().position(|&byte| byte == b'\n') {
            if buf.len().saturating_add(newline_idx) > max_bytes {
                reader.consume(newline_idx + 1);
                buf.clear();
                return Ok(BoundedLine::TooLong);
            }
            buf.extend_from_slice(&available[..newline_idx]);
            reader.consume(newline_idx + 1);
            return decode_line_buffer(buf).map(BoundedLine::Line);
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            buf.clear();
            return Ok(BoundedLine::TooLong);
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }
}

fn decode_line_buffer(buf: &mut Vec<u8>) -> HermesResult<String> {
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    let raw = std::mem::take(buf);
    String::from_utf8(raw).map_err(|_| {
        HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "ACP input stream is not valid UTF-8",
        ))
    })
}

type ActiveSessions = Arc<Mutex<HashMap<SessionId, usize>>>;

struct ActiveSessionGuard {
    active_sessions: ActiveSessions,
    session_id: SessionId,
}

impl ActiveSessionGuard {
    fn acquire(active_sessions: &ActiveSessions, session_id: SessionId) -> Self {
        let mut active = active_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = active.entry(session_id.clone()).or_insert(0);
        *count = count.saturating_add(1);
        Self {
            active_sessions: Arc::clone(active_sessions),
            session_id,
        }
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        let mut active = self
            .active_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Entry::Occupied(mut entry) = active.entry(self.session_id.clone()) {
            let count = entry.get_mut();
            *count = count.saturating_sub(1);
            if *count == 0 {
                entry.remove();
            }
        }
    }
}

fn drain_active_sessions(active_sessions: &ActiveSessions) -> Vec<SessionId> {
    let mut guard = active_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.drain().map(|(id, _)| id).collect()
}

async fn cancel_session_blocking(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    session_id: &SessionId,
) -> HermesResult<bool> {
    let agent = Arc::clone(agent);
    let controls = Arc::clone(controls);
    let session_id = session_id.clone();
    tokio::task::spawn_blocking(move || cancel_session(&agent, &controls, &session_id))
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "ACP cancellation task failed: {error}"
            )))
        })?
}

async fn cancel_active_sessions_on_shutdown(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    pending: Vec<SessionId>,
) {
    if pending.is_empty() {
        return;
    }
    let mut cancels = JoinSet::new();
    for session_id in pending {
        let agent = Arc::clone(agent);
        let controls = Arc::clone(controls);
        cancels.spawn(async move {
            if let Err(error) = cancel_session_blocking(&agent, &controls, &session_id).await {
                tracing::warn!(%error, session_id = %session_id, "ACP EOF session cancellation failed");
            }
        });
    }
    if tokio::time::timeout(ACP_EOF_CANCEL_TIMEOUT, async {
        while cancels.join_next().await.is_some() {}
    })
    .await
    .is_err()
    {
        tracing::warn!("ACP EOF session cancellation timed out");
        cancels.abort_all();
    }
}

async fn send_outgoing(outgoing: &mpsc::Sender<Value>, message: Value, timeout: Duration) -> bool {
    matches!(
        tokio::time::timeout(timeout, outgoing.send(message)).await,
        Ok(Ok(()))
    )
}

#[allow(clippy::too_many_arguments)]
async fn run_prompt_task(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    prompt: String,
    prebooked: (
        tokio::sync::watch::Receiver<bool>,
        crate::server::ActiveTurn,
    ),
    request_id: Value,
    outgoing: mpsc::Sender<Value>,
    task_secrets: Option<Arc<SecretScope>>,
    active_guard: ActiveSessionGuard,
    send_timeout: Duration,
) {
    let task_agent = Arc::clone(&agent);
    let (events_tx, mut events_rx) =
        mpsc::channel::<AgentEvent>(crate::server::TURN_EVENT_CHANNEL_CAPACITY);
    let mut reply_stream = ReplySegmentTracker::default();
    let reply_prefix = uuid::Uuid::new_v4().to_string();
    let mut events_closed = false;
    let mut writer_stalled = false;
    let result = {
        let turn = run_controlled_turn_prebooked(
            agent,
            Arc::clone(&controls),
            session_id.clone(),
            prompt,
            Some(events_tx),
            prebooked,
        );
        tokio::pin!(turn);
        loop {
            tokio::select! {
                event = events_rx.recv(), if !events_closed => {
                    match event {
                        Some(event) => {
                            if let Some(notification) = session_update(&session_id, &event, &mut reply_stream, &reply_prefix)
                                && !send_outgoing(&outgoing, notification, send_timeout).await
                            {
                                writer_stalled = true;
                                let _ = controls.cancel(&session_id);
                                break Err(HermesError::Cancelled(
                                    "ACP writer closed or stalled".to_owned(),
                                ));
                            }
                        }
                        None => events_closed = true,
                    }
                }
                result = &mut turn => break result,
            }
        }
    };
    if writer_stalled {
        if !outgoing.is_closed()
            && let Ok(Err(error)) = tokio::time::timeout(
                ACP_EOF_CANCEL_TIMEOUT,
                cancel_session_blocking(&task_agent, &controls, &session_id),
            )
            .await
        {
            tracing::warn!(%error, session_id = %session_id, "ACP stalled-writer cancellation failed");
        }
        return;
    }
    drop(active_guard);
    while let Ok(event) = events_rx.try_recv() {
        if let Some(notification) =
            session_update(&session_id, &event, &mut reply_stream, &reply_prefix)
            && !send_outgoing(&outgoing, notification, send_timeout).await
        {
            writer_stalled = true;
            break;
        }
    }
    if !writer_stalled {
        let response = match result {
            Ok(_) => rpc_result(request_id, json!({ "stopReason": "end_turn" })),
            Err(HermesError::Cancelled(_)) => {
                rpc_result(request_id, json!({ "stopReason": "cancelled" }))
            }
            Err(error) => rpc_error(
                request_id,
                -32603,
                "Agent turn failed",
                Some(json!(error.to_string())),
                task_secrets.as_deref(),
            ),
        };
        let _ = send_outgoing(&outgoing, response, send_timeout).await;
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn handle_request(
    value: &Value,
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    active_sessions: &ActiveSessions,
    controls: &Arc<TurnControls>,
    outgoing: &mpsc::Sender<Value>,
    secrets: Option<&Arc<SecretScope>>,
    tasks: &mut JoinSet<()>,
    initialized: &mut bool,
) -> Option<Value> {
    let secret_ref = secrets.map(Arc::as_ref);
    let id = value.get("id").cloned();
    let response_id = id.clone().unwrap_or(Value::Null);
    let has_response_id = id.is_some();

    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32600,
                "Invalid Request",
                Some(json!("jsonrpc must be '2.0'")),
                secret_ref,
            )
        });
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return has_response_id
            .then(|| rpc_error(response_id, -32600, "Invalid Request", None, secret_ref));
    };
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            *initialized = true;
            Some(rpc_result(
                response_id,
                json!({
                    "protocolVersion": 1,
                    "agentCapabilities": {
                        "loadSession": false,
                        "promptCapabilities": {
                            "audio": false,
                            "embeddedContext": false,
                            "image": false
                        }
                    },
                    "serverInfo": {
                        "name": "hermes-agent",
                        "version": crate::CRATE_VERSION
                    }
                }),
            ))
        }
        "session/new" => {
            if !*initialized {
                return Some(rpc_error(
                    response_id,
                    -32002,
                    "ACP is not initialized",
                    None,
                    secret_ref,
                ));
            }
            let session_count = match sessions.lock() {
                Ok(guard) => guard.len(),
                Err(_) => {
                    return Some(rpc_error(
                        response_id,
                        -32603,
                        "Session registry is unavailable",
                        None,
                        secret_ref,
                    ));
                }
            };
            if session_count >= MAX_ACP_SESSIONS {
                return Some(rpc_error(
                    response_id,
                    -32029,
                    "Too many ACP sessions",
                    Some(json!(format!(
                        "maximum of {MAX_ACP_SESSIONS} sessions reached"
                    ))),
                    secret_ref,
                ));
            }
            let session_id = SessionId::generate();
            if let Err(error) = agent.create_session(&session_id, "acp").await {
                return Some(rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation failed",
                    Some(json!(error.to_string())),
                    secret_ref,
                ));
            }
            match sessions.lock() {
                Ok(mut sessions) => {
                    if sessions.len() >= MAX_ACP_SESSIONS {
                        return Some(rpc_error(
                            response_id,
                            -32029,
                            "Too many ACP sessions",
                            Some(json!(format!(
                                "maximum of {MAX_ACP_SESSIONS} sessions reached"
                            ))),
                            secret_ref,
                        ));
                    }
                    sessions.insert(session_id.clone());
                }
                Err(_) => {
                    return Some(rpc_error(
                        response_id,
                        -32603,
                        "Session registry is unavailable",
                        None,
                        secret_ref,
                    ));
                }
            }
            Some(rpc_result(
                response_id,
                json!({ "sessionId": session_id.as_str() }),
            ))
        }
        "session/prompt" => {
            if !*initialized {
                return Some(rpc_error(
                    response_id,
                    -32002,
                    "ACP is not initialized",
                    None,
                    secret_ref,
                ));
            }
            let session_id = match required_session(&params, sessions) {
                Ok(session_id) => session_id,
                Err((code, message)) => {
                    return Some(rpc_error(response_id, code, message, None, secret_ref));
                }
            };
            let prompt = match prompt_text(&params) {
                Ok(prompt) => prompt,
                Err(message) => {
                    return Some(rpc_error(response_id, -32602, &message, None, secret_ref));
                }
            };
            if let Err(error) = agent.create_session(&session_id, "acp").await {
                return Some(rpc_error(
                    response_id,
                    -32603,
                    "Agent session persistence failed",
                    Some(json!(error.to_string())),
                    secret_ref,
                ));
            }
            let prebooked = match controls.begin(session_id.clone()) {
                Ok(pair) => pair,
                Err(error) => {
                    return Some(rpc_error(
                        response_id,
                        -32603,
                        "Agent turn failed",
                        Some(json!(error.to_string())),
                        secret_ref,
                    ));
                }
            };
            let request_id = response_id.clone();
            let agent = Arc::clone(agent);
            let controls = Arc::clone(controls);
            let outgoing = outgoing.clone();
            let task_secrets = secrets.cloned();
            let active_guard = ActiveSessionGuard::acquire(active_sessions, session_id.clone());
            tasks.spawn(run_prompt_task(
                agent,
                controls,
                session_id,
                prompt,
                prebooked,
                request_id,
                outgoing,
                task_secrets,
                active_guard,
                ACP_SEND_TIMEOUT,
            ));
            None
        }
        "session/cancel" => {
            if !*initialized {
                return has_response_id.then(|| {
                    rpc_error(
                        response_id,
                        -32002,
                        "ACP is not initialized",
                        None,
                        secret_ref,
                    )
                });
            }
            let session_id = match required_session(&params, sessions) {
                Ok(session_id) => session_id,
                Err((code, message)) => {
                    return has_response_id
                        .then(|| rpc_error(response_id, code, message, None, secret_ref));
                }
            };
            if let Err(error) = cancel_session_blocking(agent, controls, &session_id).await {
                return has_response_id.then(|| {
                    rpc_error(
                        response_id,
                        -32603,
                        "Agent session cancellation failed",
                        Some(json!(error.to_string())),
                        secret_ref,
                    )
                });
            }
            has_response_id.then(|| rpc_result(response_id, json!({})))
        }
        _ => Some(rpc_error(
            response_id,
            -32601,
            "Method not found",
            Some(json!(method)),
            secret_ref,
        )),
    }
}

fn required_session(
    params: &Value,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
) -> Result<SessionId, (i64, &'static str)> {
    let raw_id = params
        .get("sessionId")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or((-32602, "sessionId is required"))?;
    let session_id = SessionId(raw_id.to_owned());
    let sessions = sessions
        .lock()
        .map_err(|_| (-32603, "Session registry is unavailable"))?;
    if sessions.contains(&session_id) {
        Ok(session_id)
    } else {
        Err((-32602, "Unknown sessionId"))
    }
}

fn prompt_text(params: &Value) -> Result<String, String> {
    let prompt = params
        .get("prompt")
        .and_then(Value::as_array)
        .ok_or_else(|| "prompt must be an array of content blocks".to_owned())?;
    let mut text = String::new();
    for block in prompt {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(fragment) = block.get("text").and_then(Value::as_str) else {
                    return Err("text content blocks require string text".to_owned());
                };
                if text.len().saturating_add(fragment.len()) > MAX_ACP_PROMPT_BYTES {
                    return Err(format!(
                        "prompt exceeds maximum size of {MAX_ACP_PROMPT_BYTES} bytes"
                    ));
                }
                text.push_str(fragment);
            }
            Some(other) => return Err(format!("unsupported prompt content type: {other}")),
            None => return Err("every prompt content block requires a type".to_owned()),
        }
    }
    if text.trim().is_empty() {
        return Err("prompt must contain non-empty text".to_owned());
    }
    Ok(text)
}

fn session_update(
    session_id: &SessionId,
    event: &AgentEvent,
    stream: &mut ReplySegmentTracker,
    reply_prefix: &str,
) -> Option<Value> {
    let update = match event {
        AgentEvent::TextDelta { delta } => {
            let streamed = stream.record_delta(delta);
            json!({
                "sessionUpdate": "agent_message_chunk",
                "messageId": format!("{reply_prefix}-reply-{}", streamed.segment),
                "segment": streamed.segment,
                "offset": streamed.offset,
                "content": { "type": "text", "text": delta }
            })
        }
        AgentEvent::ReplySegmentSealed { next_segment, .. } => {
            let sealed = stream.seal_before_follow_up(*next_segment)?;
            json!({
                "sessionUpdate": "agent_message_complete",
                "messageId": format!("{reply_prefix}-reply-{}", sealed.sealed_segment),
                "segment": sealed.sealed_segment,
                "nextSegment": sealed.next_segment
            })
        }
        AgentEvent::ReasoningDelta { delta } => json!({
            "sessionUpdate": "agent_thought_chunk",
            "content": { "type": "text", "text": delta }
        }),
        _ => return None,
    };
    Some(json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": { "sessionId": session_id.as_str(), "update": update }
    }))
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut BufWriter<W>,
    value: &Value,
) -> HermesResult<()> {
    let encoded = serde_json::to_vec(value)?;
    match tokio::time::timeout(ACP_SEND_TIMEOUT, async {
        writer.write_all(&encoded).await?;
        writer.write_all(b"\n").await?;
        writer.flush().await
    })
    .await
    {
        Ok(result) => {
            result?;
            Ok(())
        }
        Err(_) => Err(HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "ACP writer timed out",
        ))),
    }
}

fn rpc_result(id: Value, result: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert("result".to_owned(), result);
    Value::Object(map)
}

fn redact_json_with_secrets(value: Value, secrets: Option<&SecretScope>) -> Value {
    if secrets.is_none() {
        return redact_json_value(value);
    }
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(&text, secrets)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_json_with_secrets(item, secrets))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    (
                        Redactor::redact_text(&key, secrets),
                        redact_json_with_secrets(value, secrets),
                    )
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value,
    }
}

fn rpc_error(
    id: Value,
    code: i64,
    message: &str,
    data: Option<Value>,
    secrets: Option<&SecretScope>,
) -> Value {
    let message = Redactor::redact_text(message, secrets);
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data {
        error["data"] = redact_json_with_secrets(data, secrets);
    }
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert("error".to_owned(), error);
    Value::Object(map)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::assert_is_empty, clippy::too_many_lines)]
mod tests {
    use async_trait::async_trait;
    use hermes_core::TokenUsage;
    use tokio::io::BufReader;
    use tokio::sync::{Notify, watch};

    use super::*;
    use crate::server::{EventSender, TurnOutput};

    struct RecordingAgent {
        stopped: Arc<Mutex<Vec<String>>>,
        started: Option<Arc<Notify>>,
        hold_prompt: Option<String>,
        emit_delta: Option<String>,
    }

    impl RecordingAgent {
        fn new() -> Self {
            Self {
                stopped: Arc::new(Mutex::new(Vec::new())),
                started: None,
                hold_prompt: None,
                emit_delta: None,
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for RecordingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            events: Option<EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            if self.hold_prompt.as_deref() == Some(prompt) {
                if let (Some(delta), Some(tx)) = (&self.emit_delta, &events) {
                    let _ = tx
                        .send(AgentEvent::TextDelta {
                            delta: delta.clone(),
                        })
                        .await;
                }
                if let Some(started) = &self.started {
                    started.notify_one();
                }
                loop {
                    if *cancel.borrow() || cancel.changed().await.is_err() {
                        return Err(HermesError::Cancelled("cancelled".to_owned()));
                    }
                }
            }
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn stop_session(&self, session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.stopped
                .lock()
                .unwrap()
                .push(session_id.as_str().to_owned());
            Ok(1)
        }
    }

    #[tokio::test]
    async fn session_cancel_requires_initialize_and_owned_session() {
        let agent = Arc::new(RecordingAgent::new());
        let stopped = Arc::clone(&agent.stopped);
        let (client, server) = tokio::io::duplex(16 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            None,
        ));

        // 1. Uninitialized cancel request is rejected without calling stop_session.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":1,"method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let resp: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], -32002);
        assert!(stopped.lock().unwrap().is_empty());

        // Uninitialized session/prompt is also rejected with -32002.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":11,"method":"session/prompt","params":{"sessionId":"telegram-42","prompt":[{"type":"text","text":"hi"}]}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let prompt_resp: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(prompt_resp["id"], 11);
        assert_eq!(prompt_resp["error"]["code"], -32002);

        // Also rejected when sent as a notification without id.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();

        // 2. Initialize, then attempt to cancel a foreign sessionId.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let init: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(init["id"], 2);
        assert!(init.get("result").is_some());

        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":3,"method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let foreign: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(foreign["id"], 3);
        assert_eq!(foreign["error"]["code"], -32602);
        assert!(stopped.lock().unwrap().is_empty());

        // 3. Create an owned session and verify cancel succeeds.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":4,"method":"session/new","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let created: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        let sid = created["result"]["sessionId"].as_str().unwrap().to_owned();
        let cancel_owned = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/cancel",
            "params": { "sessionId": sid }
        });
        c_write
            .write_all(format!("{cancel_owned}\n").as_bytes())
            .await
            .unwrap();
        let ok: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(ok["id"], 5);
        assert!(ok.get("result").is_some());
        assert_eq!(stopped.lock().unwrap().as_slice(), &[sid]);

        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn oversized_newline_less_line_is_rejected_without_buffering_past_cap() {
        let agent = Arc::new(RecordingAgent::new());
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            None,
        ));

        let writer_task = tokio::spawn(async move {
            let chunk = vec![b'a'; 16 * 1024];
            for _ in 0..80 {
                if c_write.write_all(&chunk).await.is_err() {
                    break;
                }
            }
            let _ = c_write.shutdown().await;
        });

        let resp_line = tokio::time::timeout(Duration::from_secs(2), lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let resp: Value = serde_json::from_str(&resp_line).unwrap();
        assert_eq!(resp["error"]["code"], -32600);
        assert!(
            resp["error"]["data"]
                .as_str()
                .unwrap()
                .contains("maximum size")
        );
        // Server closes cleanly after rejecting the oversized frame.
        assert!(
            tokio::time::timeout(Duration::from_secs(2), lines.next_line())
                .await
                .unwrap()
                .unwrap()
                .is_none()
        );
        task.await.unwrap().unwrap();
        let _ = writer_task.await;
    }

    #[tokio::test]
    async fn session_cap_and_prompt_size_cap_are_enforced() {
        let agent = Arc::new(RecordingAgent::new());
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            None,
        ));

        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let _ = lines.next_line().await.unwrap().unwrap();

        let mut first_sid = String::new();
        for idx in 1..=MAX_ACP_SESSIONS {
            let req =
                format!(r#"{{"jsonrpc":"2.0","id":{idx},"method":"session/new","params":{{}}}}"#);
            c_write.write_all(req.as_bytes()).await.unwrap();
            c_write.write_all(b"\n").await.unwrap();
            let resp: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            assert!(resp.get("result").is_some(), "session {idx}: {resp}");
            if idx == 1 {
                first_sid = resp["result"]["sessionId"].as_str().unwrap().to_owned();
            }
        }

        // Next session/new exceeds MAX_ACP_SESSIONS.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":999,"method":"session/new","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let over: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(over["error"]["code"], -32029);

        // Prompt exceeding MAX_ACP_PROMPT_BYTES is rejected.
        let huge = json!({
            "jsonrpc": "2.0",
            "id": 1000,
            "method": "session/prompt",
            "params": {
                "sessionId": first_sid,
                "prompt": [
                    { "type": "text", "text": "x".repeat(MAX_ACP_PROMPT_BYTES) },
                    { "type": "text", "text": "y" }
                ]
            }
        });
        c_write
            .write_all(format!("{huge}\n").as_bytes())
            .await
            .unwrap();
        let too_big: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(too_big["error"]["code"], -32602);
        assert!(
            too_big["error"]["message"]
                .as_str()
                .unwrap()
                .contains("maximum size")
        );

        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn rpc_error_redacts_secret_scope_and_eof_cancels_only_active_sessions() {
        let mut scope = SecretScope::in_memory();
        let secret = "acp_custom_secret_token_9988";
        scope.set("ACP_TEST_SECRET", secret).unwrap();

        let err = rpc_error(
            json!(7),
            -32603,
            &format!("msg {secret}"),
            Some(json!({ "nested": [format!("val {secret}")] })),
            Some(&scope),
        )
        .to_string();
        assert!(!err.contains(secret), "{err}");
        assert!(err.contains("[REDACTED]"), "{err}");

        // End-to-end: turn failure redacts scope secret; EOF cancels active session only.
        let started = Arc::new(Notify::new());
        let mut agent = RecordingAgent::new();
        agent.started = Some(Arc::clone(&started));
        agent.hold_prompt = Some("park".to_owned());
        let stopped = Arc::clone(&agent.stopped);

        let (client, server) = tokio::io::duplex(16 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            Arc::new(agent),
            Some(Arc::new(scope)),
        ));

        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
            .await
            .unwrap();
        let _ = lines.next_line().await.unwrap().unwrap();

        // Unknown method echoing secret is scrubbed via SecretScope.
        let echo_method = json!({ "jsonrpc": "2.0", "id": 2, "method": format!("bad/{secret}") });
        c_write
            .write_all(format!("{echo_method}\n").as_bytes())
            .await
            .unwrap();
        let method_err = lines.next_line().await.unwrap().unwrap();
        assert!(!method_err.contains(secret), "{method_err}");
        assert!(method_err.contains("[REDACTED]"), "{method_err}");

        // Idle session (completed) vs active session (parked).
        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/new\",\"params\":{}}\n")
            .await
            .unwrap();
        let idle_sid = serde_json::from_str::<Value>(&lines.next_line().await.unwrap().unwrap())
            .unwrap()["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_owned();
        let idle_prompt = json!({
            "jsonrpc": "2.0", "id": 4, "method": "session/prompt",
            "params": { "sessionId": idle_sid, "prompt": [{ "type": "text", "text": "quick" }] }
        });
        c_write
            .write_all(format!("{idle_prompt}\n").as_bytes())
            .await
            .unwrap();
        loop {
            let msg: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            if msg.get("id") == Some(&json!(4)) {
                assert_eq!(msg["result"]["stopReason"], "end_turn");
                break;
            }
        }

        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"session/new\",\"params\":{}}\n")
            .await
            .unwrap();
        let active_sid = loop {
            let msg: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            if msg.get("id") == Some(&json!(5)) {
                break msg["result"]["sessionId"].as_str().unwrap().to_owned();
            }
        };
        let active_prompt = json!({
            "jsonrpc": "2.0", "id": 6, "method": "session/prompt",
            "params": { "sessionId": active_sid, "prompt": [{ "type": "text", "text": "park" }] }
        });
        c_write
            .write_all(format!("{active_prompt}\n").as_bytes())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        // Trigger EOF while active_sid is still running.
        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
        assert_eq!(stopped.lock().unwrap().as_slice(), &[active_sid]);
    }

    #[test]
    fn active_session_guard_is_refcounted_and_handles_drained_map() {
        let active: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let sid = SessionId("s-refcount".to_owned());

        let g1 = ActiveSessionGuard::acquire(&active, sid.clone());
        let g2 = ActiveSessionGuard::acquire(&active, sid.clone());
        assert_eq!(active.lock().unwrap().get(&sid), Some(&2));

        drop(g1);
        assert_eq!(active.lock().unwrap().get(&sid), Some(&1));

        drop(g2);
        assert!(active.lock().unwrap().is_empty());

        let g3 = ActiveSessionGuard::acquire(&active, sid.clone());
        let drained = drain_active_sessions(&active);
        assert_eq!(drained, vec![sid]);
        assert!(active.lock().unwrap().is_empty());

        // Dropping after shutdown drained the map must not panic or underflow.
        drop(g3);
        assert!(active.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn writer_stall_during_in_flight_turn_calls_stop_session() {
        let mut agent = RecordingAgent::new();
        agent.hold_prompt = Some("stall".to_owned());
        agent.emit_delta = Some("chunk".to_owned());
        let stopped = Arc::clone(&agent.stopped);
        let agent: Arc<dyn GatewayAgent> = Arc::new(agent);
        let controls = Arc::new(TurnControls::default());
        let active: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let sid = SessionId("s-stall".to_owned());

        // Fill the bounded channel while keeping the receiver alive so the
        // prompt task hits a write timeout with `!outgoing.is_closed()`.
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx.send(json!({ "filler": true })).await.unwrap();

        let prebooked = controls.begin(sid.clone()).unwrap();
        let active_guard = ActiveSessionGuard::acquire(&active, sid.clone());
        tokio::time::timeout(
            Duration::from_secs(2),
            run_prompt_task(
                Arc::clone(&agent),
                Arc::clone(&controls),
                sid.clone(),
                "stall".to_owned(),
                prebooked,
                json!(1),
                outgoing_tx,
                None,
                active_guard,
                Duration::from_millis(30),
            ),
        )
        .await
        .unwrap();

        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            &[sid.as_str().to_owned()]
        );
        assert!(active.lock().unwrap().is_empty());

        // When `outgoing_rx` is closed after shutdown drains `active_sessions`,
        // `pending` captures the session before close and the prompt task does
        // not double-call `stop_session` on `SendError`.
        stopped.lock().unwrap().clear();
        let (closed_tx, closed_rx) = mpsc::channel(1);
        let prebooked = controls.begin(sid.clone()).unwrap();
        let active_guard = ActiveSessionGuard::acquire(&active, sid.clone());
        let pending = drain_active_sessions(&active);
        drop(closed_rx);
        assert_eq!(pending, vec![sid.clone()]);

        tokio::time::timeout(
            Duration::from_secs(2),
            run_prompt_task(
                agent,
                controls,
                sid,
                "stall".to_owned(),
                prebooked,
                json!(2),
                closed_tx,
                None,
                active_guard,
                Duration::from_millis(30),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.lock().unwrap().is_empty());
    }
}
