//! Agent Client Protocol (ACP) transport.
//!
//! ACP uses one JSON-RPC 2.0 object per line. Prompt execution happens in a
//! separate task, which keeps the reader available for `session/cancel` while a
//! model turn is running. No process-global stdin, stdout, or sockets are used,
//! so the transport can be exercised with `tokio::io::duplex`.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, HermesError, HermesResult, SessionId};
use hermes_security::Redactor;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader, BufWriter};
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use crate::server::{
    GatewayAgent, TurnControls, cancel_session, redact_json_value, run_controlled_turn_prebooked,
};
use crate::stream::ReplySegmentTracker;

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
    serve_acp_io_with_agent(reader, writer, agent).await
}

/// Internal transport entry point which allows a deterministic test agent.
pub(crate) async fn serve_acp_io_with_agent<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<dyn GatewayAgent>,
) -> HermesResult<()> {
    let mut lines = BufReader::new(reader).lines();
    let mut writer = BufWriter::new(writer);
    let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<Value>();
    let sessions = Arc::new(Mutex::new(HashSet::<SessionId>::new()));
    let controls = Arc::new(TurnControls::default());
    let mut tasks = JoinSet::new();
    let mut initialized = false;

    loop {
        tokio::select! {
            line = lines.next_line() => {
                let Some(line) = line? else {
                    break;
                };
                if line.trim().is_empty() {
                    continue;
                }
                let response = match serde_json::from_str::<Value>(&line) {
                    Ok(value) => handle_request(
                        &value,
                        &agent,
                        &sessions,
                        &controls,
                        &outgoing_tx,
                        &mut tasks,
                        &mut initialized,
                    )
                    .await,
                    Err(error) => Some(rpc_error(Value::Null, -32700, "Parse error", Some(json!(error.to_string())))),
                };
                if let Some(response) = response {
                    write_json_line(&mut writer, &response).await?;
                }
            }
            outgoing = outgoing_rx.recv() => {
                if let Some(outgoing) = outgoing {
                    write_json_line(&mut writer, &outgoing).await?;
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

    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    writer.shutdown().await?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_request(
    value: &Value,
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    controls: &Arc<TurnControls>,
    outgoing: &mpsc::UnboundedSender<Value>,
    tasks: &mut JoinSet<()>,
    initialized: &mut bool,
) -> Option<Value> {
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
            )
        });
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return has_response_id.then(|| rpc_error(response_id, -32600, "Invalid Request", None));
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
                ));
            }
            let session_id = SessionId::generate();
            if let Err(error) = agent.create_session(&session_id, "acp").await {
                return Some(rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation failed",
                    Some(json!(error.to_string())),
                ));
            }
            match sessions.lock() {
                Ok(mut sessions) => {
                    sessions.insert(session_id.clone());
                }
                Err(_) => {
                    return Some(rpc_error(
                        response_id,
                        -32603,
                        "Session registry is unavailable",
                        None,
                    ));
                }
            }
            Some(rpc_result(
                response_id,
                json!({ "sessionId": session_id.as_str() }),
            ))
        }
        "session/prompt" => {
            let session_id = match required_session(&params, sessions) {
                Ok(session_id) => session_id,
                Err((code, message)) => return Some(rpc_error(response_id, code, message, None)),
            };
            let prompt = match prompt_text(&params) {
                Ok(prompt) => prompt,
                Err(message) => {
                    return Some(rpc_error(response_id, -32602, &message, None));
                }
            };
            if let Err(error) = agent.create_session(&session_id, "acp").await {
                return Some(rpc_error(
                    response_id,
                    -32603,
                    "Agent session persistence failed",
                    Some(json!(error.to_string())),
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
                    ));
                }
            };
            let request_id = response_id.clone();
            let agent = Arc::clone(agent);
            let controls = Arc::clone(controls);
            let outgoing = outgoing.clone();
            tasks.spawn(async move {
                let (events_tx, mut events_rx) =
                    mpsc::channel::<AgentEvent>(crate::server::TURN_EVENT_CHANNEL_CAPACITY);
                let turn = run_controlled_turn_prebooked(
                    agent,
                    controls,
                    session_id.clone(),
                    prompt,
                    Some(events_tx),
                    prebooked,
                );
                tokio::pin!(turn);
                let mut reply_stream = ReplySegmentTracker::default();
                let reply_prefix = uuid::Uuid::new_v4().to_string();
                let mut events_closed = false;
                let result = loop {
                    tokio::select! {
                        event = events_rx.recv(), if !events_closed => {
                            match event {
                                Some(event) => {
                                    if let Some(notification) = session_update(&session_id, &event, &mut reply_stream, &reply_prefix)
                                        && outgoing.send(notification).is_err()
                                    {
                                        break Err(HermesError::Cancelled("ACP writer closed".to_owned()));
                                    }
                                }
                                None => events_closed = true,
                            }
                        }
                        result = &mut turn => break result,
                    }
                };
                while let Ok(event) = events_rx.try_recv() {
                    if let Some(notification) =
                        session_update(&session_id, &event, &mut reply_stream, &reply_prefix)
                    {
                        let _ = outgoing.send(notification);
                    }
                }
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
                    ),
                };
                let _ = outgoing.send(response);
            });
            None
        }
        "session/cancel" => {
            if let Some(raw_id) = params.get("sessionId").and_then(Value::as_str) {
                let session_id = SessionId(raw_id.to_owned());
                if let Err(error) = cancel_session(agent, controls, &session_id) {
                    return has_response_id.then(|| {
                        rpc_error(
                            response_id,
                            -32603,
                            "Agent session cancellation failed",
                            Some(json!(error.to_string())),
                        )
                    });
                }
            }
            has_response_id.then(|| rpc_result(response_id, json!({})))
        }
        _ => Some(rpc_error(
            response_id,
            -32601,
            "Method not found",
            Some(json!(method)),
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
    writer.write_all(&encoded).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

fn rpc_result(id: Value, result: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert("result".to_owned(), result);
    Value::Object(map)
}

fn rpc_error(id: Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let message = Redactor::redact_text(message, None);
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data {
        error["data"] = redact_json_value(data);
    }
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert("error".to_owned(), error);
    Value::Object(map)
}
