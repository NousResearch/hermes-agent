#![forbid(unsafe_code)]

//! Pure-Rust Slack Socket Mode envelopes, acknowledgments, and interactive actions.
//!
//! Interactive callbacks are admit-controlled by an explicit clicker allowlist.
//! Bounded, redacted parsing and envelope-ID deduplication keep retries from
//! re-executing plugin actions.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use futures_util::{Sink, SinkExt, Stream, StreamExt};
use hermes_core::{ApprovalChoice, HermesError, HermesResult};
use hermes_security::SsrfPolicy;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{Connector, client_async_tls_with_config};

use crate::telegram_media::sanitize_telegram_inline_text;

/// Default maximum accepted size of a raw Slack Socket Mode envelope.
pub const MAX_SLACK_ENVELOPE_BYTES: usize = 256 * 1024;

/// Maximum number of actions accepted in one interactive callback.
pub const MAX_SLACK_ACTIONS: usize = 16;

/// Maximum serialized size of an optional acknowledgment payload.
pub const MAX_SLACK_ACK_PAYLOAD_BYTES: usize = 16 * 1024;

/// Maximum UTF-8 byte length of a Socket Mode envelope ID.
pub const MAX_SLACK_ENVELOPE_ID_BYTES: usize = 256;

/// Default number of completed envelope acknowledgments retained for deduplication.
pub const DEFAULT_MAX_SLACK_SEEN_ENVELOPES: usize = 1_024;

const MAX_SLACK_SEEN_ENVELOPES_LIMIT: usize = 4_096;
const MAX_SLACK_CALLBACK_TYPE_BYTES: usize = 64;
const MAX_SLACK_ID_BYTES: usize = 256;
const MAX_SLACK_ACTION_VALUE_BYTES: usize = 4_096;
const MAX_SLACK_TRIGGER_ID_BYTES: usize = 512;

/// Slack Socket Mode envelope type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SlackEnvelopeKind {
    /// Connection initialization notification.
    #[serde(rename = "hello")]
    Hello,
    /// Connection termination notification.
    #[serde(rename = "disconnect")]
    Disconnect,
    /// Events API callback.
    #[serde(rename = "events_api")]
    EventsApi,
    /// Interactive component callback.
    #[serde(rename = "interactive")]
    Interactive,
    /// Slash-command callback.
    #[serde(rename = "slash_commands")]
    SlashCommands,
    /// A newer or otherwise unrecognized envelope type.
    #[serde(rename = "unknown")]
    Unknown,
}

impl SlackEnvelopeKind {
    /// Stable Slack wire name for this envelope kind.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hello => "hello",
            Self::Disconnect => "disconnect",
            Self::EventsApi => "events_api",
            Self::Interactive => "interactive",
            Self::SlashCommands => "slash_commands",
            Self::Unknown => "unknown",
        }
    }

    fn from_wire(value: &str) -> Self {
        match value {
            "hello" => Self::Hello,
            "disconnect" => Self::Disconnect,
            "events_api" => Self::EventsApi,
            "interactive" => Self::Interactive,
            "slash_commands" => Self::SlashCommands,
            _ => Self::Unknown,
        }
    }
}

/// Why a Slack Socket Mode WebSocket session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlackSocketStopReason {
    /// Slack sent a `disconnect` envelope.
    Disconnect,
    /// The peer closed the WebSocket, or the stream reached EOF.
    Closed,
    /// The caller requested shutdown through the watch signal.
    Shutdown,
}

/// Typed Slack Socket Mode envelope with its untrusted payload retained as JSON.
#[derive(Clone, PartialEq)]
pub struct SlackSocketEnvelope {
    /// Envelope ID used for acknowledgment and retry deduplication.
    ///
    /// Slack omits this on `hello` and may omit it on `disconnect`, represented by
    /// an empty string. Every other envelope kind requires a valid non-empty ID.
    pub envelope_id: String,
    /// Parsed envelope type.
    pub envelope_type: SlackEnvelopeKind,
    /// Whether Slack accepts an optional response payload with the acknowledgment.
    pub accepts_response_payload: bool,
    /// Zero-based retry attempt supplied by Slack, when present.
    pub retry_attempt: Option<u32>,
    /// Type-specific callback payload.
    pub payload: Value,
}

impl fmt::Debug for SlackSocketEnvelope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketEnvelope")
            .field("envelope_id", &"[REDACTED]")
            .field("envelope_type", &self.envelope_type)
            .field("accepts_response_payload", &self.accepts_response_payload)
            .field("retry_attempt", &self.retry_attempt)
            .field("payload", &"[REDACTED]")
            .finish()
    }
}

/// Slack Socket Mode acknowledgment.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct SlackSocketAck {
    /// ID of the envelope being acknowledged.
    pub envelope_id: String,
    /// Optional bounded response payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<Value>,
}

impl fmt::Debug for SlackSocketAck {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketAck")
            .field("envelope_id", &"[REDACTED]")
            .field("payload", &self.payload.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl SlackSocketAck {
    /// Serialize this acknowledgment after revalidating its public fields.
    pub fn to_json(&self) -> HermesResult<String> {
        validate_envelope_id(&self.envelope_id)?;
        validate_ack_payload(self.payload.as_ref())?;
        serde_json::to_string(self).map_err(|_| {
            HermesError::Serialization(
                "failed to serialize Slack Socket Mode acknowledgment".to_owned(),
            )
        })
    }
}

/// Parse and validate a bounded Slack Socket Mode envelope.
///
/// Malformed JSON errors are deliberately generic and never echo the input.
pub fn parse_slack_socket_envelope(
    raw: &str,
    max_bytes: usize,
) -> HermesResult<SlackSocketEnvelope> {
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack Socket Mode envelope exceeds the {max_bytes}-byte limit"
        )));
    }
    let value: Value = serde_json::from_str(raw).map_err(|_| {
        HermesError::Protocol("Slack Socket Mode envelope is not valid JSON".to_owned())
    })?;
    let Value::Object(object) = value else {
        return Err(HermesError::Protocol(
            "Slack Socket Mode envelope must be a JSON object".to_owned(),
        ));
    };
    let raw_kind = object
        .get("type")
        .and_then(Value::as_str)
        .filter(|kind| !kind.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Protocol(
                "Slack Socket Mode envelope requires a non-empty string type".to_owned(),
            )
        })?;
    let envelope_type = SlackEnvelopeKind::from_wire(raw_kind);
    let envelope_id = match object.get("envelope_id") {
        Some(value) => {
            let id = value.as_str().ok_or_else(|| {
                HermesError::Protocol("Slack envelope_id must be a string".to_owned())
            })?;
            validate_envelope_id(id)?;
            id.to_owned()
        }
        None if matches!(
            envelope_type,
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect
        ) =>
        {
            String::new()
        }
        None => {
            return Err(HermesError::Protocol(
                "Slack envelope_id is required for this envelope type".to_owned(),
            ));
        }
    };
    let accepts_response_payload = match object.get("accepts_response_payload") {
        Some(value) => value.as_bool().ok_or_else(|| {
            HermesError::Protocol("Slack accepts_response_payload must be a boolean".to_owned())
        })?,
        None => false,
    };
    let retry_attempt = match object.get("retry_attempt") {
        Some(Value::Null) | None => None,
        Some(value) => {
            let attempt = value.as_u64().ok_or_else(|| {
                HermesError::Protocol(
                    "Slack retry_attempt must be a non-negative integer".to_owned(),
                )
            })?;
            Some(u32::try_from(attempt).map_err(|_| {
                HermesError::Protocol("Slack retry_attempt exceeds the supported range".to_owned())
            })?)
        }
    };
    let payload = object.get("payload").cloned().unwrap_or(Value::Null);
    Ok(SlackSocketEnvelope {
        envelope_id,
        envelope_type,
        accepts_response_payload,
        retry_attempt,
        payload,
    })
}

/// Build an acknowledgment with a validated envelope ID and bounded payload.
pub fn build_slack_socket_ack(
    envelope_id: impl Into<String>,
    payload: Option<Value>,
) -> HermesResult<SlackSocketAck> {
    let envelope_id = envelope_id.into();
    validate_envelope_id(&envelope_id)?;
    validate_ack_payload(payload.as_ref())?;
    Ok(SlackSocketAck {
        envelope_id,
        payload,
    })
}

fn validate_envelope_id(envelope_id: &str) -> HermesResult<()> {
    if envelope_id.trim().is_empty()
        || envelope_id.len() > MAX_SLACK_ENVELOPE_ID_BYTES
        || envelope_id.chars().any(is_unsafe_identifier_character)
    {
        return Err(HermesError::Validation(format!(
            "Slack envelope_id must be non-empty, at most {MAX_SLACK_ENVELOPE_ID_BYTES} bytes, and contain no whitespace, control, or invisible formatting characters"
        )));
    }
    Ok(())
}

fn validate_ack_payload(payload: Option<&Value>) -> HermesResult<()> {
    let Some(payload) = payload else {
        return Ok(());
    };
    let size = serde_json::to_vec(payload).map_err(|_| {
        HermesError::Serialization("failed to measure Slack acknowledgment payload".to_owned())
    })?;
    if size.len() > MAX_SLACK_ACK_PAYLOAD_BYTES {
        return Err(HermesError::Validation(format!(
            "Slack acknowledgment payload exceeds the {MAX_SLACK_ACK_PAYLOAD_BYTES}-byte limit"
        )));
    }
    Ok(())
}

fn is_unsafe_identifier_character(character: char) -> bool {
    character.is_control()
        || character.is_whitespace()
        || matches!(
            character,
            '\u{00AD}'
                | '\u{0085}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
                | '\u{E0000}'..='\u{E007F}'
        )
}

/// One sanitized action from a Slack interactive callback.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackInteractiveAction {
    /// Action identifier used to select a registered plugin handler.
    pub action_id: String,
    /// Block Kit block identifier, or an empty string when omitted by Slack.
    pub block_id: String,
    /// Action value, or an empty string when this action type has no direct value.
    pub value: String,
    /// Slack action type from the action's `type` field.
    pub action_type: String,
}

impl fmt::Debug for SlackInteractiveAction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackInteractiveAction")
            .field("action_id", &"[REDACTED]")
            .field("block_id", &"[REDACTED]")
            .field("value", &"[REDACTED]")
            .field("action_type", &"[REDACTED]")
            .finish()
    }
}

/// Sanitized identity and action context from a Slack interactive callback.
#[derive(Clone, PartialEq, Eq)]
pub struct SlackInteractiveEvent {
    /// Interactive callback type, such as `block_actions`.
    pub callback_type: String,
    /// Slack workspace or team ID.
    pub team_id: String,
    /// Slack channel ID.
    pub channel_id: String,
    /// ID of the user who triggered the callback.
    pub user_id: String,
    /// Slack trigger ID, or an empty string when omitted.
    pub trigger_id: String,
    /// Originating message timestamp, or an empty string when omitted.
    pub message_ts: String,
    /// Bounded list of sanitized actions.
    pub actions: Vec<SlackInteractiveAction>,
}

impl fmt::Debug for SlackInteractiveEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackInteractiveEvent")
            .field("callback_type", &self.callback_type)
            .field("team_id", &"[REDACTED]")
            .field("channel_id", &"[REDACTED]")
            .field("user_id", &"[REDACTED]")
            .field("trigger_id", &"[REDACTED]")
            .field("message_ts", &"[REDACTED]")
            .field("action_count", &self.actions.len())
            .finish()
    }
}

/// Parse a sanitized interactive event from an `interactive` Socket Mode envelope.
pub fn parse_slack_interactive_event(
    envelope: &SlackSocketEnvelope,
) -> HermesResult<SlackInteractiveEvent> {
    if envelope.envelope_type != SlackEnvelopeKind::Interactive {
        return Err(HermesError::Validation(
            "Slack interactive parsing requires an interactive envelope".to_owned(),
        ));
    }
    let payload = envelope.payload.as_object().ok_or_else(|| {
        HermesError::Protocol("Slack interactive payload must be a JSON object".to_owned())
    })?;
    let callback_type = required_sanitized_field(payload, "type", MAX_SLACK_CALLBACK_TYPE_BYTES)?;
    let team_id = required_identity(payload, "team", "team_id")?;
    let channel_id = required_identity(payload, "channel", "channel_id")?;
    let user_id = required_identity(payload, "user", "user_id")?;
    let trigger_id = optional_sanitized_field(payload, "trigger_id", MAX_SLACK_TRIGGER_ID_BYTES)?;
    let message_ts = optional_message_timestamp(payload)?;
    let raw_actions = match payload.get("actions") {
        Some(Value::Array(actions)) => actions.as_slice(),
        Some(_) => {
            return Err(HermesError::Protocol(
                "Slack interactive actions must be an array".to_owned(),
            ));
        }
        None if callback_type == "block_actions" => {
            return Err(HermesError::Protocol(
                "Slack block_actions payload requires an actions array".to_owned(),
            ));
        }
        None => &[],
    };
    if raw_actions.len() > MAX_SLACK_ACTIONS {
        return Err(HermesError::Validation(format!(
            "Slack interactive callback has {} actions; the limit is {MAX_SLACK_ACTIONS}",
            raw_actions.len()
        )));
    }
    let mut actions = Vec::with_capacity(raw_actions.len());
    for raw_action in raw_actions {
        actions.push(parse_interactive_action(raw_action)?);
    }
    Ok(SlackInteractiveEvent {
        callback_type,
        team_id,
        channel_id,
        user_id,
        trigger_id,
        message_ts,
        actions,
    })
}

fn parse_interactive_action(value: &Value) -> HermesResult<SlackInteractiveAction> {
    let object = value.as_object().ok_or_else(|| {
        HermesError::Protocol("Each Slack interactive action must be an object".to_owned())
    })?;
    Ok(SlackInteractiveAction {
        action_id: required_sanitized_field(object, "action_id", MAX_SLACK_ID_BYTES)?,
        block_id: optional_sanitized_field(object, "block_id", MAX_SLACK_ID_BYTES)?,
        value: optional_sanitized_value(object, "value", MAX_SLACK_ACTION_VALUE_BYTES)?,
        action_type: required_sanitized_field(object, "type", MAX_SLACK_CALLBACK_TYPE_BYTES)?,
    })
}

fn required_sanitized_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let raw = object.get(field).and_then(Value::as_str).ok_or_else(|| {
        HermesError::Protocol(format!(
            "Slack interactive field '{field}' must be a string"
        ))
    })?;
    required_sanitized_value(raw, field, max_bytes)
}

fn required_sanitized_value(raw: &str, field: &str, max_bytes: usize) -> HermesResult<String> {
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(raw, max_bytes);
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' must not be empty after sanitization"
        )));
    }
    Ok(trimmed.to_owned())
}

fn optional_sanitized_field(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let Some(value) = object.get(field) else {
        return Ok(String::new());
    };
    let raw = value.as_str().ok_or_else(|| {
        HermesError::Protocol(format!(
            "Slack interactive field '{field}' must be a string when present"
        ))
    })?;
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(raw, max_bytes);
    Ok(sanitized.trim().to_owned())
}

fn optional_sanitized_value(
    object: &Map<String, Value>,
    field: &str,
    max_bytes: usize,
) -> HermesResult<String> {
    let raw = match object.get(field) {
        Some(value) => value.as_str().ok_or_else(|| {
            HermesError::Protocol(format!(
                "Slack interactive field '{field}' must be a string when present"
            ))
        })?,
        None => return Ok(String::new()),
    };
    if raw.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "Slack interactive field '{field}' exceeds the {max_bytes}-byte limit"
        )));
    }
    Ok(sanitize_telegram_inline_text(raw, max_bytes))
}

fn required_identity(
    payload: &Map<String, Value>,
    object_field: &str,
    scalar_field: &str,
) -> HermesResult<String> {
    let raw = payload
        .get(object_field)
        .and_then(Value::as_object)
        .and_then(|object| object.get("id"))
        .and_then(Value::as_str)
        .or_else(|| payload.get(scalar_field).and_then(Value::as_str))
        .ok_or_else(|| {
            HermesError::Protocol(format!(
                "Slack interactive payload requires an identifier in '{object_field}.id' or '{scalar_field}'"
            ))
        })?;
    required_sanitized_value(raw, scalar_field, MAX_SLACK_ID_BYTES)
}

fn optional_message_timestamp(payload: &Map<String, Value>) -> HermesResult<String> {
    let timestamp = payload
        .get("message")
        .and_then(Value::as_object)
        .and_then(|message| message.get("ts"))
        .or_else(|| payload.get("message_ts"));
    let Some(timestamp) = timestamp else {
        return Ok(String::new());
    };
    let timestamp = timestamp.as_str().ok_or_else(|| {
        HermesError::Protocol("Slack interactive message timestamp must be a string".to_owned())
    })?;
    if timestamp.len() > MAX_SLACK_CALLBACK_TYPE_BYTES {
        return Err(HermesError::Validation(format!(
            "Slack interactive message timestamp exceeds the {MAX_SLACK_CALLBACK_TYPE_BYTES}-byte limit"
        )));
    }
    let sanitized = sanitize_telegram_inline_text(timestamp, MAX_SLACK_CALLBACK_TYPE_BYTES);
    Ok(sanitized.trim().to_owned())
}

/// Fail-closed allowlist for Slack interactive clickers.
///
/// An empty `allowed_users` set denies every callback. `None` for channels or
/// teams adds no restriction; `Some` requires membership, so an explicitly empty
/// optional set also denies every callback.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct SlackClickerAllowlist {
    /// Explicitly allowed Slack user IDs.
    pub allowed_users: BTreeSet<String>,
    /// Optional Slack channel restriction.
    pub allowed_channels: Option<BTreeSet<String>>,
    /// Optional Slack team restriction.
    pub allowed_teams: Option<BTreeSet<String>>,
}

impl SlackClickerAllowlist {
    /// Create an allowlist from trimmed, non-empty user IDs.
    pub fn new<I, S>(allowed_users: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self {
            allowed_users: normalized_ids(allowed_users),
            allowed_channels: None,
            allowed_teams: None,
        }
    }

    /// Restrict callbacks to trimmed, non-empty channel IDs.
    pub fn with_channels<I, S>(mut self, allowed_channels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_channels = Some(normalized_ids(allowed_channels));
        self
    }

    /// Restrict callbacks to trimmed, non-empty team IDs.
    pub fn with_teams<I, S>(mut self, allowed_teams: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_teams = Some(normalized_ids(allowed_teams));
        self
    }

    /// Add one trimmed, non-empty user ID. Blank IDs are ignored.
    pub fn allow_user(&mut self, user_id: &str) {
        let user_id = user_id.trim();
        if !user_id.is_empty() {
            self.allowed_users.insert(user_id.to_owned());
        }
    }

    /// Whether the event's user, channel, and team satisfy this allowlist.
    pub fn is_allowed(&self, event: &SlackInteractiveEvent) -> bool {
        let user_id = event.user_id.trim();
        if user_id.is_empty() || !self.allowed_users.contains(user_id) {
            return false;
        }
        let channel_allowed = self.allowed_channels.as_ref().is_none_or(|channels| {
            let channel_id = event.channel_id.trim();
            !channel_id.is_empty() && channels.contains(channel_id)
        });
        let team_allowed = self.allowed_teams.as_ref().is_none_or(|teams| {
            let team_id = event.team_id.trim();
            !team_id.is_empty() && teams.contains(team_id)
        });
        channel_allowed && team_allowed
    }
}

impl fmt::Debug for SlackClickerAllowlist {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackClickerAllowlist")
            .field("allowed_user_count", &self.allowed_users.len())
            .field(
                "allowed_channel_count",
                &self.allowed_channels.as_ref().map(BTreeSet::len),
            )
            .field(
                "allowed_team_count",
                &self.allowed_teams.as_ref().map(BTreeSet::len),
            )
            .finish()
    }
}

fn normalized_ids<I, S>(ids: I) -> BTreeSet<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    ids.into_iter()
        .filter_map(|id| {
            let id = id.as_ref().trim();
            (!id.is_empty()).then(|| id.to_owned())
        })
        .collect()
}

/// Asynchronous plugin interface for one or more Slack interactive actions.
#[async_trait::async_trait]
pub trait SlackActionHandler: Send + Sync {
    /// Handle one authorized action and optionally return a response payload.
    async fn handle_action(
        &self,
        event: &SlackInteractiveEvent,
        action: &SlackInteractiveAction,
    ) -> HermesResult<Option<Value>>;
}

enum SeenEnvelope {
    InFlight(tokio::sync::watch::Receiver<Option<SlackSocketAck>>),
    Completed(SlackSocketAck),
}

#[derive(Default)]
struct SeenEnvelopes {
    order: VecDeque<String>,
    entries: BTreeMap<String, SeenEnvelope>,
}

impl SeenEnvelopes {
    fn insert_in_flight(
        &mut self,
        envelope_id: String,
        receiver: tokio::sync::watch::Receiver<Option<SlackSocketAck>>,
        max_seen_envelopes: usize,
    ) {
        self.order.push_back(envelope_id.clone());
        self.entries
            .insert(envelope_id, SeenEnvelope::InFlight(receiver));
        self.evict_completed(max_seen_envelopes);
    }

    fn complete(
        &mut self,
        envelope_id: &str,
        acknowledgement: SlackSocketAck,
        max_seen_envelopes: usize,
    ) {
        if matches!(
            self.entries.get(envelope_id),
            Some(SeenEnvelope::InFlight(_))
        ) {
            self.entries.insert(
                envelope_id.to_owned(),
                SeenEnvelope::Completed(acknowledgement),
            );
        }
        self.evict_completed(max_seen_envelopes);
    }

    fn evict_completed(&mut self, max_seen_envelopes: usize) {
        while self.entries.len() > max_seen_envelopes {
            let Some(position) = self.order.iter().position(|envelope_id| {
                matches!(
                    self.entries.get(envelope_id),
                    Some(SeenEnvelope::Completed(_))
                )
            }) else {
                break;
            };
            let Some(oldest) = self.order.remove(position) else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }
}

fn lock_seen(seen: &std::sync::Mutex<SeenEnvelopes>) -> std::sync::MutexGuard<'_, SeenEnvelopes> {
    match seen.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct InFlightGuard<'a> {
    seen: &'a std::sync::Mutex<SeenEnvelopes>,
    envelope_id: String,
    completion: tokio::sync::watch::Sender<Option<SlackSocketAck>>,
    neutral_acknowledgement: SlackSocketAck,
    max_seen_envelopes: usize,
    completed: bool,
}

impl InFlightGuard<'_> {
    fn complete(mut self, acknowledgement: SlackSocketAck) {
        self.finish(acknowledgement);
    }

    fn finish(&mut self, acknowledgement: SlackSocketAck) {
        {
            let mut seen = lock_seen(self.seen);
            seen.complete(
                &self.envelope_id,
                acknowledgement.clone(),
                self.max_seen_envelopes,
            );
        }
        let _ = self.completion.send(Some(acknowledgement));
        self.completed = true;
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.finish(self.neutral_acknowledgement.clone());
        }
    }
}

async fn wait_for_acknowledgement(
    mut receiver: tokio::sync::watch::Receiver<Option<SlackSocketAck>>,
    neutral_acknowledgement: SlackSocketAck,
) -> SlackSocketAck {
    loop {
        let completed = receiver.borrow_and_update().as_ref().cloned();
        if let Some(acknowledgement) = completed {
            return acknowledgement;
        }
        if receiver.changed().await.is_err() {
            return match receiver.borrow_and_update().as_ref() {
                Some(acknowledgement) => acknowledgement.clone(),
                None => neutral_acknowledgement,
            };
        }
    }
}

/// Allowlist-guarded dispatcher with window-bounded action deduplication.
///
/// Deduplication is window-limited to `max_seen_envelopes` entries, with
/// completed entries evicted in FIFO order. Concurrent retries share the
/// in-flight result without holding a lock across handler execution. In-flight
/// entries are retained until completion, even if that temporarily exceeds the
/// configured window.
pub struct SlackSocketDispatcher {
    allowlist: SlackClickerAllowlist,
    handlers: BTreeMap<String, Arc<dyn SlackActionHandler>>,
    max_seen_envelopes: usize,
    seen: std::sync::Mutex<SeenEnvelopes>,
}

impl SlackSocketDispatcher {
    /// Construct a dispatcher with explicit handlers and a bounded dedup window.
    ///
    /// `max_seen_envelopes` is clamped to `1..=4096`; zero cannot disable dedup.
    pub fn new(
        allowlist: SlackClickerAllowlist,
        handlers: BTreeMap<String, Arc<dyn SlackActionHandler>>,
        max_seen_envelopes: usize,
    ) -> Self {
        Self {
            allowlist,
            handlers,
            max_seen_envelopes: max_seen_envelopes.clamp(1, MAX_SLACK_SEEN_ENVELOPES_LIMIT),
            seen: std::sync::Mutex::new(SeenEnvelopes::default()),
        }
    }

    /// Register or replace one action handler after sanitizing its action ID.
    pub fn register_handler(
        &mut self,
        action_id: impl Into<String>,
        handler: Arc<dyn SlackActionHandler>,
    ) -> HermesResult<()> {
        let action_id =
            required_sanitized_value(&action_id.into(), "action_id", MAX_SLACK_ID_BYTES)?;
        self.handlers.insert(action_id, handler);
        Ok(())
    }

    /// Configured maximum number of cached envelope acknowledgments.
    pub fn max_seen_envelopes(&self) -> usize {
        self.max_seen_envelopes
    }

    /// Parse, deduplicate, authorize, and dispatch one raw Socket Mode envelope.
    ///
    /// `hello` and `disconnect` need no acknowledgment. Denied callbacks,
    /// unsupported actions, handler failures, and oversized handler responses all
    /// receive static, secret-free failure notices rather than internal errors.
    pub async fn handle_envelope_json(&self, raw: &str) -> HermesResult<Option<SlackSocketAck>> {
        enum DispatchAttempt {
            New(tokio::sync::watch::Sender<Option<SlackSocketAck>>),
            Retry(tokio::sync::watch::Receiver<Option<SlackSocketAck>>),
        }

        let envelope = parse_slack_socket_envelope(raw, MAX_SLACK_ENVELOPE_BYTES)?;
        if matches!(
            envelope.envelope_type,
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect
        ) {
            return Ok(None);
        }
        let neutral_acknowledgement =
            neutral_acknowledgement(&envelope.envelope_id, "action_failed")?;
        let attempt = {
            let mut seen = lock_seen(&self.seen);
            match seen.entries.get(&envelope.envelope_id) {
                Some(SeenEnvelope::Completed(acknowledgement)) => {
                    return Ok(Some(acknowledgement.clone()));
                }
                Some(SeenEnvelope::InFlight(receiver)) => DispatchAttempt::Retry(receiver.clone()),
                None => {
                    let (completion, receiver) = tokio::sync::watch::channel(None);
                    seen.insert_in_flight(
                        envelope.envelope_id.clone(),
                        receiver,
                        self.max_seen_envelopes,
                    );
                    DispatchAttempt::New(completion)
                }
            }
        };
        let completion = match attempt {
            DispatchAttempt::Retry(receiver) => {
                let acknowledgement =
                    wait_for_acknowledgement(receiver, neutral_acknowledgement).await;
                return Ok(Some(acknowledgement));
            }
            DispatchAttempt::New(completion) => completion,
        };
        let guard = InFlightGuard {
            seen: &self.seen,
            envelope_id: envelope.envelope_id.clone(),
            completion,
            neutral_acknowledgement,
            max_seen_envelopes: self.max_seen_envelopes,
            completed: false,
        };
        match self.dispatch_envelope(&envelope).await {
            Ok(Some(acknowledgement)) => {
                guard.complete(acknowledgement.clone());
                Ok(Some(acknowledgement))
            }
            outcome => outcome,
        }
    }

    /// Run a Slack Socket Mode session over a connected WebSocket.
    ///
    /// The loop reads frames until Slack sends a `disconnect` envelope, the
    /// peer closes the connection, the stream reaches EOF, or `shutdown`
    /// becomes `true`. Oversized text frames are skipped without invoking
    /// handlers; every other valid text frame is dispatched through
    /// [`Self::handle_envelope_json`].
    ///
    /// # Errors
    ///
    /// Returns an error when an envelope is invalid or a WebSocket send or
    /// receive operation fails.
    pub async fn run_slack_socket_session<S>(
        &self,
        mut socket: S,
        mut shutdown: watch::Receiver<bool>,
    ) -> HermesResult<SlackSocketStopReason>
    where
        S: Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>>
            + Sink<Message, Error = tokio_tungstenite::tungstenite::Error>
            + Unpin,
    {
        let mut shutdown_wait = std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
        loop {
            let message = tokio::select! {
                biased;
                () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                message = socket.next() => message,
            };
            let Some(message) = message else {
                return Ok(SlackSocketStopReason::Closed);
            };
            let message = message.map_err(|error| slack_socket_transport_error(&error))?;
            match message {
                Message::Text(text) => {
                    if text.len() > MAX_SLACK_ENVELOPE_BYTES {
                        tracing::warn!(
                            bytes = text.len(),
                            limit = MAX_SLACK_ENVELOPE_BYTES,
                            "skipping oversized Slack Socket Mode text frame"
                        );
                        continue;
                    }
                    let is_disconnect = matches!(
                        parse_slack_socket_envelope(text.as_str(), MAX_SLACK_ENVELOPE_BYTES)?
                            .envelope_type,
                        SlackEnvelopeKind::Disconnect
                    );
                    let acknowledgement = tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        acknowledgement = self.handle_envelope_json(text.as_str()) => acknowledgement,
                    }?;
                    if let Some(acknowledgement) = acknowledgement {
                        tokio::select! {
                            biased;
                            () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                            result = socket
                                .send(Message::Text(acknowledgement.to_json()?.into())) => result,
                        }
                        .map_err(|error| slack_socket_transport_error(&error))?;
                    }
                    if is_disconnect {
                        return Ok(SlackSocketStopReason::Disconnect);
                    }
                }
                Message::Ping(payload) => {
                    tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        result = socket.send(Message::Pong(payload)) => result,
                    }
                    .map_err(|error| slack_socket_transport_error(&error))?;
                }
                Message::Close(_) => {
                    tokio::select! {
                        biased;
                        () = &mut shutdown_wait => return Ok(SlackSocketStopReason::Shutdown),
                        _ = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            socket.flush(),
                        ) => {}
                    }
                    return Ok(SlackSocketStopReason::Closed);
                }
                _ => {}
            }
        }
    }

    async fn dispatch_envelope(
        &self,
        envelope: &SlackSocketEnvelope,
    ) -> HermesResult<Option<SlackSocketAck>> {
        match envelope.envelope_type {
            SlackEnvelopeKind::Interactive => self.dispatch_interactive(envelope).await,
            SlackEnvelopeKind::EventsApi
            | SlackEnvelopeKind::SlashCommands
            | SlackEnvelopeKind::Unknown => {
                build_slack_socket_ack(envelope.envelope_id.clone(), None).map(Some)
            }
            SlackEnvelopeKind::Hello | SlackEnvelopeKind::Disconnect => Ok(None),
        }
    }

    async fn dispatch_interactive(
        &self,
        envelope: &SlackSocketEnvelope,
    ) -> HermesResult<Option<SlackSocketAck>> {
        let event = parse_slack_interactive_event(envelope)?;
        if !self.allowlist.is_allowed(&event) {
            return neutral_acknowledgement(&envelope.envelope_id, "action_not_allowed").map(Some);
        }
        let mut matched = false;
        let mut responses = Vec::new();
        for action in &event.actions {
            let Some(handler) = self.handlers.get(&action.action_id) else {
                continue;
            };
            matched = true;
            match handler.handle_action(&event, action).await {
                Ok(Some(response)) => responses.push(response),
                Ok(None) => {}
                Err(_) => {
                    return neutral_acknowledgement(&envelope.envelope_id, "action_failed")
                        .map(Some);
                }
            }
        }
        if !matched {
            return neutral_acknowledgement(&envelope.envelope_id, "unsupported_action").map(Some);
        }
        let payload = if responses.is_empty() {
            None
        } else if responses.len() == 1 {
            responses.pop()
        } else {
            Some(Value::Array(responses))
        };
        match build_slack_socket_ack(envelope.envelope_id.clone(), payload) {
            Ok(acknowledgement) => Ok(Some(acknowledgement)),
            Err(_) => neutral_acknowledgement(&envelope.envelope_id, "action_failed").map(Some),
        }
    }
}

impl fmt::Debug for SlackSocketDispatcher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketDispatcher")
            .field("allowlist", &self.allowlist)
            .field("handler_count", &self.handlers.len())
            .field("max_seen_envelopes", &self.max_seen_envelopes)
            .finish_non_exhaustive()
    }
}

fn neutral_acknowledgement(envelope_id: &str, notice: &str) -> HermesResult<SlackSocketAck> {
    build_slack_socket_ack(
        envelope_id,
        Some(serde_json::json!({"ok": false, "error": notice})),
    )
}

async fn wait_for_slack_socket_shutdown(shutdown: &mut watch::Receiver<bool>) {
    loop {
        let requested = *shutdown.borrow();
        if requested {
            return;
        }
        if shutdown.changed().await.is_err() {
            return;
        }
    }
}

fn slack_socket_transport_error(_error: &tokio_tungstenite::tungstenite::Error) -> HermesError {
    tracing::debug!("Slack Socket Mode WebSocket transport failure");
    HermesError::Protocol("Slack Socket Mode WebSocket transport failure".to_owned())
}

/// Slack Web API endpoint used to obtain a fresh Socket Mode URL.
pub const SLACK_APPS_CONNECTIONS_OPEN_URL: &str = "https://slack.com/api/apps.connections.open";
/// Maximum accepted response from `apps.connections.open`.
pub const MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES: usize = 64 * 1024;

const MAX_SLACK_SOCKET_URL_BYTES: usize = 16 * 1024;
const SLACK_DNS_TIMEOUT: Duration = Duration::from_secs(10);
const SLACK_OPEN_TIMEOUT: Duration = Duration::from_secs(20);
const SLACK_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_SLACK_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_SLACK_RECONNECT_DELAY: Duration = Duration::from_secs(30);

/// Maps Socket Mode approval buttons to the shared gateway approval broker.
pub struct SlackApprovalActionHandler {
    broker: Arc<crate::server::GatewayApprovalBroker>,
}

impl SlackApprovalActionHandler {
    /// Create an approval action handler backed by `broker`.
    pub fn new(broker: Arc<crate::server::GatewayApprovalBroker>) -> Self {
        Self { broker }
    }
}

#[async_trait::async_trait]
impl SlackActionHandler for SlackApprovalActionHandler {
    async fn handle_action(
        &self,
        event: &SlackInteractiveEvent,
        action: &SlackInteractiveAction,
    ) -> HermesResult<Option<Value>> {
        // Interactive callbacks do not execute turns: Slack messages enter
        // through the signed webhook route, which pins the channel's shared
        // audience before running the turn. Here we only settle an already
        // parked prompt, and the broker resolves the call ID only when exactly
        // one session owns that alias.
        if event.callback_type != "block_actions"
            || event.actions.len() != 1
            || action.action_type != "button"
        {
            return Err(HermesError::Validation(
                "Slack approval requires exactly one block_actions button".to_owned(),
            ));
        }
        let choice = match action.action_id.as_str() {
            "approve" => ApprovalChoice::ApproveOnce,
            "approve_session" => ApprovalChoice::ApproveSession,
            "approve_always" => ApprovalChoice::ApproveAlways,
            "deny" => ApprovalChoice::Deny,
            _ => {
                return Err(HermesError::Validation(
                    "unsupported Slack approval action".to_owned(),
                ));
            }
        };
        let approval_id = action.value.trim();
        if approval_id.is_empty() || approval_id.eq_ignore_ascii_case("current") {
            return Err(HermesError::Validation(
                "Slack approval requires a registered call ID".to_owned(),
            ));
        }
        let response = self.broker.respond_by_call_id_for_actor(
            approval_id,
            choice,
            Some(event.user_id.as_str()),
        );
        let (accepted, actor_denied) = match response {
            crate::server::ApprovalResponse::Settled(_) => (true, false),
            crate::server::ApprovalResponse::ActorDenied => (false, true),
            crate::server::ApprovalResponse::NotFound => (false, false),
        };
        tracing::info!(
            target: "hermes::audit::approval",
            platform = "slack",
            actor_id = crate::server::sanitize_audit_identifier(&event.user_id),
            team_id = crate::server::sanitize_audit_identifier(&event.team_id),
            channel_id = crate::server::sanitize_audit_identifier(&event.channel_id),
            decision = ?choice,
            accepted,
            actor_denied,
            "Slack approval action resolved"
        );
        if actor_denied {
            return Err(HermesError::Validation(
                "Only configured approvers may answer this approval".to_owned(),
            ));
        }
        if !accepted {
            return Err(HermesError::Validation(
                "Slack approval action has no matching pending approval".to_owned(),
            ));
        }
        Ok(Some(serde_json::json!({"ok": true})))
    }
}

/// Production Slack Socket Mode reconnect runner.
pub struct SlackSocketRunner {
    app_token: SecretString,
    dispatcher: Arc<SlackSocketDispatcher>,
    connections_open_url: reqwest::Url,
    allow_private_connections: bool,
    open_timeout: Duration,
    connect_timeout: Duration,
    initial_reconnect_delay: Duration,
    max_reconnect_delay: Duration,
}

impl SlackSocketRunner {
    /// Construct a production runner with an app-level token and dispatcher.
    ///
    /// `SLACK_BOT_TOKEN` is deliberately not required: `apps.connections.open`
    /// authenticates with the `xapp-` app-level token alone.
    pub fn new(
        app_token: SecretString,
        dispatcher: Arc<SlackSocketDispatcher>,
    ) -> HermesResult<Self> {
        validate_slack_app_token(&app_token)?;
        let connections_open_url = reqwest::Url::parse(SLACK_APPS_CONNECTIONS_OPEN_URL)
            .map_err(|_| slack_protocol_error("invalid Slack connections-open endpoint"))?;
        Ok(Self {
            app_token,
            dispatcher,
            connections_open_url,
            allow_private_connections: false,
            open_timeout: SLACK_OPEN_TIMEOUT,
            connect_timeout: SLACK_CONNECT_TIMEOUT,
            initial_reconnect_delay: DEFAULT_SLACK_RECONNECT_DELAY,
            max_reconnect_delay: MAX_SLACK_RECONNECT_DELAY,
        })
    }

    /// Access the allowlist-guarded, retry-deduplicating dispatcher.
    pub fn dispatcher(&self) -> &Arc<SlackSocketDispatcher> {
        &self.dispatcher
    }

    /// Run until shutdown, refreshing the Socket Mode URL on every reconnect.
    pub async fn run(&self, mut shutdown: watch::Receiver<bool>) -> HermesResult<()> {
        let mut reconnect_delay = self.initial_reconnect_delay;
        loop {
            let attempt_shutdown = shutdown.clone();
            let outcome = {
                let attempt = async {
                    let socket_url = self.open_connection().await?;
                    self.run_connection(&socket_url, attempt_shutdown).await
                };
                let mut shutdown_wait =
                    std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
                tokio::select! {
                    biased;
                    () = &mut shutdown_wait => return Ok(()),
                    outcome = attempt => outcome,
                }
            };
            match outcome {
                Ok(SlackSocketStopReason::Shutdown) => return Ok(()),
                Ok(reason) => {
                    reconnect_delay = self.initial_reconnect_delay;
                    tracing::warn!(?reason, "Slack Socket Mode session ended; reconnecting");
                }
                Err(error) => {
                    tracing::warn!(%error, "Slack Socket Mode connection failed; reconnecting");
                }
            }
            {
                let sleep = tokio::time::sleep(reconnect_delay);
                let mut shutdown_wait =
                    std::pin::pin!(wait_for_slack_socket_shutdown(&mut shutdown));
                tokio::select! {
                    biased;
                    () = &mut shutdown_wait => return Ok(()),
                    () = sleep => {}
                }
            }
            reconnect_delay = reconnect_delay
                .checked_mul(2)
                .unwrap_or(self.max_reconnect_delay)
                .min(self.max_reconnect_delay);
        }
    }

    async fn open_connection(&self) -> HermesResult<reqwest::Url> {
        let addresses =
            resolve_slack_addresses(&self.connections_open_url, self.allow_private_connections)
                .await?;
        let client =
            build_slack_http_client(&self.connections_open_url, &addresses, self.open_timeout)?;
        let response = client
            .post(self.connections_open_url.clone())
            .bearer_auth(self.app_token.expose_secret())
            .send()
            .await
            .map_err(|_| slack_provider_error("Slack apps.connections.open transport failure"))?;
        let body = read_slack_response_body(response).await?;
        parse_slack_connections_open_response(&body, self.allow_private_connections)
    }

    async fn run_connection(
        &self,
        socket_url: &reqwest::Url,
        shutdown: watch::Receiver<bool>,
    ) -> HermesResult<SlackSocketStopReason> {
        let addresses = resolve_slack_addresses(socket_url, self.allow_private_connections).await?;
        let connect = async {
            let stream = tokio::net::TcpStream::connect(addresses.as_slice())
                .await
                .map_err(|_| slack_provider_error("Slack Socket Mode TCP connection failed"))?;
            let config = WebSocketConfig::default()
                .max_message_size(Some(MAX_SLACK_ENVELOPE_BYTES))
                .max_frame_size(Some(MAX_SLACK_ENVELOPE_BYTES));
            let connector = if socket_url.scheme() == "ws" {
                Some(Connector::Plain)
            } else {
                None
            };
            let (socket, _) =
                client_async_tls_with_config(socket_url.as_str(), stream, Some(config), connector)
                    .await
                    .map_err(|_| {
                        slack_protocol_error("Slack Socket Mode WebSocket handshake failed")
                    })?;
            Ok::<_, HermesError>(socket)
        };
        let socket = tokio::time::timeout(self.connect_timeout, connect)
            .await
            .map_err(|_| HermesError::Timeout("Slack Socket Mode connection".to_owned()))??;
        self.dispatcher
            .run_slack_socket_session(socket, shutdown)
            .await
    }
}

impl fmt::Debug for SlackSocketRunner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackSocketRunner")
            .field("app_token", &"[REDACTED]")
            .field("dispatcher", &self.dispatcher)
            .field("connections_open_url", &"[REDACTED]")
            .field("allow_private_connections", &self.allow_private_connections)
            .field("open_timeout", &self.open_timeout)
            .field("connect_timeout", &self.connect_timeout)
            .field("initial_reconnect_delay", &self.initial_reconnect_delay)
            .field("max_reconnect_delay", &self.max_reconnect_delay)
            .finish()
    }
}

fn validate_slack_app_token(token: &SecretString) -> HermesResult<()> {
    let token = token.expose_secret();
    let valid = token
        .strip_prefix("xapp-")
        .is_some_and(|suffix| !suffix.is_empty())
        && token.len() <= 512
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
    if valid {
        Ok(())
    } else {
        Err(HermesError::Config(
            "SLACK_APP_TOKEN must be a valid xapp- app-level token".to_owned(),
        ))
    }
}

#[derive(Deserialize)]
struct SlackConnectionsOpenResponse {
    ok: bool,
    url: Option<String>,
}

fn parse_slack_connections_open_response(
    body: &[u8],
    allow_loopback: bool,
) -> HermesResult<reqwest::Url> {
    if body.len() > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES {
        return Err(slack_protocol_error(
            "Slack apps.connections.open response exceeded the size limit",
        ));
    }
    let response: SlackConnectionsOpenResponse = serde_json::from_slice(body)
        .map_err(|_| slack_protocol_error("Slack apps.connections.open returned malformed JSON"))?;
    if !response.ok {
        return Err(slack_provider_error(
            "Slack apps.connections.open rejected the request",
        ));
    }
    let socket_url = response
        .url
        .ok_or_else(|| slack_protocol_error("Slack apps.connections.open omitted a URL"))?;
    validate_slack_socket_url_with_policy(&socket_url, allow_loopback)
}

/// Validate a Slack-issued Socket Mode WebSocket URL for production use.
///
/// Only credential-free `wss://` URLs on a `*.slack.com` subdomain are accepted.
/// The raw URL is never echoed into errors because its query contains a ticket.
pub fn validate_slack_socket_url(raw: &str) -> HermesResult<reqwest::Url> {
    validate_slack_socket_url_with_policy(raw, false)
}

fn validate_slack_socket_url_with_policy(
    raw: &str,
    allow_loopback: bool,
) -> HermesResult<reqwest::Url> {
    let malformed = || {
        HermesError::Security(
            "Slack Socket Mode URL failed scheme, host, credential, or fragment validation"
                .to_owned(),
        )
    };
    if raw.is_empty() || raw.len() > MAX_SLACK_SOCKET_URL_BYTES || raw.trim() != raw {
        return Err(malformed());
    }
    let raw_authority_contains_at = raw.split_once("://").is_some_and(|(_, remainder)| {
        remainder
            .split(['/', '\\', '?', '#'])
            .next()
            .is_some_and(|authority| authority.contains('@'))
    });
    if raw_authority_contains_at {
        return Err(malformed());
    }
    let url = reqwest::Url::parse(raw).map_err(|_| malformed())?;
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return Err(malformed());
    }
    if allow_loopback {
        let loopback = url.host_str().is_some_and(|host| {
            host.trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|address| address.is_loopback())
        });
        if !loopback || !matches!(url.scheme(), "ws" | "wss") {
            return Err(malformed());
        }
        return Ok(url);
    }
    let slack_host = url
        .domain()
        .is_some_and(|domain| domain.ends_with(".slack.com"));
    if url.scheme() != "wss" || !slack_host || url.port().is_some_and(|port| port != 443) {
        return Err(malformed());
    }
    Ok(url)
}

fn slack_dns_target(url: &reqwest::Url) -> HermesResult<String> {
    let mut validation_url = url.clone();
    let scheme_valid = match url.scheme() {
        "ws" => validation_url.set_scheme("http").is_ok(),
        "wss" => validation_url.set_scheme("https").is_ok(),
        "http" | "https" => true,
        _ => false,
    };
    if !scheme_valid
        || validation_url.set_username("").is_err()
        || validation_url.set_password(None).is_err()
    {
        return Err(slack_protocol_error(
            "invalid Slack URL for address validation",
        ));
    }
    validation_url.set_path("");
    validation_url.set_query(None);
    validation_url.set_fragment(None);
    Ok(validation_url.as_str().to_owned())
}

const MAX_CONCURRENT_SLACK_DNS_LOOKUPS: usize = 16;

static SLACK_DNS_LOOKUP_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> = LazyLock::new(|| {
    Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_SLACK_DNS_LOOKUPS,
    ))
});

async fn resolve_slack_addresses(
    url: &reqwest::Url,
    allow_private: bool,
) -> HermesResult<Vec<SocketAddr>> {
    let raw = slack_dns_target(url)?;
    let deadline = tokio::time::Instant::now()
        .checked_add(SLACK_DNS_TIMEOUT)
        .ok_or_else(|| HermesError::Timeout("Slack DNS resolution clock overflow".to_owned()))?;
    let permit = tokio::time::timeout_at(
        deadline,
        Arc::clone(&SLACK_DNS_LOOKUP_SEMAPHORE).acquire_owned(),
    )
    .await
    .map_err(|_| {
        HermesError::Timeout("Slack DNS resolution timed out waiting for a lookup slot".to_owned())
    })?
    .map_err(|_| slack_protocol_error("Slack DNS semaphore closed unexpectedly"))?;
    let lookup = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&raw, allow_private)
    });
    let (_, addresses) = tokio::time::timeout_at(deadline, lookup)
        .await
        .map_err(|_| HermesError::Timeout("Slack DNS resolution".to_owned()))?
        .map_err(|_| slack_protocol_error("Slack DNS task failed"))?
        .map_err(|_| HermesError::Security("Slack endpoint failed SSRF validation".to_owned()))?;
    Ok(addresses)
}

fn build_slack_http_client(
    url: &reqwest::Url,
    addresses: &[SocketAddr],
    timeout: Duration,
) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(timeout);
    if let Some(domain) = url.domain() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|_| slack_provider_error("failed to build Slack HTTP client"))
}

async fn read_slack_response_body(mut response: reqwest::Response) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES as u64)
    {
        return Err(slack_protocol_error(
            "Slack apps.connections.open response exceeded the size limit",
        ));
    }
    let status = response.status();
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| slack_provider_error("Slack response body read failed"))?
    {
        if body.len().saturating_add(chunk.len()) > MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES {
            return Err(slack_protocol_error(
                "Slack apps.connections.open response exceeded the size limit",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        return Err(slack_provider_error(
            "Slack apps.connections.open returned an HTTP error",
        ));
    }
    Ok(body)
}

fn slack_protocol_error(message: &str) -> HermesError {
    HermesError::Protocol(message.to_owned())
}

fn slack_provider_error(message: &str) -> HermesError {
    HermesError::Provider(message.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::time::timeout;
    use tokio_tungstenite::{accept_async, connect_async};

    use super::*;

    struct TestHandler {
        calls: Arc<AtomicUsize>,
        response: Option<Value>,
        fail: bool,
    }

    impl TestHandler {
        fn new(calls: Arc<AtomicUsize>, response: Option<Value>) -> Self {
            Self {
                calls,
                response,
                fail: false,
            }
        }

        fn failing(calls: Arc<AtomicUsize>) -> Self {
            Self {
                calls,
                response: None,
                fail: true,
            }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for TestHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err(HermesError::Provider(
                    "plugin failed with super-secret-token".to_owned(),
                ))
            } else {
                Ok(self.response.clone())
            }
        }
    }

    struct BarrierHandler {
        calls: Arc<AtomicUsize>,
        started: Arc<tokio::sync::Barrier>,
        release: Arc<tokio::sync::Barrier>,
    }

    impl BarrierHandler {
        fn new(
            calls: Arc<AtomicUsize>,
            started: Arc<tokio::sync::Barrier>,
            release: Arc<tokio::sync::Barrier>,
        ) -> Self {
            Self {
                calls,
                started,
                release,
            }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for BarrierHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.wait().await;
            self.release.wait().await;
            Ok(Some(json!({"handled": true})))
        }
    }

    struct PendingHandler {
        calls: Arc<AtomicUsize>,
        started: Arc<tokio::sync::Barrier>,
    }

    impl PendingHandler {
        fn new(calls: Arc<AtomicUsize>, started: Arc<tokio::sync::Barrier>) -> Self {
            Self { calls, started }
        }
    }

    #[async_trait::async_trait]
    impl SlackActionHandler for PendingHandler {
        async fn handle_action(
            &self,
            _event: &SlackInteractiveEvent,
            _action: &SlackInteractiveAction,
        ) -> HermesResult<Option<Value>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.started.wait().await;
            std::future::pending::<HermesResult<Option<Value>>>().await
        }
    }

    fn handler_map(
        action_id: &str,
        handler: Arc<TestHandler>,
    ) -> BTreeMap<String, Arc<dyn SlackActionHandler>> {
        BTreeMap::from([(action_id.to_owned(), handler as Arc<dyn SlackActionHandler>)])
    }

    fn interactive_raw(
        envelope_id: &str,
        user_id: &str,
        team_id: &str,
        channel_id: &str,
        action_id: &str,
    ) -> String {
        json!({
            "envelope_id": envelope_id,
            "type": "interactive",
            "accepts_response_payload": true,
            "retry_attempt": 0,
            "payload": {
                "type": "block_actions",
                "team": {"id": team_id},
                "channel": {"id": channel_id},
                "user": {"id": user_id},
                "trigger_id": "trigger-1",
                "message": {"ts": "1700000000.000100"},
                "actions": [{
                    "action_id": action_id,
                    "block_id": "block-1",
                    "value": "value-1",
                    "type": "button"
                }],
                "token": "unused-secret-token"
            }
        })
        .to_string()
    }

    fn parse_event(user_id: &str, team_id: &str, channel_id: &str) -> SlackInteractiveEvent {
        let envelope = parse_slack_socket_envelope(
            &interactive_raw("event-1", user_id, team_id, channel_id, "approve"),
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        parse_slack_interactive_event(&envelope).unwrap()
    }

    fn approval_action(approval_id: &str) -> (SlackInteractiveEvent, SlackInteractiveAction) {
        let mut event = parse_event("U1", "T1", "C1");
        event.actions[0].value = approval_id.to_owned();
        let action = event.actions[0].clone();
        (event, action)
    }

    #[tokio::test]
    async fn slack_approval_rejects_current_raw_session_and_unregistered_ids() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let _pending = broker.register("raw-session-key");

        for approval_id in ["current", "CURRENT", "raw-session-key", "unregistered-call"] {
            let (event, action) = approval_action(approval_id);
            assert!(
                handler.handle_action(&event, &action).await.is_err(),
                "accepted {approval_id}"
            );
        }
        assert_eq!(broker.pending_count(), 1);
    }

    #[tokio::test]
    async fn slack_approval_rejects_wrong_callback_action_type_and_multiple_actions() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let _pending = broker.register("slack-session");
        broker.associate_call_id("slack-session", "slack-call");

        let (mut event, action) = approval_action("slack-call");
        event.callback_type = "view_submission".to_owned();
        assert!(handler.handle_action(&event, &action).await.is_err());

        let (mut event, mut action) = approval_action("slack-call");
        action.action_type = "overflow".to_owned();
        event.actions[0].action_type = action.action_type.clone();
        assert!(handler.handle_action(&event, &action).await.is_err());

        let (mut event, action) = approval_action("slack-call");
        event.actions.push(action.clone());
        assert!(handler.handle_action(&event, &action).await.is_err());
        assert_eq!(broker.pending_count(), 1);
    }

    #[tokio::test]
    async fn slack_approval_approves_a_registered_call_id_once() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let pending = broker.register("slack-session");
        broker.associate_call_id("slack-session", "slack-call");
        let (event, action) = approval_action("slack-call");

        let response = handler
            .handle_action(&event, &action)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response, json!({"ok": true}));
        assert_eq!(pending.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert!(handler.handle_action(&event, &action).await.is_err());
        assert_eq!(broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn slack_approval_refuses_unlisted_actor_without_consuming_the_prompt() {
        let broker = Arc::new(crate::server::GatewayApprovalBroker::new());
        let handler = SlackApprovalActionHandler::new(Arc::clone(&broker));
        let mut pending = broker.register_scoped_for_audience(
            "slack-call",
            "slack-session",
            true,
            true,
            "",
            hermes_core::ApprovalAudience::for_chat_type("channel")
                .with_approvers(vec!["12345".to_owned()], true),
        );
        broker.associate_call_id("slack-session", "slack-call");
        let (mut event, action) = approval_action("slack-call");
        event.user_id = "99999".to_owned();

        let error = handler.handle_action(&event, &action).await.unwrap_err();
        assert!(error.to_string().contains("Only configured approvers"));
        assert!(pending.try_recv().is_err());
        assert_eq!(broker.pending_count(), 1);

        event.user_id = "12345".to_owned();
        let response = handler
            .handle_action(&event, &action)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response, json!({"ok": true}));
        assert_eq!(pending.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(broker.pending_count(), 0);
    }

    #[test]
    fn parses_hello_disconnect_and_round_trips_ack_json() {
        let hello = parse_slack_socket_envelope(
            r#"{"type":"hello","connection_info":{"app_id":"A1"}}"#,
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(hello.envelope_type, SlackEnvelopeKind::Hello);
        assert_eq!(hello.envelope_id, "");
        assert!(hello.payload.is_null());

        let disconnect = parse_slack_socket_envelope(
            r#"{"type":"disconnect","envelope_id":"bye-1","reason":"requested"}"#,
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(disconnect.envelope_type, SlackEnvelopeKind::Disconnect);
        assert_eq!(disconnect.envelope_id, "bye-1");

        let ack = build_slack_socket_ack("event-1", Some(json!({"ok": true}))).unwrap();
        let encoded = ack.to_json().unwrap();
        let decoded: SlackSocketAck = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, ack);
        assert_eq!(
            serde_json::from_str::<Value>(&encoded).unwrap()["payload"]["ok"],
            true
        );
        assert!(!format!("{ack:?}").contains("event-1"));
    }

    #[test]
    fn parses_typed_interactive_block_actions() {
        let envelope = parse_slack_socket_envelope(
            &interactive_raw("event-1", "U1", "T1", "C1", "approve"),
            MAX_SLACK_ENVELOPE_BYTES,
        )
        .unwrap();
        assert_eq!(envelope.envelope_type, SlackEnvelopeKind::Interactive);
        assert!(envelope.accepts_response_payload);
        assert_eq!(envelope.retry_attempt, Some(0));
        let event = parse_slack_interactive_event(&envelope).unwrap();
        assert_eq!(event.callback_type, "block_actions");
        assert_eq!(event.team_id, "T1");
        assert_eq!(event.channel_id, "C1");
        assert_eq!(event.user_id, "U1");
        assert_eq!(event.trigger_id, "trigger-1");
        assert_eq!(event.message_ts, "1700000000.000100");
        assert_eq!(event.actions.len(), 1);
        let action = &event.actions[0];
        assert_eq!(action.action_id, "approve");
        assert_eq!(action.block_id, "block-1");
        assert_eq!(action.value, "value-1");
        assert_eq!(action.action_type, "button");
        let debug = format!("{event:?} {action:?}");
        assert!(!debug.contains("U1"));
        assert!(!debug.contains("approve"));
        assert!(!debug.contains("value-1"));
    }

    #[test]
    fn rejects_oversized_malformed_and_invalid_envelopes() {
        let oversized = " ".repeat(MAX_SLACK_ENVELOPE_BYTES + 1);
        assert!(parse_slack_socket_envelope(&oversized, MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(parse_slack_socket_envelope("{}", 0).is_err());
        assert!(parse_slack_socket_envelope("{", MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(parse_slack_socket_envelope("[]", MAX_SLACK_ENVELOPE_BYTES).is_err());
        for raw in [
            r#"{"type":"events_api","envelope_id":""}"#,
            r#"{"type":"events_api","envelope_id":"  "}"#,
            r#"{"type":"events_api","envelope_id":"bad\u0000id"}"#,
            r#"{"type":"events_api","envelope_id":"bad\nid"}"#,
            r#"{"type":"events_api"}"#,
            r#"{"type":"events_api","envelope_id":null}"#,
            r#"{"envelope_id":"event-1"}"#,
            r#"{"type":"events_api","envelope_id":"event-1","retry_attempt":-1}"#,
            r#"{"type":"events_api","envelope_id":"event-1","accepts_response_payload":"yes"}"#,
        ] {
            assert!(
                parse_slack_socket_envelope(raw, MAX_SLACK_ENVELOPE_BYTES).is_err(),
                "{raw}"
            );
        }
        let long_id = "x".repeat(MAX_SLACK_ENVELOPE_ID_BYTES + 1);
        let raw = json!({"type": "events_api", "envelope_id": long_id}).to_string();
        assert!(parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).is_err());
        assert!(build_slack_socket_ack("bad\u{202E}", None).is_err());
    }

    #[test]
    fn rejects_whitespace_and_invisible_envelope_ids() {
        for envelope_id in [
            " id ",
            "id with space",
            "id\u{2003}with-unicode-space",
            "bad\u{00AD}id",
            "bad\u{180E}id",
            "bad\u{FFF9}id",
            "bad\u{E0001}id",
        ] {
            let raw = json!({"type": "events_api", "envelope_id": envelope_id}).to_string();
            assert!(
                parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).is_err(),
                "{envelope_id:?}"
            );
            assert!(
                build_slack_socket_ack(envelope_id, None).is_err(),
                "{envelope_id:?}"
            );
        }
    }

    #[test]
    fn rejects_more_than_sixteen_actions() {
        let actions: Vec<Value> = (0..=MAX_SLACK_ACTIONS)
            .map(|index| {
                json!({
                    "action_id": format!("action-{index}"),
                    "block_id": "block",
                    "value": "value",
                    "type": "button"
                })
            })
            .collect();
        let raw = json!({
            "envelope_id": "event-many",
            "type": "interactive",
            "payload": {
                "type": "block_actions",
                "team": {"id": "T1"},
                "channel": {"id": "C1"},
                "user": {"id": "U1"},
                "actions": actions
            }
        })
        .to_string();
        let envelope = parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).unwrap();
        assert!(parse_slack_interactive_event(&envelope).is_err());
    }

    #[test]
    fn allowlist_is_trimmed_fail_closed_and_scoped() {
        let event = parse_event("U1", "T1", "C1");
        let empty = SlackClickerAllowlist::default();
        assert!(!empty.is_allowed(&event));

        let allowlist = SlackClickerAllowlist::new([" ", " U1 ", "U2"])
            .with_channels([" C1 "])
            .with_teams([" T1 "]);
        assert!(allowlist.is_allowed(&event));
        assert!(!allowlist.is_allowed(&parse_event("U3", "T1", "C1")));
        assert!(!allowlist.is_allowed(&parse_event("U1", "T2", "C1")));
        assert!(!allowlist.is_allowed(&parse_event("U1", "T1", "C2")));
        assert!(
            !SlackClickerAllowlist::new(["U1"])
                .with_channels(std::iter::empty::<&str>())
                .is_allowed(&event)
        );
        assert!(
            !SlackClickerAllowlist::new(["U1"])
                .with_teams(std::iter::empty::<&str>())
                .is_allowed(&event)
        );
        let debug = format!("{allowlist:?}");
        assert!(!debug.contains("U1"));
        assert!(!debug.contains("T1"));
        assert!(!debug.contains("C1"));
    }

    #[tokio::test]
    async fn empty_allowlist_denies_without_invoking_handler() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::default(),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let raw = interactive_raw(
            "event-denied",
            "U-secret",
            "T-secret",
            "C-secret",
            "approve",
        );
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let encoded = ack.to_json().unwrap();
        assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_not_allowed");
        assert!(!encoded.contains("U-secret"));
        assert!(!encoded.contains("T-secret"));
        assert!(!encoded.contains("C-secret"));
        assert!(!encoded.contains("unused-secret-token"));
    }

    #[tokio::test]
    async fn wrong_team_channel_or_user_is_denied_before_dispatch() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(Arc::clone(&calls), None));
        let allowlist = SlackClickerAllowlist::new(["U1"])
            .with_teams(["T1"])
            .with_channels(["C1"]);
        let dispatcher = SlackSocketDispatcher::new(
            allowlist,
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        for (index, (user, team, channel)) in
            [("U2", "T1", "C1"), ("U1", "T2", "C1"), ("U1", "T1", "C2")]
                .into_iter()
                .enumerate()
        {
            let raw = interactive_raw(&format!("denied-{index}"), user, team, channel, "approve");
            let ack = dispatcher
                .handle_envelope_json(&raw)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_not_allowed");
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let raw = interactive_raw("allowed-1", "U1", "T1", "C1", "approve");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert!(ack.payload.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn duplicate_envelope_retry_reuses_ack_without_second_dispatch() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            1,
        );
        let raw = interactive_raw("event-retry", "U1", "T1", "C1", "approve");
        let first = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        let second = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(first, second);
        assert_eq!(first.payload.as_ref().unwrap()["handled"], true);
        assert_eq!(dispatcher.max_seen_envelopes(), 1);
    }

    #[tokio::test]
    async fn concurrent_retry_shares_ack_without_head_of_line_blocking() {
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let release = Arc::new(tokio::sync::Barrier::new(2));
        let blocked_handler = Arc::new(BarrierHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
            Arc::clone(&release),
        ));
        let immediate_handler = Arc::new(TestHandler::new(
            Arc::new(AtomicUsize::new(0)),
            Some(json!({"immediate": true})),
        ));
        let handlers = BTreeMap::from([
            (
                "blocked".to_owned(),
                blocked_handler as Arc<dyn SlackActionHandler>,
            ),
            (
                "immediate".to_owned(),
                immediate_handler as Arc<dyn SlackActionHandler>,
            ),
        ]);
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let raw = interactive_raw("event-concurrent", "U1", "T1", "C1", "blocked");
        let first = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        started.wait().await;

        let duplicate = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        tokio::task::yield_now().await;
        assert!(!duplicate.is_finished());

        let unrelated_raw = interactive_raw("event-unrelated", "U1", "T1", "C1", "immediate");
        let unrelated_ack = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            dispatcher.handle_envelope_json(&unrelated_raw),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(unrelated_ack.payload.as_ref().unwrap()["immediate"], true);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        release.wait().await;
        let first_ack = first.await.unwrap().unwrap().unwrap();
        let duplicate_ack = duplicate.await.unwrap().unwrap().unwrap();
        assert_eq!(first_ack, duplicate_ack);
        assert_eq!(first_ack.payload.as_ref().unwrap()["handled"], true);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancelled_handler_retry_reuses_neutral_ack_without_reexecution() {
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let release = Arc::new(tokio::sync::Barrier::new(2));
        let handler = Arc::new(BarrierHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
            release,
        ));
        let handlers =
            BTreeMap::from([("blocked".to_owned(), handler as Arc<dyn SlackActionHandler>)]);
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let raw = interactive_raw("event-cancelled", "U1", "T1", "C1", "blocked");
        let task = tokio::spawn({
            let dispatcher = Arc::clone(&dispatcher);
            let raw = raw.clone();
            async move { dispatcher.handle_envelope_json(&raw).await }
        });
        started.wait().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());

        let retry_ack = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            dispatcher.handle_envelope_json(&raw),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        assert_eq!(retry_ack.envelope_id, "event-cancelled");
        assert_eq!(retry_ack.payload.as_ref().unwrap()["ok"], false);
        assert_eq!(
            retry_ack.payload.as_ref().unwrap()["error"],
            "action_failed"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn one_entry_window_evicts_oldest_completed_envelope_first() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            1,
        );
        let raw_a = interactive_raw("event-a", "U1", "T1", "C1", "approve");
        let raw_b = interactive_raw("event-b", "U1", "T1", "C1", "approve");

        let first_a = dispatcher
            .handle_envelope_json(&raw_a)
            .await
            .unwrap()
            .unwrap();
        dispatcher
            .handle_envelope_json(&raw_b)
            .await
            .unwrap()
            .unwrap();
        let replayed_a = dispatcher
            .handle_envelope_json(&raw_a)
            .await
            .unwrap()
            .unwrap();

        assert_eq!(first_a, replayed_a);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let seen = lock_seen(&dispatcher.seen);
        assert_eq!(seen.entries.len(), 1);
        assert!(seen.entries.contains_key("event-a"));
        assert!(!seen.entries.contains_key("event-b"));
    }

    #[test]
    fn strips_bidi_control_zero_width_and_line_separator_characters() {
        let raw = json!({
            "envelope_id": "event-sanitize",
            "type": "interactive",
            "payload": {
                "type": "block_actions",
                "team": {"id": "T1"},
                "channel": {"id": "C1"},
                "user": {"id": "U1"},
                "actions": [{
                    "action_id": "app\u{202E}\u{200B}\u{0000}rove",
                    "block_id": "bl\u{2028}ock",
                    "value": "va\u{202E}l\u{2028}u\u{200B}e\u{0000}",
                    "type": "button"
                }]
            }
        })
        .to_string();
        let envelope = parse_slack_socket_envelope(&raw, MAX_SLACK_ENVELOPE_BYTES).unwrap();
        let event = parse_slack_interactive_event(&envelope).unwrap();
        let action = &event.actions[0];
        assert_eq!(action.action_id, "approve");
        assert_eq!(action.block_id, "bl ock");
        assert_eq!(action.value, "val ue");
        for field in [&action.action_id, &action.block_id, &action.value] {
            assert!(!field.contains(['\u{202E}', '\u{2028}', '\u{200B}', '\0']));
        }
    }

    #[tokio::test]
    async fn handler_error_returns_neutral_ack_without_sensitive_details() {
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::failing(Arc::clone(&calls)));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let raw = interactive_raw("event-error", "U1", "T1", "C1", "approve");
        let ack = dispatcher
            .handle_envelope_json(&raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(ack.payload.as_ref().unwrap()["error"], "action_failed");
        let encoded = ack.to_json().unwrap();
        assert!(!encoded.contains("super-secret-token"));
        assert!(!encoded.contains("plugin failed"));
        assert!(!encoded.contains("unused-secret-token"));
    }

    #[tokio::test]
    async fn hello_disconnect_return_none_and_ack_payloads_are_bounded() {
        let dispatcher =
            SlackSocketDispatcher::new(SlackClickerAllowlist::default(), BTreeMap::new(), 0);
        for raw in [
            r#"{"type":"hello"}"#,
            r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
        ] {
            assert!(
                dispatcher
                    .handle_envelope_json(raw)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(dispatcher.max_seen_envelopes(), 1);
        let oversized = json!({"text": "x".repeat(MAX_SLACK_ACK_PAYLOAD_BYTES)});
        assert!(build_slack_socket_ack("event-1", Some(oversized)).is_err());
    }

    #[tokio::test]
    async fn ws_session_acks_interactive_envelope_and_exits_on_disconnect() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-1", "U1", "T1", "C1", "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let request = timeout(Duration::from_secs(5), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(request.is_text());
            let acknowledgement: Value = serde_json::from_str(request.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-1");
            assert_eq!(acknowledgement["payload"]["handled"], true);
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let reason = timeout(
            Duration::from_secs(5),
            dispatcher.run_slack_socket_session(client, shutdown_rx),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Disconnect);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_stops_cleanly_on_shutdown_signal() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), socket.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let dispatcher =
            SlackSocketDispatcher::new(SlackClickerAllowlist::default(), BTreeMap::new(), 0);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let session = tokio::spawn(async move {
            dispatcher
                .run_slack_socket_session(client, shutdown_rx)
                .await
        });
        tokio::task::yield_now().await;
        shutdown_tx.send(true).unwrap();
        let reason = timeout(Duration::from_secs(5), session)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Shutdown);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_skips_oversized_text_frame_and_continues() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text("x".repeat(MAX_SLACK_ENVELOPE_BYTES + 1))),
            )
            .await
            .unwrap()
            .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-oversized",
                    "U1",
                    "T1",
                    "C1",
                    "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let request = timeout(Duration::from_secs(5), socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let acknowledgement: Value = serde_json::from_str(request.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-oversized");
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-1"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let reason = timeout(
            Duration::from_secs(5),
            dispatcher.run_slack_socket_session(client, shutdown_rx),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Disconnect);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn ws_session_shutdown_interrupts_stalled_handler() {
        let listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut socket = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                socket.send(Message::text(interactive_raw(
                    "event-stalled",
                    "U1",
                    "T1",
                    "C1",
                    "blocked",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), socket.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
        });
        let (client, _) = timeout(
            Duration::from_secs(5),
            connect_async(format!("ws://{address}/")),
        )
        .await
        .unwrap()
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Barrier::new(2));
        let handler = Arc::new(PendingHandler::new(
            Arc::clone(&calls),
            Arc::clone(&started),
        ));
        let handlers =
            BTreeMap::from([("blocked".to_owned(), handler as Arc<dyn SlackActionHandler>)]);
        let dispatcher = SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handlers,
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        );
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let session = tokio::spawn(async move {
            dispatcher
                .run_slack_socket_session(client, shutdown_rx)
                .await
        });
        timeout(Duration::from_secs(5), started.wait())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        let reason = timeout(Duration::from_secs(5), session)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reason, SlackSocketStopReason::Shutdown);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[test]
    fn connections_open_response_strictly_validates_json_url_and_size() {
        let valid = json!({
            "ok": true,
            "url": "wss://wss-primary.slack.com/link?ticket=private-ticket"
        });
        let parsed =
            parse_slack_connections_open_response(&valid.to_string().into_bytes(), false).unwrap();
        assert_eq!(parsed.scheme(), "wss");
        assert_eq!(parsed.domain(), Some("wss-primary.slack.com"));

        for invalid_url in [
            "http://wss-primary.slack.com/link?ticket=private-ticket",
            "ws://wss-primary.slack.com/link?ticket=private-ticket",
            "wss://socket.example.invalid/link?ticket=private-ticket",
            "wss://user:password@wss-primary.slack.com/link?ticket=private-ticket",
            "wss://wss-primary.slack.com.evil.invalid/link?ticket=private-ticket",
            "wss://slack.com/link?ticket=private-ticket",
            "wss://wss-primary.slack.com/link?ticket=private-ticket#fragment",
        ] {
            let body = json!({"ok": true, "url": invalid_url})
                .to_string()
                .into_bytes();
            let error = parse_slack_connections_open_response(&body, false).unwrap_err();
            assert!(
                !error.to_string().contains("private-ticket"),
                "error leaked Socket Mode ticket: {error}"
            );
        }
        for body in [
            b"{".as_slice(),
            br#"{"ok":false,"error":"invalid_auth"}"#.as_slice(),
            br#"{"ok":true}"#.as_slice(),
            br"[]".as_slice(),
        ] {
            assert!(parse_slack_connections_open_response(body, false).is_err());
        }
        let oversized = vec![b' '; MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES + 1];
        assert!(parse_slack_connections_open_response(&oversized, false).is_err());
    }

    #[test]
    fn rejects_raw_at_sign_in_socket_url_authority_without_leaking_ticket() {
        let error =
            validate_slack_socket_url("wss://@wss-primary.slack.com/link?ticket=private-ticket")
                .unwrap_err();
        assert!(!error.to_string().contains("private-ticket"));
    }

    #[test]
    fn slack_dns_target_contains_only_the_sanitized_origin() {
        let url =
            reqwest::Url::parse("ws://127.0.0.1:8443/link?ticket=private-loopback-ticket#fragment")
                .unwrap();
        let target = slack_dns_target(&url).unwrap();
        assert_eq!(target, "http://127.0.0.1:8443/");
        for secret in ["private-loopback-ticket", "link", "fragment"] {
            assert!(!target.contains(secret));
        }
    }

    fn loopback_runner(
        dispatcher: Arc<SlackSocketDispatcher>,
        connections_open_url: reqwest::Url,
    ) -> SlackSocketRunner {
        SlackSocketRunner {
            app_token: SecretString::from(["xapp", "loopback", "token"].join("-")),
            dispatcher,
            connections_open_url,
            allow_private_connections: true,
            open_timeout: Duration::from_secs(2),
            connect_timeout: Duration::from_secs(2),
            initial_reconnect_delay: Duration::from_millis(1),
            max_reconnect_delay: Duration::from_millis(4),
        }
    }

    async fn read_loopback_http_request(stream: &mut tokio::net::TcpStream) -> String {
        let mut request = Vec::new();
        loop {
            let mut buffer = [0_u8; 1024];
            let read = timeout(Duration::from_secs(5), stream.read(&mut buffer))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "HTTP request closed before its headers");
            request.extend_from_slice(&buffer[..read]);
            assert!(request.len() <= 16 * 1024, "unbounded test HTTP request");
            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                return String::from_utf8(request).unwrap();
            }
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn runner_refreshes_connections_open_after_disconnect_and_stops_on_shutdown() {
        let connections_listener =
            timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
                .await
                .unwrap()
                .unwrap();
        let connections_address = connections_listener.local_addr().unwrap();
        let websocket_listener = timeout(Duration::from_secs(5), TcpListener::bind("127.0.0.1:0"))
            .await
            .unwrap()
            .unwrap();
        let websocket_address = websocket_listener.local_addr().unwrap();
        let connections_open_calls = Arc::new(AtomicUsize::new(0));
        let socket_url = format!("ws://{websocket_address}/link?ticket=private-loopback-ticket");
        let connections_server = tokio::spawn({
            let connections_open_calls = Arc::clone(&connections_open_calls);
            let socket_url = socket_url.clone();
            async move {
                for _ in 0..2 {
                    let (mut stream, _) =
                        timeout(Duration::from_secs(5), connections_listener.accept())
                            .await
                            .unwrap()
                            .unwrap();
                    let request = read_loopback_http_request(&mut stream).await;
                    assert!(request.starts_with("POST /api/apps.connections.open HTTP/1.1\r\n"));
                    assert!(
                        request.to_ascii_lowercase().contains(
                            format!(
                                "authorization: bearer {}\r\n",
                                ["xapp", "loopback", "token"].join("-")
                            )
                            .as_str(),
                        )
                    );
                    let body = json!({"ok": true, "url": socket_url}).to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len(),
                    );
                    timeout(
                        Duration::from_secs(5),
                        stream.write_all(response.as_bytes()),
                    )
                    .await
                    .unwrap()
                    .unwrap();
                    timeout(Duration::from_secs(5), stream.shutdown())
                        .await
                        .unwrap()
                        .unwrap();
                    connections_open_calls.fetch_add(1, Ordering::SeqCst);
                }
            }
        });
        let (second_connection_tx, second_connection_rx) = tokio::sync::oneshot::channel();
        let websocket_server = tokio::spawn(async move {
            let (stream, _) = timeout(Duration::from_secs(5), websocket_listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut first = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            timeout(
                Duration::from_secs(5),
                first.send(Message::text(interactive_raw(
                    "event-reconnect",
                    "U1",
                    "T1",
                    "C1",
                    "approve",
                ))),
            )
            .await
            .unwrap()
            .unwrap();
            let acknowledgement = timeout(Duration::from_secs(5), first.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            let acknowledgement: Value =
                serde_json::from_str(acknowledgement.to_text().unwrap()).unwrap();
            assert_eq!(acknowledgement["envelope_id"], "event-reconnect");
            assert_eq!(acknowledgement["payload"]["handled"], true);
            timeout(
                Duration::from_secs(5),
                first.send(Message::text(
                    r#"{"type":"disconnect","envelope_id":"disconnect-reconnect"}"#,
                )),
            )
            .await
            .unwrap()
            .unwrap();

            let (stream, _) = timeout(Duration::from_secs(5), websocket_listener.accept())
                .await
                .unwrap()
                .unwrap();
            let mut second = timeout(Duration::from_secs(5), accept_async(stream))
                .await
                .unwrap()
                .unwrap();
            second_connection_tx.send(()).unwrap();
            loop {
                let message = timeout(Duration::from_secs(5), second.next())
                    .await
                    .unwrap();
                match message {
                    Some(Ok(Message::Close(_)) | Err(_)) | None => break,
                    Some(Ok(_)) => {}
                }
            }
        });

        let calls = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(TestHandler::new(
            Arc::clone(&calls),
            Some(json!({"handled": true})),
        ));
        let dispatcher = Arc::new(SlackSocketDispatcher::new(
            SlackClickerAllowlist::new(["U1"]),
            handler_map("approve", handler),
            DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
        ));
        let runner = Arc::new(loopback_runner(
            dispatcher,
            reqwest::Url::parse(&format!(
                "http://{connections_address}/api/apps.connections.open"
            ))
            .unwrap(),
        ));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let runner_task = tokio::spawn({
            let runner = Arc::clone(&runner);
            async move { runner.run(shutdown_rx).await }
        });
        timeout(Duration::from_secs(5), second_connection_rx)
            .await
            .unwrap()
            .unwrap();
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(5), runner_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), connections_server)
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(5), websocket_server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(connections_open_calls.load(Ordering::SeqCst), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn public_socket_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SlackSocketEnvelope>();
        assert_send_sync::<SlackSocketAck>();
        assert_send_sync::<SlackEnvelopeKind>();
        assert_send_sync::<SlackInteractiveAction>();
        assert_send_sync::<SlackInteractiveEvent>();
        assert_send_sync::<SlackClickerAllowlist>();
        assert_send_sync::<SlackSocketDispatcher>();
        assert_send_sync::<SlackSocketRunner>();
        assert_send_sync::<SlackApprovalActionHandler>();
        assert_send_sync::<Arc<dyn SlackActionHandler>>();
    }
}
