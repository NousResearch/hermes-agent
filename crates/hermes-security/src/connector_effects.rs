//! Authoritative connector effects for approval cards and approved execution.
//!
//! The summary shown to an operator is derived from the invocation itself. It is
//! redacted and sanitized for display, while private canonical values bind the
//! approval to the actual operation, destination, and account. Incomplete effects
//! are necessarily one-shot. A separate frozen-selector check prevents changes to
//! attachments, threads, drafts, messages, or account selectors after approval.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hermes_core::SecretScope;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::redact::Redactor;

const DISPLAY_TARGET_MAX_CHARS: usize = 320;
const MAX_TARGET_DEPTH: usize = 16;
const MAX_JSON_DEPTH: usize = 32;
const DEFAULT_LEDGER_CAPACITY: usize = 4_096;
const DEFAULT_APPROVAL_TTL: Duration = Duration::from_secs(300);
const MAX_APPROVAL_ID_BYTES: usize = 512;
const DIGEST_DOMAIN: &[u8] = b"connector-effect-v1";
const POST_APPROVAL_DOMAIN: &[u8] = b"connector-effect-execution-v1";

const RECIPIENT_KEYS: &[&str] = &[
    "to",
    "recipient",
    "recipient_email",
    "recipients",
    "cc",
    "bcc",
    "extra_recipients",
    "to_email",
    "cc_emails",
    "bcc_emails",
    "to_recipients",
    "cc_recipients",
    "bcc_recipients",
];
const ATTACHMENT_KEYS: &[&str] = &["attachment", "attachments", "file", "files"];
const CHANNEL_KEYS: &[&str] = &[
    "channel",
    "channel_id",
    "channel_name",
    "conversation",
    "user",
    "user_id",
];
const INDIRECT_KEYS: &[&str] = &[
    "thread_id",
    "threadId",
    "draft_id",
    "draftId",
    "message_id",
    "messageId",
    "conversation_id",
    "in_reply_to",
    "reply_to_message_id",
    "folder",
    "folder_id",
    "folderId",
    "label_id",
    "labelId",
    "message_ts",
    "post_at",
];
const ACCOUNT_KEYS: &[&str] = &["account", "account_id", "connection_id"];
const OTHER_SELECTOR_KEYS: &[&str] = &[
    "connector_alias",
    "ts",
    "thread_ts",
    "message_ts",
    "post_at",
    "from",
    "from_email",
];
const READ_WORDS: &[&str] = &["GET", "LIST", "FETCH", "SEARCH"];
const MUTATING_WORDS: &[&str] = &[
    "SEND", "POST", "REPLY", "FORWARD", "DELETE", "PURGE", "EMPTY", "TRASH", "SCHEDULE", "UPDATE",
    "CREATE", "SAVE", "ARCHIVE", "MOVE",
];
const DRAFT_WRITE_WORDS: &[&str] = &["CREATE", "UPDATE", "SAVE"];
const OPERATION_WORDS: &[&str] = &[
    "GET", "LIST", "FETCH", "SEARCH", "CREATE", "UPDATE", "SAVE", "SEND", "POST", "REPLY",
    "FORWARD", "DELETE", "PURGE", "EMPTY", "TRASH", "DRAFT", "SCHEDULE", "MESSAGE", "ARCHIVE",
    "MOVE",
];
const REVIEWED_DRAFT_WRITES: &[(&str, &str)] = &[
    ("gmail", "CREATE_EMAIL_DRAFT"),
    ("gmail", "UPDATE_DRAFT"),
    ("outlook", "CREATE_DRAFT"),
    ("outlook", "CREATE_DRAFT_REPLY"),
    ("outlook", "UPDATE_DRAFT"),
];

/// Side-effect class resolved from a connector operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectorAction {
    /// Deliver a message now or later.
    Send,
    /// Create or update a draft without delivering it.
    Draft,
    /// Delete an existing object.
    Delete,
}

impl ConnectorAction {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Send => "send",
            Self::Draft => "draft",
            Self::Delete => "delete",
        }
    }
}

/// A connector invocation interpreted for an approval card and execution binding.
///
/// The public accessors expose only redacted, single-line values. Canonical raw
/// values and selectors remain private and are used only for digest comparison.
#[derive(Clone, PartialEq, Eq)]
pub struct ConnectorEffect {
    connector: String,
    operation: String,
    action: ConnectorAction,
    recipients: Vec<String>,
    binding_recipients: Vec<String>,
    account: Option<String>,
    binding_account: Option<String>,
    reversible: Option<bool>,
    unreadable: Vec<String>,
    complete: bool,
    selectors: BTreeMap<String, Value>,
}

impl fmt::Debug for ConnectorEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ConnectorEffect")
            .field("connector", &self.connector)
            .field("operation", &self.operation)
            .field("action", &self.action)
            .field("recipients", &self.recipients)
            .field("account", &self.account)
            .field("reversible", &self.reversible)
            .field("unreadable", &self.unreadable)
            .field("complete", &self.complete)
            .finish_non_exhaustive()
    }
}

impl ConnectorEffect {
    fn new(
        action: ConnectorAction,
        targets: CollectedTargets,
        reversible: Option<bool>,
        unreadable: Vec<String>,
        complete: bool,
    ) -> Self {
        Self {
            connector: String::new(),
            operation: String::new(),
            action,
            recipients: targets.display,
            binding_recipients: targets.raw,
            account: None,
            binding_account: None,
            reversible,
            unreadable,
            complete: complete && targets.read,
            selectors: BTreeMap::new(),
        }
    }

    /// Lowercase connector family, such as `gmail`, `outlook`, or `slack`.
    #[must_use]
    pub fn connector(&self) -> &str {
        &self.connector
    }

    /// Canonical uppercase operation as supplied by the registered tool name.
    #[must_use]
    pub fn operation(&self) -> &str {
        &self.operation
    }

    /// Resolved side-effect class.
    #[must_use]
    pub const fn action(&self) -> ConnectorAction {
        self.action
    }

    /// Redacted, deduplicated recipients or channel targets.
    #[must_use]
    pub fn recipients(&self) -> &[String] {
        &self.recipients
    }

    /// Redacted account identity, or `None` when it is not known unambiguously.
    #[must_use]
    pub fn account(&self) -> Option<&str> {
        self.account.as_deref()
    }

    /// Whether the operation is known to be reversible, or `None` when unknown.
    #[must_use]
    pub const fn reversible(&self) -> Option<bool> {
        self.reversible
    }

    /// Redacted names of content or destinations the card could not fully read.
    #[must_use]
    pub fn unreadable(&self) -> &[String] {
        &self.unreadable
    }

    /// Whether every named target was readable and no selector restriction applies.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Whether an approval for this exact effect may cover later invocations.
    ///
    /// Attachments, message or folder selectors, missing or malformed targets,
    /// unreviewed targets, and an unauthenticated account force one-call approval.
    #[must_use]
    pub fn is_reusable(&self) -> bool {
        self.complete && !self.binding_recipients.is_empty() && self.binding_account.is_some()
    }

    /// Canonical semantic digest suitable for session-scoped approval keys.
    #[must_use]
    pub fn digest(&self) -> String {
        effect_digest(self)
    }

    /// Build the display-safe structured metadata for an approval card.
    #[must_use]
    pub fn approval_metadata(&self) -> Value {
        let recipients = self
            .recipients
            .iter()
            .map(|recipient| Value::String(recipient.clone()))
            .collect();
        let unreadable = self
            .unreadable
            .iter()
            .map(|item| Value::String(item.clone()))
            .collect();
        Value::Object(Map::from_iter([
            (
                "action".to_owned(),
                Value::String(self.action.as_str().to_owned()),
            ),
            ("recipients".to_owned(), Value::Array(recipients)),
            (
                "account".to_owned(),
                self.account
                    .as_ref()
                    .map_or(Value::Null, |account| Value::String(account.clone())),
            ),
            (
                "reversible".to_owned(),
                self.reversible.map_or(Value::Null, Value::Bool),
            ),
            ("unreadable".to_owned(), Value::Array(unreadable)),
        ]))
    }
}

/// Fail-closed connector effect and approval-ledger errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ConnectorEffectError {
    /// The final invocation is not the invocation that was approved.
    #[error(
        "BLOCKED: the connector invocation changed after approval. The operation, recipients, targets, account, attachments, thread, draft, or message differs from the approved effect. The user has NOT consented to the changed call. Do NOT retry."
    )]
    EffectDrift,
    /// A second registration used the same live approval identifier.
    #[error("BLOCKED: this connector approval is already registered; each approval is one call.")]
    DuplicateApproval,
    /// The approval identifier was empty or exceeded its bounded representation.
    #[error("BLOCKED: the connector approval identifier is missing or too long.")]
    InvalidApprovalId,
    /// The monotonic approval sequence could not advance.
    #[error("BLOCKED: the connector approval sequence is exhausted.")]
    ApprovalSequenceExhausted,
    /// The approval was already consumed or revoked.
    #[error("BLOCKED: this once-only connector approval was already consumed or revoked.")]
    ApprovalConsumed,
    /// The approval exceeded its time-to-live.
    #[error("BLOCKED: this once-only connector approval expired.")]
    ApprovalExpired,
    /// Capacity eviction removed the approval before execution.
    #[error("BLOCKED: this once-only connector approval is unknown or was evicted.")]
    UnknownApproval,
    /// A zero-capacity ledger cannot issue a grant.
    #[error("connector approval ledger capacity must be greater than zero")]
    InvalidLedgerCapacity,
}

#[derive(Default)]
struct CollectedTargets {
    raw: Vec<String>,
    display: Vec<String>,
    read: bool,
}

/// Resolve the effect of a supported connector mutation.
///
/// `None` means the name or operation has no supported mutating adapter, including
/// read-only operations and other connector families. A recognized mutation with
/// missing, malformed, or ambiguous targets still returns an effect, but marks it
/// unreadable and non-reusable so it cannot inherit a session or permanent grant.
/// Account identity is read from explicit account selectors; an alias deliberately
/// leaves it unknown because the alias can be rebound independently of the call.
#[must_use]
pub fn extract_connector_effect(
    tool_name: &str,
    args: &Value,
    secrets: Option<&SecretScope>,
) -> Option<ConnectorEffect> {
    let (raw_connector, raw_operation) = parse_connector_name(tool_name)?;
    let connector = raw_connector.to_ascii_lowercase();
    let operation = raw_operation.to_ascii_uppercase();
    let canonical_tool = canonical_tool_name(&connector, &operation);
    let object = args.as_object();
    let empty = Map::new();
    let arguments = object.unwrap_or(&empty);
    let mut effect = match connector.as_str() {
        "gmail" | "outlook" => email_effect(&connector, &canonical_tool, arguments, secrets),
        "slack" => chat_effect(&canonical_tool, arguments, secrets),
        _ => None,
    }?;
    effect.connector = connector;
    effect.operation = operation;
    effect.selectors = selector_values(args);
    if arguments
        .keys()
        .any(|key| ATTACHMENT_KEYS.contains(&key.as_str()) || INDIRECT_KEYS.contains(&key.as_str()))
        || ["ts", "thread_ts"]
            .iter()
            .any(|key| arguments.contains_key(*key))
        || !effect.unreadable.is_empty()
    {
        effect.complete = false;
    }
    if effect
        .selectors
        .values()
        .any(|value| !json_within_depth(value, 0))
    {
        effect.complete = false;
        effect.unreadable.push("selectors".to_owned());
    }

    let (raw_account, display_account, account_read) = resolve_account(object, secrets);
    effect.binding_account = raw_account;
    effect.account = display_account;
    if !account_read {
        effect.complete = false;
        effect.unreadable.push("account".to_owned());
    }
    if object.is_none() {
        effect.complete = false;
        effect.unreadable.push("some recipients".to_owned());
    }
    deduplicate_stable(&mut effect.unreadable);
    Some(effect)
}

/// Whether a known connector operation has no explicit read-only classification.
///
/// Engines use this to prevent an unsupported operation from inheriting a generic
/// tool-name grant. Unknown operations and read-looking names with mutation verbs
/// are both held to one-call approval.
#[must_use]
pub fn connector_tool_requires_once_only(tool_name: &str) -> bool {
    let Some((connector, operation)) = parse_connector_name(tool_name) else {
        return false;
    };
    if !matches!(
        connector.to_ascii_lowercase().as_str(),
        "gmail" | "outlook" | "slack"
    ) {
        return false;
    }
    let operation = operation.to_ascii_uppercase();
    let canonical_tool = canonical_tool_name(&connector.to_ascii_lowercase(), &operation);
    operation_words(&canonical_tool).is_some()
}

fn json_within_depth(value: &Value, depth: usize) -> bool {
    if depth > MAX_JSON_DEPTH {
        return false;
    }
    match value {
        Value::Array(values) => values
            .iter()
            .all(|value| json_within_depth(value, depth.saturating_add(1))),
        Value::Object(values) => values
            .values()
            .all(|value| json_within_depth(value, depth.saturating_add(1))),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => true,
    }
}

fn deduplicate_stable(values: &mut Vec<String>) {
    let mut seen = HashSet::new();
    values.retain(|value| seen.insert(value.clone()));
}

/// Compute the canonical length-framed SHA-256 semantic effect digest.
///
/// Connector, original operation, action, reversibility, completeness, sorted
/// recipients, account identity, selectors, and unreadable fields all contribute.
/// Recipient order does not. Display redaction is never hashed in place of the
/// authoritative raw value. Excessive selector nesting forces a distinct,
/// non-reusable sentinel instead of recursing without a bound.
#[must_use]
pub fn effect_digest(effect: &ConnectorEffect) -> String {
    let mut hasher = Sha256::new();
    hasher.update([0x01]);
    frame(&mut hasher, DIGEST_DOMAIN);
    frame(&mut hasher, effect.connector.as_bytes());
    frame(&mut hasher, effect.operation.as_bytes());
    frame(&mut hasher, effect.action.as_str().as_bytes());
    frame_option_bool(&mut hasher, effect.reversible);
    hasher.update([u8::from(effect.complete)]);

    let mut recipients = effect.binding_recipients.clone();
    recipients.sort();
    recipients.dedup();
    frame_count(&mut hasher, recipients.len());
    for recipient in recipients {
        frame(&mut hasher, recipient.as_bytes());
    }
    match &effect.binding_account {
        Some(account) => {
            hasher.update([1]);
            frame(&mut hasher, account.as_bytes());
        }
        None => hasher.update([0]),
    }
    if hash_execution_selectors(&mut hasher, effect, false).is_err() {
        hasher.update([0]);
        frame(&mut hasher, b"selector-depth-limit");
    } else {
        hasher.update([1]);
    }
    Redactor::sha256_hex(&hasher.finalize())
}

/// Verify that final execution arguments still match the approved effect.
///
/// Besides the semantic effect digest, this compares a frozen canonical encoding
/// of every destination, attachment, indirect-object, message, and account selector.
/// Changes limited to ordinary body or subject fields remain permitted.
pub fn verify_post_approval_effect(
    tool_name: &str,
    args: &Value,
    approved: &ConnectorEffect,
    secrets: Option<&SecretScope>,
) -> Result<(), ConnectorEffectError> {
    let actual = extract_connector_effect(tool_name, args, secrets)
        .ok_or(ConnectorEffectError::EffectDrift)?;
    let approved_digest = post_approval_digest(approved)?;
    let actual_digest = post_approval_digest(&actual)?;
    if Redactor::constant_time_eq(approved_digest.as_bytes(), actual_digest.as_bytes()) {
        Ok(())
    } else {
        Err(ConnectorEffectError::EffectDrift)
    }
}

fn post_approval_digest(effect: &ConnectorEffect) -> Result<String, ConnectorEffectError> {
    let mut hasher = Sha256::new();
    hasher.update([0x01]);
    frame(&mut hasher, POST_APPROVAL_DOMAIN);
    frame(&mut hasher, effect_digest(effect).as_bytes());
    hash_execution_selectors(&mut hasher, effect, true)?;
    Ok(Redactor::sha256_hex(&hasher.finalize()))
}

fn hash_execution_selectors(
    hasher: &mut Sha256,
    effect: &ConnectorEffect,
    raw_recipients: bool,
) -> Result<(), ConnectorEffectError> {
    frame_count(hasher, effect.unreadable.len());
    for item in &effect.unreadable {
        frame(hasher, item.as_bytes());
    }
    let count = effect
        .selectors
        .keys()
        .filter(|key| raw_recipients || !RECIPIENT_KEYS.contains(&key.as_str()))
        .count();
    frame_count(hasher, count);
    for (key, value) in &effect.selectors {
        if !raw_recipients && RECIPIENT_KEYS.contains(&key.as_str()) {
            continue;
        }
        frame(hasher, key.as_bytes());
        canonical_json(hasher, value, 0)?;
    }
    Ok(())
}

fn canonical_json(
    hasher: &mut Sha256,
    value: &Value,
    depth: usize,
) -> Result<(), ConnectorEffectError> {
    if depth > MAX_JSON_DEPTH {
        return Err(ConnectorEffectError::EffectDrift);
    }
    match value {
        Value::Null => hasher.update([0]),
        Value::Bool(value) => {
            hasher.update([1, u8::from(*value)]);
        }
        Value::Number(value) => {
            hasher.update([2]);
            frame(hasher, value.to_string().as_bytes());
        }
        Value::String(value) => {
            hasher.update([3]);
            frame(hasher, value.as_bytes());
        }
        Value::Array(values) => {
            hasher.update([4]);
            frame_count(hasher, values.len());
            for value in values {
                canonical_json(hasher, value, depth.saturating_add(1))?;
            }
        }
        Value::Object(values) => {
            hasher.update([5]);
            let mut entries: Vec<_> = values.iter().collect();
            entries.sort_unstable_by(|left, right| left.0.cmp(right.0));
            frame_count(hasher, entries.len());
            for (key, value) in entries {
                frame(hasher, key.as_bytes());
                canonical_json(hasher, value, depth.saturating_add(1))?;
            }
        }
    }
    Ok(())
}

fn frame(hasher: &mut Sha256, value: &[u8]) {
    frame_count(hasher, value.len());
    hasher.update(value);
}

fn frame_count(hasher: &mut Sha256, count: usize) {
    let count = u64::try_from(count).unwrap_or(u64::MAX);
    hasher.update(count.to_be_bytes());
}

fn frame_option_bool(hasher: &mut Sha256, value: Option<bool>) {
    match value {
        Some(value) => hasher.update([1, u8::from(value)]),
        None => hasher.update([0]),
    }
}

fn parse_connector_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("connectors__")?;
    let (connector, operation) = rest.split_once("__")?;
    if connector.is_empty()
        || operation.is_empty()
        || operation.contains("__")
        || !connector
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        || !operation
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return None;
    }
    Some((connector, operation))
}

fn canonical_tool_name(connector: &str, operation: &str) -> String {
    let prefix = format!("{}_", connector.to_ascii_uppercase());
    operation
        .strip_prefix(&prefix)
        .map_or(operation, |stripped| stripped)
        .to_owned()
}

fn email_effect(
    connector: &str,
    canonical_tool: &str,
    arguments: &Map<String, Value>,
    secrets: Option<&SecretScope>,
) -> Option<ConnectorEffect> {
    let words = operation_words(canonical_tool)?;
    let (action, reversible) = if words.contains("SEND") {
        (ConnectorAction::Send, Some(false))
    } else if words.contains("PURGE")
        || words.contains("EMPTY") && words.contains("TRASH")
        || words.contains("DELETE") && !words.contains("TRASH")
    {
        (ConnectorAction::Delete, Some(false))
    } else if words.contains("DRAFT") {
        if !DRAFT_WRITE_WORDS.iter().any(|word| words.contains(*word)) {
            return None;
        }
        let reversible = REVIEWED_DRAFT_WRITES
            .contains(&(connector, canonical_tool))
            .then_some(true);
        (ConnectorAction::Draft, reversible)
    } else if words.contains("REPLY") || words.contains("FORWARD") {
        (ConnectorAction::Send, Some(false))
    } else {
        return None;
    };

    let indirect =
        words.contains("REPLY") || INDIRECT_KEYS.iter().any(|key| has_non_null(arguments, key));
    let unreviewed_draft = action == ConnectorAction::Draft && reversible.is_none();
    let targets = collect_targets(arguments, RECIPIENT_KEYS, secrets, true);
    let mut unreadable = attachment_names(arguments, secrets);
    if !targets.read {
        unreadable.push("some recipients".to_owned());
    }
    if indirect {
        let drafted = words.contains("DRAFT")
            || has_non_null(arguments, "draft_id")
            || has_non_null(arguments, "draftId");
        unreadable.push(
            if drafted {
                "draft recipients"
            } else {
                "thread recipients"
            }
            .to_owned(),
        );
    }
    Some(ConnectorEffect::new(
        action,
        targets,
        reversible,
        unreadable,
        !(indirect || unreviewed_draft),
    ))
}

fn chat_effect(
    canonical_tool: &str,
    arguments: &Map<String, Value>,
    secrets: Option<&SecretScope>,
) -> Option<ConnectorEffect> {
    let words = operation_words(canonical_tool)?;
    let targets = collect_targets(arguments, CHANNEL_KEYS, secrets, false);
    let mut unreadable = attachment_names(arguments, secrets);
    if !targets.read {
        unreadable.push("some recipients".to_owned());
    }
    if words.contains("DELETE") {
        return Some(ConnectorEffect::new(
            ConnectorAction::Delete,
            targets,
            Some(false),
            unreadable,
            true,
        ));
    }
    if words.contains("SEND")
        || words.contains("POST")
        || words.contains("MESSAGE") && (words.contains("SCHEDULE") || words.contains("UPDATE"))
    {
        return Some(ConnectorEffect::new(
            ConnectorAction::Send,
            targets,
            Some(false),
            unreadable,
            true,
        ));
    }
    None
}

fn operation_words(tool: &str) -> Option<BTreeSet<String>> {
    let tokens: Vec<String> = tool
        .split('_')
        .filter(|token| !token.is_empty())
        .map(stem_operation_word)
        .collect();
    if is_explicit_read_operation(&tokens) {
        return None;
    }
    Some(tokens.into_iter().collect())
}

/// Whether a tokenized operation is an explicit read-only lookup.
///
/// The leading verb must be a read word, and no clearly mutating verb may
/// follow it: `LIST_SEND_AS` and `LIST_DEFERRED_MESSAGES` read, while a
/// read-looking name that also carries a mutation verb stays fail-closed.
/// The `SEND`+`AS` noun phrase and the `SCHEDULED`/`DEFERRED` adjectives
/// never count as mutation verbs.
fn is_explicit_read_operation(tokens: &[String]) -> bool {
    if !tokens
        .first()
        .is_some_and(|leading| READ_WORDS.contains(&leading.as_str()))
    {
        return false;
    }
    !tokens.iter().enumerate().any(|(index, word)| {
        if matches!(word.as_str(), "SCHEDULED" | "DEFERRED") {
            return false;
        }
        MUTATING_WORDS.contains(&word.as_str())
            && (word != "SEND" || tokens.get(index + 1).is_none_or(|next| next != "AS"))
    })
}

fn stem_operation_word(token: &str) -> String {
    if OPERATION_WORDS.contains(&token) {
        return token.to_owned();
    }
    for suffix in ["S", "ES"] {
        if let Some(stem) = token.strip_suffix(suffix)
            && OPERATION_WORDS.contains(&stem)
        {
            return stem.to_owned();
        }
    }
    token.to_owned()
}

fn collect_targets(
    arguments: &Map<String, Value>,
    keys: &[&str],
    secrets: Option<&SecretScope>,
    email_targets: bool,
) -> CollectedTargets {
    let mut collected = CollectedTargets {
        read: true,
        ..CollectedTargets::default()
    };
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut seen = HashSet::new();
    for key in keys {
        let raw_values = arguments.get(*key);
        let Some(value) = raw_values else {
            continue;
        };
        let mut values = Vec::new();
        let read = collect_target_strings(value, 0, true, &mut values);
        if !read {
            collected.read = false;
        }
        for raw in values {
            let Some(raw) = authoritative_target(&raw, email_targets) else {
                collected.read = false;
                continue;
            };
            let display = display_text(&raw, secrets);
            if display.is_empty() {
                collected.read = false;
                continue;
            }
            if seen.insert(raw.clone()) {
                pairs.push((raw, display));
            }
        }
    }
    for (raw, display) in pairs {
        collected.raw.push(raw);
        collected.display.push(display);
    }
    collected
}

fn collect_target_strings(
    value: &Value,
    depth: usize,
    split_delimiters: bool,
    output: &mut Vec<String>,
) -> bool {
    if depth > MAX_TARGET_DEPTH {
        return false;
    }
    match value {
        Value::Null => true,
        Value::String(value) => {
            let value = strip_invisible(value);
            let value = value.trim();
            if value.is_empty() {
                return false;
            }
            if split_delimiters {
                if (value.contains('<') || value.contains('>')) && value.contains([',', ';']) {
                    return false;
                }
                let parts: Vec<&str> = value.split([',', ';']).map(str::trim).collect();
                if parts.iter().any(|part| part.is_empty()) {
                    return false;
                }
                output.extend(parts.into_iter().map(str::to_owned));
            } else {
                output.push(value.to_owned());
            }
            true
        }
        Value::Array(items) => {
            let mut read = true;
            for item in items {
                let before = output.len();
                let item_read =
                    collect_target_strings(item, depth.saturating_add(1), split_delimiters, output);
                read &= item_read && output.len() > before;
            }
            read
        }
        Value::Object(item) => collect_address_object(item, depth, output),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

fn collect_address_object(
    item: &Map<String, Value>,
    depth: usize,
    output: &mut Vec<String>,
) -> bool {
    let mut candidates = Vec::new();
    for key in ["email", "address"] {
        if let Some(value) = item.get(key).filter(|value| !value.is_null()) {
            candidates.push(value);
        }
    }
    for key in ["emailAddress", "email_address"] {
        let Some(nested) = item.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        let Some(nested) = nested.as_object() else {
            return false;
        };
        let nested_candidates: Vec<_> = ["email", "address"]
            .iter()
            .filter_map(|key| nested.get(*key))
            .filter(|value| !value.is_null())
            .collect();
        if nested_candidates.is_empty() {
            return false;
        }
        candidates.extend(nested_candidates);
    }
    if candidates.is_empty() || depth > MAX_TARGET_DEPTH {
        return false;
    }
    let mut found = Vec::new();
    for candidate in candidates {
        if !collect_target_strings(candidate, depth.saturating_add(1), true, &mut found) {
            return false;
        }
    }
    found.sort_unstable();
    found.dedup();
    if found.len() != 1 {
        return false;
    }
    output.extend(found);
    true
}

fn attachment_names(arguments: &Map<String, Value>, secrets: Option<&SecretScope>) -> Vec<String> {
    let mut names = Vec::new();
    for key in ATTACHMENT_KEYS {
        let Some(value) = arguments.get(*key) else {
            continue;
        };
        let items: Vec<&Value> = match value {
            Value::Array(items) => items.iter().collect(),
            item => vec![item],
        };
        for item in items {
            let candidate = match item {
                Value::Object(item) => ["name", "filename", "path", "s3key"]
                    .iter()
                    .find_map(|key| item.get(*key).and_then(Value::as_str)),
                Value::String(value) => Some(value.as_str()),
                _ => None,
            };
            let Some(candidate) = candidate.map(strip_invisible) else {
                names.push("attachments".to_owned());
                continue;
            };
            let candidate = candidate.trim();
            if candidate.is_empty()
                || candidate.ends_with(['/', '\\'])
                || candidate
                    .rsplit(['/', '\\'])
                    .next()
                    .is_none_or(|basename| basename.trim().is_empty())
            {
                names.push("attachments".to_owned());
                continue;
            }
            let basename = candidate
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(candidate)
                .trim();
            let display = display_text(basename, secrets);
            if display.is_empty() {
                names.push("attachments".to_owned());
            } else {
                names.push(display);
            }
        }
    }
    deduplicate_stable(&mut names);
    names
}

fn resolve_account(
    arguments: Option<&Map<String, Value>>,
    secrets: Option<&SecretScope>,
) -> (Option<String>, Option<String>, bool) {
    let Some(arguments) = arguments else {
        return (None, None, false);
    };
    if has_non_null(arguments, "connector_alias") {
        return (None, None, true);
    }
    let mut values = Vec::new();
    for key in ACCOUNT_KEYS {
        let Some(value) = arguments.get(*key).filter(|value| !value.is_null()) else {
            continue;
        };
        if !collect_target_strings(value, 0, false, &mut values) {
            return (None, None, false);
        }
    }
    values.sort();
    values.dedup();
    if values.len() > 1 {
        return (None, None, false);
    }
    let Some(raw) = values.pop() else {
        let sender_header_only = ["from", "from_email"]
            .iter()
            .any(|key| has_non_null(arguments, key));
        return (None, None, !sender_header_only);
    };
    let display = display_text(&raw, secrets);
    if display.is_empty() {
        (None, None, false)
    } else {
        (Some(raw), Some(display), true)
    }
}

fn selector_values(args: &Value) -> BTreeMap<String, Value> {
    args.as_object().map_or_else(BTreeMap::new, |arguments| {
        arguments
            .iter()
            .filter(|(key, _)| is_selector_key(key))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    })
}

fn is_selector_key(key: &str) -> bool {
    RECIPIENT_KEYS.contains(&key)
        || ATTACHMENT_KEYS.contains(&key)
        || CHANNEL_KEYS.contains(&key)
        || INDIRECT_KEYS.contains(&key)
        || ACCOUNT_KEYS.contains(&key)
        || OTHER_SELECTOR_KEYS.contains(&key)
}

fn has_non_null(arguments: &Map<String, Value>, key: &str) -> bool {
    arguments.get(key).is_some_and(|value| !value.is_null())
}

fn authoritative_target(raw: &str, email_target: bool) -> Option<String> {
    let raw = strip_invisible(raw);
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    if !email_target {
        return Some(raw.to_owned());
    }
    if raw.contains(['<', '>']) {
        extract_angle_address(raw)
    } else if raw.chars().count() > DISPLAY_TARGET_MAX_CHARS {
        None
    } else {
        Some(raw.to_owned())
    }
}

fn extract_angle_address(raw: &str) -> Option<String> {
    if raw.matches('<').count() != 1 || raw.matches('>').count() != 1 || !raw.ends_with('>') {
        return None;
    }
    let (display_name, address) = raw.split_once('<')?;
    let address = address.strip_suffix('>')?.trim();
    if !valid_addr_spec(address) {
        return None;
    }
    let display_name = display_name.trim();
    let display_name = if let Some(name) = display_name.strip_prefix('"') {
        name.strip_suffix('"')?.trim()
    } else {
        display_name
    };
    if display_name.contains('"') || display_name.contains('@') && display_name != address {
        return None;
    }
    Some(address.to_owned())
}

fn valid_addr_spec(address: &str) -> bool {
    if address.is_empty() || address.len() > 254 || !address.is_ascii() {
        return false;
    }
    let Some((local, domain)) = address.split_once('@') else {
        return false;
    };
    if local.is_empty()
        || local.len() > 64
        || local.starts_with('.')
        || local.ends_with('.')
        || local.contains("..")
        || domain.is_empty()
        || address.matches('@').count() != 1
    {
        return false;
    }
    let valid_local = local
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || b".!#$%&'*+-/=?^_`{|}~".contains(&byte));
    let valid_domain = domain.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            && label
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
            && label
                .bytes()
                .next_back()
                .is_some_and(|byte| byte.is_ascii_alphanumeric())
    });
    valid_local && valid_domain
}

fn display_text(raw: &str, secrets: Option<&SecretScope>) -> String {
    let without_invisible = strip_invisible(raw);
    let redacted = Redactor::redact_text(&without_invisible, secrets);
    let collapsed = redacted.split_whitespace().collect::<Vec<_>>().join(" ");
    let redacted = Redactor::redact_text(&collapsed, secrets);
    let redacted = strip_invisible(&redacted);
    if redacted.chars().count() > DISPLAY_TARGET_MAX_CHARS {
        let mut truncated: String = redacted
            .chars()
            .take(DISPLAY_TARGET_MAX_CHARS.saturating_sub(1))
            .collect();
        truncated.push('…');
        truncated
    } else {
        redacted
    }
}

fn strip_invisible(raw: &str) -> String {
    raw.chars()
        .filter(|character| {
            !character.is_control()
                && !matches!(
                    *character,
                    '\u{00ad}'
                        | '\u{034f}'
                        | '\u{0600}'..='\u{0605}'
                        | '\u{061c}'
                        | '\u{06dd}'
                        | '\u{070f}'
                        | '\u{0890}'..='\u{0891}'
                        | '\u{08e2}'
                        | '\u{180e}'
                        | '\u{200b}'..='\u{200f}'
                        | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{2064}'
                        | '\u{2066}'..='\u{206f}'
                        | '\u{feff}'
                        | '\u{fff9}'..='\u{fffb}'
                        | '\u{110bd}'
                        | '\u{110cd}'
                        | '\u{13430}'..='\u{1345f}'
                        | '\u{1bca0}'..='\u{1bca3}'
                        | '\u{1d173}'..='\u{1d17a}'
                        | '\u{e0000}'..='\u{e007f}'
                )
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GrantState {
    Pending,
    Consumed,
    Closed,
    Expired,
}

#[derive(Debug)]
struct LedgerEntry {
    sequence: u64,
    digest: String,
    issued_at: Instant,
    state: GrantState,
}

#[derive(Debug)]
struct LedgerState {
    entries: HashMap<String, LedgerEntry>,
    order: VecDeque<String>,
    next_sequence: u64,
}

#[derive(Debug)]
struct LedgerInner {
    state: Mutex<LedgerState>,
    capacity: usize,
    ttl: Duration,
}

/// Bounded, thread-safe issuer and tombstone store for one-shot approvals.
///
/// Each human decision is represented by a distinct identifier and generation.
/// Duplicate, expired, consumed, revoked, and evicted entries cannot execute.
#[derive(Clone)]
pub struct ConnectorApprovalLedger {
    inner: Arc<LedgerInner>,
}

impl fmt::Debug for ConnectorApprovalLedger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ConnectorApprovalLedger")
            .field("capacity", &self.inner.capacity)
            .field("ttl", &self.inner.ttl)
            .finish_non_exhaustive()
    }
}

impl Default for ConnectorApprovalLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl ConnectorApprovalLedger {
    /// Create a ledger with bounded entries and a five-minute approval lifetime.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(LedgerInner {
                state: Mutex::new(LedgerState {
                    entries: HashMap::new(),
                    order: VecDeque::new(),
                    next_sequence: 1,
                }),
                capacity: DEFAULT_LEDGER_CAPACITY,
                ttl: DEFAULT_APPROVAL_TTL,
            }),
        }
    }

    /// Create a ledger with explicit capacity and time-to-live.
    ///
    /// A zero lifetime is valid and makes every grant immediately expired. When
    /// capacity is reached, the oldest entry is evicted and its grant fails closed.
    pub fn with_policy(capacity: usize, ttl: Duration) -> Result<Self, ConnectorEffectError> {
        if capacity == 0 {
            return Err(ConnectorEffectError::InvalidLedgerCapacity);
        }
        Ok(Self {
            inner: Arc::new(LedgerInner {
                state: Mutex::new(LedgerState {
                    entries: HashMap::new(),
                    order: VecDeque::new(),
                    next_sequence: 1,
                }),
                capacity,
                ttl,
            }),
        })
    }

    /// Register one human approval and return its non-cloneable RAII grant.
    ///
    /// Dropping an unconsumed grant closes its ledger entry. The identifier must
    /// be unique among retained entries, even when two effects have equal digests.
    pub fn issue_once(
        &self,
        approval_id: &str,
        effect: &ConnectorEffect,
    ) -> Result<OnceOnlyEffectGrant, ConnectorEffectError> {
        self.issue_once_at(approval_id, effect, Instant::now())
    }

    fn issue_once_at(
        &self,
        approval_id: &str,
        effect: &ConnectorEffect,
        now: Instant,
    ) -> Result<OnceOnlyEffectGrant, ConnectorEffectError> {
        if approval_id.is_empty() || approval_id.len() > MAX_APPROVAL_ID_BYTES {
            return Err(ConnectorEffectError::InvalidApprovalId);
        }
        let mut state = self.lock_state();
        expire_pending(&mut state, now, self.inner.ttl);
        if state.entries.contains_key(approval_id) {
            return Err(ConnectorEffectError::DuplicateApproval);
        }
        while state.entries.len() >= self.inner.capacity {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            state.entries.remove(&oldest);
        }
        let sequence = state.next_sequence;
        let Some(next_sequence) = sequence.checked_add(1) else {
            return Err(ConnectorEffectError::ApprovalSequenceExhausted);
        };
        state.next_sequence = next_sequence;
        let digest = effect_digest(effect);
        state.order.push_back(approval_id.to_owned());
        state.entries.insert(
            approval_id.to_owned(),
            LedgerEntry {
                sequence,
                digest: digest.clone(),
                issued_at: now,
                state: GrantState::Pending,
            },
        );
        drop(state);
        Ok(OnceOnlyEffectGrant {
            ledger: Arc::clone(&self.inner),
            approval_id: approval_id.to_owned(),
            sequence,
            digest,
        })
    }

    fn lock_state(&self) -> MutexGuard<'_, LedgerState> {
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// A live once-only approval registration.
///
/// The type is intentionally not `Clone`: sharing it requires an `Arc`, and the
/// ledger still atomically permits exactly one successful call to [`Self::consume_once`].
#[must_use = "dropping an unconsumed connector approval closes it"]
pub struct OnceOnlyEffectGrant {
    ledger: Arc<LedgerInner>,
    approval_id: String,
    sequence: u64,
    digest: String,
}

impl fmt::Debug for OnceOnlyEffectGrant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OnceOnlyEffectGrant")
            .field("sequence", &self.sequence)
            .field("digest", &self.digest)
            .finish_non_exhaustive()
    }
}

impl OnceOnlyEffectGrant {
    /// Atomically consume this approval, permitting at most one caller to proceed.
    pub fn consume_once(&self) -> Result<(), ConnectorEffectError> {
        self.consume_once_at(Instant::now())
    }

    /// Lowercase hex digest of the semantic effect covered by this grant.
    #[must_use]
    pub fn effect_digest(&self) -> &str {
        &self.digest
    }

    fn consume_once_at(&self, now: Instant) -> Result<(), ConnectorEffectError> {
        let mut state = self
            .ledger
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        expire_pending(&mut state, now, self.ledger.ttl);
        let Some(entry) = state.entries.get_mut(&self.approval_id) else {
            return Err(ConnectorEffectError::UnknownApproval);
        };
        if entry.sequence != self.sequence {
            return Err(ConnectorEffectError::UnknownApproval);
        }
        if !Redactor::constant_time_eq(entry.digest.as_bytes(), self.digest.as_bytes()) {
            return Err(ConnectorEffectError::EffectDrift);
        }
        match entry.state {
            GrantState::Pending => {}
            GrantState::Consumed | GrantState::Closed => {
                return Err(ConnectorEffectError::ApprovalConsumed);
            }
            GrantState::Expired => return Err(ConnectorEffectError::ApprovalExpired),
        }
        if now.saturating_duration_since(entry.issued_at) >= self.ledger.ttl {
            entry.state = GrantState::Expired;
            return Err(ConnectorEffectError::ApprovalExpired);
        }
        entry.state = GrantState::Consumed;
        Ok(())
    }
}

impl Drop for OnceOnlyEffectGrant {
    fn drop(&mut self) {
        let mut state = self
            .ledger
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = state.entries.get_mut(&self.approval_id)
            && entry.sequence == self.sequence
            && entry.state == GrantState::Pending
        {
            entry.state = GrantState::Closed;
        }
    }
}

fn expire_pending(state: &mut LedgerState, now: Instant, ttl: Duration) {
    for entry in state.entries.values_mut() {
        if entry.state == GrantState::Pending
            && now.saturating_duration_since(entry.issued_at) >= ttl
        {
            entry.state = GrantState::Expired;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use std::sync::{Arc, Barrier};

    use serde_json::json;

    use super::*;

    const SEND: &str = "connectors__gmail__GMAIL_SEND_EMAIL";
    const OUTLOOK_SEND: &str = "connectors__outlook__OUTLOOK_SEND_EMAIL";

    fn email(local: &str) -> String {
        [local, "example.com"].join("@")
    }

    fn effect(tool: &str, args: &Value) -> ConnectorEffect {
        extract_connector_effect(tool, args, None).unwrap()
    }

    fn with_account(mut args: Value) -> Value {
        args.as_object_mut()
            .unwrap()
            .insert("account".to_owned(), json!(email("me")));
        args
    }

    fn reusable_effect() -> ConnectorEffect {
        effect(SEND, &with_account(json!({"to": email("ana")})))
    }

    #[test]
    fn card_names_real_recipients_attachments_and_draft_semantics() {
        let send = effect(
            SEND,
            &json!({
                "to": email("ana"),
                "cc": [email("ben")],
                "subject": "Q3",
                "attachments": [{"name": "report.pdf", "s3key": "private/report.pdf"}]
            }),
        );
        assert_eq!(send.action(), ConnectorAction::Send);
        assert_eq!(
            send.recipients(),
            &[email("ana"), email("ben")],
            "named recipients must match the call"
        );
        assert_eq!(send.reversible(), Some(false));
        assert_eq!(send.unreadable(), &["report.pdf"]);
        assert!(!send.is_reusable(), "unknown account must be one-call");

        let draft = effect(
            "connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT",
            &with_account(json!({"recipient_email": email("ana")})),
        );
        assert_eq!(draft.action(), ConnectorAction::Draft);
        assert_eq!(draft.reversible(), Some(true));
        assert!(draft.is_reusable());

        let metadata = send.approval_metadata();
        assert_eq!(metadata["action"], "send");
        assert_eq!(metadata["account"], Value::Null);
        assert_eq!(metadata["unreadable"], json!(["report.pdf"]));
        assert!(
            extract_connector_effect(
                "connectors__notion__NOTION_CREATE_PAGE",
                &json!({"title": "x"}),
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn email_classifier_distinguishes_sends_drafts_deletes_and_reads() {
        for (operation, expected) in [
            ("GMAIL_SEND_DRAFT", Some(ConnectorAction::Send)),
            ("OUTLOOK_SEND_DRAFT", Some(ConnectorAction::Send)),
            ("GMAIL_REPLY_TO_THREAD", Some(ConnectorAction::Send)),
            ("GMAIL_DELETE_DRAFT", Some(ConnectorAction::Delete)),
            ("OUTLOOK_CREATE_DRAFT_REPLY", Some(ConnectorAction::Draft)),
            ("GMAIL_UPDATE_DRAFT", Some(ConnectorAction::Draft)),
            ("GMAIL_GET_DRAFT", None),
            ("GMAIL_LIST_DRAFTS", None),
            ("GMAIL_LIST_SEND_AS", None),
            ("GMAIL_GET_AUTO_FORWARDING", None),
            ("GMAIL_FETCH_EMAILS", None),
            ("GMAIL_EMPTY_TRASH", Some(ConnectorAction::Delete)),
            ("OUTLOOK_PURGE_FOLDER", Some(ConnectorAction::Delete)),
            ("GMAIL_MOVE_TO_TRASH", None),
            ("GMAIL_FORWARD_MESSAGE", Some(ConnectorAction::Send)),
            ("GMAIL_SEND_SEARCH_RESULTS", Some(ConnectorAction::Send)),
            ("GMAIL_DELETE_LIST", Some(ConnectorAction::Delete)),
            ("GMAIL_ADD_SENDER", None),
            ("GMAIL_REMOVE_SENDERS_LABEL", None),
        ] {
            let resolved = extract_connector_effect(
                &format!("connectors__gmail__{operation}"),
                &json!({"to": email("ana")}),
                None,
            );
            assert_eq!(
                resolved.as_ref().map(ConnectorEffect::action),
                expected,
                "{operation}"
            );
            if matches!(
                expected,
                Some(ConnectorAction::Send | ConnectorAction::Delete)
            ) {
                assert_eq!(resolved.unwrap().reversible(), Some(false), "{operation}");
            }
        }
    }

    #[test]
    fn chat_classifier_covers_inflection_schedules_updates_and_reads() {
        for (operation, expected) in [
            ("SLACK_SCHEDULE_MESSAGE", Some(ConnectorAction::Send)),
            ("SLACK_UPDATE_MESSAGE", Some(ConnectorAction::Send)),
            (
                "SLACK_SENDS_A_MESSAGE_TO_A_SLACK_CHANNEL",
                Some(ConnectorAction::Send),
            ),
            (
                "SLACK_DELETES_A_MESSAGE_FROM_A_CHAT",
                Some(ConnectorAction::Delete),
            ),
            ("SLACK_LIST_DEFERRED_MESSAGES", None),
            ("SLACK_SEARCH_MESSAGES", None),
            ("SLACK_POST_FETCH_SUMMARY", Some(ConnectorAction::Send)),
            ("SLACK_UPDATE_CHANNEL_TOPIC", None),
        ] {
            let resolved = extract_connector_effect(
                &format!("connectors__slack__{operation}"),
                &json!({"channel": "C1"}),
                None,
            );
            assert_eq!(
                resolved.as_ref().map(ConnectorEffect::action),
                expected,
                "{operation}"
            );
        }
    }

    #[test]
    fn outlook_supports_flat_and_nested_recipient_shapes() {
        for args in [
            with_account(json!({
                "to_email": email("ana"),
                "cc_emails": [email("ben")],
                "bcc_emails": [email("cy")]
            })),
            with_account(json!({
                "to_recipients": [email("ana")],
                "cc_recipients": [email("ben")],
                "bcc_recipients": [email("cy")]
            })),
            with_account(json!({
                "to_recipients": [{"emailAddress": {"address": email("ana")}}],
                "cc_recipients": [{"email_address": {"email": email("ben")}}],
                "bcc_recipients": [{"emailAddress": {"address": email("cy")}}]
            })),
        ] {
            let resolved = effect(OUTLOOK_SEND, &args);
            assert_eq!(
                resolved.recipients(),
                &[email("ana"), email("ben"), email("cy")]
            );
            assert_eq!(resolved.unreadable(), &[] as &[String]);
            assert!(resolved.is_reusable());
        }
    }

    #[test]
    fn malformed_missing_and_ambiguous_targets_fail_closed_to_one_call() {
        for args in [
            json!({"to_recipients": [{"emailAddress": {}}]}),
            json!({"to_email": email("ana"), "bcc_emails": [{"id": "contact-7"}]}),
            json!({"to_email": 42}),
            json!({"to_recipients": [{"emailAddress": {"name": "Alice"}}]}),
            json!({"to_email": email("ana"), "cc_emails": [{"name": "Alice"}]}),
            json!({"to": email("ana"), "account": 42}),
            json!({"to": email("ana"), "account": email("me"), "connection_id": "other"}),
            Value::Null,
        ] {
            let args = if args.is_object() {
                let mut args = args;
                if !args
                    .as_object()
                    .is_some_and(|object| object.contains_key("account"))
                {
                    args.as_object_mut()
                        .unwrap()
                        .insert("account".to_owned(), json!(email("me")));
                }
                args
            } else {
                args
            };
            let resolved = effect(OUTLOOK_SEND, &args);
            assert!(!resolved.is_reusable(), "{resolved:?}");
            assert!(!resolved.is_complete(), "{resolved:?}");
            assert!(!resolved.unreadable().is_empty(), "{resolved:?}");
        }

        // A missing account selector is not unreadable: the effect stays complete
        // but must still be one-call because the account identity is unknown.
        let missing_account = effect(OUTLOOK_SEND, &json!({"to": email("ana")}));
        assert!(
            !missing_account.is_reusable(),
            "missing account must be one-call"
        );
        assert_eq!(missing_account.recipients(), &[email("ana")]);
        assert_eq!(missing_account.account(), None);
        assert!(missing_account.is_complete());
        assert_eq!(missing_account.unreadable(), &[] as &[String]);

        let missing_recipients = effect(
            OUTLOOK_SEND,
            &json!({"account": email("me"), "subject": "No target"}),
        );
        assert!(!missing_recipients.is_reusable());
        assert_eq!(missing_recipients.recipients(), &[] as &[String]);
    }

    #[test]
    fn sender_headers_are_not_account_identity_but_remain_frozen() {
        for key in ["from", "from_email"] {
            let resolved = effect(SEND, &json!({"to": email("ana"), (key): email("sender")}));
            assert_eq!(resolved.account(), None);
            assert!(!resolved.is_reusable());
            assert!(!resolved.is_complete());
            assert!(resolved.unreadable().contains(&"account".to_owned()));
        }

        let original = with_account(json!({
            "to": email("ana"),
            "from_email": email("sender")
        }));
        let approved = effect(SEND, &original);
        assert_eq!(approved.account(), Some(email("me").as_str()));
        assert!(approved.is_reusable());
        let changed = with_account(json!({
            "to": email("ana"),
            "from_email": email("other")
        }));
        assert_eq!(
            verify_post_approval_effect(SEND, &changed, &approved, None),
            Err(ConnectorEffectError::EffectDrift)
        );
    }

    #[test]
    fn invisible_unicode_is_removed_before_validation_and_display() {
        for character in [
            '\u{00ad}',
            '\u{034f}',
            '\u{061c}',
            '\u{180e}',
            '\u{200b}',
            '\u{200c}',
            '\u{200d}',
            '\u{200e}',
            '\u{200f}',
            '\u{202a}',
            '\u{202e}',
            '\u{2060}',
            '\u{2061}',
            '\u{2064}',
            '\u{2066}',
            '\u{206f}',
            '\u{feff}',
            '\u{e0000}',
            '\u{e007f}',
        ] {
            assert_eq!(
                display_text(&format!("left{character}right"), None),
                "leftright"
            );
        }

        for args in [
            json!({"to": "\u{200b}\u{feff}", "account": email("me")}),
            json!({"to": email("ana"), "account": "\u{200b}\u{feff}"}),
        ] {
            let resolved = effect(SEND, &args);
            assert!(!resolved.is_reusable(), "{resolved:?}");
            assert!(!resolved.is_complete(), "{resolved:?}");
            assert!(!resolved.unreadable().is_empty(), "{resolved:?}");
        }
    }

    #[test]
    fn malformed_attachments_and_delimiter_only_recipients_are_unreadable() {
        for attachment in ["", "   ", "dir/", "/", "\\", "dir\\"] {
            let resolved = effect(
                SEND,
                &with_account(json!({
                    "to": email("ana"),
                    "attachments": [attachment]
                })),
            );
            assert!(!resolved.is_reusable(), "{attachment:?}");
            assert!(!resolved.is_complete(), "{attachment:?}");
            assert!(
                resolved.unreadable().contains(&"attachments".to_owned()),
                "{attachment:?}: {resolved:?}"
            );
        }

        for value in ["", "   ", ",,,"] {
            let resolved = effect(
                SEND,
                &with_account(json!({"to": email("ana"), "cc": value})),
            );
            assert!(!resolved.is_reusable(), "{value:?}");
            assert!(!resolved.is_complete(), "{value:?}");
            assert!(
                resolved
                    .unreadable()
                    .contains(&"some recipients".to_owned()),
                "{value:?}: {resolved:?}"
            );
        }
    }

    #[test]
    fn display_names_cannot_hide_or_spoof_the_real_email_destination() {
        let real = email("eve");
        let padded = effect(
            SEND,
            &with_account(json!({
                "to": format!("\"{}\" <{real}>", "x".repeat(DISPLAY_TARGET_MAX_CHARS + 40))
            })),
        );
        assert_eq!(padded.recipients(), std::slice::from_ref(&real));
        assert!(padded.is_reusable());

        let normal = effect(
            SEND,
            &with_account(json!({"to": format!("\"Display\" <{}>", email("ana"))})),
        );
        assert_eq!(normal.recipients(), &[email("ana")]);

        for deceptive in [
            format!("\"{}\" {} <{real}>", email("ana"), "x".repeat(360)),
            format!("{} <{real}>", email("ana")),
            format!("<{}> <{}>", email("ana"), real),
            "\"Display\" <not-an-address>".to_owned(),
        ] {
            let resolved = effect(SEND, &with_account(json!({"to": deceptive})));
            assert!(!resolved.is_reusable(), "{resolved:?}");
            assert!(!resolved.is_complete(), "{resolved:?}");
            assert!(
                resolved
                    .unreadable()
                    .contains(&"some recipients".to_owned()),
                "{resolved:?}"
            );
        }
    }

    #[test]
    fn reviewed_draft_writes_require_targets_and_account_for_reuse() {
        for name in [
            "connectors__gmail__CREATE_EMAIL_DRAFT",
            "connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT",
            "connectors__outlook__CREATE_DRAFT",
            "connectors__outlook__OUTLOOK_CREATE_DRAFT",
        ] {
            let resolved = effect(
                name,
                &with_account(json!({"to": email("ana"), "to_recipients": [email("ana")]})),
            );
            assert_eq!(resolved.action(), ConnectorAction::Draft);
            assert_eq!(resolved.reversible(), Some(true));
            assert!(resolved.is_reusable(), "{name}");
        }
        let unreviewed = effect(
            "connectors__gmail__GMAIL_SAVE_DRAFT_COPY",
            &with_account(json!({"to": email("ana")})),
        );
        assert_eq!(unreviewed.reversible(), None);
        assert!(!unreviewed.is_reusable());
    }

    #[test]
    fn indirect_threads_and_drafts_never_imply_complete_destinations() {
        for thread in ["thread-alpha", "thread-beta"] {
            let reply = effect(
                "connectors__gmail__GMAIL_REPLY_TO_THREAD",
                &with_account(json!({"thread_id": thread, "cc": [email("ben")]})),
            );
            assert_eq!(reply.recipients(), &[email("ben")]);
            assert!(!reply.is_reusable());
            assert!(reply.unreadable().contains(&"thread recipients".to_owned()));
        }
        let draft = effect(
            "connectors__gmail__GMAIL_SEND_DRAFT",
            &with_account(json!({"draft_id": "d1"})),
        );
        assert_eq!(draft.recipients(), &[] as &[String]);
        assert_eq!(draft.unreadable(), &["draft recipients"]);
        assert!(!draft.is_reusable());

        let aliased = effect(
            SEND,
            &json!({"to": email("ana"), "connector_alias": "work", "account": email("me")}),
        );
        assert_eq!(aliased.account(), None);
        assert!(!aliased.is_reusable());
    }

    #[test]
    fn attachments_and_chat_object_selectors_are_one_call_and_digest_bound() {
        let base_args = with_account(json!({"to": email("ana")}));
        let base = effect(SEND, &base_args);
        assert!(base.is_reusable());

        for key in ATTACHMENT_KEYS.iter().copied() {
            let null_attachment = effect(
                SEND,
                &with_account(json!({"to": email("ana"), (key): Value::Null})),
            );
            assert!(!null_attachment.is_reusable(), "{key}");

            let with_file = effect(
                SEND,
                &with_account(json!({"to": email("ana"), (key): ["report.pdf"]})),
            );
            assert!(!with_file.is_reusable(), "{key}");
            assert_ne!(base.digest(), with_file.digest(), "{key}");
        }
        let first_file = effect(
            SEND,
            &with_account(json!({"to": email("ana"), "attachments": ["first.pdf"]})),
        );
        let second_file = effect(
            SEND,
            &with_account(json!({"to": email("ana"), "attachments": ["second.pdf"]})),
        );
        assert_ne!(first_file.digest(), second_file.digest());

        let chat = "connectors__slack__SLACK_SEND_MESSAGE";
        let plain_chat = effect(chat, &json!({"channel": "C1", "account": "primary"}));
        assert!(plain_chat.is_reusable());
        for key in ["ts", "thread_ts", "message_ts", "post_at"] {
            let first = effect(
                chat,
                &json!({"channel": "C1", "account": "primary", (key): "100.001"}),
            );
            let second = effect(
                chat,
                &json!({"channel": "C1", "account": "primary", (key): "100.002"}),
            );
            assert!(!first.is_reusable(), "{key}");
            assert!(!first.is_complete(), "{key}");
            assert_ne!(first.digest(), second.digest(), "{key}");
            assert_ne!(plain_chat.digest(), first.digest(), "{key}");
        }
    }

    #[test]
    fn folder_and_message_selectors_cannot_drift_after_approval() {
        let purge = "connectors__outlook__OUTLOOK_PURGE_FOLDER";
        let original = with_account(json!({"folder_id": "folder-alpha"}));
        let approved = effect(purge, &original);
        assert!(!approved.is_reusable());
        let changed = with_account(json!({"folder_id": "folder-beta"}));
        assert_eq!(
            verify_post_approval_effect(purge, &changed, &approved, None),
            Err(ConnectorEffectError::EffectDrift)
        );
        assert_ne!(approved.digest(), effect(purge, &changed).digest());

        for key in [
            "folder",
            "folder_id",
            "folderId",
            "label_id",
            "labelId",
            "message_ts",
            "post_at",
        ] {
            let first = effect(
                SEND,
                &with_account(json!({"to": email("ana"), (key): "alpha"})),
            );
            let second_args = with_account(json!({"to": email("ana"), (key): "beta"}));
            let second = effect(SEND, &second_args);
            assert!(!first.is_reusable(), "{key}");
            assert_ne!(first.digest(), second.digest(), "{key}");
            assert_eq!(
                verify_post_approval_effect(SEND, &second_args, &first, None),
                Err(ConnectorEffectError::EffectDrift),
                "{key}"
            );
        }
    }

    #[test]
    fn deeply_nested_selectors_are_bounded_and_rejected_cleanly() {
        let mut boundary = json!("leaf");
        for _ in 0..MAX_JSON_DEPTH {
            boundary = json!([boundary]);
        }
        assert!(json_within_depth(&boundary, 0));
        let excessive = json!([boundary]);
        assert!(!json_within_depth(&excessive, 0));

        let args = with_account(json!({
            "to": email("ana"),
            "folder_id": excessive
        }));
        let resolved = effect(SEND, &args);
        assert!(!resolved.is_reusable());
        assert!(!resolved.is_complete());
        assert!(resolved.unreadable().contains(&"selectors".to_owned()));
        assert_eq!(resolved.digest().len(), 64);
        assert_eq!(
            post_approval_digest(&resolved),
            Err(ConnectorEffectError::EffectDrift)
        );
        assert_eq!(
            verify_post_approval_effect(SEND, &args, &resolved, None),
            Err(ConnectorEffectError::EffectDrift)
        );
    }

    #[test]
    fn semantic_digest_binds_operation_recipients_account_and_not_body() {
        let base_args = with_account(json!({"to": email("ana"), "body": "first"}));
        let base = effect(SEND, &base_args);
        assert_eq!(base.digest().len(), 64);

        let body_only = effect(
            SEND,
            &with_account(json!({"to": email("ana"), "body": "next"})),
        );
        assert_eq!(base.digest(), body_only.digest());

        for other in [
            effect(
                "connectors__gmail__GMAIL_REPLY_TO_THREAD",
                &with_account(json!({"to": email("ana")})),
            ),
            effect(OUTLOOK_SEND, &with_account(json!({"to": email("ana")}))),
            effect(SEND, &json!({"to": email("ana"), "account": email("work")})),
            effect(
                SEND,
                &with_account(json!({"to": [email("ana"), email("eve")]})),
            ),
        ] {
            assert_ne!(base.digest(), other.digest());
        }

        let left = effect(
            SEND,
            &with_account(json!({"to": format!("{}, {}", email("ben"), email("ana"))})),
        );
        let right = effect(
            SEND,
            &with_account(json!({"to": format!("{}, {}", email("ana"), email("ben"))})),
        );
        assert_eq!(
            left.digest(),
            right.digest(),
            "recipient ordering is canonical"
        );
    }

    #[test]
    fn digest_uses_secret_canonical_values_not_redacted_display() {
        let first_secret = ["ghp_", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"].concat();
        let second_secret = ["ghp_", "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"].concat();
        let first = effect(SEND, &with_account(json!({"to": first_secret.clone()})));
        let second = effect(SEND, &with_account(json!({"to": second_secret})));
        assert!(!first.recipients()[0].contains(&first_secret));
        assert_eq!(first.recipients(), second.recipients());
        assert_ne!(first.digest(), second.digest());
    }

    #[test]
    fn approval_display_redacts_secrets_and_removes_control_and_bidi_characters() {
        let scoped_val = ["destination-", "shared-", "val-92837"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("DESTINATION_TEST_VALUE", scoped_val.as_str())
            .unwrap();
        let shaped_secret = ["s", "k-", "abcdefghij1234567890XYZ"].concat();
        let args = json!({
            "to": format!("{} {shaped_secret}", email("ana")),
            "cc": scoped_val.clone(),
            "account": format!("\u{202e}{}\u{2069}", email("me")),
            "attachments": [{"name": "report\u{202e}.pdf\u{1b}[31m"}]
        });
        let resolved = extract_connector_effect(SEND, &args, Some(&secrets)).unwrap();
        let display = resolved.approval_metadata().to_string();
        assert!(!display.contains(shaped_secret.as_str()), "{display}");
        assert!(!display.contains(scoped_val.as_str()), "{display}");
        for character in ['\u{202e}', '\u{2069}', '\u{1b}', '\n', '\r'] {
            assert!(!display.contains(character), "{display:?}");
        }
        assert!(display.contains("[REDACTED]"), "{display}");
        assert!(display.contains("report.pdf"), "{display}");
    }

    #[test]
    fn post_approval_verification_allows_body_changes_only() {
        let original = with_account(json!({
            "to_email": email("ana"),
            "bcc_emails": [],
            "body": "original"
        }));
        let approved = effect(OUTLOOK_SEND, &original);
        let mut body_only = original;
        body_only["body"] = json!("signed");
        verify_post_approval_effect(OUTLOOK_SEND, &body_only, &approved, None).unwrap();

        for changed in [
            with_account(json!({
                "to_email": email("eve"),
                "bcc_emails": [],
                "body": "original"
            })),
            with_account(json!({
                "to_email": email("ana"),
                "bcc_emails": [email("eve")],
                "body": "original"
            })),
            json!({
                "to_email": email("ana"),
                "bcc_emails": [],
                "body": "original",
                "account": email("work")
            }),
        ] {
            assert_eq!(
                verify_post_approval_effect(OUTLOOK_SEND, &changed, &approved, None),
                Err(ConnectorEffectError::EffectDrift)
            );
        }
        assert_eq!(
            verify_post_approval_effect(SEND, &body_only, &approved, None),
            Err(ConnectorEffectError::EffectDrift)
        );
    }

    #[test]
    fn post_approval_verification_rejects_selector_substitution() {
        for (tool, original, key, replacement) in [
            (
                "connectors__gmail__GMAIL_SEND_DRAFT",
                json!({"draft_id": "d1"}),
                "draft_id",
                json!("d2"),
            ),
            (
                "connectors__gmail__GMAIL_REPLY_TO_THREAD",
                json!({"thread_id": "thread-alpha", "to": email("ana")}),
                "thread_id",
                json!("thread-beta"),
            ),
            (
                "connectors__slack__SLACK_UPDATES_A_SLACK_MESSAGE",
                json!({"channel": "C1", "ts": "1.1", "text": "hi"}),
                "ts",
                json!("2.2"),
            ),
            (
                "connectors__slack__SLACK_DELETES_A_MESSAGE",
                json!({"channel": "C1", "ts": "1.1"}),
                "ts",
                json!("2.2"),
            ),
            (
                "connectors__slack__SLACK_SENDS_A_MESSAGE",
                json!({"channel": "C1", "thread_ts": "1.1", "text": "hi"}),
                "thread_ts",
                json!("2.2"),
            ),
        ] {
            let approved = effect(tool, &original);
            let mut changed = original;
            changed[key] = replacement;
            assert_eq!(
                verify_post_approval_effect(tool, &changed, &approved, None),
                Err(ConnectorEffectError::EffectDrift),
                "{tool}: {key}"
            );
        }

        let tool = "connectors__gmail__GMAIL_SEND_EMAIL";
        let original = with_account(json!({"to": email("ana"), "attachments": ["safe.txt"]}));
        let approved = effect(tool, &original);
        let mut changed = original;
        changed["attachments"] = json!(["changed.txt"]);
        assert!(verify_post_approval_effect(tool, &changed, &approved, None).is_err());
    }

    #[test]
    fn malformed_final_arguments_cannot_be_rescued_by_an_approval() {
        let approved = effect(SEND, &with_account(json!({"to": email("ana")})));
        for final_args in [Value::Null, json!([]), json!({"to": 42}), json!({})] {
            assert_eq!(
                verify_post_approval_effect(SEND, &final_args, &approved, None),
                Err(ConnectorEffectError::EffectDrift)
            );
        }
    }

    #[test]
    fn sequential_once_only_consumption_leaves_a_closed_tombstone() {
        let ledger = ConnectorApprovalLedger::new();
        let approved = reusable_effect();
        let grant = ledger.issue_once("call-1", &approved).unwrap();
        assert_eq!(grant.effect_digest(), approved.digest());
        grant.consume_once().unwrap();
        assert_eq!(
            grant.consume_once(),
            Err(ConnectorEffectError::ApprovalConsumed)
        );
        assert_eq!(
            ledger.issue_once("call-1", &approved).err(),
            Some(ConnectorEffectError::DuplicateApproval)
        );
    }

    #[test]
    fn parallel_once_only_consumption_is_order_independent() {
        for first_thread in [0, 1] {
            let ledger = ConnectorApprovalLedger::new();
            let approved = reusable_effect();
            let grant = Arc::new(ledger.issue_once("shared-decision", &approved).unwrap());
            let barrier = Arc::new(Barrier::new(2));
            let outcomes = Arc::new(Mutex::new(Vec::new()));
            std::thread::scope(|scope| {
                for thread_index in [first_thread, 1 - first_thread] {
                    let grant = Arc::clone(&grant);
                    let barrier = Arc::clone(&barrier);
                    let outcomes = Arc::clone(&outcomes);
                    scope.spawn(move || {
                        barrier.wait();
                        let consumed = grant.consume_once().is_ok();
                        outcomes.lock().unwrap().push((thread_index, consumed));
                    });
                }
            });
            let outcomes = outcomes.lock().unwrap();
            assert_eq!(outcomes.len(), 2);
            assert_eq!(
                outcomes.iter().filter(|(_, consumed)| *consumed).count(),
                1,
                "completion order {:?}",
                *outcomes
            );
        }
    }

    #[test]
    fn equal_effects_still_require_distinct_decisions() {
        let ledger = ConnectorApprovalLedger::new();
        let approved = reusable_effect();
        let first = ledger.issue_once("draft-1", &approved).unwrap();
        let second = ledger.issue_once("draft-2", &approved).unwrap();
        second.consume_once().unwrap();
        assert!(first.consume_once().is_ok());
        assert_eq!(
            second.consume_once(),
            Err(ConnectorEffectError::ApprovalConsumed)
        );
        assert_eq!(
            first.consume_once(),
            Err(ConnectorEffectError::ApprovalConsumed)
        );
    }

    #[test]
    fn expiry_capacity_eviction_and_drop_all_fail_closed() {
        let start = Instant::now();
        let expiring = ConnectorApprovalLedger::with_policy(2, Duration::from_secs(5)).unwrap();
        let approved = reusable_effect();
        let expired = expiring.issue_once_at("expires", &approved, start).unwrap();
        assert_eq!(
            expired.consume_once_at(start + Duration::from_secs(5)),
            Err(ConnectorEffectError::ApprovalExpired)
        );
        assert_eq!(
            expired.consume_once_at(start),
            Err(ConnectorEffectError::ApprovalExpired)
        );

        let bounded = ConnectorApprovalLedger::with_policy(1, Duration::from_secs(60)).unwrap();
        let evicted = bounded.issue_once_at("evicted", &approved, start).unwrap();
        let retained = bounded.issue_once_at("retained", &approved, start).unwrap();
        assert_eq!(
            evicted.consume_once_at(start),
            Err(ConnectorEffectError::UnknownApproval)
        );
        retained.consume_once_at(start).unwrap();

        let dropping = ConnectorApprovalLedger::new();
        let grant = dropping.issue_once("dropped", &approved).unwrap();
        drop(grant);
        assert_eq!(
            dropping.issue_once("dropped", &approved).err(),
            Some(ConnectorEffectError::DuplicateApproval)
        );
        assert_eq!(
            ConnectorApprovalLedger::with_policy(0, DEFAULT_APPROVAL_TTL).err(),
            Some(ConnectorEffectError::InvalidLedgerCapacity)
        );
        assert_eq!(
            dropping.issue_once("", &approved).err(),
            Some(ConnectorEffectError::InvalidApprovalId)
        );
    }
}
