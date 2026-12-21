#![forbid(unsafe_code)]

//! Bounded recovery projection for durable replay tool batches.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use crate::replay_ids::{
    MAX_REPLAY_ID_BYTES, MAX_REPLAY_ID_SEGMENTS, MAX_REPLAY_TOOL_CALLS_PER_TURN, MAX_REPLAY_TURNS,
};
use crate::replay_ids::{
    coalesce_tool_call_id, is_provisional_finish_reason, tool_call_id_variants,
    tool_result_id_variants,
};
use crate::{HermesError, HermesResult};

type VariantSet = BTreeSet<String>;
type GroupKey = (String, VariantSet, Option<String>, VariantSet);
type CallOwnershipKey = (VariantSet, Option<String>);
type PairKey = (String, String);
type TypedPairKey = (String, String, Option<String>, VariantSet);
type PairOwnerCounts = BTreeMap<PairKey, usize>;
type TypedPairOwnerCounts = BTreeMap<TypedPairKey, usize>;
type TargetKey = (String, Option<String>);
type TargetOwners = BTreeMap<TargetKey, BTreeMap<String, usize>>;
type EmittedKey = (String, Option<String>, Option<String>, VariantSet);

/// Maximum number of calls accepted in one bridged batch.
pub const MAX_BRIDGED_CALLS: usize = 128;

/// Maximum byte length accepted for one bridged call's argument object.
pub const MAX_BRIDGE_ARGS_BYTES: usize = 65_536;

/// Maximum JSON nesting depth accepted for one bridged payload.
pub const MAX_BRIDGE_JSON_DEPTH: usize = 64;

/// Maximum JSON node count accepted for one bridged payload.
pub const MAX_BRIDGE_JSON_NODES: usize = 4_096;

/// Maximum serialized byte length accepted for one bridged batch payload.
const MAX_BRIDGE_BATCH_BYTES: usize = MAX_BRIDGE_ARGS_BYTES.saturating_mul(MAX_BRIDGED_CALLS);

/// Search bridge tool name.
pub const TOOL_SEARCH_NAME: &str = "tool_search";

/// Describe bridge tool name.
pub const TOOL_DESCRIBE_NAME: &str = "tool_describe";

/// Batch bridge tool name.
pub const TOOL_CALL_NAME: &str = "tool_call";

/// Tool names that may not be invoked through the batch bridge.
pub const BRIDGE_TOOL_NAMES: &[&str] = &[TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME];

/// Accepted legacy tool-name aliases and their canonical names.
pub const LEGACY_TOOL_ALIASES: &[(&str, &str)] = &[
    ("todo", "todo_list"),
    ("cronjob", "cronjob_manage"),
    ("process", "process_manage"),
    ("tour", "gui_tour"),
    ("tip", "show_tip"),
];

/// Read-only tools whose interrupted execution cannot mutate state.
pub const NO_EFFECT_TOOL_NAMES: &[&str] = &[
    "read_file",
    "search_files",
    "session_search",
    "skill_view",
    "skills_list",
    "web_extract",
    "web_search",
    "vision_analyze",
    "browser_snapshot",
    "browser_get_images",
    "browser_console",
    "read_terminal",
    "read_window_below",
    "kanban_show",
    "kanban_list",
    "kanban_attachments",
];

/// Replay-only notices for projected orphan tool rows.
pub const DANGLING_NOTICES: [&str; 2] = [
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]",
];

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

/// Return whether an interrupted execution of the named tool may have mutated state.
pub fn tool_may_have_side_effect(tool_name: &str) -> bool {
    !NO_EFFECT_TOOL_NAMES.contains(&tool_name)
}

/// One normalized call carried by a batch bridge invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedToolCallEntry {
    /// Underlying tool name.
    pub name: String,
    /// Underlying tool arguments.
    pub arguments: Map<String, Value>,
}

#[derive(Debug)]
enum NormalizeFailure {
    Invalid(String),
    Limit(String),
}

impl NormalizeFailure {
    fn into_message(self) -> String {
        match self {
            Self::Invalid(message) | Self::Limit(message) => message,
        }
    }
}

fn invalid(message: impl Into<String>) -> NormalizeFailure {
    NormalizeFailure::Invalid(message.into())
}

fn limit(message: impl Into<String>) -> NormalizeFailure {
    NormalizeFailure::Limit(message.into())
}

fn number_is_zero(number: &serde_json::Number) -> bool {
    number.as_i64() == Some(0)
        || number.as_u64() == Some(0)
        || number.as_f64().is_some_and(|value| {
            let bits = value.to_bits();
            bits == 0 || bits == (-0.0_f64).to_bits()
        })
}

#[allow(clippy::match_same_arms)]
fn python_truthy_string(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::Bool(true)) => "True".to_owned(),
        Some(Value::Bool(false)) => String::new(),
        Some(Value::Number(number)) if number_is_zero(number) => String::new(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::String(value)) => value.clone(),
        Some(Value::Array(values)) if values.is_empty() => String::new(),
        Some(Value::Object(values)) if values.is_empty() => String::new(),
        Some(value) => value.to_string(),
    }
}

/// Streaming writer that fails as soon as more than `limit` bytes are written.
struct ByteLimitWriter {
    limit: usize,
    written: usize,
}

impl ByteLimitWriter {
    fn new(limit: usize) -> Self {
        Self { limit, written: 0 }
    }
}

impl Write for ByteLimitWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.written.saturating_add(buf.len());
        if written > self.limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "limit exceeded",
            ));
        }
        self.written = written;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Bound one bridged JSON value by depth, node count, and serialized size.
fn validate_json_value_bounds(
    value: &Value,
    max_depth: usize,
    max_nodes: usize,
    max_bytes: usize,
) -> Result<(), NormalizeFailure> {
    let mut nodes = 0usize;
    let mut stack = vec![(value, 1usize)];
    while let Some((current, depth)) = stack.pop() {
        nodes = nodes.saturating_add(1);
        if depth > max_depth {
            return Err(limit(format!(
                "bridged JSON exceeds the {max_depth} depth limit"
            )));
        }
        if nodes > max_nodes {
            return Err(limit(format!(
                "bridged JSON exceeds the {max_nodes} node limit"
            )));
        }
        match current {
            Value::Array(values) => {
                if nodes.saturating_add(values.len()) > max_nodes {
                    return Err(limit(format!(
                        "bridged JSON exceeds the {max_nodes} node limit"
                    )));
                }
                stack.extend(values.iter().map(|child| (child, depth + 1)));
            }
            Value::Object(values) => {
                if nodes.saturating_add(values.len()) > max_nodes {
                    return Err(limit(format!(
                        "bridged JSON exceeds the {max_nodes} node limit"
                    )));
                }
                stack.extend(values.values().map(|child| (child, depth + 1)));
            }
            _ => {}
        }
    }
    let mut writer = ByteLimitWriter::new(max_bytes);
    serde_json::to_writer(&mut writer, value)
        .map_err(|_| limit(format!("bridged JSON exceeds the {max_bytes} byte limit")))?;
    Ok(())
}

fn validate_object_bounds(value: &Value, position: usize) -> Result<(), NormalizeFailure> {
    if !value.is_object() {
        return Err(invalid(format!(
            "tool_call calls[{position}].arguments must be an object"
        )));
    }
    validate_json_value_bounds(
        value,
        MAX_BRIDGE_JSON_DEPTH,
        MAX_BRIDGE_JSON_NODES,
        MAX_BRIDGE_ARGS_BYTES,
    )
}

#[allow(
    clippy::cognitive_complexity,
    clippy::match_same_arms,
    clippy::single_match_else
)]
fn normalize_entries_inner(args: &Value) -> Result<Vec<NormalizedToolCallEntry>, NormalizeFailure> {
    let args = args
        .as_object()
        .ok_or_else(|| invalid("tool_call requires an object of arguments"))?;

    let raw_calls = match args.get("calls") {
        Some(value) if !value.is_null() => {
            validate_json_value_bounds(
                value,
                MAX_BRIDGE_JSON_DEPTH,
                MAX_BRIDGE_JSON_NODES,
                MAX_BRIDGE_BATCH_BYTES,
            )?;
            value.clone()
        }
        _ => {
            let name = python_truthy_string(args.get("name"));
            if name.trim().is_empty() {
                return Err(invalid(
                    "tool_call requires 'calls' (an array of {name, arguments})",
                ));
            }
            let mut legacy = Map::new();
            legacy.insert(
                "name".to_owned(),
                args.get("name").cloned().unwrap_or(Value::Null),
            );
            legacy.insert(
                "arguments".to_owned(),
                args.get("arguments").cloned().unwrap_or(Value::Null),
            );
            Value::Object(legacy)
        }
    };

    let raw_calls = match raw_calls {
        Value::String(encoded) => {
            if encoded.len() > MAX_BRIDGE_ARGS_BYTES {
                return Err(limit(format!(
                    "tool_call 'calls' exceeds the {MAX_BRIDGE_ARGS_BYTES} byte limit"
                )));
            }
            serde_json::from_str(&encoded)
                .map_err(|error| invalid(format!("tool_call 'calls' is not valid JSON: {error}")))?
        }
        value => value,
    };

    let raw_calls = match raw_calls {
        Value::Object(value) => vec![Value::Object(value)],
        Value::Array(values) => values,
        _ => {
            return Err(invalid(
                "tool_call 'calls' must be a non-empty array of {name, arguments}",
            ));
        }
    };

    if raw_calls.is_empty() {
        return Err(invalid(
            "tool_call 'calls' must be a non-empty array of {name, arguments}",
        ));
    }
    if raw_calls.len() > MAX_BRIDGED_CALLS {
        return Err(limit(format!(
            "tool_call 'calls' exceeds the {MAX_BRIDGED_CALLS} call limit"
        )));
    }

    let mut entries = Vec::with_capacity(raw_calls.len());
    for (position, raw) in raw_calls.iter().enumerate() {
        let raw = raw.as_object().ok_or_else(|| {
            invalid(format!(
                "tool_call calls[{position}] must be an object with 'name' and 'arguments'"
            ))
        })?;
        let name = python_truthy_string(raw.get("name")).trim().to_owned();
        if name.is_empty() {
            return Err(invalid(format!(
                "tool_call calls[{position}] requires a 'name'"
            )));
        }
        if BRIDGE_TOOL_NAMES.contains(&name.as_str()) {
            return Err(invalid(format!(
                "tool_call cannot invoke '{name}' (it is itself a bridge tool)"
            )));
        }

        let raw_arguments = raw.get("arguments");
        let arguments = match raw_arguments {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(Value::String(value)) if value.trim().is_empty() => Value::Object(Map::new()),
            Some(Value::String(value)) => {
                if value.len() > MAX_BRIDGE_ARGS_BYTES {
                    return Err(limit(format!(
                        "tool_call calls[{position}].arguments exceeds the {MAX_BRIDGE_ARGS_BYTES} byte limit"
                    )));
                }
                let parsed = serde_json::from_str(value).map_err(|error| {
                    invalid(format!(
                        "tool_call calls[{position}].arguments is not valid JSON: {error}"
                    ))
                })?;
                validate_object_bounds(&parsed, position)?;
                parsed
            }
            Some(value) => {
                validate_object_bounds(value, position)?;
                value.clone()
            }
        };
        let Value::Object(arguments) = arguments else {
            return Err(invalid(format!(
                "tool_call calls[{position}].arguments must be an object"
            )));
        };
        entries.push(NormalizedToolCallEntry { name, arguments });
    }
    Ok(entries)
}

/// Normalize batch bridge arguments into bounded `{name, arguments}` entries.
///
/// Both the current `calls` array and the legacy single-call shape are accepted.
pub fn normalize_tool_call_entries(args: &Value) -> Result<Vec<NormalizedToolCallEntry>, String> {
    normalize_entries_inner(args).map_err(NormalizeFailure::into_message)
}

/// A replay tool call with its pairing identifiers and normalized function fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryToolCall {
    /// Optional wire identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional pairing identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Optional response-item identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_item_id: Option<String>,
    /// Optional function name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional function arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<Value>,
}

/// A replay message carrying the fields needed for durable batch projection.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecoveryMessage {
    /// Message role.
    pub role: String,
    /// Whether this row was durably persisted.
    #[serde(skip_serializing_if = "is_false")]
    pub db_persisted: bool,
    /// Whether this row is an interim response boundary.
    #[serde(skip_serializing_if = "is_false")]
    pub codex_interim: bool,
    /// Optional finish reason.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Assistant tool calls.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<RecoveryToolCall>,
    /// Durable occurrence identifiers keyed by provider call id.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_call_uids: BTreeMap<String, Value>,
    /// Tool-result pairing identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool-result tool name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Alternate tool-result tool name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Durable occurrence identifier on a tool result.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_uid: Option<String>,
    /// Message or notice content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Effect disposition carried by a projected notice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effect_disposition: Option<String>,
    /// Whether this row is a replay-only projected notice.
    #[serde(skip_serializing_if = "is_false")]
    pub projected_orphan: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(value: &bool) -> bool {
    !*value
}

fn is_codex_interim(msg: &RecoveryMessage) -> bool {
    msg.codex_interim || msg.finish_reason.as_deref() == Some("incomplete")
}

/// Return whether a message is a replay-only projected orphan notice.
pub fn is_projected_orphan(msg: &RecoveryMessage) -> bool {
    msg.projected_orphan
}

/// Return only messages that are not projected orphan notices.
pub fn without_projected_orphans(messages: &[RecoveryMessage]) -> Vec<RecoveryMessage> {
    messages
        .iter()
        .filter(|message| !is_projected_orphan(message))
        .cloned()
        .collect()
}

/// Return the first index of the trailing contiguous tool-message run.
pub fn trailing_tool_run_start(messages: &[RecoveryMessage]) -> usize {
    let mut start = messages.len();
    while start > 0 && messages[start - 1].role == "tool" {
        start -= 1;
    }
    start
}

/// Return whether the trailing contiguous tool run contains a real receipt.
pub fn trailing_tool_run_has_receipt(messages: &[RecoveryMessage]) -> bool {
    let start = trailing_tool_run_start(messages);
    messages[start..]
        .iter()
        .any(|message| !is_projected_orphan(message))
}

fn legacy_alias(name: &str) -> Option<&'static str> {
    LEGACY_TOOL_ALIASES
        .iter()
        .find_map(|(alias, canonical)| (*alias == name).then_some(*canonical))
}

fn call_name(call: &RecoveryToolCall) -> Option<&str> {
    call.name.as_deref().filter(|name| !name.is_empty())
}

fn row_tool_name(row: &RecoveryMessage) -> Option<&str> {
    row.tool_name
        .as_deref()
        .filter(|name| !name.is_empty())
        .or_else(|| row.name.as_deref().filter(|name| !name.is_empty()))
}

#[allow(clippy::single_match_else)]
fn bridged_target_names(call: &RecoveryToolCall) -> HermesResult<Vec<String>> {
    if call_name(call) != Some(TOOL_CALL_NAME) {
        return Ok(Vec::new());
    }
    let Some(raw_arguments) = call.arguments.as_ref() else {
        return Ok(Vec::new());
    };
    let arguments = match raw_arguments {
        Value::String(encoded) if !encoded.trim().is_empty() => {
            if encoded.len() > MAX_BRIDGE_ARGS_BYTES {
                return Err(validation(format!(
                    "tool_call arguments exceeds the {MAX_BRIDGE_ARGS_BYTES} byte limit"
                )));
            }
            match serde_json::from_str(encoded) {
                Ok(value) => value,
                Err(_) => return Ok(Vec::new()),
            }
        }
        value => {
            validate_json_value_bounds(
                value,
                MAX_BRIDGE_JSON_DEPTH,
                MAX_BRIDGE_JSON_NODES,
                MAX_BRIDGE_BATCH_BYTES,
            )
            .map_err(|failure| validation(failure.into_message()))?;
            value.clone()
        }
    };
    if !arguments.is_object() {
        return Ok(Vec::new());
    }
    match normalize_entries_inner(&arguments) {
        Ok(entries) => Ok(entries.into_iter().map(|entry| entry.name).collect()),
        Err(NormalizeFailure::Limit(message)) => Err(validation(message)),
        Err(NormalizeFailure::Invalid(_)) => Ok(Vec::new()),
    }
}

fn call_names(call: &RecoveryToolCall) -> HermesResult<BTreeSet<String>> {
    let Some(name) = call_name(call) else {
        return Ok(BTreeSet::new());
    };
    let mut raw_names = vec![name.to_owned()];
    raw_names.extend(bridged_target_names(call)?);
    let mut expanded: BTreeSet<String> = raw_names.iter().cloned().collect();
    for raw_name in &raw_names {
        if let Some(canonical) = legacy_alias(raw_name) {
            expanded.insert(canonical.to_owned());
        }
    }
    Ok(expanded)
}

fn validate_identifier(value: &str) -> HermesResult<()> {
    if value.len() > MAX_REPLAY_ID_BYTES {
        return Err(validation(format!(
            "a replay identifier exceeds the {MAX_REPLAY_ID_BYTES} byte limit"
        )));
    }
    if value.split('|').count() > MAX_REPLAY_ID_SEGMENTS {
        return Err(validation(format!(
            "a replay identifier exceeds the {MAX_REPLAY_ID_SEGMENTS} segment limit"
        )));
    }
    Ok(())
}

fn validate_optional_identifier(value: Option<&str>) -> HermesResult<()> {
    value.map_or(Ok(()), validate_identifier)
}

fn validate_messages(messages: &[RecoveryMessage]) -> HermesResult<()> {
    if messages.len() > MAX_REPLAY_TURNS {
        return Err(validation(format!(
            "a replay transcript exceeds the {MAX_REPLAY_TURNS} turn limit"
        )));
    }
    for message in messages {
        if message.tool_calls.len() > MAX_REPLAY_TOOL_CALLS_PER_TURN {
            return Err(validation(format!(
                "an assistant replay turn exceeds the {MAX_REPLAY_TOOL_CALLS_PER_TURN} tool-call limit"
            )));
        }
        for call in &message.tool_calls {
            validate_optional_identifier(call.call_id.as_deref())?;
            validate_optional_identifier(call.id.as_deref())?;
            validate_optional_identifier(call.response_item_id.as_deref())?;
        }
        validate_optional_identifier(message.tool_call_id.as_deref())?;
        validate_optional_identifier(message.tool_call_uid.as_deref())?;
        for (key, value) in &message.tool_call_uids {
            validate_identifier(key)?;
            if let Value::String(uid) = value {
                validate_identifier(uid)?;
            }
            if let Value::Array(uids) = value {
                for uid in uids {
                    if let Some(uid) = uid.as_str() {
                        validate_identifier(uid)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn tool_run_end(messages: &[RecoveryMessage], start: usize) -> usize {
    let mut end = start;
    while end < messages.len() && messages[end].role == "tool" {
        end += 1;
    }
    end
}

fn ordered_tool_call_uids(
    calls: &[RecoveryToolCall],
    uids: &BTreeMap<String, Value>,
) -> HermesResult<Vec<Option<String>>> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut ordered = Vec::with_capacity(calls.len());
    for call in calls {
        let call_id = coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref())?;
        let selected = match uids.get(&call_id) {
            Some(Value::String(uid)) => Some(uid.clone()),
            Some(Value::Array(uids)) => {
                let next = seen.entry(call_id).or_insert(0);
                let selected = uids.get(*next).and_then(Value::as_str).map(str::to_owned);
                *next += 1;
                selected
            }
            _ => None,
        };
        ordered.push(selected.filter(|uid| !uid.is_empty()));
    }
    Ok(ordered)
}

#[allow(clippy::cognitive_complexity)]
fn matching_call_indices(
    row: &RecoveryMessage,
    call_variant_sets: &[BTreeSet<String>],
    call_uids: Option<&[Option<String>]>,
    call_primary_ids: Option<&[String]>,
    call_names: Option<&[BTreeSet<String>]>,
) -> HermesResult<Vec<usize>> {
    let raw_id = row.tool_call_id.as_deref();
    let variants = tool_result_id_variants(raw_id)?;
    if variants.is_empty() {
        return Ok(Vec::new());
    }
    let mut hits: Vec<usize> = call_variant_sets
        .iter()
        .enumerate()
        .filter(|(_, candidate)| !variants.is_disjoint(candidate))
        .map(|(index, _)| index)
        .collect();
    if hits.is_empty() {
        return Ok(hits);
    }

    if let Some(raw_id) = raw_id.filter(|value| value.contains('|')) {
        let parts: Vec<&str> = raw_id.split('|').map(str::trim).collect();
        if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() || parts[0] == parts[1] {
            return Ok(Vec::new());
        }
        let (left, right) = (parts[0], parts[1]);
        if let Some(primary_ids) = call_primary_ids {
            hits.retain(|&index| {
                primary_ids
                    .get(index)
                    .is_some_and(|primary| primary.as_str() == left)
                    && (call_variant_sets[index].contains(right)
                        || (call_variant_sets[index].len() == 1
                            && !call_variant_sets
                                .iter()
                                .enumerate()
                                .any(|(other, variants)| {
                                    other != index && variants.contains(right)
                                })))
            });
        } else {
            hits.retain(|&index| {
                call_variant_sets[index].contains(left) && call_variant_sets[index].contains(right)
            });
        }
        if hits.is_empty() {
            return Ok(hits);
        }
    }

    if hits.len() > 1
        && !is_projected_orphan(row)
        && let Some(primary_ids) = call_primary_ids
    {
        let mut distinct = BTreeSet::new();
        for &index in &hits {
            if let Some(primary) = primary_ids.get(index) {
                distinct.insert(primary);
            }
        }
        if distinct.len() > 1 {
            return Ok(Vec::new());
        }
    }

    let result_uid = row.tool_call_uid.as_deref().filter(|uid| !uid.is_empty());
    if let Some(result_uid) = result_uid
        && let Some(uids) = call_uids
        && hits
            .iter()
            .any(|&index| uids.get(index).is_some_and(Option::is_some))
    {
        hits.retain(|&index| uids.get(index).and_then(|uid| uid.as_deref()) == Some(result_uid));
    } else if is_projected_orphan(row)
        && let Some(uids) = call_uids
    {
        let uidless: Vec<usize> = hits
            .iter()
            .copied()
            .filter(|&index| uids.get(index).is_none_or(Option::is_none))
            .collect();
        if !uidless.is_empty() {
            hits = uidless;
        }
    }

    if let (Some(result_name), Some(names)) = (row_tool_name(row), call_names) {
        let canonical = legacy_alias(result_name).unwrap_or(result_name);
        hits.retain(|&index| {
            names.get(index).is_some_and(|candidate_names| {
                candidate_names.is_empty()
                    || candidate_names.contains(result_name)
                    || candidate_names.contains(canonical)
            })
        });
    }

    if hits.len() > 1 && is_projected_orphan(row) {
        let exact: Vec<usize> = hits
            .iter()
            .copied()
            .filter(|&index| call_variant_sets[index] == variants)
            .collect();
        if !exact.is_empty() {
            hits = exact;
        }
    }
    Ok(hits)
}

#[allow(clippy::cognitive_complexity)]
fn accepted_call_hits(
    row: &RecoveryMessage,
    hits: &[usize],
    call_variant_sets: &[BTreeSet<String>],
    call_uids: Option<&[Option<String>]>,
    call_names: Option<&[BTreeSet<String>]>,
) -> bool {
    if hits.is_empty() {
        return false;
    }
    if hits.len() == 1 {
        return true;
    }
    if !is_projected_orphan(row)
        && let Some(names) = call_names
    {
        let has_uid = call_uids.is_some_and(|uids| {
            hits.iter()
                .any(|&index| uids.get(index).is_some_and(Option::is_some))
        });
        let has_durable_side_effect = row.db_persisted
            && hits.iter().any(|&index| {
                names.get(index).is_some_and(|candidate_names| {
                    candidate_names
                        .iter()
                        .any(|name| tool_may_have_side_effect(name))
                })
            });
        let distinct_names: BTreeSet<&BTreeSet<String>> =
            hits.iter().filter_map(|&index| names.get(index)).collect();
        if (has_uid || has_durable_side_effect) && distinct_names.len() > 1 {
            return false;
        }
    }

    let mut ownership_keys: BTreeSet<CallOwnershipKey> = BTreeSet::new();
    for &index in hits {
        ownership_keys.insert((
            call_variant_sets[index].clone(),
            call_uids
                .and_then(|uids| uids.get(index))
                .cloned()
                .flatten(),
        ));
    }
    if ownership_keys.len() == 1 {
        return true;
    }
    is_projected_orphan(row)
        && call_uids.is_some_and(|uids| {
            let mut distinct_uids = BTreeSet::new();
            for &index in hits {
                if let Some(uid) = uids.get(index) {
                    distinct_uids.insert(uid.clone());
                }
            }
            distinct_uids.len() == 1 && uids.get(hits[0]).is_some_and(Option::is_some)
        })
}

fn real_owned_indices(
    run: &[RecoveryMessage],
    call_variant_sets: &[BTreeSet<String>],
    call_uids: &[Option<String>],
    call_primary_ids: &[String],
    call_names: &[BTreeSet<String>],
) -> HermesResult<BTreeSet<usize>> {
    let mut owned = BTreeSet::new();
    for row in run {
        if is_projected_orphan(row) {
            continue;
        }
        let hits = matching_call_indices(
            row,
            call_variant_sets,
            Some(call_uids),
            Some(call_primary_ids),
            Some(call_names),
        )?;
        if accepted_call_hits(
            row,
            &hits,
            call_variant_sets,
            Some(call_uids),
            Some(call_names),
        ) {
            owned.extend(hits);
        }
    }
    Ok(owned)
}

fn augment_projected_row(
    row_index: usize,
    seen: &mut BTreeSet<usize>,
    adjacency: &BTreeMap<usize, Vec<usize>>,
    match_call: &mut BTreeMap<usize, usize>,
) -> bool {
    let Some(candidates) = adjacency.get(&row_index).map(Vec::as_slice) else {
        return false;
    };
    for &candidate in candidates {
        if !seen.insert(candidate) {
            continue;
        }
        let previous_row = match_call.get(&candidate).copied();
        let assignable = previous_row
            .is_none_or(|other_row| augment_projected_row(other_row, seen, adjacency, match_call));
        if assignable {
            match_call.insert(candidate, row_index);
            return true;
        }
    }
    false
}

fn assign_projected_rows(
    rows: &[RecoveryMessage],
    call_variant_sets: &[BTreeSet<String>],
    call_uids: &[Option<String>],
    call_primary_ids: &[String],
    call_names: &[BTreeSet<String>],
    real_owned: &BTreeSet<usize>,
) -> HermesResult<BTreeMap<usize, usize>> {
    let mut adjacency: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row_index, row) in rows.iter().enumerate() {
        if !is_projected_orphan(row) {
            continue;
        }
        let mut hits = matching_call_indices(
            row,
            call_variant_sets,
            Some(call_uids),
            Some(call_primary_ids),
            Some(call_names),
        )?;
        hits.retain(|candidate| !real_owned.contains(candidate));
        if accepted_call_hits(
            row,
            &hits,
            call_variant_sets,
            Some(call_uids),
            Some(call_names),
        ) {
            adjacency.insert(row_index, hits);
        }
    }

    let mut match_call: BTreeMap<usize, usize> = BTreeMap::new();
    let mut row_indices: Vec<usize> = adjacency.keys().copied().collect();
    row_indices.sort_by_key(|&index| (adjacency[&index].len(), index));
    for row_index in row_indices {
        augment_projected_row(row_index, &mut BTreeSet::new(), &adjacency, &mut match_call);
    }
    Ok(match_call
        .into_iter()
        .map(|(call_index, row_index)| (row_index, call_index))
        .collect())
}

struct RunOwnership {
    group_variants: Vec<BTreeSet<String>>,
    group_uids: Vec<Option<String>>,
    group_primary_ids: Vec<String>,
    group_names: Vec<BTreeSet<String>>,
    group_members: Vec<Vec<usize>>,
    real_owned: BTreeSet<usize>,
    projected_assignment: BTreeMap<usize, usize>,
}

fn run_ownership(
    calls: &[RecoveryToolCall],
    call_uids: Option<&[Option<String>]>,
    run: &[RecoveryMessage],
) -> HermesResult<RunOwnership> {
    let mut group_variants: Vec<BTreeSet<String>> = Vec::new();
    let mut group_uids: Vec<Option<String>> = Vec::new();
    let mut group_primary_ids: Vec<String> = Vec::new();
    let mut group_names: Vec<BTreeSet<String>> = Vec::new();
    let mut group_members: Vec<Vec<usize>> = Vec::new();
    let mut group_by_key: BTreeMap<GroupKey, usize> = BTreeMap::new();

    for (index, call) in calls.iter().enumerate() {
        let variants = tool_call_id_variants(
            call.call_id.as_deref(),
            call.id.as_deref(),
            call.response_item_id.as_deref(),
        )?;
        if variants.is_empty() {
            continue;
        }
        let primary_id = coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref())?;
        let uid = call_uids
            .and_then(|uids| uids.get(index))
            .cloned()
            .flatten();
        let names = call_names(call)?;
        let key = (
            primary_id.clone(),
            variants.clone(),
            uid.clone(),
            names.clone(),
        );
        if let Some(&group_index) = group_by_key.get(&key) {
            group_members[group_index].push(index);
        } else {
            let group_index = group_variants.len();
            group_by_key.insert(key, group_index);
            group_variants.push(variants);
            group_uids.push(uid);
            group_primary_ids.push(primary_id);
            group_names.push(names);
            group_members.push(vec![index]);
        }
    }

    let (real_owned, projected_assignment) = if group_variants.is_empty() {
        (BTreeSet::new(), BTreeMap::new())
    } else {
        let real_owned = real_owned_indices(
            run,
            &group_variants,
            &group_uids,
            &group_primary_ids,
            &group_names,
        )?;
        let projected_assignment = assign_projected_rows(
            run,
            &group_variants,
            &group_uids,
            &group_primary_ids,
            &group_names,
            &real_owned,
        )?;
        (real_owned, projected_assignment)
    };

    Ok(RunOwnership {
        group_variants,
        group_uids,
        group_primary_ids,
        group_names,
        group_members,
        real_owned,
        projected_assignment,
    })
}

fn ordered_pair_owners(
    group_primary_ids: &[String],
    group_variants: &[BTreeSet<String>],
    group_uids: &[Option<String>],
    group_names: &[BTreeSet<String>],
) -> (PairOwnerCounts, TypedPairOwnerCounts) {
    let mut bare: PairOwnerCounts = BTreeMap::new();
    let mut typed: TypedPairOwnerCounts = BTreeMap::new();
    for (group_index, variants) in group_variants.iter().enumerate() {
        let primary_id = &group_primary_ids[group_index];
        if primary_id.is_empty() {
            continue;
        }
        for variant in variants {
            if variant == primary_id || variant.contains('|') {
                continue;
            }
            *bare
                .entry((primary_id.clone(), variant.clone()))
                .or_default() += 1;
            *typed
                .entry((
                    primary_id.clone(),
                    variant.clone(),
                    group_uids[group_index].clone(),
                    group_names[group_index].clone(),
                ))
                .or_default() += 1;
        }
    }
    (bare, typed)
}

fn unique_pair_secondaries(
    primary_id: &str,
    variants: &BTreeSet<String>,
    uid: Option<&str>,
    names: &BTreeSet<String>,
    pair_owners: &PairOwnerCounts,
    typed_pair_owners: &TypedPairOwnerCounts,
) -> (Option<String>, Option<String>) {
    let secondaries: Vec<String> = variants
        .iter()
        .filter(|variant| !primary_id.is_empty() && variant.as_str() != primary_id)
        .filter(|variant| !variant.contains('|'))
        .cloned()
        .collect();
    for variant in &secondaries {
        if pair_owners
            .get(&(primary_id.to_owned(), variant.clone()))
            .copied()
            == Some(1)
        {
            return (Some(variant.clone()), None);
        }
    }
    for variant in &secondaries {
        if !names.is_empty()
            && typed_pair_owners
                .get(&(
                    primary_id.to_owned(),
                    variant.clone(),
                    uid.map(str::to_owned),
                    names.clone(),
                ))
                .copied()
                == Some(1)
        {
            return (None, Some(variant.clone()));
        }
    }
    (None, None)
}

fn cached_bridged_targets<'a>(
    cache: &'a mut BTreeMap<usize, Vec<String>>,
    index: usize,
    call: &RecoveryToolCall,
) -> HermesResult<&'a [String]> {
    match cache.entry(index) {
        std::collections::btree_map::Entry::Occupied(entry) => Ok(entry.into_mut().as_slice()),
        std::collections::btree_map::Entry::Vacant(entry) => {
            let targets = bridged_target_names(call)?;
            Ok(entry.insert(targets).as_slice())
        }
    }
}

#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn partial_batch_results(
    calls: &[RecoveryToolCall],
    call_uids: &[Option<String>],
    answered_indices: &BTreeSet<usize>,
) -> HermesResult<Vec<RecoveryMessage>> {
    let ownership = run_ownership(calls, Some(call_uids), &[])?;
    let mut owners: BTreeMap<String, usize> = BTreeMap::new();
    for variants in &ownership.group_variants {
        for variant in variants {
            *owners.entry(variant.clone()).or_default() += 1;
        }
    }
    let mut primary_owners: BTreeMap<String, usize> = BTreeMap::new();
    for primary_id in &ownership.group_primary_ids {
        if !primary_id.is_empty() {
            *primary_owners.entry(primary_id.clone()).or_default() += 1;
        }
    }
    let (pair_owners, typed_pair_owners) = ordered_pair_owners(
        &ownership.group_primary_ids,
        &ownership.group_variants,
        &ownership.group_uids,
        &ownership.group_names,
    );

    let pair_secondaries: Vec<(Option<String>, Option<String>)> =
        (0..ownership.group_variants.len())
            .map(|group_index| {
                unique_pair_secondaries(
                    &ownership.group_primary_ids[group_index],
                    &ownership.group_variants[group_index],
                    ownership.group_uids[group_index].as_deref(),
                    &ownership.group_names[group_index],
                    &pair_owners,
                    &typed_pair_owners,
                )
            })
            .collect();

    let mut bridged_targets: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut group_target_owners: TargetOwners = BTreeMap::new();
    for (group_index, members) in ownership.group_members.iter().enumerate() {
        let Some(&member) = members.first() else {
            continue;
        };
        let targets = cached_bridged_targets(&mut bridged_targets, member, &calls[member])?;
        let uid = ownership.group_uids[group_index]
            .as_ref()
            .filter(|uid| !uid.is_empty())
            .cloned();
        let counts = group_target_owners
            .entry((ownership.group_primary_ids[group_index].clone(), uid))
            .or_default();
        for target in targets {
            *counts.entry(target.clone()).or_default() += 1;
        }
    }

    let mut emitted: BTreeSet<EmittedKey> = BTreeSet::new();
    let mut results = Vec::new();
    for (group_index, members) in ownership.group_members.iter().enumerate() {
        if members
            .iter()
            .any(|member| answered_indices.contains(member))
        {
            continue;
        }
        let Some(&representative) = members.first() else {
            continue;
        };
        let call = &calls[representative];
        let key = &ownership.group_primary_ids[group_index];
        let uid = &ownership.group_uids[group_index];
        let has_uid = uid.as_deref().is_some_and(|uid| !uid.is_empty());
        let name = call_name(call);
        let unique_vars: Vec<String> = ownership.group_variants[group_index]
            .iter()
            .filter(|variant| owners.get(*variant).copied() == Some(1))
            .cloned()
            .collect();

        let bare_group_count = (0..ownership.group_variants.len())
            .filter(|&other_index| {
                let other_variants = &ownership.group_variants[other_index];
                let same_name_scope = ownership.group_names[group_index].is_empty()
                    || ownership.group_names[other_index].is_empty()
                    || ownership.group_names[other_index] == ownership.group_names[group_index];
                let (bare_match, typed_match) = &pair_secondaries[other_index];
                other_variants.contains(key)
                    && ownership.group_uids[other_index] == *uid
                    && same_name_scope
                    && !other_variants
                        .iter()
                        .any(|variant| owners.get(variant).copied() == Some(1))
                    && bare_match.is_none()
                    && typed_match.is_none()
            })
            .count();

        let unique_uid_name = !ownership.group_names[group_index].is_empty()
            && (0..ownership.group_variants.len())
                .filter(|&other_index| {
                    ownership.group_variants[other_index].contains(key)
                        && ownership.group_uids[other_index] == *uid
                        && ownership.group_names[other_index] == ownership.group_names[group_index]
                })
                .count()
                == 1;
        let lone_uidless = !has_uid
            && (0..ownership.group_variants.len())
                .filter(|&other_index| {
                    ownership.group_variants[other_index].contains(key)
                        && ownership.group_uids[other_index]
                            .as_deref()
                            .is_none_or(str::is_empty)
                })
                .count()
                == 1;
        let unique_primary = !key.is_empty() && primary_owners.get(key).copied() == Some(1);
        let unique_pair_secondary = pair_secondaries[group_index]
            .0
            .clone()
            .or_else(|| pair_secondaries[group_index].1.clone());
        let unique_owner = owners.get(key).copied() == Some(1)
            || has_uid
            || !unique_vars.is_empty()
            || unique_primary
            || unique_pair_secondary.is_some()
            || bare_group_count == 1
            || unique_uid_name
            || lone_uidless;

        let mut notice_id = key.clone();
        if !key.is_empty() && owners.get(key).copied().is_some_and(|count| count > 1) {
            if let Some(composite) = unique_vars.iter().find(|variant| variant.contains('|')) {
                notice_id.clone_from(composite);
            } else if let Some(variant) = unique_vars.first() {
                notice_id = format!("{key}|{variant}");
            } else if let Some(secondary) = unique_pair_secondary {
                notice_id = format!("{key}|{secondary}");
            } else if unique_primary {
                let secondary = ownership.group_variants[group_index]
                    .iter()
                    .find(|variant| *variant != key && !variant.contains('|'));
                if let Some(secondary) = secondary {
                    notice_id = format!("{key}|{secondary}");
                }
            }
        }

        let targets = cached_bridged_targets(&mut bridged_targets, representative, call)?;
        let occurrence_uid = uid.as_ref().filter(|uid| !uid.is_empty()).cloned();
        let target_key = (key.clone(), occurrence_uid.clone());
        let target_counts = group_target_owners.get(&target_key);
        let notice_tool_name = if targets.is_empty() {
            name.map(str::to_owned)
        } else {
            targets
                .iter()
                .find(|target| {
                    target_counts
                        .and_then(|counts| counts.get(*target))
                        .copied()
                        == Some(1)
                })
                .or(targets.first())
                .cloned()
        };
        let cnames = ownership.group_names[group_index].clone();
        let dedupe_key = (
            notice_id.clone(),
            occurrence_uid.clone(),
            notice_tool_name.clone(),
            cnames,
        );
        if notice_id.is_empty() || !unique_owner || emitted.contains(&dedupe_key) {
            continue;
        }
        if let Some(name) = name
            && tool_may_have_side_effect(name)
        {
            emitted.insert(dedupe_key);
            let notice = RecoveryMessage {
                role: "tool".to_owned(),
                db_persisted: true,
                tool_call_id: Some(notice_id),
                tool_name: notice_tool_name,
                tool_call_uid: occurrence_uid,
                content: Some(DANGLING_NOTICES[0].to_owned()),
                effect_disposition: Some("unknown".to_owned()),
                projected_orphan: true,
                ..RecoveryMessage::default()
            };
            results.push(notice);
        }
    }
    Ok(results)
}

fn batch_span(
    messages: &[RecoveryMessage],
    start: usize,
) -> HermesResult<(usize, Vec<RecoveryToolCall>, Vec<Option<String>>)> {
    let Some(head) = messages.get(start) else {
        return Ok((start, Vec::new(), Vec::new()));
    };
    let mut head_finish = head.finish_reason.clone();
    let mut calls = head.tool_calls.clone();
    let mut call_uids = ordered_tool_call_uids(&calls, &head.tool_call_uids)?;
    let mut run_end = start;
    if is_codex_interim(head) {
        return Ok((run_end, calls, call_uids));
    }
    while run_end + 1 < messages.len() {
        let next = &messages[run_end + 1];
        if next.role != "assistant" || !next.db_persisted || is_codex_interim(next) {
            break;
        }
        let next_calls = next.tool_calls.clone();
        let next_uids = ordered_tool_call_uids(&next_calls, &next.tool_call_uids)?;
        if is_provisional_finish_reason(head_finish.as_deref()) {
            calls = next_calls;
            call_uids = next_uids;
            head_finish.clone_from(&next.finish_reason);
        } else if !next_calls.is_empty() {
            calls.extend(next_calls);
            call_uids.extend(next_uids);
        }
        run_end += 1;
    }
    if calls.len() > MAX_REPLAY_TOOL_CALLS_PER_TURN {
        return Err(validation(format!(
            "an assistant replay batch exceeds the {MAX_REPLAY_TOOL_CALLS_PER_TURN} tool-call limit"
        )));
    }
    Ok((run_end, calls, call_uids))
}

fn answered_call_indices(
    messages: &[RecoveryMessage],
    start: usize,
    calls: &[RecoveryToolCall],
    call_uids: &[Option<String>],
) -> HermesResult<(BTreeSet<usize>, usize)> {
    let end = tool_run_end(messages, start);
    let ownership = run_ownership(calls, Some(call_uids), &messages[start..end])?;
    let mut matched_groups = ownership.real_owned.clone();
    matched_groups.extend(ownership.projected_assignment.values().copied());
    let indices = matched_groups
        .iter()
        .flat_map(|&group_index| ownership.group_members[group_index].iter().copied())
        .collect();
    Ok((indices, end - start))
}

fn ordered_results(
    calls: &[RecoveryToolCall],
    results: &[RecoveryMessage],
    call_uids: &[Option<String>],
) -> HermesResult<Vec<RecoveryMessage>> {
    let ownership = run_ownership(calls, Some(call_uids), results)?;
    let mut positioned: Vec<(usize, &RecoveryMessage)> = results.iter().enumerate().collect();
    let mut keyed = Vec::with_capacity(positioned.len());
    for (result_index, row) in positioned.drain(..) {
        let position = if is_projected_orphan(row) {
            ownership
                .projected_assignment
                .get(&result_index)
                .and_then(|&group_index| ownership.group_members.get(group_index))
                .and_then(|members| members.first())
                .copied()
                .unwrap_or(calls.len())
        } else {
            let hits = matching_call_indices(
                row,
                &ownership.group_variants,
                Some(&ownership.group_uids),
                Some(&ownership.group_primary_ids),
                Some(&ownership.group_names),
            )?;
            if accepted_call_hits(
                row,
                &hits,
                &ownership.group_variants,
                Some(&ownership.group_uids),
                Some(&ownership.group_names),
            ) {
                ownership
                    .group_members
                    .get(hits[0])
                    .and_then(|members| members.first())
                    .copied()
                    .unwrap_or(calls.len())
            } else {
                calls.len()
            }
        };
        keyed.push((position, result_index, row));
    }
    keyed.sort_by_key(|(position, result_index, _)| (*position, *result_index));
    Ok(keyed.into_iter().map(|(_, _, row)| row.clone()).collect())
}

/// Project replay-only UNKNOWN notices for durable batches with missing receipts.
///
/// When `include_empty` is true, durable batches without any receipt are also considered.
#[allow(clippy::cognitive_complexity)]
pub fn project_partial_batches(
    messages: &[RecoveryMessage],
    include_empty: bool,
) -> HermesResult<(Vec<RecoveryMessage>, usize)> {
    validate_messages(messages)?;

    let mut projected = Vec::new();
    let mut repairs = 0;
    let mut cursor = 0;
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        if message.role != "assistant"
            || !message.db_persisted
            || (!include_empty && message.tool_calls.is_empty())
        {
            index += 1;
            continue;
        }
        let (run_end, calls, call_uids) = batch_span(messages, index)?;
        index = run_end + 1;
        if calls.is_empty() {
            continue;
        }
        let (answered_indices, count) =
            answered_call_indices(messages, run_end + 1, &calls, &call_uids)?;
        if (count == 0 && !include_empty) || answered_indices.len() == calls.len() {
            continue;
        }
        let results = &messages[run_end + 1..run_end + 1 + count];
        if count > 0 && !include_empty {
            let mut keys = BTreeSet::new();
            for call in &calls {
                keys.extend(tool_call_id_variants(
                    call.call_id.as_deref(),
                    call.id.as_deref(),
                    call.response_item_id.as_deref(),
                )?);
            }
            let mut durable_match = false;
            for row in results {
                if !row.db_persisted {
                    continue;
                }
                let variants = tool_result_id_variants(row.tool_call_id.as_deref())?;
                if !keys.is_disjoint(&variants) {
                    durable_match = true;
                    break;
                }
            }
            if !durable_match {
                continue;
            }
        }
        let pending = partial_batch_results(&calls, &call_uids, &answered_indices)?;
        if pending.is_empty() {
            continue;
        }
        repairs += pending.len();
        projected.extend(messages[cursor..=run_end].iter().cloned());
        let mut combined = pending;
        combined.extend(results.iter().cloned());
        projected.extend(ordered_results(&calls, &combined, &call_uids)?);
        cursor = run_end + 1 + count;
        if projected.len() > MAX_REPLAY_TURNS {
            return Err(validation(format!(
                "a projected replay transcript exceeds the {MAX_REPLAY_TURNS} turn limit"
            )));
        }
    }
    if repairs == 0 {
        return Ok((messages.to_vec(), 0));
    }
    projected.extend(messages[cursor..].iter().cloned());
    if projected.len() > MAX_REPLAY_TURNS {
        return Err(validation(format!(
            "a projected replay transcript exceeds the {MAX_REPLAY_TURNS} turn limit"
        )));
    }
    Ok((projected, repairs))
}

/// Project store-read batches, including durable batches with zero receipts.
pub fn project_store_read_batches(
    messages: &[RecoveryMessage],
) -> HermesResult<(Vec<RecoveryMessage>, usize)> {
    project_partial_batches(messages, true)
}
