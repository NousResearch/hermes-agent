#![forbid(unsafe_code)]

//! Bounded replay tool-call identity reconciliation.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::{HermesError, HermesResult};

/// Maximum number of messages accepted by [`reconcile_chat_tool_ids`].
pub const MAX_REPLAY_TURNS: usize = 4_096;

/// Maximum number of tool calls accepted on either side of one assistant message.
pub const MAX_REPLAY_TOOL_CALLS_PER_TURN: usize = 512;

/// Maximum byte length accepted for any raw replay identifier.
pub const MAX_REPLAY_ID_BYTES: usize = 4_096;

/// Maximum number of `|`-delimited segments accepted in one replay identifier.
pub const MAX_REPLAY_ID_SEGMENTS: usize = 64;

/// Finish reasons that mark an assistant step as provisional.
pub const PROVISIONAL_FINISH_REASONS: &[&str] = &["verification_required", "verify_hook_continue"];

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

fn validate_id_bytes(value: Option<&str>) -> HermesResult<()> {
    match value {
        Some(value) if value.len() > MAX_REPLAY_ID_BYTES => Err(validation(format!(
            "a replay identifier exceeds the {MAX_REPLAY_ID_BYTES} byte limit"
        ))),
        _ => Ok(()),
    }
}

fn expand_tool_id_variants(values: &[Option<&str>]) -> HermesResult<BTreeSet<String>> {
    for &value in values {
        validate_id_bytes(value)?;
    }

    let mut variants = BTreeSet::new();
    for &raw in values {
        let Some(raw) = raw else {
            continue;
        };
        let value = raw.trim();
        if value.is_empty() {
            continue;
        }
        if value.split('|').count() > MAX_REPLAY_ID_SEGMENTS {
            return Err(validation(format!(
                "a replay identifier exceeds the {MAX_REPLAY_ID_SEGMENTS} segment limit"
            )));
        }
        variants.insert(value.to_owned());
        for part in value.split('|') {
            let part = part.trim();
            if !part.is_empty() {
                variants.insert(part.to_owned());
            }
        }
    }
    Ok(variants)
}

/// Return whether a finish reason exactly matches a provisional reason.
pub fn is_provisional_finish_reason(reason: Option<&str>) -> bool {
    reason.is_some_and(|reason| PROVISIONAL_FINISH_REASONS.contains(&reason))
}

/// Return every unique identifier spelling carried by a tool call.
pub fn tool_call_id_variants(
    call_id: Option<&str>,
    id: Option<&str>,
    response_item_id: Option<&str>,
) -> HermesResult<BTreeSet<String>> {
    expand_tool_id_variants(&[call_id, id, response_item_id])
}

/// Return every unique identifier spelling carried by a tool result.
pub fn tool_result_id_variants(tool_call_id: Option<&str>) -> HermesResult<BTreeSet<String>> {
    expand_tool_id_variants(&[tool_call_id])
}

/// Return the effective identifier of a tool call, or an empty string when absent.
pub fn coalesce_tool_call_id(call_id: Option<&str>, id: Option<&str>) -> HermesResult<String> {
    validate_id_bytes(call_id)?;
    validate_id_bytes(id)?;

    for raw in [call_id, id] {
        let Some(raw) = raw else {
            continue;
        };
        let value = raw.trim();
        if value.is_empty() {
            continue;
        }
        if let Some((left, _)) = value.split_once('|') {
            let left = left.trim();
            if !left.is_empty() {
                return Ok(left.to_owned());
            }
        }
        return Ok(value.to_owned());
    }
    Ok(String::new())
}

/// Map every uniquely owned identifier variant to its target identifier.
pub fn unique_variant_map(pairs: &[(BTreeSet<String>, String)]) -> BTreeMap<String, String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (variants, _) in pairs {
        for variant in variants {
            *counts.entry(variant.as_str()).or_default() += 1;
        }
    }

    let mut result = BTreeMap::new();
    for (variants, target_id) in pairs {
        for variant in variants {
            if counts.get(variant.as_str()) == Some(&1) {
                result.insert(variant.clone(), target_id.clone());
            }
        }
    }
    result
}

/// A replay tool call with its original and current wire identifier fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayToolCall {
    /// Optional pairing identifier.
    pub call_id: Option<String>,
    /// Optional wire identifier.
    pub id: Option<String>,
    /// Optional response-item identifier.
    pub response_item_id: Option<String>,
}

/// A replay message carrying the identifier state needed for reconciliation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReplayMessage {
    /// An assistant message with original and current tool calls.
    Assistant {
        /// Tool calls before transport sanitization.
        orig_tool_calls: Vec<ReplayToolCall>,
        /// Tool calls after transport sanitization.
        cur_tool_calls: Vec<ReplayToolCall>,
    },
    /// A tool result with original and current pairing identifiers.
    Tool {
        /// Pairing identifier before transport sanitization.
        orig_tool_call_id: Option<String>,
        /// Pairing identifier after transport sanitization.
        cur_tool_call_id: Option<String>,
    },
    /// Any other message role.
    Other,
}

fn validate_tool_turn(
    orig_tool_calls: &[ReplayToolCall],
    cur_tool_calls: &[ReplayToolCall],
) -> HermesResult<()> {
    if orig_tool_calls.len() > MAX_REPLAY_TOOL_CALLS_PER_TURN
        || cur_tool_calls.len() > MAX_REPLAY_TOOL_CALLS_PER_TURN
    {
        return Err(validation(format!(
            "an assistant replay turn exceeds the {MAX_REPLAY_TOOL_CALLS_PER_TURN} tool-call limit"
        )));
    }
    for tool_call in orig_tool_calls.iter().chain(cur_tool_calls) {
        validate_id_bytes(tool_call.call_id.as_deref())?;
        validate_id_bytes(tool_call.id.as_deref())?;
        validate_id_bytes(tool_call.response_item_id.as_deref())?;
    }
    Ok(())
}

/// Reconcile tool-result identifiers against sanitized assistant tool-call identifiers.
///
/// The returned vector has one entry per input message. A `Some` entry is the replacement
/// `tool_call_id` for a tool result; every other message yields `None`.
pub fn reconcile_chat_tool_ids(
    messages: &[ReplayMessage],
    mistral_tool_ids: bool,
) -> HermesResult<Vec<Option<String>>> {
    if messages.len() > MAX_REPLAY_TURNS {
        return Err(validation(format!(
            "a replay transcript exceeds the {MAX_REPLAY_TURNS} turn limit"
        )));
    }

    let mut active_variant_map: BTreeMap<String, String> = BTreeMap::new();
    let mut unchanged_composites: BTreeSet<String> = BTreeSet::new();
    let mut reconciled = Vec::with_capacity(messages.len());

    for message in messages {
        let replacement = match message {
            ReplayMessage::Assistant {
                orig_tool_calls,
                cur_tool_calls,
            } => {
                active_variant_map.clear();
                unchanged_composites.clear();
                validate_tool_turn(orig_tool_calls, cur_tool_calls)?;

                if orig_tool_calls.len() == cur_tool_calls.len() {
                    let mut pairs = Vec::with_capacity(orig_tool_calls.len());
                    for (orig, cur) in orig_tool_calls.iter().zip(cur_tool_calls) {
                        let Some(cur_id) = cur.id.as_deref().filter(|id| !id.is_empty()) else {
                            continue;
                        };
                        pairs.push((
                            tool_call_id_variants(
                                orig.call_id.as_deref(),
                                orig.id.as_deref(),
                                orig.response_item_id.as_deref(),
                            )?,
                            cur_id.to_owned(),
                        ));
                    }
                    active_variant_map = unique_variant_map(&pairs);

                    if !mistral_tool_ids {
                        for (orig, cur) in orig_tool_calls.iter().zip(cur_tool_calls) {
                            if let Some(cur_id) = cur.id.as_deref()
                                && cur_id.contains('|')
                                && orig.id.as_deref() == Some(cur_id)
                            {
                                unchanged_composites.insert(cur_id.to_owned());
                            }
                        }
                    }
                }
                None
            }
            ReplayMessage::Tool {
                orig_tool_call_id,
                cur_tool_call_id,
            } => {
                validate_id_bytes(orig_tool_call_id.as_deref())?;
                validate_id_bytes(cur_tool_call_id.as_deref())?;

                if active_variant_map.is_empty() {
                    None
                } else {
                    let orig_tid = orig_tool_call_id.as_deref();
                    let cur_tid = cur_tool_call_id.as_deref();
                    let mut mapped = orig_tid
                        .and_then(|tool_call_id| active_variant_map.get(tool_call_id))
                        .map(String::as_str);

                    if mapped.is_none()
                        && let Some(orig_tid) = orig_tid
                        && orig_tid.contains('|')
                    {
                        let variants = tool_result_id_variants(Some(orig_tid))?;
                        let mut targets = BTreeSet::new();
                        for variant in &variants {
                            if let Some(target) = active_variant_map.get(variant) {
                                targets.insert(target.as_str());
                            }
                        }
                        if targets.len() == 1 {
                            mapped = targets.into_iter().next();
                        }
                    }

                    mapped.and_then(|mapped| {
                        let preserve_composite = cur_tid.is_some_and(|cur_tid| {
                            unchanged_composites.contains(mapped)
                                && mapped
                                    .split_once('|')
                                    .is_some_and(|(left, _)| left == cur_tid)
                        });
                        if mapped.is_empty() || Some(mapped) == cur_tid || preserve_composite {
                            None
                        } else {
                            Some(mapped.to_owned())
                        }
                    })
                }
            }
            ReplayMessage::Other => {
                active_variant_map.clear();
                unchanged_composites.clear();
                None
            }
        };
        reconciled.push(replacement);
    }

    Ok(reconciled)
}
