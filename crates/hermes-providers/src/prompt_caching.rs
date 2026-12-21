//! Anthropic prompt caching: breakpoint placement, TTL tiers, and one-shot planning.
//!
//! The default layout spends at most [`MAX_CACHE_BREAKPOINTS`] `cache_control`
//! breakpoints on one request: the static system prefix and the end of the
//! system prompt (or, in the tool-cache layout, the last tools entry), plus
//! the trailing cacheable messages. All markers of one request share a single
//! TTL tier ([`CacheTtl`]). Empty or whitespace-only content never carries a
//! breakpoint, and a one-shot request (no tools, at most one user turn, no
//! assistant or tool turns, not already decorated) is planned without
//! markers because no later call can read the cache entry back.

use serde_json::{Map, Value, json};

/// Maximum number of `cache_control` breakpoints one request may carry.
pub const MAX_CACHE_BREAKPOINTS: usize = 4;

/// Default ephemeral TTL tier name: five minutes.
pub const DEFAULT_CACHE_TTL: &str = "5m";

/// Extended ephemeral TTL tier name: one hour.
pub const LONG_CACHE_TTL: &str = "1h";

/// Ephemeral cache marker TTL tier for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheTtl {
    /// Default ephemeral tier (five minutes); the marker omits `ttl`.
    #[default]
    Default,
    /// Extended tier (one hour); the marker carries `ttl: "1h"`.
    OneHour,
}

/// Resolve a requested TTL tier: [`LONG_CACHE_TTL`] selects the extended tier
/// and every other value (including `None`) the default ephemeral tier.
pub fn normalize_cache_ttl(ttl: Option<&str>) -> CacheTtl {
    if ttl == Some(LONG_CACHE_TTL) {
        CacheTtl::OneHour
    } else {
        CacheTtl::Default
    }
}

/// Build the `cache_control` marker for a TTL tier: `{"type": "ephemeral"}`
/// for the default tier, plus `"ttl": "1h"` for the extended tier.
pub fn build_cache_marker(ttl: CacheTtl) -> Value {
    match ttl {
        CacheTtl::Default => json!({"type": "ephemeral"}),
        CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
    }
}

/// Request-local message and tool sections with their cache markers applied.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptCachePlan {
    /// Planned messages: request-local copies with the breakpoints applied.
    pub messages: Vec<Value>,
    /// Planned tools: copies without stale markers; the tool-cache layout
    /// marks the last entry.
    pub tools: Vec<Value>,
}

/// Options selecting the cache layout for one resolved request destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CacheControlOptions<'a> {
    /// TTL tier shared by every marker of the request.
    pub cache_ttl: CacheTtl,
    /// Whether the destination speaks the native Messages protocol, where
    /// `role:tool` and blank content carry a top-level marker.
    pub native_anthropic: bool,
    /// Immutable prefix of the stored system prompt that earns a dedicated
    /// breakpoint at the prefix boundary.
    pub static_system_prefix: Option<&'a str>,
    /// Whether envelope `role:tool` messages may carry part-level markers;
    /// proxies that reject them relocate the marker into invalid positions.
    pub tool_part_markers: bool,
    /// Whether the system-suffix budget is spent on the tools array instead
    /// of the volatile system suffix.
    pub direct_native_tool_cache: bool,
    /// Master switch: `false` plans the request without any marker.
    pub enabled: bool,
}

impl Default for CacheControlOptions<'_> {
    fn default() -> Self {
        Self {
            cache_ttl: CacheTtl::Default,
            native_anthropic: false,
            static_system_prefix: None,
            tool_part_markers: true,
            direct_native_tool_cache: false,
            enabled: true,
        }
    }
}

/// Whether a request no later call can read back from the cache is planned
/// without markers: no tools, no assistant or tool turns, at most one user
/// turn, and no message the caller already decorated (a decorated request
/// will be replayed, so that decision wins over the shape).
pub fn is_one_shot_request(messages: &[Value], tools: &[Value]) -> bool {
    if !tools.is_empty() {
        return false;
    }
    let turns = messages.iter().filter(|message| message.is_object());
    if turns.clone().any(carries_decoration) {
        return false;
    }
    let mut user_turns = 0_usize;
    for turn in turns {
        match turn.get("role").and_then(Value::as_str) {
            Some("user") => user_turns += 1,
            Some("assistant" | "tool") => return false,
            _ => {}
        }
    }
    user_turns <= 1
}

/// Whether the message or one of its content parts already carries a marker.
fn carries_decoration(message: &Value) -> bool {
    let Some(object) = message.as_object() else {
        return false;
    };
    if object.contains_key("cache_control") {
        return true;
    }
    object
        .get("content")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(part_carries_decoration))
}

/// Whether a content part carries a top-level marker.
fn part_carries_decoration(part: &Value) -> bool {
    part.as_object()
        .is_some_and(|object| object.contains_key("cache_control"))
}

/// A content block that can carry a breakpoint: any object block except a
/// text block whose text is empty or whitespace-only.
pub fn is_cacheable_block(block: &Value) -> bool {
    let Some(object) = block.as_object() else {
        return false;
    };
    if object.get("type").and_then(Value::as_str) == Some("text") {
        object
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty())
    } else {
        true
    }
}

/// Insert a cache marker into an object value.
pub fn mark_cache_control(value: &mut Value, marker: &Value) {
    if let Some(object) = value.as_object_mut() {
        object.insert("cache_control".to_owned(), marker.clone());
    }
}

/// Mark the trailing message of a native request: plain-text content wraps
/// into a single marked text block, and block arrays mark the last block that
/// can carry a breakpoint, skipping trailing whitespace-only text blocks.
pub fn apply_trailing_message_marker(message: &mut Value, marker: &Value) {
    let Some(content) = message
        .as_object_mut()
        .and_then(|object| object.get_mut("content"))
    else {
        return;
    };
    match content {
        Value::String(text) if !text.trim().is_empty() => {
            let text = text.clone();
            *content = Value::Array(vec![text_part(&text, Some(marker))]);
        }
        Value::Array(blocks) => {
            if let Some(block) = blocks
                .iter_mut()
                .rev()
                .find(|block| is_cacheable_block(block))
            {
                mark_cache_control(block, marker);
            }
        }
        _ => {}
    }
}

/// Whether a marker on this message is honored by the destination.
///
/// The native protocol honors every message; the envelope only honors
/// markers inside content parts, so a message whose trailing part cannot
/// carry a breakpoint must not consume one. Agrees with
/// [`apply_cache_marker`], which marks the trailing cacheable block.
fn can_carry_marker(message: &Value, native_anthropic: bool, tool_part_markers: bool) -> bool {
    if native_anthropic {
        return true;
    }
    let Some(object) = message.as_object() else {
        return false;
    };
    if object.get("role").and_then(Value::as_str) == Some("tool") && !tool_part_markers {
        return false;
    }
    match object.get("content") {
        Some(Value::Array(blocks)) => blocks.last().is_some_and(is_cacheable_block),
        Some(Value::String(text)) => !text.trim().is_empty(),
        _ => false,
    }
}

/// Whether content is missing, null, or an empty string.
fn content_is_blank(content: Option<&Value>) -> bool {
    match content {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        _ => false,
    }
}

/// Add a cache marker to a single message, handling every content shape:
/// a top-level marker for native `role:tool` and blank content (unless the
/// envelope excludes open tool or assistant turns), a wrapped marked text
/// part for string content, and a marker on the trailing cacheable block for
/// block arrays. Returns whether a marker was placed.
fn apply_cache_marker(
    message: &mut Value,
    marker: &Value,
    native_anthropic: bool,
    tool_part_markers: bool,
) -> bool {
    let Some(object) = message.as_object_mut() else {
        return false;
    };
    let role = object
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if role == "tool" && !native_anthropic && !tool_part_markers {
        return false;
    }
    if (role == "tool" && native_anthropic) || content_is_blank(object.get("content")) {
        if !matches!(role.as_str(), "tool" | "assistant") || native_anthropic {
            object.insert("cache_control".to_owned(), marker.clone());
            return true;
        }
        return false;
    }
    let Some(content) = object.get_mut("content") else {
        return false;
    };
    match content {
        Value::String(text) if !text.trim().is_empty() => {
            let text = text.clone();
            *content = Value::Array(vec![text_part(&text, Some(marker))]);
            true
        }
        Value::Array(blocks) => {
            if let Some(block) = blocks
                .iter_mut()
                .rev()
                .find(|block| is_cacheable_block(block))
            {
                mark_cache_control(block, marker);
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Mark the static system prefix (and optionally the prompt suffix); returns
/// the number of markers applied.
///
/// The stored system prompt stays one string, split only in the request:
/// `[prefix, suffix]` text parts when the prefix matches and the suffix is
/// non-blank. A blank suffix marks the whole prompt as one block instead of
/// an empty text block. `mark_suffix = false` is the tool-cache layout (the
/// suffix budget is spent on the tools array), and `fallback_to_whole =
/// false` marks nothing when the split is impossible.
fn apply_system_cache_markers(
    message: &mut Value,
    marker: &Value,
    static_system_prefix: Option<&str>,
    native_anthropic: bool,
    mark_suffix: bool,
    fallback_to_whole: bool,
) -> usize {
    let prefix = static_system_prefix.filter(|prefix| !prefix.is_empty());
    let content = message.get("content").and_then(Value::as_str);
    if let (Some(prefix), Some(content)) = (prefix, content)
        && content.starts_with(prefix)
    {
        let suffix = content[prefix.len()..].to_owned();
        if !suffix.trim().is_empty() {
            let parts = vec![
                text_part(prefix, Some(marker)),
                text_part(&suffix, mark_suffix.then_some(marker)),
            ];
            if let Some(object) = message.as_object_mut() {
                object.insert("content".to_owned(), Value::Array(parts));
            }
            return usize::from(mark_suffix) + 1;
        }
    } else if !fallback_to_whole {
        return 0;
    }
    usize::from(apply_cache_marker(message, marker, native_anthropic, true))
}

/// A text content part, optionally carrying the cache marker.
fn text_part(text: &str, marker: Option<&Value>) -> Value {
    let mut part = Map::new();
    part.insert("type".to_owned(), json!("text"));
    part.insert("text".to_owned(), json!(text));
    if let Some(marker) = marker {
        part.insert("cache_control".to_owned(), marker.clone());
    }
    Value::Object(part)
}

/// Indexes of legal ends of completed transaction runs and ordinary turns.
///
/// An assistant turn with pending calls is open until its results arrive, a
/// user turn is open while anything follows it, and a blank assistant turn
/// cannot close a request, so none of them spends a breakpoint.
fn completed_transaction_endpoint_indexes(
    messages: &[Value],
    native_anthropic: bool,
) -> Vec<usize> {
    fn tool_run_end(messages: &[Value], start: usize) -> usize {
        let mut end = start;
        while end < messages.len()
            && messages[end].get("role").and_then(Value::as_str) == Some("tool")
        {
            end += 1;
        }
        end
    }

    let mut endpoints = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        let message = &messages[index];
        let role = message.get("role").and_then(Value::as_str);
        if role == Some("assistant")
            && message
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| !calls.is_empty())
        {
            let result_end = tool_run_end(messages, index + 1);
            if result_end > index + 1
                && can_carry_marker(&messages[result_end - 1], native_anthropic, true)
            {
                endpoints.push(result_end - 1);
            }
            index = result_end;
            continue;
        }
        if role == Some("tool") {
            index = tool_run_end(messages, index);
            continue;
        }
        if role != Some("system") {
            let open_turn = (role == Some("user") && index + 1 < messages.len())
                || (role == Some("assistant") && content_is_blank(message.get("content")));
            if !open_turn && can_carry_marker(message, native_anthropic, true) {
                endpoints.push(index);
            }
        }
        index += 1;
    }
    endpoints
}

/// Count the wire-visible cache markers in a request-local plan: top-level
/// markers on messages and tools, plus markers on message content parts.
pub fn count_cache_markers(messages: &[Value], tools: &[Value]) -> usize {
    let mut count = 0_usize;
    for message in messages {
        let Some(object) = message.as_object() else {
            continue;
        };
        count += usize::from(object.contains_key("cache_control"));
        if let Some(parts) = object.get("content").and_then(Value::as_array) {
            count += parts
                .iter()
                .filter(|part| part_carries_decoration(part))
                .count();
        }
    }
    for tool in tools {
        count += usize::from(
            tool.as_object()
                .is_some_and(|object| object.contains_key("cache_control")),
        );
    }
    count
}

/// Return copied tools without request-local cache markers.
pub fn strip_tool_cache_control(tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut copy = tool.clone();
            if let Some(object) = copy.as_object_mut() {
                object.remove("cache_control");
            }
            copy
        })
        .collect()
}

/// Remove cache markers and undo decoration-produced list shapes, in place.
///
/// Flattening to a string is restricted to the shapes the planner produces
/// from string content: a single plain text part, the two- or three-part
/// system split, and a two-part user split whose first part carried the
/// marker (the scaffold-registry lookup of the upstream derivation is not
/// part of this port, so only the marked shape is recognized).
pub fn strip_cache_control(messages: &mut [Value]) {
    for message in messages.iter_mut() {
        strip_message(message);
    }
}

fn strip_message(message: &mut Value) {
    let Some(object) = message.as_object_mut() else {
        return;
    };
    object.remove("cache_control");
    let role = object
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let replacement = {
        let Some(content) = object.get_mut("content").and_then(Value::as_array_mut) else {
            return;
        };
        let user_pair = role == "user"
            && content.len() == 2
            && content.iter().all(serde_json::Value::is_object);
        let first_part_marked = user_pair
            && content.first().is_some_and(part_carries_decoration)
            && !content.get(1).is_some_and(part_carries_decoration);
        let first_system_marked =
            role == "system" && content.first().is_some_and(part_carries_decoration);
        if content.iter().any(part_carries_decoration) {
            for part in content.iter_mut() {
                if let Some(part_object) = part.as_object_mut() {
                    part_object.remove("cache_control");
                }
            }
        }
        let plain_text = !content.is_empty()
            && content.iter().all(|part| {
                let Some(part_object) = part.as_object() else {
                    return false;
                };
                part_object.keys().all(|key| key == "type" || key == "text")
                    && part_object
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("text")
                        == "text"
                    && part_object.get("text").is_some_and(Value::is_string)
            });
        let flatten = plain_text
            && (content.len() == 1
                || (role == "system"
                    && (content.len() == 2 || (content.len() == 3 && first_system_marked)))
                || first_part_marked);
        flatten.then(|| {
            content
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<String>()
        })
    };
    if let Some(joined) = replacement {
        object.insert("content".to_owned(), Value::String(joined));
    }
}

/// Re-canonicalise planner output before re-planning: every message that
/// carries a marker or a content-parts list is stripped to its stored shape.
fn strip_decorated(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            let mut copy = message.clone();
            if copy.as_object().is_some_and(|object| {
                object.contains_key("cache_control")
                    || object.get("content").is_some_and(Value::is_array)
            }) {
                strip_message(&mut copy);
            }
            copy
        })
        .collect()
}

/// Apply cache markers to request-local copies of the messages using the
/// envelope layout: the system prompt (static prefix plus suffix) first, then
/// the trailing cacheable messages, within the [`MAX_CACHE_BREAKPOINTS`]
/// budget.
///
/// Idempotent: prior decoration is stripped from the copies first, so
/// repeated planning can never accumulate markers.
pub fn apply_anthropic_cache_control(
    messages: &[Value],
    options: &CacheControlOptions,
) -> Vec<Value> {
    let mut messages = strip_decorated(messages);
    if messages.is_empty() {
        return messages;
    }
    let marker = build_cache_marker(options.cache_ttl);
    let mut non_system = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if message.get("role").and_then(Value::as_str) != Some("system")
            && can_carry_marker(message, options.native_anthropic, options.tool_part_markers)
        {
            non_system.push(index);
        }
    }
    let mut breakpoints_used = 0_usize;
    if let Some(first) = messages.first_mut()
        && first.get("role").and_then(Value::as_str) == Some("system")
    {
        breakpoints_used = apply_system_cache_markers(
            first,
            &marker,
            options.static_system_prefix,
            options.native_anthropic,
            true,
            true,
        );
    }
    let budget = MAX_CACHE_BREAKPOINTS.saturating_sub(breakpoints_used);
    let start = non_system.len().saturating_sub(budget);
    for &index in &non_system[start..] {
        apply_cache_marker(
            &mut messages[index],
            &marker,
            options.native_anthropic,
            options.tool_part_markers,
        );
    }
    messages
}

/// Build request-local cache sections for one resolved destination.
///
/// With [`CacheControlOptions::direct_native_tool_cache`] and a non-empty
/// tools list, the tool-cache layout marks the static system prefix (never
/// the volatile suffix), the last tools entry, and the ends of the last two
/// completed transactions. Otherwise the envelope layout of
/// [`apply_anthropic_cache_control`] applies. A one-shot request (see
/// [`is_one_shot_request`]) or a disabled plan is returned without any
/// marker, so a write no later call reads back is never bought.
pub fn build_prompt_cache_plan(
    messages: &[Value],
    tools: &[Value],
    options: &CacheControlOptions,
) -> PromptCachePlan {
    let mut planned_tools = strip_tool_cache_control(tools);
    if !options.enabled || is_one_shot_request(messages, tools) {
        return PromptCachePlan {
            messages: strip_decorated(messages),
            tools: planned_tools,
        };
    }
    if !options.direct_native_tool_cache || planned_tools.is_empty() {
        return PromptCachePlan {
            messages: apply_anthropic_cache_control(messages, options),
            tools: planned_tools,
        };
    }
    let mut messages = strip_decorated(messages);
    let marker = build_cache_marker(options.cache_ttl);
    if let Some(first) = messages.first_mut()
        && first.get("role").and_then(Value::as_str) == Some("system")
    {
        apply_system_cache_markers(
            first,
            &marker,
            options.static_system_prefix,
            true,
            false,
            false,
        );
    }
    if let Some(last_tool) = planned_tools.last_mut() {
        mark_cache_control(last_tool, &marker);
    }
    let endpoints = completed_transaction_endpoint_indexes(&messages, true);
    let start = endpoints.len().saturating_sub(2);
    for &endpoint in &endpoints[start..] {
        apply_cache_marker(&mut messages[endpoint], &marker, true, true);
    }
    PromptCachePlan {
        messages,
        tools: planned_tools,
    }
}
