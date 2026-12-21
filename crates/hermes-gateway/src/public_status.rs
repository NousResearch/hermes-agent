//! Public projection of gateway platform status and diagnostics.
//!
//! This module mirrors the upstream allowlisted projection used by public
//! status surfaces: platform keys are bounded and validated, writer-identity
//! stamps are stripped, platform entries are reduced to an allowlist, and
//! free-form diagnostics are classified into bounded codes.

#![forbid(unsafe_code)]

use std::collections::HashSet;

use serde_json::{Map, Value};
use time::{Date, Month, OffsetDateTime, Time};

/// Maximum number of UTF-8 bytes inspected from status text or timestamp input.
pub const MAX_STATUS_TEXT_BYTES: usize = 16_384;

/// Maximum length of one profile or platform key segment.
const MAX_STATUS_KEY_SEGMENT_BYTES: usize = 64;

/// Maximum length of a namespaced `<profile>:<platform>` status key.
const MAX_PROFILE_PLATFORM_KEY_BYTES: usize = MAX_STATUS_KEY_SEGMENT_BYTES * 2 + 1;

/// Maximum accepted length of a plain runtime platform key.
const MAX_STATUS_KEY_BYTES: usize = 256;

/// Maximum length of a bounded lowercase snake_case public code.
const MAX_PUBLIC_CODE_BYTES: usize = 64;

/// Earliest plausible epoch timestamp (2000-01-01T00:00:00Z).
const MIN_PLAUSIBLE_EPOCH_SECS: f64 = 946_684_800.0;

/// Maximum accepted clock skew ahead of now for numeric timestamps (one day).
const MAX_FUTURE_SKEW_SECS: f64 = 86_400.0;

/// States retained verbatim by [`public_platform_entry`].
const PUBLIC_PLATFORM_STATES: [&str; 9] = [
    "connected",
    "connecting",
    "disabled",
    "disconnected",
    "fatal",
    "paused",
    "retrying",
    "running",
    "ok",
];

/// Per-entry writer identity stamps stripped before public projection.
const PRIVATE_PLATFORM_ENTRY_KEYS: [&str; 2] = ["writer_pid", "writer_start_time"];

fn is_status_key_segment(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    if bytes.len() > MAX_STATUS_KEY_SEGMENT_BYTES
        || !(first.is_ascii_lowercase() || first.is_ascii_digit())
    {
        return false;
    }
    bytes.iter().skip(1).all(|byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_' || *byte == b'-'
    })
}

fn is_public_code(value: &str) -> bool {
    let bytes = value.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    if bytes.len() > MAX_PUBLIC_CODE_BYTES || !first.is_ascii_lowercase() {
        return false;
    }
    bytes
        .iter()
        .skip(1)
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_')
}

/// Accept only the runner's public `<profile>:<platform>` key grammar.
pub fn is_profile_platform_status_key(key: &str) -> bool {
    if key.len() > MAX_PROFILE_PLATFORM_KEY_BYTES {
        return false;
    }
    let Some((profile, platform)) = key.split_once(':') else {
        return false;
    };
    is_status_key_segment(profile) && is_status_key_segment(platform)
}

/// Whether a runtime-status platform key may appear publicly.
///
/// Namespaced `<profile>:<platform>` keys are validated against the grammar
/// unconditionally. Plain keys are checked against the configured set when it
/// loaded and passed through when it did not.
pub fn status_platform_key_allowed<S: std::hash::BuildHasher>(
    key: &str,
    configured: Option<&HashSet<String, S>>,
) -> bool {
    if key.len() > MAX_STATUS_KEY_BYTES {
        return false;
    }
    if key.contains(':') {
        return is_profile_platform_status_key(key);
    }
    configured.is_none_or(|set| set.contains(key))
}

/// Strip writer-identity stamps from a platform entry before projection.
pub fn strip_private_platform_entry_keys(value: &Value) -> Value {
    let Value::Object(map) = value else {
        return value.clone();
    };
    let mut stripped = map.clone();
    for key in PRIVATE_PLATFORM_ENTRY_KEYS {
        stripped.remove(key);
    }
    Value::Object(stripped)
}

/// Merge independent per-profile gateway platform states under validated
/// `<profile>:<platform>` keys without overwriting existing entries.
pub fn merge_profile_gateway_platforms(
    gateway_platforms: &Map<String, Value>,
    profile_platforms: &Map<String, Value>,
    active: &str,
) -> Map<String, Value> {
    let mut merged = gateway_platforms.clone();
    for (profile, platforms) in profile_platforms {
        if profile.as_str() == active || !is_status_key_segment(profile) {
            continue;
        }
        let Some(platforms) = platforms.as_object() else {
            continue;
        };
        for (key, value) in platforms {
            if key.contains(':') || !is_status_key_segment(key) || !value.is_object() {
                continue;
            }
            let namespaced = format!("{profile}:{key}");
            if !is_profile_platform_status_key(&namespaced) || merged.contains_key(&namespaced) {
                continue;
            }
            merged.insert(namespaced, strip_private_platform_entry_keys(value));
        }
    }
    merged
}

fn entry_state_is_fatal(value: &Value) -> bool {
    value
        .as_object()
        .and_then(|object| object.get("state"))
        .and_then(Value::as_str)
        == Some("fatal")
}

/// Public projection of a runtime's platform map.
///
/// A cleanly stopped gateway's platform states are cleared, while a
/// `startup_failed` gateway retains only fatal entries as its diagnosis.
pub fn project_gateway_platforms<S: std::hash::BuildHasher>(
    gateway_platforms: &Map<String, Value>,
    configured: Option<&HashSet<String, S>>,
    gateway_running: bool,
    gateway_state: Option<&str>,
) -> Map<String, Value> {
    let mut platforms = Map::new();
    for (key, value) in gateway_platforms {
        if status_platform_key_allowed(key, configured) {
            platforms.insert(key.clone(), strip_private_platform_entry_keys(value));
        }
    }
    if gateway_running {
        return platforms;
    }
    if gateway_state == Some("startup_failed") {
        return platforms
            .into_iter()
            .filter(|(_, value)| entry_state_is_fatal(value))
            .collect();
    }
    Map::new()
}

/// Allowlisted, value-validated view of one platform entry for an unverified caller.
pub fn public_platform_entry(value: &Value) -> Map<String, Value> {
    let Some(object) = value.as_object() else {
        return Map::new();
    };
    let mut entry = Map::new();
    if let Some(state) = object.get("state")
        && !state.is_null()
    {
        let projected = match state.as_str() {
            Some(label) if PUBLIC_PLATFORM_STATES.contains(&label) => label.to_owned(),
            _ => "unknown".to_owned(),
        };
        entry.insert("state".to_owned(), Value::String(projected));
    }
    if let Some(code) = object.get("error_code").and_then(Value::as_str)
        && is_public_code(code)
    {
        entry.insert("error_code".to_owned(), Value::String(code.to_owned()));
    }
    if let Some(needs_attention) = object.get("needs_attention")
        && let Value::Bool(flag) = needs_attention
    {
        entry.insert("needs_attention".to_owned(), Value::Bool(*flag));
    }
    for key in ["retrying_since", "updated_at"] {
        if let Some(stamp) = object.get(key).and_then(Value::as_str)
            && let Some(normalized) = normalize_iso_timestamp(stamp)
        {
            entry.insert(key.to_owned(), Value::String(normalized));
        }
    }
    entry
}

/// Coerce a persisted `updated_at` value to the RFC3339 string that public
/// status promises, or `None` when the value is not a plausible timestamp.
pub fn normalize_updated_at(value: &Value, now_unix_secs: Option<f64>) -> Option<String> {
    match value {
        Value::String(raw) => normalize_iso_timestamp(raw),
        Value::Number(number) => normalize_epoch_timestamp(number.as_f64()?, now_unix_secs),
        _ => None,
    }
}

fn normalize_iso_timestamp(raw: &str) -> Option<String> {
    if raw.len() > MAX_STATUS_TEXT_BYTES {
        return None;
    }
    let trimmed = raw.trim();
    let candidate = match trimmed
        .strip_suffix('Z')
        .or_else(|| trimmed.strip_suffix('z'))
    {
        Some(stem) => format!("{stem}+00:00"),
        None => trimmed.to_owned(),
    };
    if !candidate.is_ascii() {
        return None;
    }
    let bytes = candidate.as_bytes();
    if bytes.len() < 10 || bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let year = parse_ascii_digits(bytes, 0, 4)?;
    if year == 0 {
        return None;
    }
    let year = i32::try_from(year).ok()?;
    let month_value = u8::try_from(parse_ascii_digits(bytes, 5, 2)?).ok()?;
    let day = u8::try_from(parse_ascii_digits(bytes, 8, 2)?).ok()?;
    let month = month_from_number(month_value)?;
    let date = Date::from_calendar_date(year, month, day).ok()?;

    let mut cursor = 10usize;
    let mut hour = 0u8;
    let mut minute = 0u8;
    let mut second = 0u8;
    let mut microsecond = 0u32;
    let mut offset_minutes = 0i32;

    if cursor < bytes.len() {
        let separator = *bytes.get(cursor)?;
        if !matches!(separator, b'T' | b't' | b' ') {
            return None;
        }
        cursor += 1;
        hour = u8::try_from(parse_ascii_digits(bytes, cursor, 2)?).ok()?;
        cursor += 2;
        if cursor < bytes.len() && bytes.get(cursor) == Some(&b':') {
            cursor += 1;
            minute = u8::try_from(parse_ascii_digits(bytes, cursor, 2)?).ok()?;
            cursor += 2;
            if cursor < bytes.len() && bytes.get(cursor) == Some(&b':') {
                cursor += 1;
                second = u8::try_from(parse_ascii_digits(bytes, cursor, 2)?).ok()?;
                cursor += 2;
                if let Some(&marker) = bytes.get(cursor)
                    && (marker == b'.' || marker == b',')
                {
                    cursor += 1;
                    let (fraction, consumed) = parse_fraction_micros(bytes, cursor)?;
                    microsecond = fraction;
                    cursor = consumed;
                }
            }
        }
        if cursor < bytes.len() {
            offset_minutes = parse_offset_minutes(bytes, cursor)?;
        }
    }

    let _time = Time::from_hms_micro(hour, minute, second, microsecond).ok()?;
    let fraction = if microsecond == 0 {
        String::new()
    } else {
        format!(".{microsecond:06}")
    };
    let offset = format_offset_minutes(offset_minutes);
    Some(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{fraction}{offset}",
        date.year(),
        month_number(date.month()),
        date.day(),
        hour,
        minute,
        second
    ))
}

fn parse_ascii_digits(bytes: &[u8], start: usize, count: usize) -> Option<u32> {
    let end = start.checked_add(count)?;
    let digits = bytes.get(start..end)?;
    let mut value = 0u32;
    for &byte in digits {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_fraction_micros(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut cursor = start;
    let mut microsecond = 0u32;
    let mut digits = 0usize;
    while let Some(&byte) = bytes.get(cursor) {
        if !byte.is_ascii_digit() {
            break;
        }
        if digits < 6 {
            microsecond = microsecond * 10 + u32::from(byte - b'0');
        }
        digits += 1;
        cursor += 1;
    }
    if digits == 0 {
        return None;
    }
    for _ in digits..6 {
        microsecond *= 10;
    }
    Some((microsecond, cursor))
}

fn parse_offset_minutes(bytes: &[u8], start: usize) -> Option<i32> {
    let sign = match *bytes.get(start)? {
        b'+' => 1i32,
        b'-' => -1i32,
        _ => return None,
    };
    let mut cursor = start + 1;
    let hour = parse_ascii_digits(bytes, cursor, 2)?;
    cursor += 2;
    let minute = match bytes.get(cursor).copied() {
        None => 0u32,
        Some(b':') => {
            cursor += 1;
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor += 2;
            value
        }
        Some(byte) if byte.is_ascii_digit() => {
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor += 2;
            value
        }
        Some(_) => return None,
    };
    if cursor != bytes.len() || hour > 23 || minute > 59 {
        return None;
    }
    let total = i32::try_from(hour * 60 + minute).ok()?;
    Some(sign * total)
}

fn format_offset_minutes(total_minutes: i32) -> String {
    if total_minutes == 0 {
        return "+00:00".to_owned();
    }
    let sign = if total_minutes < 0 { '-' } else { '+' };
    let absolute = total_minutes.unsigned_abs();
    format!("{sign}{:02}:{:02}", absolute / 60, absolute % 60)
}

fn month_from_number(month: u8) -> Option<Month> {
    Some(match month {
        1 => Month::January,
        2 => Month::February,
        3 => Month::March,
        4 => Month::April,
        5 => Month::May,
        6 => Month::June,
        7 => Month::July,
        8 => Month::August,
        9 => Month::September,
        10 => Month::October,
        11 => Month::November,
        12 => Month::December,
        _ => return None,
    })
}

const fn month_number(month: Month) -> u8 {
    match month {
        Month::January => 1,
        Month::February => 2,
        Month::March => 3,
        Month::April => 4,
        Month::May => 5,
        Month::June => 6,
        Month::July => 7,
        Month::August => 8,
        Month::September => 9,
        Month::October => 10,
        Month::November => 11,
        Month::December => 12,
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn normalize_epoch_timestamp(seconds: f64, now_unix_secs: Option<f64>) -> Option<String> {
    if !seconds.is_finite() || seconds < MIN_PLAUSIBLE_EPOCH_SECS {
        return None;
    }
    let now = match now_unix_secs {
        Some(now) => now,
        None => current_unix_timestamp(),
    };
    if !now.is_finite() || seconds > now + MAX_FUTURE_SKEW_SECS {
        return None;
    }
    let whole_seconds_f = seconds.trunc();
    let mut epoch_seconds = whole_seconds_f as i64;
    let mut microsecond = ((seconds - whole_seconds_f) * 1_000_000.0).round() as i64;
    if microsecond >= 1_000_000 {
        epoch_seconds = epoch_seconds.checked_add(1)?;
        microsecond = 0;
    } else if microsecond < 0 {
        return None;
    }
    let stamp = OffsetDateTime::from_unix_timestamp(epoch_seconds).ok()?;
    let date = stamp.date();
    let time = stamp.time();
    let fraction = if microsecond == 0 {
        String::new()
    } else {
        format!(".{microsecond:06}")
    };
    Some(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{fraction}+00:00",
        date.year(),
        month_number(date.month()),
        date.day(),
        time.hour(),
        time.minute(),
        time.second()
    ))
}

#[allow(clippy::cast_precision_loss)]
fn current_unix_timestamp() -> f64 {
    OffsetDateTime::now_utc().unix_timestamp() as f64
}

fn bounded_lowercase(raw: Option<&str>) -> String {
    let text = raw.unwrap_or_default();
    truncate_utf8(text, MAX_STATUS_TEXT_BYTES).to_lowercase()
}

fn truncate_utf8(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    value.get(..end).unwrap_or_default()
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn classify_gateway_error_lower(text: &str) -> &'static str {
    if contains_any(
        text,
        &["auth", "token", "unauthorized", "forbidden", "401", "403"],
    ) {
        "auth_failed"
    } else if text.contains("rate") && text.contains("limit") {
        "rate_limited"
    } else if contains_any(text, &["timeout", "timed out"]) {
        "timeout"
    } else if contains_any(
        text,
        &[
            "network",
            "connection",
            "dns",
            "socket",
            "connect call failed",
            "failed to connect",
            "cannot connect",
            "unreachable",
            "name resolution",
        ],
    ) {
        "network_error"
    } else if contains_any(text, &["config", "missing", "invalid"]) {
        "invalid_config"
    } else if text.contains("startup") {
        "startup_failed"
    } else if text.contains("fatal") {
        "platform_fatal"
    } else {
        "unknown"
    }
}

/// Reduce free-form gateway error text to a bounded operational class.
pub fn classify_gateway_error(raw: Option<&str>) -> &'static str {
    let text = bounded_lowercase(raw);
    classify_gateway_error_lower(&text)
}

/// Reduce free-form shutdown text to a bounded operational class.
pub fn classify_exit_reason(
    raw: Option<&str>,
    state: Option<&str>,
    restart_requested: bool,
) -> Option<&'static str> {
    if restart_requested {
        return Some("restart_requested");
    }
    let state_name = bounded_lowercase(state);
    if raw.is_none() && state_name != "startup_failed" {
        return None;
    }
    let text = bounded_lowercase(raw);
    let classified = classify_gateway_error_lower(&text);
    if state_name == "startup_failed" {
        return Some(if classified == "unknown" {
            "startup_failed"
        } else {
            classified
        });
    }
    if text.contains("signal") || text.contains("sigterm") || text.contains("sigint") {
        return Some("signal");
    }
    if state_name == "stopped" && (text.contains("shutdown") || text.contains("stop")) {
        return Some("planned_stop");
    }
    Some(classified)
}

/// Return an already bounded code unchanged, otherwise classify the free text.
pub fn public_exit_reason(reason: Option<&str>, state: Option<&str>) -> Option<String> {
    let reason = reason?;
    if is_public_code(reason) {
        return Some(reason.to_owned());
    }
    classify_exit_reason(Some(reason), state, false).map(str::to_owned)
}

/// Project a runtime platform map to the public allowlisted representation.
pub fn project_public_platform_map<S: std::hash::BuildHasher>(
    gateway_platforms: &Map<String, Value>,
    configured: Option<&HashSet<String, S>>,
    gateway_running: bool,
    gateway_state: Option<&str>,
) -> Map<String, Value> {
    project_gateway_platforms(
        gateway_platforms,
        configured,
        gateway_running,
        gateway_state,
    )
    .into_iter()
    .map(|(key, value)| (key, Value::Object(public_platform_entry(&value))))
    .collect()
}
