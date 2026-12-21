//! External drain-control marker contract (dashboard -> gateway).
//!
//! No control channel exists into a running gateway, so begin/cancel-drain writes
//! (or removes) `{HERMES_HOME}/.drain_request.json` and the gateway reads it live.
//! An active marker means `gateway_state -> "draining"`. Two lenient staleness
//! signals (either suffices): epoch mismatch and expiry past
//! [`DRAIN_REQUEST_MAX_AGE_SECONDS`]. Reading never raises: a malformed file
//! reads as `{}` — still drain-active (fail-safe toward quiescing). Staleness
//! rejects only on a definite verdict.

#![forbid(unsafe_code)]

use std::io::Read as _;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult, open_regular_nofollow};
use hermes_security::PathPolicy;
use serde_json::{Map, Value, json};
use time::format_description::well_known::Rfc3339;
use time::{Date, Month, OffsetDateTime, PrimitiveDateTime, Time, UtcOffset};

/// Maximum bytes accepted when reading the drain-request marker.
pub const MAX_DRAIN_MARKER_BYTES: usize = 64 * 1024;

/// `drain_reason` a graceful restart publishes for its after-turn wait.
pub const RESTART_WAIT_REASON: &str = "restart_wait";

/// Name of the drain-request marker inside `HERMES_HOME`.
pub const DRAIN_REQUEST_FILENAME: &str = ".drain_request.json";

/// Maximum age of a same-epoch drain marker before it is treated as stale.
pub const DRAIN_REQUEST_MAX_AGE_SECONDS: f64 = 3600.0;

/// WebSocket verbs an interactive client may still call during a restart wait.
pub const RESTART_WAIT_WS_METHODS: &[&str] = &[
    "ping",
    "runtime.describe",
    "session.resume",
    "session.detach",
    "session.events.since",
    "session.info",
    "session.list",
    "prompt.submit",
    "prompt.receipt",
    "session.interrupt",
    "approval.pending",
    "approval.received",
    "approval.respond",
    "clarify.respond",
    "clarify.lock",
    "client.hello",
    "client.capabilities",
    "client.activity",
];

/// Result of evaluating a drain marker against the current epoch and clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrainMarkerState {
    /// Whether an active (present, same-epoch, unexpired) marker is present.
    pub active: bool,
    /// Whether the active marker asks to suppress the shutdown broadcast.
    pub suppress_notification: bool,
}

impl DrainMarkerState {
    const INACTIVE: Self = Self {
        active: false,
        suppress_notification: false,
    };
}

/// True while `draining`, still `running`, and in a restart's after-turn wait.
pub fn restart_wait_open(draining: bool, running: bool, drain_reason: Option<&str>) -> bool {
    draining && running && drain_reason == Some(RESTART_WAIT_REASON)
}

/// True when `path` is one of the read routes allowed during a restart wait.
pub fn restart_wait_read_path_allowed(path: &str) -> bool {
    if matches!(
        path,
        "/api/health"
            | "/api/status"
            | "/api/actions/hermes-update/status"
            | "/api/hermes/update/active-work"
            | "/api/profiles/sessions"
            | "/api/profiles/sessions/sidebar"
    ) {
        return true;
    }
    let Some(rest) = path.strip_prefix("/api/sessions/") else {
        return false;
    };
    let (session_id, tail) = match rest.split_once('/') {
        Some((session_id, tail)) => (session_id, Some(tail)),
        None => (rest, None),
    };
    if session_id.is_empty() {
        return false;
    }
    match tail {
        None | Some("messages" | "messages/around" | "timeline") => true,
        Some(tail) => match tail.strip_prefix("messages/") {
            Some(digits) => !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()),
            None => false,
        },
    }
}

/// True for an allowlisted read request while the gateway is in a restart wait.
pub fn restart_wait_read(
    method: &str,
    path: Option<&str>,
    draining: bool,
    running: bool,
    drain_reason: Option<&str>,
) -> bool {
    method == "GET"
        && path.is_some_and(restart_wait_read_path_allowed)
        && restart_wait_open(draining, running, drain_reason)
}

/// True when an interactive WebSocket verb must be refused because the gateway drains.
pub fn ws_method_refused_while_draining(draining: bool, method: &str) -> bool {
    draining && !RESTART_WAIT_WS_METHODS.contains(&method)
}

/// True when an interactive WebSocket verb must be refused during a live drain.
///
/// [`ws_method_refused_while_draining`] preserves upstream
/// `gateway/drain_control.py` semantics, where `prompt.submit` stays allowed
/// during a restart wait because the successor owner queues new turns. This
/// runtime executes turns immediately rather than queueing them for a successor
/// owner, so live dispatch must also refuse `prompt.submit` while draining
/// unless `supports_queued_successor_turns` is true.
pub fn ws_method_refused_in_live_drain(
    draining: bool,
    method: &str,
    supports_queued_successor_turns: bool,
) -> bool {
    ws_method_refused_while_draining(draining, method)
        || (draining && !supports_queued_successor_turns && method == "prompt.submit")
}

/// Identity of this container/VM instantiation (`"<boot_id>:<pid1_start>"`).
///
/// Stable for the life of PID 1 (a gateway-only respawn keeps honouring an
/// in-flight drain) but changes when the machine is recreated. Returns `""`
/// when neither `/proc` source is readable.
pub fn current_instantiation_epoch() -> String {
    let boot_id = match std::fs::read_to_string("/proc/sys/kernel/random/boot_id") {
        Ok(text) => text.trim().to_owned(),
        Err(_) => String::new(),
    };
    let pid1_start = match std::fs::read_to_string("/proc/1/stat") {
        Ok(text) => match text.rsplit_once(')') {
            Some((_, tail)) => tail
                .split_whitespace()
                .nth(19)
                .map_or_else(String::new, str::to_owned),
            None => String::new(),
        },
        Err(_) => String::new(),
    };
    if boot_id.is_empty() && pid1_start.is_empty() {
        String::new()
    } else {
        format!("{boot_id}:{pid1_start}")
    }
}

/// Evaluate a raw drain marker against `current_epoch` and `now`.
///
/// `None` is inactive. Malformed or non-object JSON falls back to `{}` and stays
/// active (fail-safe toward quiescing). A definite epoch mismatch or an age
/// strictly greater than [`DRAIN_REQUEST_MAX_AGE_SECONDS`] is inactive; missing,
/// unparseable, or future timestamps remain active.
pub fn evaluate_drain_marker(
    raw: Option<&str>,
    current_epoch: &str,
    now: OffsetDateTime,
) -> DrainMarkerState {
    let Some(raw) = raw else {
        return DrainMarkerState::INACTIVE;
    };
    let body = parse_marker_body(raw);
    if let Some(marker_epoch) = body.get("epoch").and_then(Value::as_str)
        && !current_epoch.is_empty()
        && !marker_epoch.is_empty()
        && marker_epoch != current_epoch
    {
        return DrainMarkerState::INACTIVE;
    }
    if let Some(requested_at) = body
        .get("requested_at")
        .and_then(Value::as_str)
        .and_then(parse_iso_timestamp)
        && is_marker_expired(requested_at, now)
    {
        return DrainMarkerState::INACTIVE;
    }
    let suppress_notification = body
        .get("suppress_notification")
        .is_some_and(json_value_is_truthy);
    DrainMarkerState {
        active: true,
        suppress_notification,
    }
}

/// Python `bool(...)` truthiness for a parsed JSON value.
fn json_value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number
            .as_i64()
            .map(|value| value != 0)
            .or_else(|| number.as_u64().map(|value| value != 0))
            .or_else(|| number.as_f64().map(|value| value != 0.0))
            .unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Absolute path to the drain-request marker under `home`.
pub fn drain_request_path(home: &Path) -> PathBuf {
    home.join(DRAIN_REQUEST_FILENAME)
}

/// Write the begin-drain marker atomically with owner-only `0o600` permissions.
///
/// Re-writing refreshes `requested_at` (a keep-alive past the max-age). Returns
/// the exact payload written.
pub fn write_drain_request(
    home: &Path,
    principal: &str,
    suppress_notification: bool,
) -> HermesResult<Value> {
    let requested_at = OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .map_err(|error| HermesError::Validation(format!("invalid drain timestamp: {error}")))?;
    let payload = json!({
        "action": "drain",
        "requested_at": requested_at,
        "principal": principal,
        "epoch": current_instantiation_epoch(),
        "suppress_notification": suppress_notification,
    });
    let bytes = serde_json::to_vec(&payload)?;
    write_marker_atomic(home, &bytes)?;
    Ok(payload)
}

#[cfg(unix)]
fn write_marker_atomic(home: &Path, bytes: &[u8]) -> HermesResult<()> {
    let dir_fd = PathPolicy::open_or_create_private_dir(home)?;
    PathPolicy::write_atomic_in_dir(&dir_fd, DRAIN_REQUEST_FILENAME, bytes)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_marker_atomic(home: &Path, bytes: &[u8]) -> HermesResult<()> {
    std::fs::create_dir_all(home)?;
    let policy = PathPolicy::new(home)?;
    policy.write_atomic(Path::new(DRAIN_REQUEST_FILENAME), bytes, false)?;
    Ok(())
}

/// Remove the drain marker without following a symlink or blocking on a FIFO.
///
/// Returns `true` when a marker entry existed and was removed, `false` when it
/// was already absent (idempotent).
pub fn cancel_drain_request(home: &Path) -> HermesResult<bool> {
    match std::fs::symlink_metadata(home) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink hermes home: {}",
                home.display()
            )));
        }
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(false);
        }
        _ => {}
    }
    let path = drain_request_path(home);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() => Ok(false),
        Ok(_) => match std::fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.into()),
        },
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error.into()),
    }
}

/// Return the marker payload, `{}` when present but unparseable, `None` when
/// absent or refused (symlink, FIFO, oversized, or unreadable).
pub fn read_drain_request(home: &Path) -> Option<Value> {
    let raw = read_marker_text(home)?;
    let stripped = match raw.strip_prefix('\u{feff}') {
        Some(rest) => rest,
        None => raw.as_str(),
    };
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(map)) => Some(Value::Object(map)),
        _ => Some(Value::Object(Map::new())),
    }
}

/// True iff an active (present, same-epoch, unexpired) drain marker exists.
pub fn drain_requested(home: &Path) -> bool {
    let raw = read_marker_text(home);
    evaluate_drain_marker(
        raw.as_deref(),
        &current_instantiation_epoch(),
        OffsetDateTime::now_utc(),
    )
    .active
}

/// True iff an active marker asks to suppress the shutdown broadcast.
pub fn drain_notification_suppressed(home: &Path) -> bool {
    let raw = read_marker_text(home);
    let state = evaluate_drain_marker(
        raw.as_deref(),
        &current_instantiation_epoch(),
        OffsetDateTime::now_utc(),
    );
    state.active && state.suppress_notification
}

fn parse_marker_body(raw: &str) -> Map<String, Value> {
    let stripped = match raw.strip_prefix('\u{feff}') {
        Some(rest) => rest,
        None => raw,
    };
    match serde_json::from_str::<Value>(stripped) {
        Ok(Value::Object(body)) => body,
        _ => Map::new(),
    }
}

fn read_marker_text(home: &Path) -> Option<String> {
    let bytes = read_bounded_marker(home)?;
    match String::from_utf8(bytes) {
        Ok(text) => Some(text),
        // Invalid UTF-8 is an unparseable marker: fail safe toward quiescing.
        Err(_) => Some("{".to_owned()),
    }
}

fn read_bounded_marker(home: &Path) -> Option<Vec<u8>> {
    match std::fs::symlink_metadata(home) {
        Ok(meta) if meta.file_type().is_symlink() => return None,
        _ => {}
    }
    let path = drain_request_path(home);
    let Ok(Some((file, meta))) = open_regular_nofollow(&path, "drain request marker", false) else {
        return None;
    };
    let max_bytes = u64::try_from(MAX_DRAIN_MARKER_BYTES).unwrap_or(u64::MAX);
    if meta.len() > max_bytes {
        return None;
    }
    let mut limited = file.take(max_bytes.saturating_add(1));
    let mut bytes = Vec::new();
    if limited.read_to_end(&mut bytes).is_err() || bytes.len() > MAX_DRAIN_MARKER_BYTES {
        return None;
    }
    Some(bytes)
}

#[allow(clippy::cast_precision_loss)]
fn is_marker_expired(requested_at: OffsetDateTime, now: OffsetDateTime) -> bool {
    let age = now - requested_at;
    let age_seconds =
        age.whole_seconds() as f64 + f64::from(age.subsec_nanoseconds()) / 1_000_000_000.0;
    age_seconds > DRAIN_REQUEST_MAX_AGE_SECONDS
}

fn parse_iso_timestamp(raw: &str) -> Option<OffsetDateTime> {
    if raw.is_empty() || !raw.is_ascii() {
        return None;
    }
    let bytes = raw.as_bytes();
    let (body, trailing_z) = match bytes.last().copied() {
        Some(b'Z' | b'z') => {
            let end = bytes.len().saturating_sub(1);
            (bytes.get(..end)?, true)
        }
        _ => (bytes, false),
    };
    if body.len() < 10 || body.get(4) != Some(&b'-') || body.get(7) != Some(&b'-') {
        return None;
    }
    let year_value = parse_ascii_digits(body, 0, 4)?;
    if year_value == 0 {
        return None;
    }
    let year = i32::try_from(year_value).ok()?;
    let month_number = u8::try_from(parse_ascii_digits(body, 5, 2)?).ok()?;
    let day = u8::try_from(parse_ascii_digits(body, 8, 2)?).ok()?;
    let month = month_from_number(month_number)?;
    let date = Date::from_calendar_date(year, month, day).ok()?;

    let mut cursor = 10_usize;
    let mut time = Time::MIDNIGHT;
    let mut offset_minutes = 0_i32;
    if cursor < body.len() {
        let separator = *body.get(cursor)?;
        if !matches!(separator, b'T' | b't' | b' ') {
            return None;
        }
        cursor += 1;
        let hour = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
        cursor += 2;
        let mut minute = 0_u8;
        let mut second = 0_u8;
        let mut nanosecond = 0_u32;
        if body.get(cursor) == Some(&b':') {
            cursor += 1;
            minute = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
            cursor += 2;
            if body.get(cursor) == Some(&b':') {
                cursor += 1;
                second = u8::try_from(parse_ascii_digits(body, cursor, 2)?).ok()?;
                cursor += 2;
                if matches!(body.get(cursor).copied(), Some(b'.' | b',')) {
                    cursor += 1;
                    let (parsed_nanos, next) = parse_fraction_nanos(body, cursor)?;
                    nanosecond = parsed_nanos;
                    cursor = next;
                }
            }
        }
        time = Time::from_hms_nano(hour, minute, second, nanosecond).ok()?;
        if trailing_z {
            if cursor != body.len() {
                return None;
            }
        } else if cursor < body.len() {
            offset_minutes = parse_offset_minutes(body, cursor)?;
        }
    } else if trailing_z {
        return None;
    }
    let offset_seconds = offset_minutes.checked_mul(60)?;
    let offset = UtcOffset::from_whole_seconds(offset_seconds).ok()?;
    Some(PrimitiveDateTime::new(date, time).assume_offset(offset))
}

fn parse_ascii_digits(bytes: &[u8], start: usize, count: usize) -> Option<u32> {
    let end = start.checked_add(count)?;
    let digits = bytes.get(start..end)?;
    let mut value = 0_u32;
    for &byte in digits {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_fraction_nanos(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut cursor = start;
    let mut nanos = 0_u32;
    let mut digits = 0_usize;
    while let Some(&byte) = bytes.get(cursor) {
        if !byte.is_ascii_digit() {
            break;
        }
        if digits < 9 {
            nanos = nanos.checked_mul(10)?.checked_add(u32::from(byte - b'0'))?;
        }
        digits += 1;
        cursor += 1;
    }
    if digits == 0 {
        return None;
    }
    for _ in digits..9 {
        nanos = nanos.checked_mul(10)?;
    }
    Some((nanos, cursor))
}

fn parse_offset_minutes(bytes: &[u8], start: usize) -> Option<i32> {
    let sign = match bytes.get(start).copied()? {
        b'+' => 1_i32,
        b'-' => -1_i32,
        _ => return None,
    };
    let mut cursor = start.checked_add(1)?;
    let hour = parse_ascii_digits(bytes, cursor, 2)?;
    cursor = cursor.checked_add(2)?;
    let minute = match bytes.get(cursor).copied() {
        None => 0_u32,
        Some(b':') => {
            cursor = cursor.checked_add(1)?;
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor = cursor.checked_add(2)?;
            value
        }
        Some(byte) if byte.is_ascii_digit() => {
            let value = parse_ascii_digits(bytes, cursor, 2)?;
            cursor = cursor.checked_add(2)?;
            value
        }
        Some(_) => return None,
    };
    if cursor != bytes.len() || hour > 23 || minute > 59 {
        return None;
    }
    let total = i32::try_from(hour.checked_mul(60)?.checked_add(minute)?).ok()?;
    sign.checked_mul(total)
}

fn month_from_number(number: u8) -> Option<Month> {
    match number {
        1 => Some(Month::January),
        2 => Some(Month::February),
        3 => Some(Month::March),
        4 => Some(Month::April),
        5 => Some(Month::May),
        6 => Some(Month::June),
        7 => Some(Month::July),
        8 => Some(Month::August),
        9 => Some(Month::September),
        10 => Some(Month::October),
        11 => Some(Month::November),
        12 => Some(Month::December),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn suppress_notification_uses_python_truthiness() {
        let now = OffsetDateTime::now_utc();
        for value in [
            json!(true),
            json!(1),
            json!(-1),
            json!(i64::MIN),
            json!(u64::MAX),
            json!(0.5),
            json!("yes"),
            json!([1]),
            json!({"a": 1}),
        ] {
            let raw = json!({ "suppress_notification": value }).to_string();
            let state = evaluate_drain_marker(Some(&raw), "", now);
            assert!(state.active, "{raw}");
            assert!(state.suppress_notification, "{raw}");
        }
        for value in [
            json!(false),
            json!(0),
            json!(0.0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
            Value::Null,
        ] {
            let raw = json!({ "suppress_notification": value }).to_string();
            let state = evaluate_drain_marker(Some(&raw), "", now);
            assert!(state.active, "{raw}");
            assert!(!state.suppress_notification, "{raw}");
        }
        let missing = evaluate_drain_marker(Some("{}"), "", now);
        assert!(missing.active);
        assert!(!missing.suppress_notification);
    }

    #[test]
    fn live_drain_refuses_prompt_submit_unless_queued_successor_turns_supported() {
        assert!(ws_method_refused_in_live_drain(
            true,
            "prompt.submit",
            false
        ));
        assert!(!ws_method_refused_in_live_drain(
            true,
            "prompt.submit",
            true
        ));
        assert!(!ws_method_refused_in_live_drain(
            false,
            "prompt.submit",
            false
        ));
        assert!(ws_method_refused_in_live_drain(true, "config.set", false));
        assert!(ws_method_refused_in_live_drain(true, "config.set", true));
        for allowed in ["ping", "session.interrupt", "approval.respond"] {
            assert!(!ws_method_refused_in_live_drain(true, allowed, false));
        }
    }
}
