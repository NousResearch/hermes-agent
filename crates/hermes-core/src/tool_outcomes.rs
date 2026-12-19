//! Detection of stored tool-result shapes that do not prove a call finished.

#![forbid(unsafe_code)]

use serde_json::{Deserializer, Map, Value};

use crate::types::Message;

const CANCELLED_LINE_PREFIX: &str = "[Tool execution cancelled";
const CANCELLED_SYNTHETIC_LINE: &str = "Turn cancelled before tool execution completed.";
const ORPHAN_RECOVERY_PREFIX: &str = "[Orphan recovery";
const UNSAVED_TRUNCATION_SUFFIX: &str = " chars. Full output could not be saved to sandbox.]";
const MCP_INTERRUPTED_ERROR: &str = "MCP call interrupted: user sent a new message";
const MCP_TIMEOUT_ERROR_PREFIX: &str = "MCP call failed: TimeoutError:";

fn interrupt_marker_line(line: &str) -> bool {
    let Some(inner) = line
        .strip_prefix('[')
        .and_then(|line| line.strip_suffix(']'))
    else {
        return false;
    };
    let lower = inner.to_ascii_lowercase();
    let remainder = ["command interrupted", "execution interrupted"]
        .iter()
        .find_map(|prefix| lower.strip_prefix(prefix));
    remainder.is_some_and(|rest| {
        rest.chars()
            .next()
            .is_none_or(|character| !character.is_alphanumeric() && character != '_')
    })
}

fn timeout_marker_line(line: &str) -> bool {
    let Some(inner) = line
        .strip_prefix('[')
        .and_then(|line| line.strip_suffix(']'))
    else {
        return false;
    };
    let lower = inner.to_ascii_lowercase();
    let Some(remainder) = lower.strip_prefix("command timed out after") else {
        return false;
    };
    remainder
        .chars()
        .next()
        .is_none_or(|character| !character.is_alphanumeric() && character != '_')
}

fn marker_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with(CANCELLED_LINE_PREFIX)
        || trimmed.starts_with(ORPHAN_RECOVERY_PREFIX)
        || interrupt_marker_line(trimmed)
        || timeout_marker_line(trimmed)
}

fn last_nonempty_line(text: &str) -> &str {
    text.trim_end().rsplit('\n').next().unwrap_or_default()
}

fn zero_or_absent_exit_code(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null | Value::Bool(false)) => true,
        Some(Value::Number(number)) => number.as_f64() == Some(0.0),
        Some(_) => false,
    }
}

fn timeout_exit_code(value: Option<&Value>) -> bool {
    value
        .is_some_and(|exit_code| exit_code.as_i64() == Some(124) || exit_code.as_u64() == Some(124))
}

/// Return true only for an executor interrupt marker on the output's final line.
///
/// A JSON envelope must have a present, non-zero `exit_code` and a string `output`.
/// Bare text has no exit-code requirement. A quoted marker earlier in the output is data.
pub fn is_interrupted_tool_result(content: &str) -> bool {
    let output = content;
    if content.trim_start().starts_with('{') {
        let Ok(Value::Object(envelope)) = serde_json::from_str::<Value>(content) else {
            return false;
        };
        if zero_or_absent_exit_code(envelope.get("exit_code")) {
            return false;
        }
        let Some(envelope_output) = envelope.get("output").and_then(Value::as_str) else {
            return false;
        };
        return interrupt_marker_line(last_nonempty_line(envelope_output));
    }
    interrupt_marker_line(last_nonempty_line(output))
}

fn leading_envelope(text: &str) -> Option<Map<String, Value>> {
    let stripped = text.trim_start();
    if !stripped.starts_with('{') {
        return None;
    }
    let mut stream = Deserializer::from_str(stripped).into_iter::<Value>();
    match stream.next() {
        Some(Ok(Value::Object(envelope))) => Some(envelope),
        _ => None,
    }
}

fn unfinished_mcp_error(error: Option<&Value>) -> bool {
    let Some(error) = error.and_then(Value::as_str) else {
        return false;
    };
    if error == MCP_INTERRUPTED_ERROR || error.starts_with(MCP_TIMEOUT_ERROR_PREFIX) {
        return true;
    }
    let Some(rest) = error.strip_prefix("MCP call failed: RuntimeError: MCP ") else {
        return false;
    };
    let Some((operation, teardown)) = rest.split_once(" was aborted by a ") else {
        return false;
    };
    let Some((cause, _)) = teardown.split_once(" teardown;") else {
        return false;
    };
    !operation.is_empty() && !cause.is_empty()
}

fn string_field_is(envelope: &Map<String, Value>, key: &str, candidates: &[&str]) -> bool {
    envelope
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|value| candidates.contains(&value))
}

fn unfinished_envelope(envelope: &Map<String, Value>) -> bool {
    if envelope.get("outcome_uncertain").and_then(Value::as_bool) == Some(true)
        || envelope.get("timed_out").and_then(Value::as_bool) == Some(true)
        || envelope.get("interrupted").and_then(Value::as_bool) == Some(true)
        || unfinished_mcp_error(envelope.get("error"))
        || string_field_is(
            envelope,
            "code",
            &["timeout_outcome_unknown", "transport_outcome_unknown"],
        )
        || string_field_is(envelope, "outcome", &["cancelled", "timed_out"])
    {
        return true;
    }
    if string_field_is(envelope, "status", &["cancelled", "interrupted", "timeout"])
        || timeout_exit_code(envelope.get("exit_code"))
    {
        return true;
    }
    if zero_or_absent_exit_code(envelope.get("exit_code")) {
        return false;
    }
    envelope
        .get("output")
        .and_then(Value::as_str)
        .is_some_and(|output| marker_line(last_nonempty_line(output)))
}

fn text_lines(text: &str) -> Vec<(usize, &str)> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((_, character)) = chars.next() {
        if matches!(
            character,
            '\n' | '\r'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{001c}'
                | '\u{001d}'
                | '\u{001e}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        ) {
            if character == '\r' && chars.peek().is_some_and(|(_, next)| *next == '\n') {
                chars.next();
            }
            let end = chars.peek().map_or(text.len(), |(offset, _)| *offset);
            lines.push((start, &text[start..end]));
            start = end;
        }
    }
    if start < text.len() {
        lines.push((start, &text[start..]));
    }
    lines
}

fn unfinished_text(text: &str) -> bool {
    if leading_envelope(text).is_some_and(|envelope| unfinished_envelope(&envelope)) {
        return true;
    }
    for (offset, raw_line) in text_lines(text) {
        let line = raw_line.trim();
        if marker_line(line)
            || line == CANCELLED_SYNTHETIC_LINE
            || line.ends_with(UNSAVED_TRUNCATION_SUFFIX)
        {
            return true;
        }
        let candidate = if line == "{" { &text[offset..] } else { line };
        if leading_envelope(candidate).is_some_and(|envelope| unfinished_envelope(&envelope)) {
            return true;
        }
    }
    false
}

/// Return whether text or its effect disposition fails to prove a tool call finished.
///
/// The leading JSON envelope may have appended text. Every line is also scanned for
/// cancellation, interruption, timeout, orphan-recovery, and embedded-envelope evidence.
pub fn is_unfinished_tool_result(content: &str, effect_disposition: Option<&str>) -> bool {
    effect_disposition == Some("unknown") || unfinished_text(content)
}

/// Return whether a stored message fails to prove its tool call finished.
pub fn is_unfinished_message_result(message: &Message) -> bool {
    is_unfinished_tool_result(&message.content, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interruption_requires_the_marker_on_the_last_nonempty_line() {
        assert!(is_interrupted_tool_result(
            "partial output\n[Command interrupted]\n \t"
        ));
        assert!(is_interrupted_tool_result(
            "partial output\n[EXECUTION INTERRUPTED - local kernel]"
        ));
        assert!(!is_interrupted_tool_result(
            "[Command interrupted]\nquoted normal output"
        ));
        assert!(!is_interrupted_tool_result(
            "partial\n[Command interrupted] trailing quote"
        ));
        assert!(!is_interrupted_tool_result(
            "partial\n  [Command interrupted]"
        ));
        assert!(is_unfinished_tool_result(
            "partial\n  [Command interrupted]",
            None
        ));
        assert!(!is_interrupted_tool_result("[command interrupted_suffix]"));
        assert!(!is_interrupted_tool_result("[execution interrupted2]"));
    }

    #[test]
    fn interruption_json_requires_a_nonzero_exit_and_complete_envelope() {
        assert!(is_interrupted_tool_result(
            r#"{"exit_code":130,"output":"partial\n[Command interrupted]"}"#
        ));
        for content in [
            r#"{"exit_code":0,"output":"[Command interrupted]"}"#,
            r#"{"output":"[Command interrupted]"}"#,
            r#"{"exit_code":130,"output":[]}"#,
            r#"{"exit_code":130,"output":"[Command interrupted]"} trailing"#,
            r#"{"exit_code":130,"output":bad}"#,
        ] {
            assert!(!is_interrupted_tool_result(content), "{content}");
        }
    }

    #[test]
    fn unfinished_detection_accepts_a_leading_envelope_with_trailing_text() {
        let cancelled = r#"{"error":"Tool execution cancelled.","status":"cancelled"}"#;
        assert!(is_unfinished_tool_result(
            &format!("{cancelled}\n[subdirectory hint]"),
            None
        ));
        assert!(!is_interrupted_tool_result(&format!(
            "{}\nhint",
            r#"{"exit_code":130,"output":"[Command interrupted]"}"#
        )));
        assert!(is_unfinished_tool_result(
            &format!(
                "{}\nhint",
                r#"{"exit_code":130,"output":"[Command interrupted]"}"#
            ),
            None
        ));
    }

    #[test]
    fn failure_status_timeout_and_effect_shapes_refuse() {
        for content in [
            r#"{"status":"cancelled"}"#,
            r#"{"status":"interrupted"}"#,
            r#"{"status":"timeout"}"#,
            r#"{"exit_code":124}"#,
            r#"{"timed_out":true}"#,
            r#"{"interrupted":true}"#,
            r#"{"outcome_uncertain":true}"#,
            r#" {"status":"timeout"}"#,
            r#"{"status":"timeout"} trailing text"#,
            "before\n[Tool execution cancelled — skipped]",
            "before\n[Orphan recovery: interrupted read-only tool did not complete.]",
            CANCELLED_SYNTHETIC_LINE,
            "cut output [... 42 chars. Full output could not be saved to sandbox.]",
        ] {
            assert!(is_unfinished_tool_result(content, None), "{content}");
        }
        assert!(!is_unfinished_tool_result(
            "wrapper\n{\"status\": \"timeout\"\n}",
            None
        ));
        assert!(is_unfinished_tool_result("unavailable", Some("unknown")));
        assert!(!is_unfinished_tool_result("unavailable", Some("none")));
    }

    #[test]
    fn lost_acknowledgements_and_unanswered_clarifications_refuse() {
        for content in [
            r#"{"code":"timeout_outcome_unknown"}"#,
            r#"{"code":"transport_outcome_unknown"}"#,
            r#"{"outcome":"cancelled"}"#,
            r#"{"outcome":"timed_out"}"#,
            r#"{"error":"MCP call interrupted: user sent a new message"}"#,
            r#"{"error":"MCP call failed: TimeoutError: deadline"}"#,
            r#"{"error":"MCP call failed: RuntimeError: MCP tools/call on 'files' was aborted by a reconnect teardown; verify its effect"}"#,
        ] {
            assert!(is_unfinished_tool_result(content, None), "{content}");
        }
        for content in [
            r#"{"code":"stale_element"}"#,
            r#"{"outcome":"submitted"}"#,
            r#"{"error":"MCP call failed: McpError: invalid params"}"#,
            r#"{"error":"MCP call failed: RuntimeError: MCP  was aborted by a  teardown;"}"#,
        ] {
            assert!(!is_unfinished_tool_result(content, None), "{content}");
        }
    }

    #[test]
    fn non_string_code_and_outcome_do_not_hide_a_real_status() {
        for content in [
            r#"{"code":[]}"#,
            r#"{"code":{}}"#,
            r#"{"outcome":[]}"#,
            r#"{"outcome":{}}"#,
        ] {
            assert!(!is_unfinished_tool_result(content, None));
            let envelope = &content[..content.len() - 1];
            assert!(is_unfinished_tool_result(
                &format!(r#"{envelope}, "status":"timeout"}}"#),
                None
            ));
        }
    }

    #[test]
    fn standalone_open_brace_scans_an_indented_envelope_without_invalid_slices() {
        let text = "<tool-result-metadata>\n  {\n  \"status\": \"timeout\",\n  \"output\": \"é🦀\"\n  }\n</tool-result-metadata>";
        assert!(is_unfinished_tool_result(text, None));
    }

    #[test]
    fn arbitrary_utf8_text_and_message_helpers_are_safe() {
        for text in [
            "",
            "\0",
            "é🦀\n東京\n",
            "{\"code\":[],\"outcome\":{},\"output\":\"é🦀\"}",
        ] {
            assert!(!is_unfinished_tool_result(text, Some("none")), "{text:?}");
            assert!(!is_interrupted_tool_result(text), "{text:?}");
        }
        let interrupted = "{\"exit_code\":-1,\"output\":\"é🦀\\n[EXECUTION INTERRUPTED]\"}";
        assert!(is_unfinished_tool_result(interrupted, None));
        assert!(is_interrupted_tool_result(interrupted));
        for separator in ['\r', '\u{2028}'] {
            assert!(is_unfinished_tool_result(
                &format!("é🦀{separator}[Command interrupted]"),
                None
            ));
            assert!(!is_unfinished_tool_result(
                &format!("é🦀{separator}完成🦀"),
                None
            ));
        }

        let message = Message::tool_result("c1", "terminal", CANCELLED_SYNTHETIC_LINE);
        assert!(is_unfinished_message_result(&message));
        let finished = Message::tool_result("c1", "terminal", "é🦀 complete");
        assert!(!is_unfinished_message_result(&finished));
    }
}
