//! Per-tool approval policy: ordered `approvals.tools` resolution, canonical
//! invocation digests, and redacted model-facing display helpers.
//!
//! Policy keys are exact tool names or `fnmatch` globs. Exact keys win over
//! every glob; overlapping globs resolve in declaration order. Callers pass
//! already-normalized keys (trimmed and lowercased) and a tool name that this
//! module normalizes before matching.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use hermes_core::SecretScope;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::redact::Redactor;

pub use hermes_core::config::ToolVerb;

/// Maximum number of Unicode scalar values shown in an invocation preview.
const DISPLAY_ARGS_CHARS: usize = 600;

/// Case-sensitive `fnmatch` matching for already-lowercased names and patterns.
///
/// Supports `*`, `?`, `[seq]`, and `[!seq]` character classes over Unicode
/// scalar values. Only a leading `!` negates a class; a leading `^` is a
/// literal character, matching Python's `fnmatch.fnmatchcase`. An unclosed `[`
/// is matched literally. The matcher is iterative with a single star
/// backtrack point, so it never recurses, never panics, and runs in
/// `O(name × pattern)` time in the worst case.
pub fn fnmatch_case(name: &str, pattern: &str) -> bool {
    let text: Vec<char> = name.chars().collect();
    let pattern: Vec<char> = pattern.chars().collect();
    let mut text_index = 0;
    let mut pattern_index = 0;
    let mut star_pattern: Option<usize> = None;
    let mut star_text = 0;

    while text_index < text.len() {
        let mut matched = false;
        if let Some(&pattern_char) = pattern.get(pattern_index) {
            match pattern_char {
                '*' => {
                    star_pattern = Some(pattern_index);
                    star_text = text_index;
                    pattern_index += 1;
                    continue;
                }
                '?' => {
                    matched = true;
                    pattern_index += 1;
                }
                '[' => {
                    if let Some((class_matched, next_index)) =
                        match_class(text[text_index], &pattern, pattern_index)
                    {
                        matched = class_matched;
                        pattern_index = next_index;
                    } else {
                        matched = pattern_char == text[text_index];
                        pattern_index += 1;
                    }
                }
                literal => {
                    matched = literal == text[text_index];
                    pattern_index += 1;
                }
            }
        }

        if matched {
            text_index += 1;
            continue;
        }

        if let Some(star_index) = star_pattern {
            star_text += 1;
            text_index = star_text;
            pattern_index = star_index + 1;
        } else {
            return false;
        }
    }

    while pattern
        .get(pattern_index)
        .is_some_and(|value| *value == '*')
    {
        pattern_index += 1;
    }
    pattern_index == pattern.len()
}

/// Match one character against the class starting at `start`, returning the
/// class verdict and the pattern index just past the closing `]`.
///
/// Returns `None` when the class has no closing bracket, so the caller can
/// treat the opening `[` literally.
fn match_class(ch: char, pattern: &[char], start: usize) -> Option<(bool, usize)> {
    let mut index = start.checked_add(1)?;
    let negated = pattern.get(index).is_some_and(|value| *value == '!');
    if negated {
        index += 1;
    }

    let class_start = index;
    if pattern.get(index) == Some(&']') {
        index += 1;
    }
    while pattern.get(index).is_some_and(|value| *value != ']') {
        index += 1;
    }
    if index >= pattern.len() {
        return None;
    }

    let class = pattern.get(class_start..index)?;
    let mut matched = false;
    let mut position = 0;
    while position < class.len() {
        let first = class[position];
        if position + 2 < class.len() && class[position + 1] == '-' {
            let last = class[position + 2];
            if first <= ch && ch <= last {
                matched = true;
            }
            position += 3;
        } else {
            if first == ch {
                matched = true;
            }
            position += 1;
        }
    }

    Some((if negated { !matched } else { matched }, index + 1))
}

/// Resolve the configured verb for `tool_name`.
///
/// The name and keys are trimmed and lowercased defensively. An exact key
/// always beats globs, regardless of declaration order; otherwise the first
/// matching glob wins.
pub fn resolve_tool_policy(policy: &[(String, ToolVerb)], tool_name: &str) -> Option<ToolVerb> {
    let name = tool_name.trim().to_lowercase();
    if let Some((_, verb)) = policy
        .iter()
        .find(|(key, _)| key.trim().to_lowercase() == name)
    {
        return Some(*verb);
    }
    policy
        .iter()
        .find(|(key, _)| fnmatch_case(&name, &key.trim().to_lowercase()))
        .map(|(_, verb)| *verb)
}

/// Canonicalize JSON object keys recursively, preserving array order.
fn canonical_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .map(|(key, value)| (key.as_str(), canonical_json(value)))
                .collect();
            let mut object = serde_json::Map::new();
            for (key, value) in sorted {
                object.insert(key.to_owned(), value);
            }
            Value::Object(object)
        }
        Value::Array(values) => Value::Array(values.iter().map(canonical_json).collect()),
        other => other.clone(),
    }
}

/// Redact every string leaf and object key in a JSON value.
///
/// Object keys are re-emitted in sorted order, matching the canonical display
/// shape. Redacted keys that collide overwrite each other, which is acceptable
/// because this value is only used for display, never for policy decisions or
/// digests.
fn redact_json_value(value: Value, secrets: Option<&SecretScope>) -> Value {
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(&text, secrets)),
        Value::Array(values) => Value::Array(
            values
                .into_iter()
                .map(|value| redact_json_value(value, secrets))
                .collect(),
        ),
        Value::Object(object) => {
            let mut redacted = BTreeMap::new();
            for (key, value) in object {
                redacted.insert(
                    Redactor::redact_text(&key, secrets),
                    redact_json_value(value, secrets),
                );
            }
            Value::Object(redacted.into_iter().collect())
        }
        other => other,
    }
}

/// Digest of one exact tool invocation.
///
/// The tool name is trimmed and lowercased, object keys are canonicalized
/// recursively, the envelope is serialized deterministically, and the first 16
/// lowercase hex characters of the SHA-256 digest are returned.
pub fn invocation_digest(tool_name: &str, args: &Value) -> String {
    let normalized = tool_name.trim().to_lowercase();
    let mut envelope = serde_json::Map::new();
    envelope.insert("args".to_owned(), canonical_json(args));
    envelope.insert("tool".to_owned(), Value::String(normalized));
    let serialized = serde_json::to_string(&Value::Object(envelope)).unwrap_or_default();
    let digest = hex::encode(Sha256::digest(serialized.as_bytes()));
    digest.chars().take(16).collect()
}

/// Redacted, bounded preview of an exact invocation.
///
/// Structured string leaves and object keys are redacted before serialization,
/// then the serialized JSON text is redacted again so credential shapes that
/// span multiple structured values are caught. The complete redacted
/// serialization is truncated to 600 Unicode scalar values only when necessary,
/// so a secret that straddles the boundary is never cut into an unmasked
/// fragment.
pub fn display_invocation(tool_name: &str, args: &Value, secrets: Option<&SecretScope>) -> String {
    let canonical = canonical_json(args);
    let redacted_value = redact_json_value(canonical, secrets);
    let serialized = match serde_json::to_string(&redacted_value) {
        Ok(serialized) => serialized,
        Err(_) => "null".to_owned(),
    };
    let redacted = Redactor::redact_text(&serialized, secrets);
    let total_chars = redacted.chars().count();
    let shown = if total_chars > DISPLAY_ARGS_CHARS {
        let mut truncated: String = redacted.chars().take(DISPLAY_ARGS_CHARS).collect();
        let _ = write!(truncated, "… ({total_chars} chars)");
        truncated
    } else {
        redacted
    };
    format!("{tool_name} {shown}")
}

/// Generic model-facing message for an unevaluable per-tool policy.
///
/// The concrete configuration value or error text is intentionally omitted.
pub fn unavailable_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: '{tool_name}' was not run because the per-tool approval policy (approvals.tools in config.yaml) could not be evaluated; call blocked. Do NOT retry; ask the user to check the policy."
    )
}

/// Model-facing message for an explicit `deny` rule.
pub fn deny_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: the '{tool_name}' tool is set to 'deny' in approvals.tools and cannot be used, not even in yolo mode. Do NOT retry this tool."
    )
}

/// Model-facing message for an explicit `ask` rule with no human present.
pub fn no_human_message(tool_name: &str) -> String {
    format!(
        "BLOCKED: '{tool_name}' is set to 'ask' in approvals.tools and no user is present to approve it. Do NOT retry; report that it needs the user's approval."
    )
}

/// Session approval key binding one exact invocation.
pub fn policy_pattern_key(tool_name: &str, args: &Value) -> String {
    let normalized = tool_name.trim().to_lowercase();
    format!(
        "tool_policy:{normalized}:{}",
        invocation_digest(&normalized, args)
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn policy(entries: &[(&str, ToolVerb)]) -> Vec<(String, ToolVerb)> {
        entries
            .iter()
            .map(|(key, verb)| ((*key).to_owned(), *verb))
            .collect()
    }

    #[test]
    fn fnmatch_supports_wildcards_classes_and_ranges() {
        assert!(fnmatch_case("terminal", "terminal"));
        assert!(!fnmatch_case("terminal", "Terminal"));
        assert!(fnmatch_case("mcp__gmail__send", "mcp_*"));
        assert!(fnmatch_case("a", "*"));
        assert!(fnmatch_case("", "*"));
        assert!(!fnmatch_case("", "?"));
        assert!(fnmatch_case("abc", "a?c"));
        assert!(!fnmatch_case("ac", "a?c"));
        assert!(fnmatch_case("a\nb", "a*b"));

        assert!(fnmatch_case("b", "[abc]"));
        assert!(!fnmatch_case("d", "[abc]"));
        assert!(!fnmatch_case("b", "[!abc]"));
        assert!(fnmatch_case("d", "[!abc]"));
        assert!(fnmatch_case("^", "[^abc]"));
        assert!(fnmatch_case("b", "[^abc]"));
        assert!(!fnmatch_case("d", "[^abc]"));
        assert!(fnmatch_case("^]", "[^]]"));
        assert!(!fnmatch_case("a]", "[^]]"));
        assert!(fnmatch_case("^a]", "[^]a]"));
        assert!(!fnmatch_case("aa]", "[^]a]"));
        assert!(fnmatch_case("m", "[a-z]"));
        assert!(!fnmatch_case("M", "[a-z]"));

        assert!(fnmatch_case("]", "[]]"));
        assert!(fnmatch_case("a", "[]a]"));
        assert!(fnmatch_case("[", "["));
        assert!(fnmatch_case("[abc", "[abc"));
        assert!(!fnmatch_case("xabc", "[abc"));
        assert!(fnmatch_case("日本語", "日?語"));
    }

    #[test]
    fn fnmatch_handles_pathological_patterns_without_panicking() {
        let pattern = "*a".repeat(2_000);
        let candidate = "a".repeat(2_000) + "b";
        assert!(!fnmatch_case(&candidate, &pattern));

        for pattern in ["[", "[!", "[^", "[]", "[!]", "[a-", "[z-a]", "[--]"] {
            let _ = fnmatch_case("anything", pattern);
        }

        let unclosed = "[".repeat(1_000);
        assert!(!fnmatch_case("x", &unclosed));
        assert!(fnmatch_case("日本語", "*"));
    }

    #[test]
    fn resolve_exact_beats_globs_and_is_case_insensitive() {
        let rules = policy(&[
            ("*", ToolVerb::Deny),
            ("mcp_*", ToolVerb::Ask),
            ("terminal", ToolVerb::Allow),
        ]);
        assert_eq!(
            resolve_tool_policy(&rules, "  TeRmInAl  "),
            Some(ToolVerb::Allow)
        );
        assert_eq!(
            resolve_tool_policy(&rules, "mcp_mail"),
            Some(ToolVerb::Deny)
        );
        assert_eq!(resolve_tool_policy(&rules, "browser"), Some(ToolVerb::Deny));

        let ordered = policy(&[("mcp_*", ToolVerb::Ask), ("*", ToolVerb::Deny)]);
        assert_eq!(
            resolve_tool_policy(&ordered, "mcp_mail"),
            Some(ToolVerb::Ask)
        );

        let mixed_key_policy = policy(&[("*", ToolVerb::Deny), ("TeRmInAl", ToolVerb::Ask)]);
        assert_eq!(
            resolve_tool_policy(&mixed_key_policy, "terminal"),
            Some(ToolVerb::Ask)
        );
    }

    #[test]
    fn resolve_globs_follow_declaration_order_and_support_classes() {
        let policy = policy(&[
            ("mcp_*", ToolVerb::Ask),
            ("mcp_admin_*", ToolVerb::Deny),
            ("tool_[abc]", ToolVerb::Allow),
            ("tool_[!abc]", ToolVerb::Deny),
            ("range_[a-z]", ToolVerb::Ask),
            ("literal_[", ToolVerb::Allow),
            ("job_?", ToolVerb::Allow),
        ]);
        assert_eq!(
            resolve_tool_policy(&policy, "mcp_admin_mail"),
            Some(ToolVerb::Ask)
        );
        assert_eq!(
            resolve_tool_policy(&policy, "tool_a"),
            Some(ToolVerb::Allow)
        );
        assert_eq!(resolve_tool_policy(&policy, "tool_d"), Some(ToolVerb::Deny));
        assert_eq!(resolve_tool_policy(&policy, "range_m"), Some(ToolVerb::Ask));
        assert_eq!(
            resolve_tool_policy(&policy, "literal_["),
            Some(ToolVerb::Allow)
        );
        assert_eq!(resolve_tool_policy(&policy, "job_7"), Some(ToolVerb::Allow));
        assert_eq!(resolve_tool_policy(&policy, "none"), None);
    }

    #[test]
    fn invocation_digest_is_canonical_and_input_sensitive() {
        let left = json!({"z": 1, "a": {"y": 2, "x": 3}});
        let right = json!({"a": {"x": 3, "y": 2}, "z": 1});
        assert_eq!(
            invocation_digest("terminal", &left),
            invocation_digest("terminal", &right)
        );
        assert_ne!(
            invocation_digest("terminal", &left),
            invocation_digest("browser", &left)
        );
        assert_ne!(
            invocation_digest("terminal", &left),
            invocation_digest("terminal", &json!({"z": 2}))
        );
        assert_eq!(
            invocation_digest("terminal", &left),
            invocation_digest("  TeRmInAl  ", &left)
        );
        assert_ne!(
            invocation_digest("tool", &json!([1, 2])),
            invocation_digest("tool", &json!([2, 1]))
        );

        let digest = invocation_digest("terminal", &left);
        assert_eq!(digest.len(), 16);
        assert!(
            digest
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase())
        );
    }

    #[test]
    fn display_invocation_redacts_credential_shapes_before_truncation() {
        let secret = ["sk-", "test", "0123456789", "abcdefghijklmnop"].concat();
        let args = json!({"api": secret.clone(), "nested": {"token": secret.clone()}});
        let shown = display_invocation("terminal", &args, None);
        assert!(shown.starts_with("terminal "));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains("abcdefghijklmnop"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
    }

    #[test]
    fn display_invocation_redacts_scoped_secret_with_json_special_characters() {
        let mut secrets = SecretScope::in_memory();
        let secret = "p@ss\"word\\next\nline".to_owned();
        secrets.set("note", secret.clone()).unwrap();
        let escaped = serde_json::to_string(&secret).unwrap();
        assert!(!escaped.contains('\n'));

        let args = json!({
            "note": secret.clone(),
            "nested": [{"note": secret.clone()}],
        });
        let shown = display_invocation("terminal", &args, Some(&secrets));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains(&escaped), "{shown}");
        assert!(!shown.contains("p@ss"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");

        let mut keyed = serde_json::Map::new();
        keyed.insert(secret.clone(), json!("benign-value"));
        let keyed_shown = display_invocation("tool", &Value::Object(keyed), Some(&secrets));
        assert!(!keyed_shown.contains(&secret), "{keyed_shown}");
        assert!(!keyed_shown.contains(&escaped), "{keyed_shown}");
    }

    #[test]
    fn display_invocation_redacts_scoped_secret_straddling_boundary() {
        let mut secrets = SecretScope::in_memory();
        let secret = ["boundary", "_", "value", "_", "1234567890"].concat();
        secrets.set("SYNTHETIC_VALUE", secret.clone()).unwrap();

        // The 600-character cut lands 17 characters into the redacted value.
        let args = json!({
            "a": "x".repeat(570),
            "b": format!("{secret}{}", "y".repeat(80)),
        });
        let shown = display_invocation("terminal", &args, Some(&secrets));
        assert!(!shown.contains(&secret), "{shown}");
        assert!(!shown.contains("boundary_value"), "{shown}");
        assert!(!shown.contains("_value_"), "{shown}");
        assert!(shown.contains("[REDACTED]"), "{shown}");
        assert!(shown.ends_with("… (675 chars)"), "{shown}");
    }

    #[test]
    fn display_invocation_truncates_multibyte_text_by_characters() {
        let args = json!({"text": "é".repeat(700)});
        let shown = display_invocation("tool", &args, None);
        assert!(!shown.contains('\u{FFFD}'), "{shown}");
        assert!(shown.ends_with("chars)"), "{shown}");
        assert!(shown.chars().count() < 700, "{shown}");
    }

    #[test]
    fn policy_pattern_key_binds_the_tool_and_exact_arguments() {
        let args = json!({"to": "alice"});
        let key = policy_pattern_key("send_message", &args);
        assert_eq!(
            key,
            format!(
                "tool_policy:send_message:{}",
                invocation_digest("send_message", &args)
            )
        );
        assert_ne!(
            key,
            policy_pattern_key("send_message", &json!({"to": "bob"}))
        );
        assert_eq!(key, policy_pattern_key("  SeNd_MeSsAgE  ", &args));
    }

    #[test]
    fn message_helpers_are_generic_and_do_not_leak_policy_details() {
        let messages = [
            unavailable_message("terminal"),
            deny_message("terminal"),
            no_human_message("terminal"),
        ];
        for message in &messages {
            assert_ne!(message, "");
            assert!(!message.contains("maybe"), "{message}");
            assert!(!message.contains("EIO"), "{message}");
            assert!(!message.contains("raw-config-value"), "{message}");
        }
        assert!(messages[0].contains("could not be evaluated"));
        assert!(messages[1].contains("deny"));
        assert!(messages[1].contains("yolo"));
        assert!(!messages[1].contains("--yolo"));
        assert!(!messages[1].contains("approvals.mode: off"));
        assert!(messages[2].contains("ask"));
        assert!(messages[2].contains("no user"));
    }
}
