//! Output formatting and central redaction helpers.

use std::io::Write;

use hermes_core::{HermesConfig, HermesResult, SecretScope};
use hermes_security::Redactor;
use serde::Serialize;
use serde_json::Value;

/// Command output writer with an optional structured-JSON mode.
pub(crate) struct Printer<'a> {
    output: &'a mut dyn Write,
    pub(crate) json: bool,
}

impl<'a> Printer<'a> {
    /// Create a printer over any synchronous writer.
    pub(crate) fn new(output: &'a mut dyn Write, json: bool) -> Self {
        Self { output, json }
    }

    /// Write a line of human-readable text.
    pub(crate) fn line(&mut self, text: &str) -> HermesResult<()> {
        self.output.write_all(text.as_bytes())?;
        self.output.write_all(b"\n")?;
        Ok(())
    }

    /// Write arbitrary text, adding only a missing trailing newline.
    pub(crate) fn text(&mut self, text: &str) -> HermesResult<()> {
        self.output.write_all(text.as_bytes())?;
        if !text.ends_with('\n') {
            self.output.write_all(b"\n")?;
        }
        Ok(())
    }

    /// Write a serializable value as pretty JSON.
    pub(crate) fn value<T: Serialize + ?Sized>(&mut self, value: &T) -> HermesResult<()> {
        serde_json::to_writer_pretty(&mut self.output, value)?;
        self.output.write_all(b"\n")?;
        Ok(())
    }
}

/// Convert configuration to JSON while preventing credentials from being printed.
pub(crate) fn redacted_config_value(
    config: &HermesConfig,
    secrets: &SecretScope,
) -> HermesResult<Value> {
    let mut value = serde_json::to_value(config)?;
    redact_value(&mut value, secrets, None);
    Ok(value)
}

/// Redact arbitrary JSON strings, sensitive object values, and URL userinfo.
pub(crate) fn redact_value(value: &mut Value, secrets: &SecretScope, key: Option<&str>) {
    if key.is_some_and(is_sensitive_key) {
        *value = Value::String("[REDACTED]".to_owned());
        return;
    }

    match value {
        Value::String(text) => {
            *text = redact_display_text(text, secrets);
        }
        Value::Array(items) => {
            for item in items {
                redact_value(item, secrets, None);
            }
        }
        Value::Object(map) => {
            for (child_key, child) in map {
                redact_value(child, secrets, Some(child_key));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Apply both profile-scoped and pattern-based secret redaction to display text.
pub(crate) fn redact_display_text(text: &str, secrets: &SecretScope) -> String {
    let redacted = Redactor::redact_text(text, Some(secrets));
    redact_url_userinfo(&redacted)
}

/// Determine whether a configuration key conventionally contains a secret.
pub(crate) fn is_sensitive_key(key: &str) -> bool {
    key.to_ascii_lowercase()
        .split('.')
        .any(is_sensitive_segment)
}

/// Determine whether one dot-separated key segment conventionally contains a secret.
fn is_sensitive_segment(segment: &str) -> bool {
    matches!(
        segment,
        "api_key"
            | "token"
            | "secret"
            | "password"
            | "authorization"
            | "credential"
            | "credentials"
            | "private_key"
            | "passphrase"
            | "cookie"
            | "api-key"
    ) || segment.ends_with("_api_key")
        || segment.ends_with("_token")
        || segment.ends_with("_secret")
        || segment.ends_with("_password")
        || segment.ends_with("_private_key")
        || segment.ends_with("_passphrase")
        || segment.ends_with("_cookie")
        || segment.ends_with("-api-key")
        || segment.ends_with("-token")
        || segment.ends_with("-secret")
        || segment.ends_with("-password")
}

/// Remove URL userinfo and sensitive query values without requiring a URL dependency.
pub(crate) fn redact_url_userinfo(text: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(offset) = text[cursor..].find("://") {
        let scheme_end = cursor + offset;
        let authority_start = scheme_end + 3;
        redacted.push_str(&text[cursor..authority_start]);

        let authority_end = text[authority_start..]
            .char_indices()
            .find_map(|(offset, ch)| {
                (ch == '/'
                    || ch == '?'
                    || ch == '#'
                    || ch.is_whitespace()
                    || ch == '"'
                    || ch == '\''
                    || ch == ')'
                    || ch == ']'
                    || ch == '>'
                    || ch == '}'
                    || ch == ','
                    || ch == ';'
                    || (ch == ':' && text[authority_start + offset..].starts_with("://")))
                .then_some(authority_start + offset)
            })
            .unwrap_or(text.len());

        let authority = &text[authority_start..authority_end];
        if let Some(at) = authority.rfind('@') {
            redacted.push_str("[REDACTED]");
            redacted.push_str(&authority[at..]);
        } else {
            redacted.push_str(authority);
        }
        cursor = authority_end;
    }
    redacted.push_str(&text[cursor..]);
    redact_sensitive_query(&redacted)
}

/// Redact query values whose keys indicate credentials.
fn redact_sensitive_query(text: &str) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(offset) = text[cursor..].find('?') {
        let query_start = cursor + offset;
        redacted.push_str(&text[cursor..query_start]);
        redacted.push('?');

        let value_start = query_start + 1;
        let query_end = text[value_start..]
            .char_indices()
            .find_map(|(offset, ch)| {
                (ch == '#'
                    || ch.is_whitespace()
                    || ch == '"'
                    || ch == '\''
                    || ch == ')'
                    || ch == ']'
                    || ch == '>'
                    || ch == '}'
                    || ch == ','
                    || ch == ';')
                    .then_some(value_start + offset)
            })
            .unwrap_or(text.len());

        let query = &text[value_start..query_end];
        let redacted_query = query
            .split('&')
            .map(redact_query_pair)
            .collect::<Vec<_>>()
            .join("&");
        redacted.push_str(&redacted_query);
        cursor = query_end;
    }
    redacted.push_str(&text[cursor..]);
    redacted
}

/// Redact one `&`-separated query pair, including pairs nested after a `?` in the value.
fn redact_query_pair(pair: &str) -> String {
    let Some((key, value)) = pair.split_once('=') else {
        return pair.to_owned();
    };
    if is_sensitive_key(key) || is_sensitive_key(key.rsplit('?').next().unwrap_or(key)) {
        return format!("{key}=[REDACTED]");
    }
    let Some((head, rest)) = value.split_once('?') else {
        return pair.to_owned();
    };
    let nested = rest
        .split('?')
        .map(|segment| match segment.split_once('=') {
            Some((nested_key, _)) if is_sensitive_key(nested_key) => {
                format!("{nested_key}=[REDACTED]")
            }
            _ => segment.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("?");
    format!("{key}={head}?{nested}")
}

#[cfg(test)]
mod tests {
    use super::{is_sensitive_key, redact_url_userinfo};

    #[test]
    fn redacts_all_urls_and_sensitive_queries() {
        let input = "ok https://ok.example and https://user:pass@db.example/p?api_key=RAW&keep=1#frag and http://:p2@x.io?token=T2";
        assert_eq!(
            redact_url_userinfo(input),
            "ok https://ok.example and https://[REDACTED]@db.example/p?api_key=[REDACTED]&keep=1#frag and http://[REDACTED]@x.io?token=[REDACTED]"
        );
    }

    #[test]
    fn preserves_query_delimiters() {
        assert_eq!(
            redact_url_userinfo("(\"https://u:p@h.io?secret=S\")"),
            "(\"https://[REDACTED]@h.io?secret=[REDACTED]\")"
        );
    }

    #[test]
    fn redacts_userinfo_behind_nested_scheme_separators() {
        assert_eq!(
            redact_url_userinfo("foo://bar://u:p@h"),
            "foo://bar://[REDACTED]@h"
        );
        assert_eq!(
            redact_url_userinfo("https://https://u:p@db.example"),
            "https://https://[REDACTED]@db.example"
        );
        assert_eq!(
            redact_url_userinfo("foo://://u:p@h"),
            "foo://://[REDACTED]@h"
        );
    }

    #[test]
    fn redacts_sensitive_pairs_nested_after_query_values() {
        assert_eq!(
            redact_url_userinfo("https://a.io?next=https://y.io?token=RAW&keep=1"),
            "https://a.io?next=https://y.io?token=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io?token=a?b"),
            "https://a.io?token=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io?foo?token=RAW"),
            "https://a.io?foo?token=[REDACTED]"
        );
    }

    #[test]
    fn detects_sensitive_dot_path_leaves() {
        assert!(is_sensitive_key("foo.token"));
        assert!(is_sensitive_key("tls.private_key"));
        assert!(is_sensitive_key("x.api-key"));
        assert!(!is_sensitive_key("foo.name"));
    }

    #[test]
    fn detects_sensitive_non_leaf_dot_segments() {
        assert!(is_sensitive_key("foo.credentials.raw"));
    }
}
