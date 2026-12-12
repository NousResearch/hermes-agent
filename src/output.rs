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
fn is_sensitive_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    matches!(
        key.as_str(),
        "api_key"
            | "token"
            | "secret"
            | "password"
            | "authorization"
            | "credential"
            | "credentials"
    ) || key.ends_with("_api_key")
        || key.ends_with("_token")
        || key.ends_with("_secret")
        || key.ends_with("_password")
}

/// Remove URL userinfo and sensitive query values without requiring a URL dependency.
fn redact_url_userinfo(text: &str) -> String {
    let Some(scheme_end) = text.find("://") else {
        return text.to_owned();
    };
    let authority_start = scheme_end + 3;
    let authority_end = text[authority_start..]
        .find(['/', '?', '#'])
        .map_or(text.len(), |offset| authority_start + offset);
    let authority = &text[authority_start..authority_end];
    let Some(at) = authority.rfind('@') else {
        return redact_sensitive_query(text);
    };

    let mut redacted = String::with_capacity(text.len());
    redacted.push_str(&text[..authority_start]);
    redacted.push_str("[REDACTED]@");
    redacted.push_str(&authority[at + 1..]);
    redacted.push_str(&text[authority_end..]);
    redact_sensitive_query(&redacted)
}

/// Redact query values whose keys indicate credentials.
fn redact_sensitive_query(text: &str) -> String {
    let Some(query_start) = text.find('?') else {
        return text.to_owned();
    };
    let fragment_start = text[query_start..]
        .find('#')
        .map_or(text.len(), |offset| query_start + offset);
    let query = &text[query_start + 1..fragment_start];
    let redacted_query = query
        .split('&')
        .map(|pair| {
            let Some((key, _)) = pair.split_once('=') else {
                return pair.to_owned();
            };
            if is_sensitive_key(key) {
                format!("{key}=[REDACTED]")
            } else {
                pair.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("&");
    format!(
        "{}?{}{}",
        &text[..query_start],
        redacted_query,
        &text[fragment_start..]
    )
}
