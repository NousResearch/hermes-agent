//! Profile-scoped `.env` secret store backed by `zeroize::Zeroizing`.
//!
//! Secrets are kept strictly per-profile and never mutated into global process
//! `std::env`, eliminating cross-profile secret leakage in multiplexed gateways.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use zeroize::Zeroizing;

use crate::error::{HermesError, HermesResult};

/// Process-environment keys whose values are treated as secrets by
/// [`SecretScope::redact`] whenever the process-env fallback is active.
const KNOWN_ENV_SECRET_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "HERMES_API_KEY",
    "HERMES_GATEWAY_BEARER_TOKEN",
    "HERMES_WEBHOOK_SECRET",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "HERMES_PAIRING_SECRET",
    "TAVILY_API_KEY",
    "BRAVE_API_KEY",
    "ELEVENLABS_API_KEY",
    "FAL_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_BEARER_TOKEN",
    "DAYTONA_API_KEY",
    "VERCEL_TOKEN",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "MSGRAPH_ACCESS_TOKEN",
    "MSGRAPH_CLIENT_STATE",
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
];

/// Scoped in-memory secret store synchronized with `<HERMES_HOME>/.env`.
#[derive(Clone)]
pub struct SecretScope {
    path: Option<PathBuf>,
    entries: BTreeMap<String, Zeroizing<String>>,
    fallback_process_env: bool,
}

impl fmt::Debug for SecretScope {
    /// Debug-print only the backing path, key names, entry count, and fallback
    /// state — never cleartext secret values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretScope")
            .field("path", &self.path)
            .field("keys", &self.entries.keys().collect::<Vec<_>>())
            .field("count", &self.entries.len())
            .field("fallback_process_env", &self.fallback_process_env)
            .finish()
    }
}

impl Default for SecretScope {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl SecretScope {
    /// Create an empty, isolated in-memory secret scope (for tests or air-gapped sessions).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            entries: BTreeMap::new(),
            fallback_process_env: false,
        }
    }

    /// Load a profile-scoped `.env` file. When `fallback_process_env` is true, keys
    /// missing from `.env` fall back to the launching process environment (default profile).
    pub fn load(path: &Path, fallback_process_env: bool) -> HermesResult<Self> {
        let mut entries = BTreeMap::new();
        if path.exists() {
            let meta = std::fs::symlink_metadata(path)?;
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing symlink .env file: {}",
                    path.display()
                )));
            }
            let raw = Zeroizing::new(std::fs::read_to_string(path)?);
            for (line_no, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let stripped = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
                let Some((k, v)) = stripped.split_once('=') else {
                    return Err(HermesError::Config(format!(
                        "malformed .env entry at {}:{}",
                        path.display(),
                        line_no + 1
                    )));
                };
                let key = validate_env_key(k.trim())?;
                let val = unquote_env_value(v.trim());
                entries.insert(key, Zeroizing::new(val));
            }
        }
        Ok(Self {
            path: Some(path.to_path_buf()),
            entries,
            fallback_process_env,
        })
    }

    /// Retrieve a secret value wrapped in `Zeroizing<String>`.
    pub fn get(&self, key: &str) -> Option<Zeroizing<String>> {
        if let Some(val) = self.entries.get(key)
            && !val.is_empty()
        {
            return Some(val.clone());
        }
        if self.fallback_process_env
            && let Ok(val) = std::env::var(key)
            && !val.is_empty()
        {
            return Some(Zeroizing::new(val));
        }
        None
    }

    /// Insert or update a secret value in memory.
    pub fn set(&mut self, key: &str, value: impl Into<String>) -> HermesResult<()> {
        let key = validate_env_key(key)?;
        let value = value.into();
        if value.contains('\0') {
            return Err(HermesError::Validation(format!(
                "secret value for '{key}' must not contain NUL bytes"
            )));
        }
        self.entries.insert(key, Zeroizing::new(value));
        Ok(())
    }

    /// Remove a secret key from memory.
    pub fn remove(&mut self, key: &str) -> bool {
        self.entries.remove(key).is_some()
    }

    /// List configured secret key names (never values).
    pub fn keys(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Persist all entries atomically to the owning `.env` file with `0600` permissions.
    ///
    /// The temporary file is created directly with owner-only `0600` permissions
    /// (via [`std::fs::OpenOptions::create_new`] plus `mode(0o600)` on Unix) before
    /// any secret bytes are written, eliminating the `0644 -> 0600` umask race of
    /// create-then-chmod, and then renamed over the `.env` path.
    pub fn save_atomic(&self) -> HermesResult<()> {
        let Some(path) = &self.path else {
            return Err(HermesError::Config(
                "in-memory SecretScope has no file path".to_owned(),
            ));
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::paths::ensure_private_dir(parent)?;
        }
        let mut buf = Zeroizing::new(String::new());
        for (k, v) in &self.entries {
            buf.push_str(k);
            buf.push('=');
            buf.push_str(&quote_env_value(v));
            buf.push('\n');
        }
        let tmp = path.with_extension(format!("env.tmp.{}", uuid::Uuid::new_v4()));
        crate::paths::write_private_new(&tmp, buf.as_bytes())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Replace every known secret value (length >= 6, longest-first) in `text` with `[REDACTED]`.
    ///
    /// When this scope was loaded with `fallback_process_env`, the current values of
    /// well-known environment secret keys (provider and gateway API keys, webhook
    /// secrets, search API keys) are redacted as well, since the fallback could
    /// resolve them for callers.
    pub fn redact(&self, text: &str) -> String {
        let mut vals: Vec<&str> = self
            .entries
            .values()
            .map(|v| v.as_str())
            .filter(|v| v.len() >= 6)
            .collect();
        let env_vals: Vec<String> = if self.fallback_process_env {
            KNOWN_ENV_SECRET_KEYS
                .iter()
                .filter_map(|key| std::env::var(key).ok())
                .filter(|val| val.len() >= 6)
                .collect()
        } else {
            Vec::new()
        };
        vals.extend(env_vals.iter().map(String::as_str));
        vals.sort_by_key(|v| std::cmp::Reverse(v.len()));
        let mut out = text.to_owned();
        for val in vals {
            out = out.replace(val, "[REDACTED]");
        }
        out
    }
}

fn validate_env_key(raw: &str) -> HermesResult<String> {
    if raw.is_empty() || raw.len() > 128 {
        return Err(HermesError::Validation(format!(
            "invalid secret key '{raw}'"
        )));
    }
    let mut chars = raw.bytes();
    let Some(first) = chars.next() else {
        return Err(HermesError::Validation("empty secret key".to_owned()));
    };
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !chars.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(HermesError::Validation(format!(
            "secret key '{raw}' must match [A-Za-z_][A-Za-z0-9_]*"
        )));
    }
    Ok(raw.to_owned())
}

fn unquote_env_value(raw: &str) -> String {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        return unescape_env_value(&raw[1..raw.len() - 1]);
    }
    raw.to_owned()
}

/// Unescape a quoted `.env` value in a single left-to-right character pass.
///
/// Recognized sequences: `\\` -> `\`, `\n` -> newline, `\r` -> CR, `\t` -> tab,
/// `\"` -> `"`. Any other sequence is preserved verbatim. A single pass means a
/// literal `\\n` (escaped backslash followed by `n`) correctly yields the two
/// characters `\n` instead of an escaped-backslash-plus-newline.
fn unescape_env_value(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') | None => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('"') => out.push('"'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

fn quote_env_value(raw: &str) -> String {
    if raw.contains([' ', '\t', '\n', '#', '"', '\'', '$']) {
        let escaped = raw
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n");
        format!("\"{escaped}\"")
    } else {
        raw.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::KNOWN_ENV_SECRET_KEYS;

    #[test]
    fn phase_two_environment_secret_keys_are_registered() {
        for key in [
            "ELEVENLABS_API_KEY",
            "FAL_KEY",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_BEARER_TOKEN",
            "DAYTONA_API_KEY",
            "VERCEL_TOKEN",
            "WHATSAPP_ACCESS_TOKEN",
            "WHATSAPP_APP_SECRET",
            "WHATSAPP_VERIFY_TOKEN",
            "MSGRAPH_ACCESS_TOKEN",
            "MSGRAPH_CLIENT_STATE",
            "TELEGRAM_BOT_TOKEN",
            "DISCORD_BOT_TOKEN",
            "SLACK_BOT_TOKEN",
        ] {
            assert!(KNOWN_ENV_SECRET_KEYS.contains(&key), "missing {key}");
        }
    }
}
