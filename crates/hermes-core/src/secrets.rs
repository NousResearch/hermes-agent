//! Profile-scoped `.env` secret store backed by `zeroize::Zeroizing`.
//!
//! Secrets are kept strictly per-profile and never mutated into global process
//! `std::env`, eliminating cross-profile secret leakage in multiplexed gateways.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use zeroize::Zeroizing;

use crate::error::{HermesError, HermesResult};

/// Scoped in-memory secret store synchronized with `<HERMES_HOME>/.env`.
#[derive(Debug, Clone)]
pub struct SecretScope {
    path: Option<PathBuf>,
    entries: BTreeMap<String, Zeroizing<String>>,
    fallback_process_env: bool,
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
        std::fs::write(&tmp, buf.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Replace every known secret value (length >= 6, longest-first) in `text` with `[REDACTED]`.
    pub fn redact(&self, text: &str) -> String {
        let mut vals: Vec<&str> = self
            .entries
            .values()
            .map(|v| v.as_str())
            .filter(|v| v.len() >= 6)
            .collect();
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
        return raw[1..raw.len() - 1]
            .replace("\\n", "\n")
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
    }
    raw.to_owned()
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
