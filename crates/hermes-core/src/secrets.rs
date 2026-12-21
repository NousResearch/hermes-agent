//! Profile-scoped `.env` secret store backed by `zeroize::Zeroizing`.
//!
//! Secrets are kept strictly per-profile and never mutated into global process
//! `std::env`, eliminating cross-profile secret leakage in multiplexed gateways.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak,
};

use zeroize::Zeroizing;

use crate::error::{HermesError, HermesResult};

const SECRET_REVISION_PREFIX: &str = "# hermes-secret-revision-v1:";

/// Process-environment keys whose values are treated as secrets by
/// [`SecretScope::redact`] whenever the process-env fallback is active.
const KNOWN_ENV_SECRET_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "HINDSIGHT_LLM_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "FIREWORKS_API_KEY",
    "DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "MINIMAX_API_KEY",
    "ZAI_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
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
    "SLACK_APP_TOKEN",
    "HERMES_MCP_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
];

/// Return whether `key` names a process-environment secret understood by the
/// built-in secret redactor. Comparisons are ASCII case-insensitive.
#[must_use]
pub fn is_known_env_secret_key(key: &str) -> bool {
    KNOWN_ENV_SECRET_KEYS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(key))
}

/// Environment keys that can be supplied by an owner-readable `<KEY>_FILE`
/// mount rather than a literal secret environment variable.
pub const FILE_BACKED_ENV_KEYS: &[&str] = &[
    "HERMES_GATEWAY_BEARER_TOKEN",
    "HERMES_PAIRING_SECRET",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "FIREWORKS_API_KEY",
    "DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "MINIMAX_API_KEY",
    "ZAI_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
    "HERMES_MCP_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "MSGRAPH_CLIENT_STATE",
];

const MAX_SECRET_FILE_BYTES: u64 = 64 * 1024;
const MAX_ENV_FILE_BYTES: u64 = 1024 * 1024;

/// Scoped in-memory secret store synchronized with `<HERMES_HOME>/.env`.
#[derive(Clone)]
pub struct SecretScope {
    path: Option<PathBuf>,
    entries: BTreeMap<String, Zeroizing<String>>,
    file_entries: BTreeMap<String, Zeroizing<String>>,
    revisions: BTreeMap<String, u64>,
    fallback_process_env: bool,
}

#[allow(clippy::missing_fields_in_debug)]
impl fmt::Debug for SecretScope {
    /// Debug-print only the backing path, key names, entry count, and fallback
    /// state — never cleartext secret values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys = self.keys();
        f.debug_struct("SecretScope")
            .field("path", &self.path)
            .field("keys", &keys)
            .field("count", &keys.len())
            .field("revisions", &self.revisions)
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
            file_entries: BTreeMap::new(),
            revisions: BTreeMap::new(),
            fallback_process_env: false,
        }
    }

    /// Load a profile-scoped `.env` file. When `fallback_process_env` is true, keys
    /// missing from `.env` fall back to the launching process environment (default profile)
    /// and `<KEY>_FILE` mounts from the process environment are loaded into this scope.
    pub fn load(path: &Path, fallback_process_env: bool) -> HermesResult<Self> {
        Self::load_with_file_env(path, fallback_process_env, |key| std::env::var_os(key))
    }

    /// Load, mutate, and optionally persist a file-backed scope while holding
    /// both the in-process path mutex and the OS advisory lock on `<path>.lock`.
    ///
    /// `mutate` returns whether the scope should be saved and the caller-visible
    /// value. The lock remains held across loading, mutation, and the atomic
    /// write, so concurrent writers cannot interleave reads and saves.
    pub fn mutate_locked<T>(
        path: &Path,
        fallback_process_env: bool,
        mutate: impl FnOnce(&mut SecretScope) -> HermesResult<(bool, T)>,
    ) -> HermesResult<T> {
        let process_lock = file_mutation_lock(path);
        let _file_guard = acquire_file_mutation_lock(process_lock.as_ref(), path)?;
        let mut scope = Self::load(path, fallback_process_env)?;
        let (should_save, value) = mutate(&mut scope)?;
        if should_save {
            scope.save_atomic()?;
        }
        Ok(value)
    }

    fn load_with_file_env<F>(
        path: &Path,
        fallback_process_env: bool,
        file_env: F,
    ) -> HermesResult<Self>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        reject_symlink_path_or_parent(path)?;
        let lexical_path = lexically_normalize(path);
        reject_symlink_path_or_parent(&lexical_path)?;
        let normalized_path = canonical_lock_key(path);
        reject_symlink_path_or_parent(&normalized_path)?;
        #[cfg(unix)]
        let allow_insecure_env_perms =
            file_env("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
        let mut entries = BTreeMap::new();
        let mut revisions = BTreeMap::new();
        match std::fs::symlink_metadata(&normalized_path) {
            Ok(lmeta) => {
                if lmeta.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink .env file: {}",
                        normalized_path.display()
                    )));
                }
                if !lmeta.is_file() {
                    return Err(HermesError::Security(format!(
                        ".env is not a regular file: {}",
                        normalized_path.display()
                    )));
                }
                let file = open_env_file(&normalized_path)?;
                let meta = file.metadata()?;
                if !meta.is_file() {
                    return Err(HermesError::Security(format!(
                        ".env is not a regular file: {}",
                        normalized_path.display()
                    )));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;

                    if (meta.dev(), meta.ino()) != (lmeta.dev(), lmeta.ino()) {
                        return Err(HermesError::Security(format!(
                            ".env changed while it was being opened: {}",
                            normalized_path.display()
                        )));
                    }
                    let mode = meta.mode() & 0o777;
                    if mode & 0o077 != 0 && !allow_insecure_env_perms {
                        return Err(HermesError::Security(format!(
                            ".env permissions are too open (mode {mode:o}); use 0600 or set HERMES_ALLOW_INSECURE_ENV_PERMS=1: {}",
                            normalized_path.display()
                        )));
                    }
                }
                let mut bytes = Zeroizing::new(Vec::new());
                (&file)
                    .take(MAX_ENV_FILE_BYTES + 1)
                    .read_to_end(&mut bytes)?;
                if (bytes.len() as u64) > MAX_ENV_FILE_BYTES {
                    return Err(HermesError::Security(format!(
                        ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit: {}",
                        normalized_path.display()
                    )));
                }
                let raw = Zeroizing::new(String::from_utf8(std::mem::take(&mut *bytes)).map_err(
                    |_| {
                        HermesError::Validation(format!(
                            ".env must contain valid UTF-8: {}",
                            normalized_path.display()
                        ))
                    },
                )?);
                for (line_no, line) in raw.lines().enumerate() {
                    let trimmed = line.trim();
                    if let Some(encoded) = trimmed.strip_prefix(SECRET_REVISION_PREFIX) {
                        let Some((name, raw_revision)) = encoded.split_once('=') else {
                            return Err(HermesError::Config(format!(
                                "malformed secret revision at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            )));
                        };
                        let key = validate_env_key(name)?;
                        let revision = raw_revision.parse::<u64>().map_err(|_| {
                            HermesError::Config(format!(
                                "invalid secret revision for '{key}' at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            ))
                        })?;
                        if revisions.insert(key.clone(), revision).is_some() {
                            return Err(HermesError::Config(format!(
                                "duplicate secret revision for '{key}' at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            )));
                        }
                        continue;
                    }
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    let stripped = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
                    let Some((k, v)) = stripped.split_once('=') else {
                        return Err(HermesError::Config(format!(
                            "malformed .env entry at {}:{}",
                            normalized_path.display(),
                            line_no + 1
                        )));
                    };
                    let key = validate_env_key(k.trim())?;
                    let val = unquote_env_value(v.trim());
                    entries.insert(key, Zeroizing::new(val));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let mut scope = Self {
            path: Some(normalized_path),
            entries,
            file_entries: BTreeMap::new(),
            revisions,
            fallback_process_env,
        };
        if fallback_process_env {
            scope.load_file_secrets_with(&file_env)?;
        }
        scope.validate_telegram_chat_allowlist()?;
        Ok(scope)
    }

    /// Whether this scope is permitted to read fallback secrets and `<KEY>_FILE`
    /// mounts from the launching process environment (true only for the default profile).
    #[must_use]
    pub const fn allows_process_env_fallback(&self) -> bool {
        self.fallback_process_env
    }

    /// Load configured Kubernetes-style `<KEY>_FILE` mounts into this scope.
    /// File contents replace literal values and trailing CR/LF bytes are removed;
    /// whitespace inside the secret itself is preserved. A malformed or unreadable
    /// configured file is an error rather than an empty credential fallback.
    pub fn load_file_secrets(&mut self) -> HermesResult<()> {
        self.load_file_secrets_with(|key| std::env::var_os(key))
    }

    fn load_file_secrets_with<F>(&mut self, file_env: F) -> HermesResult<()>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        #[cfg(unix)]
        let allow_insecure_env_perms =
            file_env("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
        #[cfg(not(unix))]
        let allow_insecure_env_perms = false;
        for key in FILE_BACKED_ENV_KEYS {
            let file_key = format!("{key}_FILE");
            let Some(path) = file_env(&file_key) else {
                continue;
            };
            let value =
                read_secret_file_with_permissions(Path::new(&path), key, allow_insecure_env_perms)?;
            self.file_entries.insert((*key).to_owned(), value);
        }
        Ok(())
    }

    fn validate_stored_telegram_chat_allowlist(&self) -> HermesResult<()> {
        const KEY: &str = "TELEGRAM_ALLOWED_CHATS";
        if let Some(value) = self.entries.get(KEY)
            && telegram_chat_list_is_empty(value.as_str())
        {
            return Err(HermesError::Config(format!(
                "{KEY} must contain at least one numeric Telegram chat ID when configured"
            )));
        }
        Ok(())
    }

    fn validate_telegram_chat_allowlist(&self) -> HermesResult<()> {
        const KEY: &str = "TELEGRAM_ALLOWED_CHATS";
        let configured = self.file_entries.contains_key(KEY)
            || self.entries.contains_key(KEY)
            || (self.fallback_process_env && std::env::var_os(KEY).is_some());
        let value = self.get_respecting_empty(KEY);
        if configured
            && value
                .as_ref()
                .is_none_or(|value| telegram_chat_list_is_empty(value.as_str()))
        {
            return Err(HermesError::Config(format!(
                "{KEY} must contain at least one numeric Telegram chat ID when configured"
            )));
        }
        Ok(())
    }

    fn effective_entry(&self, key: &str) -> Option<&Zeroizing<String>> {
        self.file_entries.get(key).or_else(|| self.entries.get(key))
    }

    /// Retrieve a secret value wrapped in `Zeroizing<String>`.
    pub fn get(&self, key: &str) -> Option<Zeroizing<String>> {
        if let Some(val) = self.effective_entry(key)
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

    /// Retrieve a value while preserving an explicitly configured empty string.
    ///
    /// A file-backed or persistent entry present in this scope always wins, including
    /// an empty entry. Process-environment fallback is consulted only when the key is absent.
    pub fn get_respecting_empty(&self, key: &str) -> Option<Zeroizing<String>> {
        if let Some(value) = self.effective_entry(key) {
            return Some(value.clone());
        }
        if self.fallback_process_env {
            return std::env::var(key).ok().map(Zeroizing::new);
        }
        None
    }

    /// Insert or update a secret value in memory, advancing its revision.
    pub fn set(&mut self, key: &str, value: impl Into<String>) -> HermesResult<()> {
        let key = validate_env_key(key)?;
        let value = value.into();
        if value.contains('\0') {
            return Err(HermesError::Validation(format!(
                "secret value for '{key}' must not contain NUL bytes"
            )));
        }
        self.file_entries.remove(&key);
        self.entries.insert(key.clone(), Zeroizing::new(value));
        self.advance_revision(&key);
        Ok(())
    }

    /// Remove a secret key from memory, retaining a revision tombstone.
    pub fn remove(&mut self, key: &str) -> bool {
        let removed_persistent = self.entries.remove(key).is_some();
        let removed_file = self.file_entries.remove(key).is_some();
        let removed = removed_persistent || removed_file;
        if removed {
            self.advance_revision(key);
        }
        removed
    }

    fn advance_revision(&mut self, key: &str) {
        let next = self
            .revisions
            .get(key)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        self.revisions.insert(key.to_owned(), next);
    }

    fn current_revision(&self, key: &str) -> u64 {
        self.revisions.get(key).copied().unwrap_or(0)
    }

    /// List configured secret key names (never values).
    pub fn keys(&self) -> Vec<String> {
        self.entries
            .keys()
            .chain(self.file_entries.keys())
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Return the longest byte length among values (length >= 6) and encoded
    /// variants this scope may redact.
    ///
    /// Process-environment fallback values are included only when this scope
    /// permits that fallback, and only values long enough for text redaction.
    #[must_use]
    pub fn max_secret_len(&self) -> usize {
        let stored = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .map(|variant| variant.len())
            .fold(0, usize::max);
        if !self.fallback_process_env {
            return stored;
        }
        let from_process_env = KNOWN_ENV_SECRET_KEYS
            .iter()
            .filter_map(|key| std::env::var(key).ok())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(&value))
            .map(|variant| variant.len())
            .fold(0, usize::max);
        stored.max(from_process_env)
    }

    /// Clamp a streaming split point so no active secret value is bisected.
    ///
    /// A split is moved left to the start of a complete occurrence that would
    /// otherwise cross it, or to the start of a trailing prefix of a value that
    /// is still arriving. The returned index is always a UTF-8 character
    /// boundary and never exceeds the requested split point.
    #[must_use]
    pub fn clamp_split_for_secrets(&self, text: &str, split: usize) -> usize {
        let mut split = text.floor_char_boundary(split.min(text.len()));
        if split == 0 {
            return 0;
        }

        let mut values: Vec<String> = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .collect();
        if self.fallback_process_env {
            for key in KNOWN_ENV_SECRET_KEYS {
                if let Ok(value) = std::env::var(key)
                    && value.len() >= 6
                {
                    values.extend(secret_redaction_variants(&value));
                }
            }
        }

        for secret in values {
            clamp_split_for_secret(text, &secret, &mut split);
            if split == 0 {
                break;
            }
        }
        split
    }

    /// Whether `haystack` contains any scoped or fallback secret value or a
    /// percent-encoded or base64-encoded variant of one.
    ///
    /// Every stored entry is checked regardless of length. With the process-environment
    /// fallback active, every known environment secret key is checked through
    /// [`Self::get_respecting_empty`], so an explicitly stored empty value
    /// suppresses the fallback instead of leaking it.
    #[must_use]
    pub fn contains_secret_bytes(&self, haystack: &[u8]) -> bool {
        if self
            .entries
            .values()
            .chain(self.file_entries.values())
            .any(|value| secret_value_occurs(haystack, value.as_str()))
        {
            return true;
        }
        if !self.fallback_process_env {
            return false;
        }
        KNOWN_ENV_SECRET_KEYS.iter().any(|key| {
            self.get_respecting_empty(key)
                .is_some_and(|value| secret_value_occurs(haystack, value.as_str()))
        })
    }

    /// Persist only persistent entries atomically to the owning `.env` file with `0600` permissions.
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
        self.validate_stored_telegram_chat_allowlist()?;
        let mut buf = Zeroizing::new(String::new());
        for (k, v) in &self.entries {
            buf.push_str(k);
            buf.push('=');
            buf.push_str(&quote_env_value(v));
            buf.push('\n');
        }
        for (key, revision) in &self.revisions {
            buf.push_str(SECRET_REVISION_PREFIX);
            buf.push_str(key);
            buf.push('=');
            buf.push_str(&revision.to_string());
            buf.push('\n');
        }
        if (buf.len() as u64) > MAX_ENV_FILE_BYTES {
            return Err(HermesError::Security(format!(
                ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit"
            )));
        }
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink .env file: {}",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::paths::ensure_private_dir(parent)?;
        }
        let tmp = path.with_extension(format!("env.tmp.{}", uuid::Uuid::new_v4()));
        crate::paths::write_private_new(&tmp, buf.as_bytes())?;
        let mut guard = crate::paths::TempFileGuard::new(&tmp);
        std::fs::rename(&tmp, path)?;
        guard.disarm();
        Ok(())
    }

    /// Replace every known secret value (length >= 6) and its percent-encoded
    /// and base64-encoded variants (longest-first) in `text` with `[REDACTED]`.
    ///
    /// When this scope was loaded with `fallback_process_env`, the current values of
    /// well-known environment secret keys (provider and gateway API keys, webhook
    /// secrets, search API keys) are redacted as well, since the fallback could
    /// resolve them for callers.
    pub fn redact(&self, text: &str) -> String {
        self.redact_with_env(text, |key| std::env::var(key).ok())
    }

    fn redact_with_env<F>(&self, text: &str, env: F) -> String
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut values: Vec<String> = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .collect();
        if self.fallback_process_env {
            for key in KNOWN_ENV_SECRET_KEYS {
                if let Some(value) = env(key)
                    && value.len() >= 6
                {
                    values.extend(secret_redaction_variants(&value));
                }
            }
        }
        values.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
        values.dedup();
        let mut out = text.to_owned();
        for value in values {
            out = out.replace(&value, "[REDACTED]");
        }
        out
    }
}

/// Move `split` left when `secret` would otherwise be bisected by it.
///
/// The scan uses a prefix table so overlapping complete matches are detected,
/// and it retains the longest prefix of `secret` that is a suffix of `text` to
/// cover a value that is still arriving.
fn clamp_split_for_secret(text: &str, secret: &str, split: &mut usize) {
    let haystack = text.as_bytes();
    let needle = secret.as_bytes();
    if needle.is_empty() {
        return;
    }

    let mut prefix = vec![0_usize; needle.len()];
    let mut border = 0_usize;
    for index in 1..needle.len() {
        while border > 0 && needle[index] != needle[border] {
            border = prefix[border - 1];
        }
        if needle[index] == needle[border] {
            border += 1;
        }
        prefix[index] = border;
    }

    let mut matched = 0_usize;
    for (index, byte) in haystack.iter().copied().enumerate() {
        while matched > 0 && byte != needle[matched] {
            matched = prefix[matched - 1];
        }
        if byte == needle[matched] {
            matched += 1;
        }
        if matched == needle.len() {
            let end = index + 1;
            if let Some(start) = end.checked_sub(needle.len()) {
                let start = text.floor_char_boundary(start);
                if start < *split && end > *split {
                    *split = (*split).min(start);
                }
            }
            if end < haystack.len() {
                matched = prefix[matched - 1];
            }
        }
    }

    if matched == 0 {
        return;
    }
    let Some(candidate) = haystack.len().checked_sub(matched) else {
        return;
    };
    let candidate = text.floor_char_boundary(candidate);
    if candidate >= *split {
        return;
    }
    let Some(suffix) = text.get(candidate..) else {
        return;
    };
    if !suffix.is_empty() && suffix.len() <= secret.len() && secret.starts_with(suffix) {
        *split = (*split).min(candidate);
    }
}

fn secret_value_occurs(haystack: &[u8], secret: &str) -> bool {
    secret_redaction_variants(secret)
        .iter()
        .any(|variant| contains_byte_slice(haystack, variant.as_bytes()))
}

/// Return a secret's raw form plus the common encodings that can appear in
/// URLs, form bodies, JSON payloads, and logs.
///
/// Variants are ordered longest-first so redaction cannot leave a shorter
/// encoded prefix behind after a longer match has already been replaced.
fn secret_redaction_variants(secret: &str) -> Vec<String> {
    if secret.is_empty() {
        return Vec::new();
    }

    let mut variants = Vec::with_capacity(7);
    variants.push(secret.to_owned());
    variants.push(percent_encode_secret(secret, true));
    variants.push(percent_encode_secret(secret, false));
    variants.extend([
        base64_encode_secret(secret, false, true),
        base64_encode_secret(secret, false, false),
        base64_encode_secret(secret, true, true),
        base64_encode_secret(secret, true, false),
    ]);

    variants.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    variants.dedup();
    variants
}

fn percent_encode_secret(value: &str, uppercase: bool) -> String {
    const UPPER_HEX: &[u8; 16] = b"0123456789ABCDEF";
    const LOWER_HEX: &[u8; 16] = b"0123456789abcdef";
    let hex = if uppercase { UPPER_HEX } else { LOWER_HEX };
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(hex[usize::from(byte >> 4)]));
            encoded.push(char::from(hex[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

fn base64_encode_secret(value: &str, url_safe: bool, padding: bool) -> String {
    const STANDARD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const URL_SAFE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let table = if url_safe { URL_SAFE } else { STANDARD };
    let bytes = value.as_bytes();
    let mut encoded = String::with_capacity(
        bytes
            .len()
            .saturating_mul(4)
            .saturating_div(3)
            .saturating_add(4),
    );

    for chunk in bytes.chunks(3) {
        let Some((&first, rest)) = chunk.split_first() else {
            continue;
        };
        let second = rest.first().copied();
        let third = rest.get(1).copied();

        encoded.push(char::from(table[usize::from(first >> 2)]));
        let second_sextet = (first & 0x03) << 4;
        if let Some(second) = second {
            encoded.push(char::from(
                table[usize::from(second_sextet | (second >> 4))],
            ));
            let third_sextet = (second & 0x0f) << 2;
            if let Some(third) = third {
                encoded.push(char::from(table[usize::from(third_sextet | (third >> 6))]));
                encoded.push(char::from(table[usize::from(third & 0x3f)]));
            } else {
                encoded.push(char::from(table[usize::from(third_sextet)]));
                if padding {
                    encoded.push('=');
                }
            }
        } else {
            encoded.push(char::from(table[usize::from(second_sextet)]));
            if padding {
                encoded.push_str("==");
            }
        }
    }

    encoded
}

fn contains_byte_slice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

/// Ownership level requested for a secret-store mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecretLevel {
    /// The single agent profile bound to the store.
    Agent,
    /// The profile owner's shared secrets.
    Owner,
    /// Tenant-wide shared secrets.
    Tenant,
}

/// Object-safe interface exposed by a store permanently bound to one profile.
///
/// Keys are environment-variable identifiers, never paths. Implementations do
/// not accept caller-supplied scope identifiers or fall back to another store.
pub trait SecretStore: Send + Sync {
    /// Read one key from the bound profile.
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>>;

    /// Read a key's current revision, or `None` when the key is absent.
    fn revision(&self, name: &str) -> HermesResult<Option<u64>>;

    /// Read a key's monotonic CAS revision, including delete tombstones (`0` if never written).
    fn current_revision(&self, name: &str) -> HermesResult<u64>;

    /// List key names visible in the bound profile, sorted and unique.
    fn names(&self) -> HermesResult<Vec<String>>;

    /// Create or replace a key at `level` in the bound profile.
    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()>;

    /// Replace a key when `expected_revision` still matches and return its new revision.
    /// Passing `None` performs a legacy write that still advances the revision.
    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64>;

    /// Delete a key at `level`, returning whether this store contained it.
    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool>;
}

struct FileMutationGuard<'a> {
    lock_file: std::fs::File,
    _process_guard: MutexGuard<'a, ()>,
}

impl Drop for FileMutationGuard<'_> {
    fn drop(&mut self) {
        let _ = self.lock_file.unlock();
    }
}

/// Acquire the process-local path mutex and the OS advisory lock on `<path>.lock`.
///
/// The returned guard keeps both locks held until it is dropped. The lock file is
/// opened without following symlinks, checked to be a regular file, and forced to
/// owner-only permissions before the advisory lock is taken.
fn acquire_file_mutation_lock<'a>(
    process_lock: &'a Mutex<()>,
    path: &Path,
) -> HermesResult<FileMutationGuard<'a>> {
    let process_guard = match process_lock.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        crate::paths::ensure_private_dir(parent)?;
    }
    let mut lock_path = path.as_os_str().to_os_string();
    lock_path.push(".lock");
    let lock_path = PathBuf::from(lock_path);
    #[cfg(unix)]
    let lock_file = open_private_lock_file(&lock_path)?;
    #[cfg(not(unix))]
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    if !lock_file.metadata()?.is_file() {
        return Err(HermesError::Security(
            "secret mutation lock is not a regular file".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        lock_file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    lock_file.lock()?;
    Ok(FileMutationGuard {
        lock_file,
        _process_guard: process_guard,
    })
}

/// A profile-pinned view of a [`SecretScope`].
///
/// Clones share only the exact scope from which they were created. Reads never
/// consult process-environment fallback, and every mutation is validated,
/// persisted before becoming visible, and confined to the same backing scope.
#[derive(Clone)]
pub struct ScopeBoundSecretStore {
    scope: Arc<RwLock<SecretScope>>,
    file_mutation_lock: Option<Arc<Mutex<()>>>,
    file_mutation_path: Option<PathBuf>,
}

impl fmt::Debug for ScopeBoundSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scope = self.read_scope();
        f.debug_struct("ScopeBoundSecretStore")
            .field("path", &scope.path)
            .field("keys", &scope.keys())
            .finish()
    }
}

impl ScopeBoundSecretStore {
    fn from_scope(scope: SecretScope) -> Self {
        let file_mutation_lock = scope.path.as_deref().map(file_mutation_lock);
        let file_mutation_path = scope.path.clone();
        Self {
            scope: Arc::new(RwLock::new(scope)),
            file_mutation_lock,
            file_mutation_path,
        }
    }

    fn read_scope(&self) -> RwLockReadGuard<'_, SecretScope> {
        match self.scope.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn write_scope(&self) -> RwLockWriteGuard<'_, SecretScope> {
        match self.scope.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn lock_file_mutation(&self) -> HermesResult<Option<FileMutationGuard<'_>>> {
        let Some(process_lock) = self.file_mutation_lock.as_deref() else {
            return Ok(None);
        };
        let path = self.file_mutation_path.as_deref().ok_or_else(|| {
            HermesError::Config("file-backed secret store has no mutation lock path".to_owned())
        })?;
        acquire_file_mutation_lock(process_lock, path).map(Some)
    }

    fn latest_scope(scope: &SecretScope) -> HermesResult<SecretScope> {
        match scope.path.as_deref() {
            Some(path) => SecretScope::load(path, false),
            None => Ok(scope.clone()),
        }
    }

    fn refresh_if_file_backed(scope: &mut SecretScope) -> HermesResult<()> {
        if scope.path.is_some() {
            *scope = Self::latest_scope(scope)?;
        }
        Ok(())
    }
}

impl SecretStore for ScopeBoundSecretStore {
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>> {
        let key = validate_env_key(name)?;
        if self.file_mutation_lock.is_some() {
            let mut scope = self.write_scope();
            let _file_guard = self.lock_file_mutation()?;
            Self::refresh_if_file_backed(&mut scope)?;
            return Ok(scope
                .effective_entry(&key)
                .filter(|value| !value.is_empty())
                .cloned());
        }
        let scope = self.read_scope();
        Ok(scope
            .effective_entry(&key)
            .filter(|value| !value.is_empty())
            .cloned())
    }

    fn revision(&self, name: &str) -> HermesResult<Option<u64>> {
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        Self::refresh_if_file_backed(&mut scope)?;
        Ok(scope
            .entries
            .contains_key(&key)
            .then(|| scope.current_revision(&key)))
    }

    fn current_revision(&self, name: &str) -> HermesResult<u64> {
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        Self::refresh_if_file_backed(&mut scope)?;
        Ok(scope.current_revision(&key))
    }

    fn names(&self) -> HermesResult<Vec<String>> {
        if self.file_mutation_lock.is_some() {
            let mut scope = self.write_scope();
            let _file_guard = self.lock_file_mutation()?;
            Self::refresh_if_file_backed(&mut scope)?;
            return Ok(scope.keys());
        }
        Ok(self.read_scope().keys())
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        self.set_with_revision(name, value, level, None).map(|_| ())
    }

    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        let mut next = Self::latest_scope(&scope)?;
        let current_revision = next.current_revision(&key);
        if expected_revision.is_some_and(|expected| expected != current_revision) {
            return Err(HermesError::Conflict(format!(
                "secret '{key}' changed before the edit; re-read it before saving"
            )));
        }
        next.set(&key, value.as_str())?;
        let new_revision = next.current_revision(&key);
        persist_mutation(&next, "set", &key)?;
        *scope = next;
        Ok(new_revision)
    }

    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        let mut next = Self::latest_scope(&scope)?;
        let removed = next.remove(&key);
        if !removed {
            *scope = next;
            return Ok(false);
        }
        persist_mutation(&next, "delete", &key)?;
        *scope = next;
        Ok(true)
    }
}

/// Local file-backed storage for exactly one profile's `.env` file.
#[derive(Debug, Clone)]
pub struct LocalSecretStore {
    bound: ScopeBoundSecretStore,
}

impl LocalSecretStore {
    /// Open `env_path` without inheriting secrets from process environment.
    pub fn load(env_path: &Path) -> HermesResult<Self> {
        Ok(Self::from_scope(SecretScope::load(env_path, false)?))
    }

    /// Create an isolated in-memory local store.
    pub fn in_memory() -> Self {
        Self::from_scope(SecretScope::in_memory())
    }

    /// Bind an existing scope without permitting later scope changes.
    pub fn from_scope(scope: SecretScope) -> Self {
        Self {
            bound: ScopeBoundSecretStore::from_scope(scope),
        }
    }

    /// Return another handle pinned to this same profile.
    pub fn bind(&self) -> ScopeBoundSecretStore {
        self.bound.clone()
    }
}

impl SecretStore for LocalSecretStore {
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>> {
        self.bound.get(name)
    }

    fn revision(&self, name: &str) -> HermesResult<Option<u64>> {
        self.bound.revision(name)
    }

    fn current_revision(&self, name: &str) -> HermesResult<u64> {
        self.bound.current_revision(name)
    }

    fn names(&self) -> HermesResult<Vec<String>> {
        self.bound.names()
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        self.bound.set(name, value, level)
    }

    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64> {
        self.bound
            .set_with_revision(name, value, level, expected_revision)
    }

    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool> {
        self.bound.delete(name, level)
    }
}

/// Backend registered for exclusive, named secret-store selection.
pub trait SecretStoreProvider: Send + Sync {
    /// Stable, short provider identifier.
    fn name(&self) -> &str;

    /// Check local prerequisites without performing network operations.
    fn is_available(&self) -> bool {
        true
    }

    /// Levels supported by this backend.
    fn levels(&self) -> &'static [SecretLevel] {
        &[SecretLevel::Agent]
    }

    /// Verify tenant/profile isolation before a handle can be opened.
    fn assert_isolating(&self) -> HermesResult<()>;

    /// Open a store pinned to `profile_home`.
    fn open(&self, profile_home: &Path) -> HermesResult<ScopeBoundSecretStore>;
}

/// Built-in provider for profile-local `.env` storage.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalSecretStoreProvider;

impl SecretStoreProvider for LocalSecretStoreProvider {
    fn name(&self) -> &'static str {
        "local"
    }

    fn assert_isolating(&self) -> HermesResult<()> {
        Ok(())
    }

    fn open(&self, profile_home: &Path) -> HermesResult<ScopeBoundSecretStore> {
        Ok(LocalSecretStore::load(&profile_home.join(".env"))?.bind())
    }
}

fn open_env_file(path: &Path) -> std::io::Result<std::fs::File> {
    crate::paths::open_readonly_nofollow(path)
}

#[cfg(unix)]
fn open_private_lock_file(path: &Path) -> HermesResult<std::fs::File> {
    if let Some((file, _metadata)) =
        crate::paths::open_regular_nofollow(path, ".env mutation lock", false)?
    {
        return Ok(file);
    }
    match crate::paths::write_private_new(path, b"") {
        Ok(()) => {}
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    crate::paths::open_regular_nofollow(path, ".env mutation lock", false)?
        .map(|(file, _metadata)| file)
        .ok_or_else(|| {
            HermesError::Security(".env mutation lock disappeared while being opened".to_owned())
        })
}

fn lexically_normalize(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match normalized.components().next_back() {
                Some(Component::Normal(_)) => {
                    normalized.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                None | Some(Component::ParentDir | Component::CurDir) => {
                    normalized.push(Component::ParentDir.as_os_str());
                }
            },
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    normalized
}

fn reject_symlink_path_or_parent(path: &Path) -> HermesResult<()> {
    use std::path::Component;

    let (anchor, tail) = crate::paths::split_trusted_os_prefix(path);
    let mut current = anchor;
    for component in tail.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir | Component::Prefix(_) | Component::RootDir => {
                current.push(component.as_os_str());
            }
            Component::Normal(part) => {
                current.push(part);
                match std::fs::symlink_metadata(&current) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let kind = if current == path {
                            ".env file"
                        } else {
                            "ancestor directory for .env file"
                        };
                        return Err(HermesError::Security(format!(
                            "refusing symlink {kind}: {}",
                            current.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }
    Ok(())
}

fn canonical_lock_key(path: &Path) -> PathBuf {
    use std::path::Component;

    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    if let Ok(canonical) = std::fs::canonicalize(&absolute) {
        return canonical;
    }
    let mut resolved = PathBuf::new();
    let mut missing_prefix = false;
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !missing_prefix {
                    let candidate = resolved.join(component.as_os_str());
                    if let Ok(canonical) = std::fs::canonicalize(&candidate) {
                        resolved = canonical;
                        continue;
                    }
                    missing_prefix = true;
                }
                if !matches!(
                    resolved.components().next_back(),
                    None | Some(Component::RootDir | Component::Prefix(_))
                ) {
                    resolved.pop();
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                        missing_prefix = false;
                    }
                }
            }
            Component::Prefix(_) | Component::RootDir => {
                resolved.push(component.as_os_str());
            }
            Component::Normal(segment) => {
                resolved.push(segment);
                if !missing_prefix {
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                    } else {
                        missing_prefix = true;
                    }
                }
            }
        }
    }
    resolved
}

fn file_mutation_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let key = canonical_lock_key(path);
    let locks = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut locks = match locks.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    locks.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    lock
}

fn require_agent_level(level: SecretLevel) -> HermesResult<()> {
    if level == SecretLevel::Agent {
        Ok(())
    } else {
        Err(HermesError::Security(
            "the local secret store holds the agent level only".to_owned(),
        ))
    }
}

fn persist_mutation(scope: &SecretScope, operation: &str, key: &str) -> HermesResult<()> {
    if scope.path.is_some() {
        scope.save_atomic().map_err(|_| {
            HermesError::Storage(format!("credential write failed: {operation} {key}"))
        })?;
    }
    Ok(())
}

fn telegram_chat_list_is_empty(value: &str) -> bool {
    let mut count = 0_usize;
    for chat in value
        .split(',')
        .map(str::trim)
        .filter(|chat| !chat.is_empty())
    {
        if chat.parse::<i64>().is_err() {
            return true;
        }
        count += 1;
    }
    count == 0
}

/// Re-read an owner-only `<KEY>_FILE` mount into zeroizing memory.
///
/// This performs the same size, regular-file, UTF-8, and permission checks as startup
/// file-secret loading and never puts the value in an error.
pub fn read_file_backed_secret(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    read_secret_file(path, key)
}

fn read_secret_file(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    #[cfg(unix)]
    let allow_insecure_env_perms =
        std::env::var_os("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
    #[cfg(not(unix))]
    let allow_insecure_env_perms = false;
    read_secret_file_with_permissions(path, key, allow_insecure_env_perms)
}

fn read_secret_file_with_permissions(
    path: &Path,
    key: &str,
    allow_insecure_env_perms: bool,
) -> HermesResult<Zeroizing<String>> {
    #[cfg(not(unix))]
    let _ = allow_insecure_env_perms;
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{key}_FILE must name a nonempty path"
        )));
    }
    let lmeta = std::fs::symlink_metadata(path)
        .map_err(|error| HermesError::Config(format!("cannot read {key}_FILE: {error}")))?;
    if lmeta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {key}_FILE"
        )));
    }
    if !lmeta.is_file() {
        return Err(HermesError::Security(format!(
            "{key}_FILE is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        if lmeta.permissions().mode() & 0o400 == 0 {
            return Err(HermesError::Security(format!(
                "{key}_FILE must be owner-readable"
            )));
        }
    }
    let file = open_env_file(path).map_err(|error| {
        HermesError::Security(format!("cannot safely open {key}_FILE: {error}"))
    })?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "{key}_FILE is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (metadata.dev(), metadata.ino()) != (lmeta.dev(), lmeta.ino()) {
            return Err(HermesError::Security(format!(
                "{key}_FILE changed while it was being opened"
            )));
        }
        let mode = metadata.mode() & 0o777;
        if mode & 0o400 == 0 {
            return Err(HermesError::Security(format!(
                "{key}_FILE must be owner-readable"
            )));
        }
        if mode & 0o077 != 0 && !allow_insecure_env_perms {
            return Err(HermesError::Security(format!(
                "{key}_FILE permissions are too open (mode {mode:o}); use 0600 or set HERMES_ALLOW_INSECURE_ENV_PERMS=1"
            )));
        }
    }
    if metadata.len() > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeds the {MAX_SECRET_FILE_BYTES}-byte limit"
        )));
    }
    let mut bytes = Zeroizing::new(Vec::new());
    file.take(MAX_SECRET_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeded the {MAX_SECRET_FILE_BYTES}-byte limit while reading"
        )));
    }
    std::str::from_utf8(bytes.as_slice())
        .map_err(|_| HermesError::Validation(format!("{key}_FILE must contain valid UTF-8")))?;
    let mut value =
        Zeroizing::new(String::from_utf8(std::mem::take(&mut *bytes)).map_err(|_| {
            HermesError::Validation(format!("{key}_FILE must contain valid UTF-8"))
        })?);
    let trimmed_len = value.trim_end_matches(['\r', '\n']).len();
    value.truncate(trimmed_len);
    if key == "TELEGRAM_ALLOWED_CHATS" && telegram_chat_list_is_empty(value.as_str()) {
        return Err(HermesError::Config(format!(
            "{key}_FILE must not be empty and must contain only numeric Telegram chat IDs"
        )));
    }
    if value.contains('\0') {
        return Err(HermesError::Security(format!(
            "{key}_FILE must not contain NUL bytes"
        )));
    }
    Ok(value)
}

fn validate_env_key(raw: &str) -> HermesResult<String> {
    const RULE: &str = "secret key must match [A-Za-z_][A-Za-z0-9_]* and be 1..=128 bytes";
    let Some((first, rest)) = raw.as_bytes().split_first() else {
        return Err(HermesError::Validation(RULE.to_owned()));
    };
    if raw.len() > 128
        || !(first.is_ascii_alphabetic() || *first == b'_')
        || !rest
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return Err(HermesError::Validation(RULE.to_owned()));
    }
    Ok(raw.to_owned())
}

fn unquote_env_value(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return unescape_env_value(&raw[1..raw.len() - 1]);
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return raw[1..raw.len() - 1].to_owned();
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
    if raw
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '#' | '"' | '\'' | '$' | '\\'))
    {
        let escaped = raw
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\t', "\\t");
        format!("\"{escaped}\"")
    } else {
        raw.to_owned()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{KNOWN_ENV_SECRET_KEYS, read_secret_file};

    fn write_test_env(path: &std::path::Path, contents: impl AsRef<[u8]>) {
        std::fs::write(path, contents).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    #[test]
    fn contains_secret_bytes_matches_short_values_in_text_and_binary() {
        let mut scope = super::SecretScope::in_memory();
        let short_value = ["98", "76"].concat();
        scope
            .set("SHORT_SCANNED_VALUE", short_value.clone())
            .unwrap();
        scope.set("EMPTY_SCANNED_VALUE", "").unwrap();

        assert!(scope.contains_secret_bytes(format!("prefix {short_value} suffix").as_bytes()));
        let mut binary = b"header\0".to_vec();
        binary.extend_from_slice(short_value.as_bytes());
        binary.extend_from_slice(b"\xff\n");
        assert!(scope.contains_secret_bytes(&binary));
        assert!(!scope.contains_secret_bytes(b"prefix 98 suffix"));
        assert!(!scope.contains_secret_bytes(b""));
    }

    #[test]
    fn redaction_covers_short_percent_encoded_and_base64_variants() {
        let mut scope = super::SecretScope::in_memory();
        scope.set("SHORT_VALUE", "abcde").unwrap();
        scope.set("ENCODED_VALUE", "a/b+c=").unwrap();
        scope.set("BASE64_VALUE", "base64-secret").unwrap();
        scope.set("URLSAFE_VALUE", "??>>??").unwrap();

        assert_eq!(scope.redact("x abcde y"), "x abcde y");
        assert!(scope.contains_secret_bytes(b"x abcde y"));
        assert_eq!(
            scope.redact("x a%2Fb%2Bc%3D y"),
            "x [REDACTED] y",
            "uppercase percent escapes must be redacted"
        );
        assert_eq!(
            scope.redact("x a%2fb%2bc%3d y"),
            "x [REDACTED] y",
            "lowercase percent escapes must be redacted"
        );
        assert_eq!(scope.redact("x YmFzZTY0LXNlY3JldA== y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x YmFzZTY0LXNlY3JldA y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x Pz8+Pj8/ y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x Pz8-Pj8_ y"), "x [REDACTED] y");

        assert!(scope.contains_secret_bytes(b"a%2Fb%2Bc%3D"));
        assert!(scope.contains_secret_bytes(b"YmFzZTY0LXNlY3JldA=="));
        assert!(scope.max_secret_len() >= "YmFzZTY0LXNlY3JldA==".len());

        let encoded = "YmFzZTY0LXNlY3JldA==";
        let text = format!("prefix {encoded} suffix");
        let start = text.find(encoded).unwrap();
        let clamped = scope.clamp_split_for_secrets(&text, start + 3);
        assert!(
            clamped <= start,
            "split crossed an encoded secret at {start}"
        );
    }

    #[test]
    fn base64_encoding_matches_standard_vectors() {
        assert_eq!(
            super::base64_encode_secret("base64-secret", false, true),
            "YmFzZTY0LXNlY3JldA=="
        );
        assert_eq!(
            super::base64_encode_secret("base64-secret", false, false),
            "YmFzZTY0LXNlY3JldA"
        );
        assert_eq!(super::base64_encode_secret("~~~", false, true), "fn5+");
        assert_eq!(super::base64_encode_secret("~~~", true, true), "fn5-");
    }

    #[test]
    fn env_keys_are_strict_ascii_identifiers() {
        for valid in ["A", "_", "_A1", "OPENAI_API_KEY", "a_b_9"] {
            assert_eq!(super::validate_env_key(valid).unwrap().as_str(), valid);
        }

        for invalid in [
            "", "1A", "A-B", "A B", "A\tB", "A\rB", "A\nB", "A=B", "A.B", "A/B", "A\0B", "Aé", "Ａ",
        ] {
            let error = super::validate_env_key(invalid).unwrap_err();
            assert!(matches!(error, super::HermesError::Validation(_)));
            let message = error.to_string();
            assert!(message.contains("must match [A-Za-z_]"), "{message:?}");
            if !invalid.is_empty() {
                assert!(!message.contains(invalid), "unsafe key echoed: {message:?}");
            }
        }

        let max_len = format!("A{}", "B".repeat(127));
        assert!(super::validate_env_key(&max_len).is_ok());
        let too_long = format!("A{}", "B".repeat(128));
        assert!(super::validate_env_key(&too_long).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn env_loader_enforces_owner_only_permissions_with_explicit_override() {
        use std::os::unix::fs::PermissionsExt;

        use super::{HermesError, SecretScope};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let marker = "synthetic-secret-never-print";
        write_test_env(&path, format!("OPENAI_API_KEY={marker}\n"));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

        let error = SecretScope::load_with_file_env(&path, false, |_| None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        assert!(error.to_string().contains("mode 644"));
        assert!(!error.to_string().contains(marker));

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let private = SecretScope::load_with_file_env(&path, false, |_| None).unwrap();
        assert_eq!(private.get("OPENAI_API_KEY").unwrap().as_str(), marker);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let overridden = SecretScope::load_with_file_env(&path, false, |key| {
            (key == "HERMES_ALLOW_INSECURE_ENV_PERMS").then(|| std::ffi::OsString::from("1"))
        })
        .unwrap();
        assert_eq!(overridden.get("OPENAI_API_KEY").unwrap().as_str(), marker);
    }

    #[cfg(unix)]
    #[test]
    fn env_loader_rejects_fifos_without_blocking() {
        use std::process::Command;

        use super::{HermesError, SecretScope};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let status = Command::new("mkfifo").arg(&path).status().unwrap();
        assert!(status.success());

        let error = SecretScope::load_with_file_env(&path, false, |_| None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        assert!(error.to_string().contains("not a regular file"));
    }

    #[test]
    fn file_backed_secrets_trim_newlines_and_require_owner_readability() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("telegram-token");
        write_test_env(&path, "synthetic-token\r\n\n");
        assert_eq!(
            read_secret_file(&path, "TELEGRAM_BOT_TOKEN")
                .unwrap()
                .as_str(),
            "synthetic-token"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o200)).unwrap();
            let error = read_secret_file(&path, "TELEGRAM_BOT_TOKEN").err();
            assert!(error.is_some_and(|error| error.to_string().contains("owner-readable")));
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    #[test]
    fn secret_file_loader_rejects_invalid_utf8() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("invalid-utf8-secret");
        write_test_env(&path, [0xff, 0xfe, 0xfd]);
        let error = read_secret_file(&path, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Validation(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("valid UTF-8"));
    }

    #[cfg(unix)]
    #[test]
    fn secret_file_loader_rejects_symlink_paths() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("secret-target");
        let marker = "symlink-target-secret";
        write_test_env(&target, marker);
        let link = directory.path().join("secret-link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = read_secret_file(&link, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("symlink"));
        assert!(!error.to_string().contains(marker));
    }

    #[cfg(unix)]
    #[test]
    fn secret_file_loader_enforces_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("secret-value");
        let marker = "private-mode-secret";
        write_test_env(&path, marker);
        assert_eq!(
            read_secret_file(&path, "OPENAI_API_KEY").unwrap().as_str(),
            marker
        );

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let error = read_secret_file(&path, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("mode 644"));
        assert!(!error.to_string().contains(marker));
    }

    #[test]
    fn file_backed_values_remain_transient_and_explicit_writes_override_them() {
        let directory = tempfile::tempdir().unwrap();
        let mounted_path = directory.path().join("mounted-secret");
        let mounted_value = "mounted-file-secret-123456";
        write_test_env(&mounted_path, format!("{mounted_value}\n"));
        let env_path = directory.path().join(".env");
        write_test_env(&env_path, "OPENAI_API_KEY=persistent-original\n");
        let mut scope = super::SecretScope::load_with_file_env(&env_path, true, |key| {
            (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_os_string())
        })
        .unwrap();

        assert_eq!(scope.get("OPENAI_API_KEY").unwrap().as_str(), mounted_value);
        assert_eq!(
            scope
                .get_respecting_empty("OPENAI_API_KEY")
                .unwrap()
                .as_str(),
            mounted_value
        );
        assert_eq!(
            scope.redact(&format!("value={mounted_value}")),
            "value=[REDACTED]"
        );
        assert!(scope.contains_secret_bytes(mounted_value.as_bytes()));
        let debug = format!("{scope:?}");
        assert!(debug.contains("OPENAI_API_KEY"));
        assert!(!debug.contains(mounted_value));

        scope.set("PERSISTED_KEY", "persistent-test-value").unwrap();
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&env_path).unwrap();
        assert!(on_disk.contains("OPENAI_API_KEY=persistent-original"));
        assert!(on_disk.contains("PERSISTED_KEY=persistent-test-value"));
        assert!(!on_disk.contains(mounted_value));

        scope.set("OPENAI_API_KEY", "explicit-replacement").unwrap();
        assert_eq!(
            scope.get("OPENAI_API_KEY").unwrap().as_str(),
            "explicit-replacement"
        );
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&env_path).unwrap();
        assert!(on_disk.contains("OPENAI_API_KEY=explicit-replacement"));
        assert!(!on_disk.contains(mounted_value));
    }

    #[test]
    fn explicit_empty_slack_entries_override_conflicting_process_environment() {
        const CHILD: &str = "HERMES_TEST_SLACK_EMPTY_ENV_CHILD";
        const ENV_PATH: &str = "HERMES_TEST_SLACK_EMPTY_ENV_PATH";

        if std::env::var_os(CHILD).is_some() {
            let path = std::path::PathBuf::from(std::env::var_os(ENV_PATH).unwrap());
            let scope = super::SecretScope::load(&path, true).unwrap();
            assert_eq!(
                scope
                    .get_respecting_empty("SLACK_ALLOWED_USERS")
                    .unwrap()
                    .as_str(),
                "U-from-dotenv"
            );
            for key in [
                "SLACK_APP_TOKEN",
                "SLACK_ALLOWED_CHANNELS",
                "SLACK_ALLOWED_TEAMS",
            ] {
                assert!(
                    scope
                        .get_respecting_empty(key)
                        .is_some_and(|value| value.is_empty()),
                    "{key} did not preserve its explicit empty value"
                );
            }
            assert_eq!(
                scope
                    .get_respecting_empty("SLACK_TEST_PROCESS_ONLY")
                    .unwrap()
                    .as_str(),
                "process-fallback"
            );
            let process_token = std::env::var("SLACK_APP_TOKEN").unwrap();
            assert_eq!(
                scope.redact(&format!("token={process_token}")),
                "token=[REDACTED]"
            );
            return;
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(
            &path,
            concat!(
                "SLACK_APP_TOKEN=\n",
                "SLACK_ALLOWED_USERS=U-from-dotenv\n",
                "SLACK_ALLOWED_CHANNELS=\n",
                "SLACK_ALLOWED_TEAMS=\n",
            ),
        );
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("secrets::tests::explicit_empty_slack_entries_override_conflicting_process_environment")
            .arg("--exact")
            .arg("--nocapture")
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env(CHILD, "1")
            .env(ENV_PATH, &path)
            .env(
                "SLACK_APP_TOKEN",
                ["xapp", "process", "secret", "123456"].join("-"),
            )
            .env("SLACK_ALLOWED_USERS", "U-from-process")
            .env("SLACK_ALLOWED_CHANNELS", "C-from-process")
            .env("SLACK_ALLOWED_TEAMS", "T-from-process")
            .env("SLACK_TEST_PROCESS_ONLY", "process-fallback")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn slack_app_token_file_is_loaded_and_redacted() {
        let directory = tempfile::tempdir().unwrap();
        let token_path = directory.path().join("slack-app-token");
        let token = ["xapp", "file", "fixture", "123456"].join("-");
        write_test_env(&token_path, format!("{token}\r\n"));
        let env_path = directory.path().join(".env");
        let scope = super::SecretScope::load_with_file_env(&env_path, true, |key| {
            (key == "SLACK_APP_TOKEN_FILE").then(|| token_path.as_os_str().to_os_string())
        })
        .unwrap();

        assert!(KNOWN_ENV_SECRET_KEYS.contains(&"SLACK_APP_TOKEN"));
        assert!(super::FILE_BACKED_ENV_KEYS.contains(&"SLACK_APP_TOKEN"));
        assert_eq!(scope.get("SLACK_APP_TOKEN").unwrap().as_str(), token);
        assert_eq!(scope.redact(&format!("token={token}")), "token=[REDACTED]");
    }

    #[test]
    fn hindsight_llm_process_env_key_is_redacted_only_with_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let input = "provider output: synthetic-hindsight-secret";
        let env = |key: &str| {
            (key == "HINDSIGHT_LLM_API_KEY").then(|| "synthetic-hindsight-secret".to_owned())
        };

        let fallback = super::SecretScope::load_with_file_env(&path, true, |_| None).unwrap();
        assert_eq!(
            fallback.redact_with_env(input, env),
            "provider output: [REDACTED]"
        );

        let isolated = super::SecretScope::load_with_file_env(&path, false, |_| None).unwrap();
        assert_eq!(isolated.redact_with_env(input, env), input);
    }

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
        for key in [
            "WHATSAPP_APP_SECRET",
            "WHATSAPP_VERIFY_TOKEN",
            "MSGRAPH_CLIENT_STATE",
            "DEEPSEEK_API_KEY",
            "XAI_API_KEY",
            "GROQ_API_KEY",
            "FIREWORKS_API_KEY",
            "DEEPINFRA_API_KEY",
            "TOGETHER_API_KEY",
            "HF_TOKEN",
            "DASHSCOPE_API_KEY",
            "MINIMAX_API_KEY",
            "ZAI_API_KEY",
            "OLLAMA_API_KEY",
            "LMSTUDIO_API_KEY",
        ] {
            assert!(KNOWN_ENV_SECRET_KEYS.contains(&key), "missing {key}");
            assert!(
                super::FILE_BACKED_ENV_KEYS.contains(&key),
                "missing file-backed {key}"
            );
        }
    }

    #[test]
    fn telegram_allowed_chats_rejects_blank_and_comma_only_configuration() {
        assert!(KNOWN_ENV_SECRET_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));
        assert!(super::FILE_BACKED_ENV_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("allowed-chats");
        for value in ["  \r\n", ",", ", ,"] {
            write_test_env(&path, value);
            let error = read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS").unwrap_err();
            assert!(error.to_string().contains("must not be empty"));
        }
        write_test_env(&path, "7,-100\n");
        assert_eq!(
            read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS")
                .unwrap()
                .as_str(),
            "7,-100"
        );

        let env_path = directory.path().join(".env");
        for value in ["   ", ",", ", ,"] {
            write_test_env(&env_path, format!("TELEGRAM_ALLOWED_CHATS={value}\n"));
            assert!(super::SecretScope::load(&env_path, false).is_err());
        }
        let missing = directory.path().join("missing");
        assert!(read_secret_file(&missing, "TELEGRAM_ALLOWED_CHATS").is_err());
    }

    #[test]
    fn scope_bound_stores_isolate_crud_and_persist_only_their_profile() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let first = LocalSecretStore::load(&directory.path().join("first.env")).unwrap();
        let second = LocalSecretStore::load(&directory.path().join("second.env")).unwrap();
        let first_bound = first.bind();
        let second_bound = second.bind();

        first_bound
            .set(
                "SHARED_KEY",
                Zeroizing::new("first-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        second_bound
            .set(
                "SHARED_KEY",
                Zeroizing::new("second-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        first_bound
            .set(
                "FIRST_ONLY",
                Zeroizing::new("first-only-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();

        assert_eq!(
            first_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret"
        );
        assert_eq!(
            second_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );
        assert!(second_bound.get("FIRST_ONLY").unwrap().is_none());
        assert_eq!(
            first_bound.names().unwrap(),
            vec!["FIRST_ONLY", "SHARED_KEY"]
        );
        assert_eq!(
            first.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret",
            "all handles must share only their original scope"
        );

        let first_reloaded = LocalSecretStore::load(&directory.path().join("first.env")).unwrap();
        let second_reloaded = LocalSecretStore::load(&directory.path().join("second.env")).unwrap();
        assert_eq!(
            first_reloaded.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret"
        );
        assert_eq!(
            second_reloaded.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );

        assert!(
            first_bound
                .delete("SHARED_KEY", SecretLevel::Agent)
                .unwrap()
        );
        assert!(
            !first_bound
                .delete("SHARED_KEY", SecretLevel::Agent)
                .unwrap()
        );
        assert!(first_bound.get("SHARED_KEY").unwrap().is_none());
        assert_eq!(
            second_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );
    }

    #[test]
    fn scope_bound_stores_reject_path_keys_and_non_agent_levels() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let store = LocalSecretStore::load(&directory.path().join("scope.env")).unwrap();
        let bound = store.bind();
        bound
            .set(
                "LOCAL_KEY",
                Zeroizing::new("local-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();

        for key in [
            "../other/LOCAL_KEY",
            "/tmp/foreign",
            "other/LOCAL_KEY",
            "..",
            "OTHER.KEY",
            "other\\LOCAL_KEY",
        ] {
            assert!(bound.get(key).is_err(), "read accepted {key}");
            assert!(
                bound
                    .set(
                        key,
                        Zeroizing::new("foreign-secret".to_owned()),
                        SecretLevel::Agent,
                    )
                    .is_err(),
                "write accepted {key}"
            );
            assert!(bound.delete(key, SecretLevel::Agent).is_err());
        }
        for level in [SecretLevel::Owner, SecretLevel::Tenant] {
            assert!(
                bound
                    .set(
                        "FOREIGN_LEVEL",
                        Zeroizing::new("foreign-secret".to_owned()),
                        level,
                    )
                    .is_err()
            );
            assert!(bound.delete("LOCAL_KEY", level).is_err());
        }
        assert_eq!(bound.names().unwrap(), vec!["LOCAL_KEY"]);
        assert_eq!(
            bound.get("LOCAL_KEY").unwrap().unwrap().as_str(),
            "local-secret"
        );
        assert!(!directory.path().join("other").exists());
        assert!(!directory.path().join("tmp").exists());

        let debug = format!("{bound:?}");
        assert!(!debug.contains("local-secret"), "{debug}");
        assert!(debug.contains("LOCAL_KEY"), "{debug}");
    }

    #[test]
    fn secret_updates_check_revisions_and_preserve_delete_tombstones() {
        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let store = LocalSecretStore::in_memory();
        let first = store
            .set_with_revision(
                "TOKEN",
                Zeroizing::new("first".to_owned()),
                SecretLevel::Agent,
                None,
            )
            .unwrap();
        assert_eq!(first, 1);
        assert_eq!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("second".to_owned()),
                    SecretLevel::Agent,
                    Some(first),
                )
                .unwrap(),
            2
        );
        let stale = store
            .set_with_revision(
                "TOKEN",
                Zeroizing::new("stale".to_owned()),
                SecretLevel::Agent,
                Some(first),
            )
            .unwrap_err();
        assert!(matches!(stale, HermesError::Conflict(_)));
        assert!(stale.to_string().contains("revision conflict"));
        assert!(!stale.to_string().contains("second"));
        assert_eq!(store.get("TOKEN").unwrap().unwrap().as_str(), "second");

        store
            .set(
                "TOKEN",
                Zeroizing::new("legacy".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        assert_eq!(store.revision("TOKEN").unwrap(), Some(3));
        assert!(store.delete("TOKEN", SecretLevel::Agent).unwrap());
        assert_eq!(store.revision("TOKEN").unwrap(), None);
        let tombstone_revision = store.current_revision("TOKEN").unwrap();
        assert_eq!(tombstone_revision, 4);
        assert!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("stale recreation".to_owned()),
                    SecretLevel::Agent,
                    Some(3),
                )
                .is_err()
        );
        assert_eq!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("recreated".to_owned()),
                    SecretLevel::Agent,
                    Some(tombstone_revision),
                )
                .unwrap(),
            5
        );
    }

    #[test]
    fn secret_revisions_survive_atomic_file_reloads() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("scope.env");
        let store = LocalSecretStore::load(&path).unwrap();
        for (expected, value) in [(None, "first"), (Some(1), "second")] {
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new(value.to_owned()),
                    SecretLevel::Agent,
                    expected,
                )
                .unwrap();
        }
        assert_eq!(store.revision("TOKEN").unwrap(), Some(2));
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(on_disk.contains("# hermes-secret-revision-v1:TOKEN=2"));

        let reopened = LocalSecretStore::load(&path).unwrap();
        assert_eq!(reopened.revision("TOKEN").unwrap(), Some(2));
        assert_eq!(
            reopened
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("third".to_owned()),
                    SecretLevel::Agent,
                    Some(2),
                )
                .unwrap(),
            3
        );
        assert_eq!(
            LocalSecretStore::load(&path)
                .unwrap()
                .get("TOKEN")
                .unwrap()
                .unwrap()
                .as_str(),
            "third"
        );
    }

    #[test]
    fn only_one_independent_file_handle_saves_a_revision() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("shared.env");
        let first = LocalSecretStore::load(&path).unwrap();
        first
            .set(
                "TOKEN",
                Zeroizing::new("initial".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        let second = LocalSecretStore::load(&path).unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let writers = [(first.clone(), "first"), (second, "second")].map(|(store, value)| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                match store.set_with_revision(
                    "TOKEN",
                    Zeroizing::new(value.to_owned()),
                    SecretLevel::Agent,
                    Some(1),
                ) {
                    Ok(revision) => revision,
                    Err(HermesError::Conflict(_)) => 0,
                    Err(error) => panic!("unexpected write failure: {error}"),
                }
            })
        });
        let mut revisions = writers.map(|writer| writer.join().unwrap());
        revisions.sort_unstable();
        assert_eq!(revisions, [0, 2]);
        assert_eq!(first.revision("TOKEN").unwrap(), Some(2));
        assert!(["first", "second"].contains(&first.get("TOKEN").unwrap().unwrap().as_str()));
    }

    #[cfg(unix)]
    #[test]
    fn mutate_locked_holds_exclusive_lock_and_persists_and_clears_entries() {
        use std::fs::TryLockError;

        use super::SecretScope;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let lock_path = directory.path().join(".env.lock");

        let stored = SecretScope::mutate_locked(&path, false, |scope| {
            let probe = std::fs::File::open(&lock_path).unwrap();
            assert!(
                matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
                "mutation lock was not held for the whole callback"
            );
            scope.set("TOKEN", "locked-secret")?;
            Ok((true, scope.get("TOKEN").is_some()))
        })
        .unwrap();
        assert!(stored);
        assert_eq!(
            SecretScope::load(&path, false)
                .unwrap()
                .get("TOKEN")
                .unwrap()
                .as_str(),
            "locked-secret"
        );
        std::fs::File::open(&lock_path).unwrap().try_lock().unwrap();

        let removed = SecretScope::mutate_locked(&path, false, |scope| {
            let probe = std::fs::File::open(&lock_path).unwrap();
            assert!(
                matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
                "mutation lock was not held while clearing an entry"
            );
            let existed = scope.remove("TOKEN");
            Ok((true, existed))
        })
        .unwrap();
        assert!(removed);
        assert!(
            SecretScope::load(&path, false)
                .unwrap()
                .get("TOKEN")
                .is_none()
        );
    }

    #[test]
    fn independent_file_handles_observe_cross_handle_updates_and_deletes_immediately() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("shared.env");
        let handle_a = LocalSecretStore::load(&path).unwrap();
        let handle_b = LocalSecretStore::load(&path).unwrap();

        handle_b
            .set(
                "TOKEN",
                Zeroizing::new("from-b".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        assert_eq!(handle_a.get("TOKEN").unwrap().unwrap().as_str(), "from-b");
        assert_eq!(handle_a.names().unwrap(), vec!["TOKEN".to_owned()]);

        assert!(handle_b.delete("TOKEN", SecretLevel::Agent).unwrap());
        assert_eq!(handle_a.get("TOKEN").unwrap(), None);
        assert_eq!(handle_a.names().unwrap(), Vec::<String>::new());
        assert!(!handle_a.delete("TOKEN", SecretLevel::Agent).unwrap());
        let tombstone_rev = handle_a.current_revision("TOKEN").unwrap();
        assert_eq!(tombstone_rev, 2);
        assert_eq!(
            handle_a
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("recreated-by-a".to_owned()),
                    SecretLevel::Agent,
                    Some(tombstone_rev),
                )
                .unwrap(),
            3
        );
        assert_eq!(
            handle_b.get("TOKEN").unwrap().unwrap().as_str(),
            "recreated-by-a"
        );
    }

    #[test]
    fn aliased_paths_and_symlinked_parents_share_file_mutation_lock() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore, file_mutation_lock};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let real_root = directory.path().join("real");
        let profile_dir = real_root.join("profile");
        std::fs::create_dir_all(&profile_dir).unwrap();
        let canonical_path = profile_dir.join("shared.env");
        let dotdot_path = profile_dir.join("sub").join("..").join("shared.env");

        let lock_canonical = file_mutation_lock(&canonical_path);
        let lock_dotdot = file_mutation_lock(&dotdot_path);
        assert!(Arc::ptr_eq(&lock_canonical, &lock_dotdot));

        #[cfg(unix)]
        {
            let link_root = directory.path().join("link");
            std::os::unix::fs::symlink(&real_root, &link_root).unwrap();
            // Direct symlink parent directory is refused symmetrically on load.
            let direct_symlink_parent = link_root.join("direct.env");
            let err = LocalSecretStore::load(&direct_symlink_parent).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err:?}");

            // `file_mutation_lock` still canonicalizes through symlinked ancestors, while
            // `LocalSecretStore::load` refuses symlinked ancestors symmetrically with `save_atomic`.
            let linked_profile_path = link_root.join("profile").join("shared.env");
            let lock_linked = file_mutation_lock(&linked_profile_path);
            assert!(Arc::ptr_eq(&lock_canonical, &lock_linked));
            let ancestor_err = LocalSecretStore::load(&linked_profile_path).unwrap_err();
            assert!(
                matches!(ancestor_err, HermesError::Security(_)),
                "{ancestor_err:?}"
            );

            let first = LocalSecretStore::load(&dotdot_path).unwrap();
            let second = LocalSecretStore::load(&canonical_path).unwrap();

            // Verify both handles can persist individually.
            let rev1 = first
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("from-dotdot".to_owned()),
                    SecretLevel::Agent,
                    Some(0),
                )
                .unwrap();
            assert_eq!(rev1, 1);
            assert!(!profile_dir.join("sub").exists());
            let rev2 = second
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("from-linked".to_owned()),
                    SecretLevel::Agent,
                    Some(1),
                )
                .unwrap();
            assert_eq!(rev2, 2);

            // Verify concurrent CAS races across aliased paths serialize cleanly on every round.
            for expected in 2..7 {
                let barrier = Arc::new(Barrier::new(2));
                let writers = [(first.clone(), "dotdot"), (second.clone(), "linked")].map(
                    |(store, value)| {
                        let barrier = Arc::clone(&barrier);
                        thread::spawn(move || {
                            barrier.wait();
                            match store.set_with_revision(
                                "TOKEN",
                                Zeroizing::new(format!("{value}-{expected}")),
                                SecretLevel::Agent,
                                Some(expected),
                            ) {
                                Ok(revision) => revision,
                                Err(HermesError::Conflict(_)) => 0,
                                Err(error) => panic!("unexpected write failure: {error}"),
                            }
                        })
                    },
                );
                let mut revisions = writers.map(|writer| writer.join().unwrap());
                revisions.sort_unstable();
                assert_eq!(revisions, [0, expected + 1]);
            }
            assert_eq!(first.revision("TOKEN").unwrap(), Some(7));
            assert_eq!(second.revision("TOKEN").unwrap(), Some(7));
            assert!(!profile_dir.join("sub").exists());
        }
    }

    #[test]
    fn isolated_scopes_ignore_ambient_file_env_and_reject_dangling_symlinks_and_preserve_cr() {
        use super::{SecretScope, quote_env_value, unquote_env_value};

        let directory = tempfile::tempdir().unwrap();
        let host_secret_file = directory.path().join("host-gateway-token");
        write_test_env(&host_secret_file, "host-super-secret-token\n");

        let isolated_path = directory.path().join("isolated.env");
        let mut isolated = SecretScope::load_with_file_env(&isolated_path, false, |env_key| {
            (env_key == "HERMES_GATEWAY_BEARER_TOKEN_FILE")
                .then(|| host_secret_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(!isolated.allows_process_env_fallback());
        assert!(isolated.get("HERMES_GATEWAY_BEARER_TOKEN").is_none());
        isolated.set("TENANT_KEY", "line1\rline2\\end").unwrap();
        isolated.save_atomic().unwrap();

        let on_disk = std::fs::read_to_string(&isolated_path).unwrap();
        assert!(!on_disk.contains("host-super-secret-token"));
        let reloaded = SecretScope::load(&isolated_path, false).unwrap();
        assert_eq!(
            reloaded.get("TENANT_KEY").unwrap().as_str(),
            "line1\rline2\\end"
        );
        assert_eq!(
            unquote_env_value(&quote_env_value("a\rb\nc\\d\te")),
            "a\rb\nc\\d\te"
        );

        let default_path = directory.path().join("default.env");
        let default_scope = SecretScope::load_with_file_env(&default_path, true, |env_key| {
            (env_key == "HERMES_GATEWAY_BEARER_TOKEN_FILE")
                .then(|| host_secret_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(default_scope.allows_process_env_fallback());
        assert_eq!(
            default_scope
                .get("HERMES_GATEWAY_BEARER_TOKEN")
                .unwrap()
                .as_str(),
            "host-super-secret-token"
        );

        #[cfg(unix)]
        {
            let dangling = directory.path().join("dangling.env");
            std::os::unix::fs::symlink(directory.path().join("nonexistent-target"), &dangling)
                .unwrap();
            let err = SecretScope::load(&dangling, false).unwrap_err();
            assert!(err.to_string().contains("refusing symlink"), "{err}");

            // save_atomic must also refuse symlink destination and leave no temp files behind.
            let scope_to_symlink = SecretScope {
                path: Some(dangling.clone()),
                entries: std::collections::BTreeMap::new(),
                file_entries: std::collections::BTreeMap::new(),
                revisions: std::collections::BTreeMap::new(),
                fallback_process_env: false,
            };
            let save_err = scope_to_symlink.save_atomic().unwrap_err();
            assert!(
                save_err.to_string().contains("refusing symlink"),
                "{save_err}"
            );
            let leftover_temps: Vec<_> = std::fs::read_dir(directory.path())
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| entry.file_name().to_string_lossy().contains(".env.tmp."))
                .collect();
            assert!(leftover_temps.is_empty());
        }
    }

    #[test]
    fn hr15_and_hr18_save_atomic_limits_symlink_ancestors_error_paths_and_quotes() {
        use super::{
            LocalSecretStore, MAX_ENV_FILE_BYTES, SecretLevel, SecretScope, SecretStore,
            unquote_env_value,
        };
        use zeroize::Zeroizing;

        // Single-quoted values are verbatim; double-quoted values unescape.
        assert_eq!(unquote_env_value(r#"'a\nb\"c\\d'"#), r#"a\nb\"c\\d"#);
        assert_eq!(unquote_env_value(r#""a\nb\"c\\d""#), "a\nb\"c\\d");

        let dir = tempfile::tempdir().unwrap();
        let env_path = dir.path().join(".env");
        let store = LocalSecretStore::load(&env_path).unwrap();
        store
            .set(
                "TELEGRAM_ALLOWED_CHATS",
                Zeroizing::new("7,-100".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        let before = std::fs::read_to_string(&env_path).unwrap();

        // Invalid TELEGRAM_ALLOWED_CHATS and > 1 MiB writes fail without overwriting `.env`.
        for bad in ["", "   ", ",", "abc", "7,abc"] {
            assert!(
                store
                    .set(
                        "TELEGRAM_ALLOWED_CHATS",
                        Zeroizing::new(bad.to_owned()),
                        SecretLevel::Agent,
                    )
                    .is_err(),
                "expected rejection for '{bad}'"
            );
            assert_eq!(std::fs::read_to_string(&env_path).unwrap(), before);
        }
        let oversized = "x".repeat(usize::try_from(MAX_ENV_FILE_BYTES).unwrap() + 1);
        assert!(
            store
                .set("BIG_KEY", Zeroizing::new(oversized), SecretLevel::Agent)
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&env_path).unwrap(), before);
        assert!(SecretScope::load(&env_path, false).is_ok());

        // read_secret_file omits raw file paths from error messages.
        let secret_marker = "secret-mount-path-marker-991";
        let missing = dir.path().join(secret_marker);
        let err = read_secret_file(&missing, "OPENAI_API_KEY")
            .unwrap_err()
            .to_string();
        assert!(err.contains("OPENAI_API_KEY_FILE"));
        assert!(!err.contains(secret_marker), "{err}");

        let as_dir = dir.path().join(format!("{secret_marker}-dir"));
        std::fs::create_dir(&as_dir).unwrap();
        let err = read_secret_file(&as_dir, "OPENAI_API_KEY")
            .unwrap_err()
            .to_string();
        assert!(!err.contains(secret_marker), "{err}");

        let bad_chats = dir.path().join(format!("{secret_marker}-chats"));
        write_test_env(&bad_chats, "abc\n");
        let err = read_secret_file(&bad_chats, "TELEGRAM_ALLOWED_CHATS")
            .unwrap_err()
            .to_string();
        assert!(err.contains("TELEGRAM_ALLOWED_CHATS_FILE"));
        assert!(!err.contains(secret_marker), "{err}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};

            let unreadable = dir.path().join(format!("{secret_marker}-mode0"));
            std::fs::write(&unreadable, "val").unwrap();
            std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
            let err = read_secret_file(&unreadable, "OPENAI_API_KEY")
                .unwrap_err()
                .to_string();
            assert!(!err.contains(secret_marker), "{err}");

            // Grandparent symlink ancestor is rejected on SecretScope::load.
            let real_anc = dir.path().join("real-anc");
            std::fs::create_dir_all(real_anc.join("sub")).unwrap();
            let link_anc = dir.path().join("link-anc");
            symlink(&real_anc, &link_anc).unwrap();
            let err = SecretScope::load(&link_anc.join("sub").join(".env"), false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("refusing symlink"), "{err}");

            // Nonexistent component before `..` cannot mask a symlink ancestor prior to canonicalization.
            let masked = dir
                .path()
                .join("missing")
                .join("..")
                .join("link-anc")
                .join(".env");
            assert!(matches!(
                LocalSecretStore::load(&masked),
                Err(super::HermesError::Security(_))
            ));
        }
    }
}
