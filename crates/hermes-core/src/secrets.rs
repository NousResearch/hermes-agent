//! Profile-scoped `.env` secret store backed by `zeroize::Zeroizing`.
//!
//! Secrets are kept strictly per-profile and never mutated into global process
//! `std::env`, eliminating cross-profile secret leakage in multiplexed gateways.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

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
    "MAD_ROUTER_API_KEY",
    "RS_WORCH_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
];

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
    "MAD_ROUTER_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "RS_WORCH_TOKEN",
];

const MAX_SECRET_FILE_BYTES: u64 = 64 * 1024;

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
    /// missing from `.env` fall back to the launching process environment (default profile)
    /// and `<KEY>_FILE` mounts from the process environment are loaded into this scope.
    pub fn load(path: &Path, fallback_process_env: bool) -> HermesResult<Self> {
        Self::load_with_file_env(path, fallback_process_env, |key| std::env::var_os(key))
    }

    fn load_with_file_env<F>(
        path: &Path,
        fallback_process_env: bool,
        file_env: F,
    ) -> HermesResult<Self>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        let mut entries = BTreeMap::new();
        match std::fs::symlink_metadata(path) {
            Ok(meta) => {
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
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let mut scope = Self {
            path: Some(path.to_path_buf()),
            entries,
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
        for key in FILE_BACKED_ENV_KEYS {
            let file_key = format!("{key}_FILE");
            let Some(path) = file_env(&file_key) else {
                continue;
            };
            let value = read_secret_file(Path::new(&path), key)?;
            self.set(key, value.as_str())?;
        }
        Ok(())
    }

    fn validate_telegram_chat_allowlist(&self) -> HermesResult<()> {
        const KEY: &str = "TELEGRAM_ALLOWED_CHATS";
        let configured = self.entries.contains_key(KEY)
            || (self.fallback_process_env && std::env::var_os(KEY).is_some());
        let value = self.entries.get(KEY).cloned().or_else(|| {
            self.fallback_process_env
                .then(|| std::env::var(KEY).ok().map(Zeroizing::new))
                .flatten()
        });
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
        let mut buf = Zeroizing::new(String::new());
        for (k, v) in &self.entries {
            buf.push_str(k);
            buf.push('=');
            buf.push_str(&quote_env_value(v));
            buf.push('\n');
        }
        let tmp = path.with_extension(format!("env.tmp.{}", uuid::Uuid::new_v4()));
        if let Err(err) = crate::paths::write_private_new(&tmp, buf.as_bytes()) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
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

    /// List key names visible in the bound profile, sorted and unique.
    fn names(&self) -> HermesResult<Vec<String>>;

    /// Create or replace a key at `level` in the bound profile.
    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()>;

    /// Delete a key at `level`, returning whether this store contained it.
    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool>;
}

/// A profile-pinned view of a [`SecretScope`].
///
/// Clones share only the exact scope from which they were created. Reads never
/// consult process-environment fallback, and every mutation is validated,
/// persisted before becoming visible, and confined to the same backing scope.
#[derive(Clone)]
pub struct ScopeBoundSecretStore {
    scope: Arc<RwLock<SecretScope>>,
}

impl fmt::Debug for ScopeBoundSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scope = self.read_scope();
        f.debug_struct("ScopeBoundSecretStore")
            .field("path", &scope.path)
            .field("keys", &scope.entries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl ScopeBoundSecretStore {
    fn from_shared(scope: Arc<RwLock<SecretScope>>) -> Self {
        Self { scope }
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
}

impl SecretStore for ScopeBoundSecretStore {
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>> {
        let key = validate_env_key(name)?;
        let scope = self.read_scope();
        Ok(scope
            .entries
            .get(&key)
            .filter(|value| !value.is_empty())
            .cloned())
    }

    fn names(&self) -> HermesResult<Vec<String>> {
        Ok(self.read_scope().keys())
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let mut next = scope.clone();
        next.set(&key, value.as_str())?;
        persist_mutation(&next, "set", &key)?;
        *scope = next;
        Ok(())
    }

    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let mut next = scope.clone();
        let removed = next.remove(&key);
        if !removed {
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
            bound: ScopeBoundSecretStore::from_shared(Arc::new(RwLock::new(scope))),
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

    fn names(&self) -> HermesResult<Vec<String>> {
        self.bound.names()
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        self.bound.set(name, value, level)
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
    value.split(',').all(|chat| chat.trim().is_empty())
}

/// Re-read an owner-only `<KEY>_FILE` mount into zeroizing memory.
///
/// This performs the same size, regular-file, UTF-8, and owner-readability
/// checks as startup file-secret loading and never puts the value in an error.
pub fn read_file_backed_secret(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    read_secret_file(path, key)
}

fn read_secret_file(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{key}_FILE must name a nonempty path"
        )));
    }
    let metadata = std::fs::metadata(path).map_err(|error| {
        HermesError::Config(format!(
            "cannot read {key}_FILE '{}': {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "{key}_FILE '{}' is not a regular file",
            path.display()
        )));
    }
    if metadata.len() > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeds the {MAX_SECRET_FILE_BYTES}-byte limit"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        if metadata.permissions().mode() & 0o400 == 0 {
            return Err(HermesError::Security(format!(
                "{key}_FILE '{}' must be owner-readable",
                path.display()
            )));
        }
    }
    let file = std::fs::File::open(path)?;
    let mut bytes = Zeroizing::new(Vec::new());
    file.take(MAX_SECRET_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeded the {MAX_SECRET_FILE_BYTES}-byte limit while reading"
        )));
    }
    let mut value =
        Zeroizing::new(String::from_utf8(std::mem::take(&mut *bytes)).map_err(|_| {
            HermesError::Validation(format!("{key}_FILE must contain valid UTF-8"))
        })?);
    let trimmed_len = value.trim_end_matches(['\r', '\n']).len();
    value.truncate(trimmed_len);
    if key == "TELEGRAM_ALLOWED_CHATS" && telegram_chat_list_is_empty(value.as_str()) {
        return Err(HermesError::Config(format!(
            "{key}_FILE '{}' must not be empty when chat restriction is configured",
            path.display()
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

    #[test]
    fn file_backed_secrets_trim_newlines_and_require_owner_readability() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("telegram-token");
        std::fs::write(&path, "synthetic-token\r\n\n").unwrap();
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

    #[test]
    fn telegram_allowed_chats_rejects_blank_and_comma_only_configuration() {
        assert!(KNOWN_ENV_SECRET_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));
        assert!(super::FILE_BACKED_ENV_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("allowed-chats");
        for value in ["  \r\n", ",", ", ,"] {
            std::fs::write(&path, value).unwrap();
            let error = read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS").unwrap_err();
            assert!(error.to_string().contains("must not be empty"));
        }
        std::fs::write(&path, "7,-100\n").unwrap();
        assert_eq!(
            read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS")
                .unwrap()
                .as_str(),
            "7,-100"
        );

        let env_path = directory.path().join(".env");
        for value in ["   ", ",", ", ,"] {
            std::fs::write(&env_path, format!("TELEGRAM_ALLOWED_CHATS={value}\n")).unwrap();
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
    fn isolated_scopes_ignore_ambient_file_env_and_reject_dangling_symlinks_and_preserve_cr() {
        use super::{SecretScope, quote_env_value, unquote_env_value};

        let directory = tempfile::tempdir().unwrap();
        let host_secret_file = directory.path().join("host-gateway-token");
        std::fs::write(&host_secret_file, "host-super-secret-token\n").unwrap();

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
}
