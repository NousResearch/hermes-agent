//! Internal security, HTTP, digest, and atomic-I/O helpers shared by `hermes-ecosystem` modules.

use std::net::SocketAddr;
use std::path::{Component, Path};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::redirect::Policy;
use reqwest::{Client, Response};
use url::{Host, Url};
use uuid::Uuid;

/// Default outbound HTTP timeout in seconds.
pub(crate) const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 30;

/// Maximum identifier length for skill/plugin slugs.
pub(crate) const MAX_SLUG_LEN: usize = 64;

/// Atomically write `bytes` to `path` with owner-only `0600` permissions on Unix.
///
/// Refuses symlink targets, ensures parent directories exist with `0700` permissions,
/// creates a uniquely named temporary file directly with `0600` mode (no `0644 -> 0600`
/// umask race), syncs it, and renames it into place.
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    reject_symlink(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        ensure_private_dir(parent)?;
    }

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("state");
    let tmp_name = format!(".{file_name}.tmp.{}", Uuid::new_v4());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => Path::new(&tmp_name).to_path_buf(),
    };

    if let Err(err) = write_private_new(&tmp_path, bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(HermesError::Io(err));
    }

    Ok(())
}

/// Refuse `path` if it already exists as a symlink.
pub(crate) fn reject_symlink(path: &Path) -> HermesResult<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "refusing symlink target '{}'",
            path.display()
        )));
    }
    Ok(())
}

/// Read a regular file on disk while enforcing a strict upper byte limit (`max_bytes`).
///
/// Refuses symlinks and non-regular files, verifies metadata size prior to allocating,
/// and enforces the limit again with [`std::io::Read::take`] to defeat concurrent file growth.
pub(crate) fn read_file_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<Vec<u8>> {
    use std::io::Read;

    let lmeta = std::fs::symlink_metadata(path)?;
    if lmeta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {kind} '{}'",
            path.display()
        )));
    }
    if !lmeta.is_file() {
        return Err(HermesError::Validation(format!(
            "{kind} '{}' is not a regular file",
            path.display()
        )));
    }
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if lmeta.len() > max_u64 {
        return Err(HermesError::Security(format!(
            "{kind} '{}' size ({} bytes) exceeds limit ({max_bytes} bytes)",
            path.display(),
            lmeta.len()
        )));
    }

    let file = std::fs::File::open(path)?;
    let fmeta = file.metadata()?;
    if !fmeta.is_file() {
        return Err(HermesError::Validation(format!(
            "{kind} '{}' is not a regular file",
            path.display()
        )));
    }
    if fmeta.len() > max_u64 {
        return Err(HermesError::Security(format!(
            "{kind} '{}' size ({} bytes) exceeds limit ({max_bytes} bytes)",
            path.display(),
            fmeta.len()
        )));
    }

    let mut bytes = Vec::new();
    let mut reader = file.take(max_u64.saturating_add(1));
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "{kind} '{}' exceeded limit ({max_bytes} bytes) while reading",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Read a UTF-8 regular file on disk while enforcing a strict upper byte limit (`max_bytes`).
pub(crate) fn read_to_string_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<String> {
    let bytes = read_file_bounded(path, max_bytes, kind)?;
    String::from_utf8(bytes).map_err(|err| {
        HermesError::Validation(format!(
            "{kind} '{}' is not valid UTF-8: {err}",
            path.display()
        ))
    })
}

#[cfg(unix)]
fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Validate `raw_url` against [`SsrfPolicy`] (including DNS resolution) and construct a
/// [`reqwest::Client`] pinned to the validated socket addresses with `redirect::Policy::none()`
/// and `.no_proxy()` so ambient proxy variables cannot bypass DNS pinning.
pub(crate) async fn resolve_and_build_client(
    raw_url: &str,
    allow_private: bool,
    timeout_secs: u64,
) -> HermesResult<(Url, Client)> {
    let owned_url = raw_url.to_owned();
    let (validated_url, pinned_addrs): (Url, Vec<SocketAddr>) =
        tokio::task::spawn_blocking(move || {
            SsrfPolicy::resolve_and_validate_url(&owned_url, allow_private)
        })
        .await
        .map_err(|err| HermesError::Protocol(format!("URL resolution task failed: {err}")))??;

    let mut builder = Client::builder().redirect(Policy::none()).no_proxy();
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, &pinned_addrs);
    }
    let client = builder
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(concat!("hermes-ecosystem/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| {
            HermesError::Protocol(format!("HTTP client initialization failed: {err}"))
        })?;

    Ok((validated_url, client))
}

/// Reject any 3xx redirect response returned when `redirect::Policy::none()` is active.
pub(crate) fn reject_redirect(response: &Response) -> HermesResult<()> {
    if response.status().is_redirection() {
        return Err(HermesError::Security(format!(
            "HTTP redirect ({}) refused by redirect policy",
            response.status()
        )));
    }
    Ok(())
}

/// Read an HTTP response body while enforcing an upper byte limit (`max_bytes`).
///
/// Fails closed if `Content-Length` or the streamed payload exceeds `max_bytes`.
pub(crate) async fn read_bounded_bytes(
    mut response: Response,
    max_bytes: usize,
) -> HermesResult<Vec<u8>> {
    if let Some(length) = response.content_length()
        && length > max_bytes as u64
    {
        return Err(HermesError::Security(format!(
            "response body size ({length} bytes) exceeds limit ({max_bytes} bytes)"
        )));
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| HermesError::Protocol(format!("failed reading HTTP body: {err}")))?
    {
        let next_len = bytes.len().saturating_add(chunk.len());
        if next_len > max_bytes {
            return Err(HermesError::Security(format!(
                "streamed response body exceeded limit ({max_bytes} bytes)"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Perform a bounded download with explicit HTTPS transport policy.
pub(crate) async fn http_get_bounded_with_policy(
    raw_url: &str,
    allow_private: bool,
    timeout_secs: u64,
    max_bytes: usize,
    require_https: bool,
) -> HermesResult<Vec<u8>> {
    enforce_https_download(raw_url, require_https)?;
    let (url, client) = resolve_and_build_client(raw_url, allow_private, timeout_secs).await?;
    let response = client.get(url).send().await.map_err(|err| {
        let detail = Redactor::redact_text(&err.without_url().to_string(), None);
        HermesError::Protocol(format!("HTTP GET failed: {detail}"))
    })?;
    reject_redirect(&response)?;
    if !response.status().is_success() {
        return Err(HermesError::Protocol(format!(
            "HTTP GET failed with status {}",
            response.status()
        )));
    }
    read_bounded_bytes(response, max_bytes).await
}

/// Enforce `security.require_https_downloads` without forbidding explicit
/// loopback HTTP used by local mirrors and test servers.
pub(crate) fn enforce_https_download(raw_url: &str, required: bool) -> HermesResult<()> {
    if !required {
        return Ok(());
    }
    let parsed = Url::parse(raw_url)
        .map_err(|error| HermesError::Validation(format!("invalid download URL: {error}")))?;
    if parsed.scheme() == "https" {
        return Ok(());
    }
    let loopback = match parsed.host() {
        Some(Host::Domain(domain)) => {
            domain.eq_ignore_ascii_case("localhost")
                || domain
                    .rsplit_once('.')
                    .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case("localhost"))
        }
        Some(Host::Ipv4(address)) => address.is_loopback(),
        Some(Host::Ipv6(address)) => address.is_loopback(),
        None => false,
    };
    if parsed.scheme() == "http" && loopback {
        return Ok(());
    }
    Err(HermesError::Security(format!(
        "refusing non-https url: {raw_url} (security.require_https_downloads is on)"
    )))
}

/// Validate a 64-character hex SHA-256 string and return its normalized lowercase representation.
pub(crate) fn normalize_sha256_hex(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(format!(
            "invalid SHA-256 hex digest (expected 64 hex chars, got {} chars)",
            trimmed.len()
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Verify that `bytes` match `expected_hex` using constant-time digest comparison.
///
/// Returns the computed lowercase SHA-256 hex digest on success.
pub(crate) fn verify_sha256_hex(bytes: &[u8], expected_hex: &str) -> HermesResult<String> {
    let expected = normalize_sha256_hex(expected_hex)?;
    let actual = Redactor::sha256_hex(bytes);
    if !Redactor::constant_time_eq(actual.as_bytes(), expected.as_bytes()) {
        return Err(HermesError::Security(format!(
            "SHA-256 digest mismatch: expected {expected}, computed {actual}"
        )));
    }
    Ok(actual)
}

/// Validate a strict slug identifier (`[a-z0-9][a-z0-9_-]{0,63}`).
pub(crate) fn validate_slug(value: &str, kind: &str) -> HermesResult<()> {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_SLUG_LEN {
        return Err(HermesError::Validation(format!(
            "{kind} name '{value}' must be 1..={MAX_SLUG_LEN} ASCII characters"
        )));
    }
    let head_ok = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    let tail_ok = bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_');
    if !head_ok || !tail_ok {
        return Err(HermesError::Validation(format!(
            "invalid {kind} name '{value}': must match [a-z0-9][a-z0-9_-]*"
        )));
    }
    Ok(())
}

/// Validate a relative path string with no traversal, root/prefix, backslashes, or NUL bytes.
pub(crate) fn validate_safe_relative_path(raw: &str, kind: &str) -> HermesResult<()> {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') {
        return Err(HermesError::Security(format!(
            "invalid {kind} relative path '{raw}'"
        )));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(HermesError::Security(format!(
            "{kind} path '{raw}' must be relative"
        )));
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(HermesError::Security(format!(
                    "{kind} path '{raw}' contains forbidden path traversal or root component"
                )));
            }
        }
    }
    if !has_normal {
        return Err(HermesError::Security(format!(
            "{kind} path '{raw}' has no file component"
        )));
    }
    Ok(())
}
