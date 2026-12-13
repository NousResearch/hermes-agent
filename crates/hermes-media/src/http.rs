//! Hardened HTTP plumbing shared by the media transports.
//!
//! Every transport builds its client through [`build_client`], which disables
//! redirects and applies explicit connect/request deadlines. Response payloads are
//! always streamed through [`read_bounded_response`] so a hostile or buggy upstream
//! cannot force unbounded allocation. Error bodies pass through
//! [`sanitize_secret_text`] before they become part of a [`hermes_core::HermesError`],
//! which keeps provider keys out of logs and model-visible messages.

use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::{Client, Response, StatusCode};
use url::{Host, Url};

/// Largest error payload retained from a failed HTTP response.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Maximum number of characters of an error body folded into an error message.
const MAX_ERROR_TEXT_CHARS: usize = 2_048;

/// Connect deadline applied to every media HTTP client.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Build a hardened HTTP client with redirects disabled and the supplied deadline.
pub(crate) fn build_client(timeout: Duration) -> HermesResult<Client> {
    Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout)
        .build()
        .map_err(|error| {
            HermesError::Provider(format!(
                "failed to build media HTTP client: {}",
                Redactor::redact_text(&error.to_string(), None)
            ))
        })
}

/// Validate an outbound media endpoint against [`SsrfPolicy`].
///
/// The check is strict by default. Passing `allow_loopback` permits only loopback
/// destinations (`127.0.0.0/8`, `::1`, `localhost`, or `*.localhost`) so local mock
/// servers and on-device gateways can be exercised; private, link-local, and cloud
/// metadata addresses remain blocked.
pub fn validate_media_endpoint(raw_url: &str, allow_loopback: bool) -> HermesResult<Url> {
    let parsed = Url::parse(raw_url).map_err(|error| {
        HermesError::Validation(format!(
            "media endpoint is not a valid URL: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?;
    match SsrfPolicy::validate_url(raw_url, false) {
        Ok(url) => Ok(url),
        Err(_) if allow_loopback && host_is_loopback(&parsed) => {
            SsrfPolicy::validate_url(raw_url, true).map_err(sanitize_endpoint_error)
        }
        Err(error) => Err(sanitize_endpoint_error(error)),
    }
}

/// Wrap the SSRF rejection so no credential-bearing URL is echoed verbatim.
fn sanitize_endpoint_error(error: HermesError) -> HermesError {
    match error {
        HermesError::Security(reason) => HermesError::Security(format!(
            "media endpoint rejected by SSRF policy: {}",
            Redactor::redact_text(&reason, None)
        )),
        other => other,
    }
}

/// Whether a parsed URL targets only the local loopback interface.
fn host_is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(address)) => address.is_loopback(),
        Some(Host::Ipv6(address)) => address.is_loopback(),
        Some(Host::Domain(domain)) => {
            let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
            normalized == "localhost" || normalized.ends_with(".localhost")
        }
        None => false,
    }
}

/// Append an API suffix to an already validated base URL.
///
/// The base may be an origin (`https://api.openai.com`) or already include `/v1`;
/// a leading `v1/` in `suffix` is de-duplicated. Query and fragment components from
/// the base are discarded so credentials cannot ride along in a query string.
pub(crate) fn join_endpoint(base: &Url, suffix: &str) -> HermesResult<Url> {
    let mut suffix = suffix.trim_matches('/');
    if suffix.is_empty() {
        return Err(HermesError::Validation(
            "API endpoint suffix must not be empty".to_owned(),
        ));
    }
    if suffix
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(HermesError::Validation(format!(
            "API endpoint suffix '{suffix}' contains an unsafe path segment"
        )));
    }
    let mut base_path = base.path().trim_end_matches('/').to_owned();
    if base_path.ends_with("/v1")
        && let Some(rest) = suffix.strip_prefix("v1/")
    {
        suffix = rest;
    }
    base_path.push('/');
    base_path.push_str(suffix);
    let mut url = base.clone();
    url.set_path(&base_path);
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

/// Resolve a server-provided absolute or relative job URL and validate it.
pub(crate) fn resolve_server_url(base: &Url, raw: &str, allow_loopback: bool) -> HermesResult<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "server returned an empty polling URL".to_owned(),
        ));
    }
    let candidate = if Url::parse(trimmed).is_ok() {
        trimmed.to_owned()
    } else {
        base.join(trimmed)
            .map_err(|error| {
                HermesError::Provider(format!(
                    "server returned an unusable polling URL: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?
            .to_string()
    };
    validate_media_endpoint(&candidate, allow_loopback)
}

/// Read at most `limit` response bytes, rejecting an oversized payload.
pub(crate) async fn read_bounded_response(
    mut response: Response,
    limit: usize,
    label: &str,
) -> HermesResult<Vec<u8>> {
    if let Some(length) = response.content_length()
        && length > u64::try_from(limit).unwrap_or(u64::MAX)
    {
        return Err(HermesError::Provider(format!(
            "{label} declared {length} bytes, exceeding the {limit}-byte limit"
        )));
    }
    let mut payload = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "{label} body stream failed: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })? {
        if payload.len().saturating_add(chunk.len()) > limit {
            return Err(HermesError::Provider(format!(
                "{label} response exceeded the {limit}-byte limit"
            )));
        }
        payload.extend_from_slice(&chunk);
    }
    Ok(payload)
}

/// Drain a bounded, lossy UTF-8 error body for inclusion in diagnostics.
pub(crate) async fn read_error_body(response: Response) -> String {
    match read_bounded_response(response, MAX_ERROR_BODY_BYTES, "provider error").await {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => "<unreadable error body>".to_owned(),
    }
}

/// Build a redacted provider error for a non-success HTTP status.
pub(crate) fn status_error(
    provider: &str,
    status: StatusCode,
    body: &str,
    secret: Option<&str>,
) -> HermesError {
    let sanitized = sanitize_secret_text(body, secret);
    let trimmed = sanitized.trim();
    let summary = if trimmed.is_empty() {
        status
            .canonical_reason()
            .unwrap_or("no status description")
            .to_owned()
    } else {
        truncate_chars(trimmed, MAX_ERROR_TEXT_CHARS)
    };
    HermesError::Provider(format!(
        "{provider} returned HTTP {}: {summary}",
        status.as_u16()
    ))
}

/// Redact known secret shapes and one explicit secret value from `text`.
pub(crate) fn sanitize_secret_text(text: &str, secret: Option<&str>) -> String {
    let mut sanitized = Redactor::redact_text(text, None);
    if let Some(secret) = secret
        && secret.len() >= 4
    {
        sanitized = sanitized.replace(secret, "[REDACTED]");
    }
    sanitized
}

/// Convert a reqwest transport failure into a redacted provider error.
pub(crate) fn transport_error(provider: &str, error: &reqwest::Error) -> HermesError {
    HermesError::Provider(format!(
        "{provider} request failed: {}",
        Redactor::redact_text(&error.to_string(), None)
    ))
}

/// Parse a bounded JSON response without echoing its payload on failure.
pub(crate) fn parse_json_response(bytes: &[u8], provider: &str) -> HermesResult<serde_json::Value> {
    serde_json::from_slice(bytes).map_err(|error| {
        HermesError::Provider(format!(
            "{provider} returned invalid JSON: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })
}

/// Truncate `text` to at most `max_chars` Unicode scalar values.
pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut truncated: String = text.chars().take(max_chars).collect();
    truncated.push_str("...");
    truncated
}
