//! LLM provider transports, model catalog, credential pooling, and routing for Hermes.

#![forbid(unsafe_code)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use futures_util::StreamExt;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::{Client, ClientBuilder};
use serde_json::Value;
use tokio::sync::Semaphore;
use url::{Host, Url};

pub mod anthropic;
pub mod catalog;
pub mod credential_reload;
pub mod diagnostics;
pub mod failure;
pub mod openai;
pub mod pool;
pub mod prompt_caching;
pub mod responses;
pub mod router;
pub mod types;

pub use anthropic::AnthropicProvider;
pub use catalog::{
    ModelCatalog, ModelInfo, OPENAI_COMPATIBLE_PRESETS, ProviderPreset, find_provider_preset,
    list_provider_presets,
};
pub use credential_reload::{CredentialReload, FileCredentialReload, SecretStoreCredentialReload};
pub use failure::{
    ProviderFailureClass, ProviderFailureVerdict, ProviderTurnTracker, RouteAttemptTally,
    TurnFailureFields,
};
pub use openai::OpenAiCompatibleProvider;
pub use pool::{
    CredentialAuthError, CredentialAuthType, CredentialPool, CredentialPoolSummary,
    CredentialState, LIVE_RETRY_WAIT_CAP, PooledCredential, RetryConfig, compute_backoff,
    is_retryable_status,
};
pub use prompt_caching::{
    CacheControlOptions, CacheTtl, PromptCachePlan, apply_anthropic_cache_control,
    build_prompt_cache_plan, is_one_shot_request,
};
pub use responses::OpenAiResponsesProvider;
pub use router::{
    AuxiliaryTask, DEFAULT_FALLBACK_COOLDOWN, FallbackEntry, FallbackProvider, ProviderRoute,
    ProviderRouter,
};
pub use types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, MockProvider, ProviderError, StreamChunk,
    ToolChoice, ToolDefinition,
};

const PROVIDER_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
const PROVIDER_TCP_KEEPALIVE: Duration = Duration::from_secs(20);
const PROVIDER_POOL_MAX_IDLE_PER_HOST: usize = 20;
const PROVIDER_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard wall-clock cap covering request construction, connection setup, and
/// upload up to receipt of response headers.
///
/// Non-streaming clients apply it to the whole exchange. Streaming clients
/// replace the whole-request bound with idle and total stream deadlines and rely
/// on [`send_request_with_timeout`] to bound the upload/write phase.
pub(crate) const PROVIDER_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Sanitized message surfaced when the request deadline elapses before
/// response headers arrive.
///
/// Deliberately static: it never includes the URL, credentials, or request
/// body.
pub(crate) const PROVIDER_REQUEST_TIMEOUT_MESSAGE: &str =
    "provider request timed out before response headers";

/// Maximum quiet interval tolerated between provider stream chunks.
///
/// The bound resets after every received chunk. A separate total deadline and
/// line ceiling bound streams that continually produce comments or empty data.
pub(crate) const PROVIDER_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub(crate) const PROVIDER_STREAM_IDLE_TIMEOUT_MESSAGE: &str =
    "provider stream timed out after idle period";

/// Maximum wall-clock duration of one provider SSE stream.
pub(crate) const PROVIDER_STREAM_MAX_DURATION: Duration = Duration::from_mins(30);
pub(crate) const PROVIDER_STREAM_MAX_DURATION_MESSAGE: &str =
    "provider stream exceeded maximum total duration";
/// Maximum number of lines processed from one provider SSE stream.
pub(crate) const MAX_SSE_LINES_PER_STREAM: usize = 200_000;

/// Maximum buffered bytes permitted for one newline-delimited SSE frame.
pub(crate) const MAX_SSE_BUFFER_BYTES: usize = 4 * 1024 * 1024;
/// Maximum byte length permitted for a non-streaming JSON provider response.
pub(crate) const MAX_PROVIDER_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum raw byte length read from an error response body before redaction.
pub(crate) const MAX_PROVIDER_ERROR_BYTES: usize = 64 * 1024;
/// Maximum Unicode scalar count retained in formatted provider error bodies.
pub(crate) const MAX_ERROR_DISPLAY_CHARS: usize = 8_192;
/// Maximum Unicode scalar count retained in SSE error / trailing-event snippets.
pub(crate) const MAX_SSE_EVENT_ERROR_CHARS: usize = 1_024;
/// Maximum cumulative output bytes (`content` + `reasoning` + `pending` tool calls) in SSE.
pub(crate) const MAX_SSE_ACCUMULATED_BYTES: usize = 16 * 1024 * 1024;
/// Maximum tool-call entries permitted in a single provider response or SSE stream.
pub const MAX_PENDING_TOOL_CALLS: usize = 256;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_LOOKUP_SEMAPHORE: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(DNS_LOOKUP_CONCURRENCY)));

fn hardened_client_builder_base() -> ClientBuilder {
    hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(PROVIDER_CONNECT_TIMEOUT)
        .pool_idle_timeout(PROVIDER_POOL_IDLE_TIMEOUT)
        .pool_max_idle_per_host(PROVIDER_POOL_MAX_IDLE_PER_HOST)
        .tcp_keepalive(PROVIDER_TCP_KEEPALIVE)
}

fn hardened_client_builder() -> ClientBuilder {
    hardened_client_builder_base().timeout(PROVIDER_REQUEST_TIMEOUT)
}

fn hardened_streaming_client_builder() -> ClientBuilder {
    hardened_client_builder_base().read_timeout(PROVIDER_STREAM_IDLE_TIMEOUT)
}

fn build_client(builder: ClientBuilder) -> HermesResult<Client> {
    builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build hardened HTTP client: {}",
            error.without_url()
        ))
    })
}

/// Build the hardened HTTP client shared by non-streaming provider transports.
///
/// Redirects and ambient proxies are disabled (preserving DNS-pinning guarantees),
/// connections time out after 30 seconds, and whole requests time out after five
/// minutes. Idle pooled sockets and TCP keep-alive probes use the same 20-second
/// bound as upstream's conservative proxy-safe policy, with at most 20 idle
/// sockets retained per host. Client construction never panics; a builder failure
/// is surfaced as [`HermesError::Provider`].
pub(crate) fn build_hardened_client() -> HermesResult<Client> {
    build_client(hardened_client_builder())
}

/// Build the hardened HTTP client shared by streaming provider transports.
///
/// The connect bound stays at 30 seconds, but the whole-request timeout is
/// replaced by [`PROVIDER_STREAM_IDLE_TIMEOUT`] applied to each socket read and
/// reset after every received chunk. Parsers separately enforce a total stream
/// deadline and line ceiling while stalled streams fail promptly.
pub(crate) fn build_hardened_streaming_client() -> HermesResult<Client> {
    build_client(hardened_streaming_client_builder())
}

fn build_pinned(
    mut builder: ClientBuilder,
    url: &Url,
    addrs: &[SocketAddr],
) -> HermesResult<Client> {
    if let Some(domain) = url.domain() {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    build_client(builder)
}

pub(crate) fn build_pinned_client(url: &Url, addrs: &[SocketAddr]) -> HermesResult<Client> {
    build_pinned(hardened_client_builder(), url, addrs)
}

pub(crate) fn build_pinned_streaming_client(
    url: &Url,
    addrs: &[SocketAddr],
) -> HermesResult<Client> {
    build_pinned(hardened_streaming_client_builder(), url, addrs)
}

/// Send one provider request with a hard deadline on the upload/write phase.
///
/// The deadline covers everything up to receipt of response headers. Transport
/// failures are handed to `map_transport` so every provider keeps its existing
/// label and credential scrubbing; an elapsed deadline yields a static
/// sanitized [`ProviderError::Http`] that never contains the URL, credentials,
/// or request body.
pub(crate) async fn send_request_with_timeout(
    request: reqwest::RequestBuilder,
    map_transport: impl FnOnce(reqwest::Error) -> ProviderError,
) -> Result<reqwest::Response, ProviderError> {
    match tokio::time::timeout(PROVIDER_REQUEST_TIMEOUT, request.send()).await {
        Ok(result) => result.map_err(map_transport),
        Err(_) => Err(ProviderError::Http(
            PROVIDER_REQUEST_TIMEOUT_MESSAGE.to_owned(),
        )),
    }
}

pub(crate) fn is_loopback_url(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        Some(Host::Domain(domain)) => domain
            .trim_end_matches('.')
            .eq_ignore_ascii_case("localhost"),
        None => false,
    }
}

fn is_forbidden_metadata_host(domain: &str) -> bool {
    let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "metadata.google.internal" | "metadata.goog" | "metadata"
    )
}

fn is_forbidden_metadata_or_link_local_v4(ip: Ipv4Addr) -> bool {
    ip.is_link_local()
        || ip.octets()[0] == 0
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip == Ipv4Addr::new(100, 100, 100, 200)
}

pub(crate) fn is_forbidden_metadata_or_link_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_metadata_or_link_local_v4(v4),
        IpAddr::V6(v6) => {
            if v6.is_unicast_link_local()
                || v6.is_unspecified()
                || v6.is_multicast()
                || v6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)
            {
                return true;
            }
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_forbidden_metadata_or_link_local_v4(mapped);
            }
            let segments = v6.segments();
            let embedded = match segments {
                // IPv4-translated (::ffff:0:0/96) and NAT64 well-known (64:ff9b::/96).
                [0, 0, 0, 0, 0xffff, 0, hi, lo] | [0x0064, 0xff9b, 0, 0, 0, 0, hi, lo] => {
                    Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
                }
                // Deprecated IPv4-compatible (::a.b.c.d), excluding :: and ::1.
                [0, 0, 0, 0, 0, 0, hi, lo] if (hi, lo) != (0, 0) && (hi, lo) != (0, 1) => {
                    Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
                }
                _ => None,
            };
            embedded.is_some_and(is_forbidden_metadata_or_link_local_v4)
        }
    }
}

fn check_provider_host_and_ip_always_blocked(url: &Url) -> HermesResult<()> {
    match url.host() {
        Some(Host::Domain(domain)) if is_forbidden_metadata_host(domain) => {
            Err(HermesError::Security(format!(
                "provider endpoint hostname '{domain}' is a blocked metadata host"
            )))
        }
        Some(Host::Ipv4(ip)) if is_forbidden_metadata_or_link_local(IpAddr::V4(ip)) => {
            Err(HermesError::Security(format!(
                "provider endpoint address {ip} is a blocked link-local, metadata, or special-use address"
            )))
        }
        Some(Host::Ipv6(ip)) if is_forbidden_metadata_or_link_local(IpAddr::V6(ip)) => {
            Err(HermesError::Security(format!(
                "provider endpoint address {ip} is a blocked link-local, metadata, or special-use address"
            )))
        }
        _ => Ok(()),
    }
}

/// Statically validate a provider `base_url` at construction time.
///
/// Rejects query strings, fragments, blocked link-local/metadata destinations
/// (even when `allow_private` is enabled), and plaintext `http://` on
/// non-loopback endpoints when credentials are configured or private endpoints
/// are disallowed.
pub(crate) fn validate_provider_base_url(
    base_url: &str,
    allow_private: bool,
    has_credentials: bool,
) -> HermesResult<Url> {
    let trimmed = base_url.trim();
    let validated = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_ssrf_error(error, trimmed, None))?;
    if validated.query().is_some() || validated.fragment().is_some() {
        return Err(HermesError::Validation(
            "provider base_url must not contain a query string or fragment".to_owned(),
        ));
    }
    check_provider_host_and_ip_always_blocked(&validated)?;
    if validated.scheme() != "https" && !is_loopback_url(&validated) {
        if has_credentials {
            return Err(HermesError::Validation(
                "refusing to configure provider credentials over plaintext HTTP for a non-loopback endpoint"
                    .to_owned(),
            ));
        }
        if !allow_private {
            return Err(HermesError::Validation(
                "provider base_url must use https:// for non-loopback endpoints when private endpoints are disallowed"
                    .to_owned(),
            ));
        }
    }
    Ok(validated)
}

async fn run_bounded_dns_lookup<T, F>(
    semaphore: &Arc<Semaphore>,
    timeout: Duration,
    lookup: F,
) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let deadline = tokio::time::Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| {
            HermesError::Timeout("provider DNS resolution timeout overflowed clock".to_owned())
        })?;
    let permit = tokio::time::timeout_at(deadline, Arc::clone(semaphore).acquire_owned())
        .await
        .map_err(|_| {
            HermesError::Timeout(
                "provider DNS resolution timed out waiting for a lookup slot".to_owned(),
            )
        })?
        .map_err(|error| {
            HermesError::Provider(format!("provider DNS lookup semaphore failed: {error}"))
        })?;
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        lookup()
    });
    tokio::time::timeout_at(deadline, task)
        .await
        .map_err(|_| HermesError::Timeout("provider DNS resolution timed out".to_owned()))?
        .map_err(|error| {
            HermesError::Provider(format!("provider DNS resolution task failed: {error}"))
        })?
}

/// Resolve and validate `endpoint`, returning the validated URL and a client
/// pinned to its resolved addresses (reusing `fallback_client` for IP literals).
///
/// `streaming` selects the idle-read-bounded client and its matching fallback
/// so SSE bodies are not capped by the non-streaming whole-request timeout.
pub(crate) async fn resolve_and_pin_provider_client(
    endpoint: &str,
    allow_private: bool,
    has_credential: bool,
    fallback_client: &Client,
    fallback_streaming_client: &Client,
    credential: Option<&str>,
    streaming: bool,
) -> Result<(Url, Client), ProviderError> {
    let parsed = Url::parse(endpoint)
        .map_err(|error| ProviderError::Ssrf(scrub_text(&error.to_string(), credential)))?;
    if has_credential && parsed.scheme() != "https" && !is_loopback_url(&parsed) {
        return Err(ProviderError::Ssrf(
            "refusing to send provider credentials over plaintext HTTP to a non-loopback endpoint"
                .to_owned(),
        ));
    }
    let owned_endpoint = endpoint.to_owned();
    let (validated_url, addrs) =
        run_bounded_dns_lookup(&DNS_LOOKUP_SEMAPHORE, DNS_LOOKUP_TIMEOUT, move || {
            let (url, addrs) = SsrfPolicy::resolve_and_validate_url(&owned_endpoint, allow_private)?;
            check_provider_host_and_ip_always_blocked(&url)?;
            for addr in &addrs {
                if is_forbidden_metadata_or_link_local(addr.ip()) {
                    return Err(HermesError::Security(format!(
                        "provider endpoint resolved to blocked link-local, metadata, or special-use address {}",
                        addr.ip()
                    )));
                }
            }
            Ok((url, addrs))
        })
        .await
        .map_err(|error| map_resolution_error(error, endpoint, credential))?;

    if has_credential
        && validated_url.scheme() != "https"
        && !addrs.iter().all(|addr| addr.ip().is_loopback())
    {
        return Err(ProviderError::Ssrf(
            "refusing to send provider credentials over plaintext HTTP to a non-loopback address"
                .to_owned(),
        ));
    }

    let client = if validated_url.domain().is_some() {
        let built = if streaming {
            build_pinned_streaming_client(&validated_url, &addrs)
        } else {
            build_pinned_client(&validated_url, &addrs)
        };
        built.map_err(|error| map_resolution_error(error, endpoint, credential))?
    } else if streaming {
        fallback_streaming_client.clone()
    } else {
        fallback_client.clone()
    };
    Ok((validated_url, client))
}

fn sanitize_url_message(message: &str, raw_url: &str, credential: Option<&str>) -> String {
    let without_raw = if raw_url.is_empty() {
        message.to_owned()
    } else {
        message.replace(raw_url, "[REDACTED_URL]")
    };
    scrub_text(&without_raw, credential)
}

fn sanitize_ssrf_error(error: HermesError, raw_url: &str, credential: Option<&str>) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url, credential))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url, credential))
        }
        other => HermesError::Security(sanitize_url_message(
            &other.to_string(),
            raw_url,
            credential,
        )),
    }
}

fn map_resolution_error(
    error: HermesError,
    raw_url: &str,
    credential: Option<&str>,
) -> ProviderError {
    match error {
        HermesError::Security(message) | HermesError::Validation(message) => {
            ProviderError::Ssrf(sanitize_url_message(&message, raw_url, credential))
        }
        other => ProviderError::Http(sanitize_url_message(
            &other.to_string(),
            raw_url,
            credential,
        )),
    }
}

/// Scrub the active explicit credential (when non-blank) before running [`Redactor::redact_text`].
pub(crate) fn scrub_text(text: &str, credential: Option<&str>) -> String {
    let scrubbed = match credential {
        Some(secret) if !secret.trim().is_empty() => text.replace(secret, "[REDACTED]"),
        _ => text.to_owned(),
    };
    Redactor::redact_text(&scrubbed, None)
}

/// Scrub `text` first (including the active explicit credential) and then truncate
/// to at most `max_chars` Unicode scalar values so secrets crossing the boundary
/// cannot leak partial fragments.
pub(crate) fn scrub_and_truncate(text: &str, credential: Option<&str>, max_chars: usize) -> String {
    scrub_text(text, credential)
        .chars()
        .take(max_chars)
        .collect()
}

pub(crate) fn transport_error(message: &str, credential: Option<&str>) -> ProviderError {
    ProviderError::Http(scrub_and_truncate(
        message,
        credential,
        MAX_SSE_EVENT_ERROR_CHARS,
    ))
}

pub(crate) fn protocol_error(
    message: impl Into<String>,
    credential: Option<&str>,
) -> ProviderError {
    ProviderError::InvalidResponse(scrub_and_truncate(
        &message.into(),
        credential,
        MAX_SSE_EVENT_ERROR_CHARS,
    ))
}

/// Await the next item from a provider body stream with an idle deadline.
///
/// The deadline resets after every received item. Callers that also need a
/// total wall-clock bound should use [`next_sse_chunk_with_limits`].
pub(crate) async fn next_chunk_with_timeout<S, T, E>(
    stream: &mut S,
    idle_timeout: Duration,
) -> Result<Option<Result<T, E>>, ProviderError>
where
    S: futures_util::Stream<Item = Result<T, E>> + Unpin,
{
    tokio::time::timeout(idle_timeout, stream.next())
        .await
        .map_err(|_| ProviderError::Http(PROVIDER_STREAM_IDLE_TIMEOUT_MESSAGE.to_owned()))
}

pub(crate) async fn next_sse_chunk_with_limits<S, T, E>(
    stream: &mut S,
    idle_timeout: Duration,
    stream_deadline: tokio::time::Instant,
) -> Result<Option<Result<T, E>>, ProviderError>
where
    S: futures_util::Stream<Item = Result<T, E>> + Unpin,
{
    let remaining = stream_deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err(ProviderError::Http(
            PROVIDER_STREAM_MAX_DURATION_MESSAGE.to_owned(),
        ));
    }
    let stream_expires_first = remaining <= idle_timeout;
    next_chunk_with_timeout(stream, idle_timeout.min(remaining))
        .await
        .map_err(|error| {
            if stream_expires_first {
                ProviderError::Http(PROVIDER_STREAM_MAX_DURATION_MESSAGE.to_owned())
            } else {
                error
            }
        })
}

pub(crate) fn charge_sse_line(
    line_count: &mut usize,
    max_lines: usize,
) -> Result<(), ProviderError> {
    *line_count = (*line_count).saturating_add(1);
    if *line_count > max_lines {
        return Err(ProviderError::Protocol(
            "provider SSE stream exceeded maximum line limit".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) async fn send_stream_chunk(
    sender: Option<&ChunkSender>,
    chunk: StreamChunk,
) -> Result<(), ProviderError> {
    if let Some(sender) = sender {
        sender
            .send(chunk)
            .await
            .map_err(|_| ProviderError::Cancelled("provider stream receiver closed".to_owned()))?;
    }
    Ok(())
}

pub(crate) async fn read_bounded_bytes(
    response: reqwest::Response,
    max_bytes: usize,
    provider_label: &str,
    credential: Option<&str>,
    timing: &diagnostics::ApiAttemptTiming,
) -> Result<Vec<u8>, ProviderError> {
    let max_bytes_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if response
        .content_length()
        .is_some_and(|declared| declared > max_bytes_u64)
    {
        return Err(ProviderError::Protocol(format!(
            "{provider_label} response body exceeded maximum size of {max_bytes} bytes"
        )));
    }
    let initial_cap = response
        .content_length()
        .and_then(|declared| usize::try_from(declared).ok())
        .map_or(0, |declared| declared.min(64 * 1024));
    let mut collected = Vec::with_capacity(initial_cap);
    let mut stream = response.bytes_stream();
    while let Some(item) =
        next_chunk_with_timeout(&mut stream, PROVIDER_STREAM_IDLE_TIMEOUT).await?
    {
        let chunk = item.map_err(|error| {
            transport_error(
                &format!(
                    "{provider_label} response body read failed: {}",
                    error.without_url()
                ),
                credential,
            )
        })?;
        if !chunk.is_empty() {
            timing.first_chunk();
        }
        if collected.len().saturating_add(chunk.len()) > max_bytes {
            return Err(ProviderError::Protocol(format!(
                "{provider_label} response body exceeded maximum size of {max_bytes} bytes"
            )));
        }
        collected.extend_from_slice(&chunk);
    }
    Ok(collected)
}

pub(crate) async fn read_bounded_json(
    response: reqwest::Response,
    provider_label: &str,
    credential: Option<&str>,
    timing: &diagnostics::ApiAttemptTiming,
) -> Result<Value, ProviderError> {
    let bytes = read_bounded_bytes(
        response,
        MAX_PROVIDER_JSON_BYTES,
        provider_label,
        credential,
        timing,
    )
    .await?;
    serde_json::from_slice::<Value>(&bytes).map_err(|error| {
        protocol_error(
            format!("invalid {provider_label} JSON response: {error}"),
            credential,
        )
    })
}

pub(crate) async fn read_error_body(
    response: reqwest::Response,
    credential: Option<&str>,
    timing: &diagnostics::ApiAttemptTiming,
) -> String {
    let mut collected = Vec::new();
    let mut stream = response.bytes_stream();
    let drain = async {
        loop {
            match next_chunk_with_timeout(&mut stream, PROVIDER_STREAM_IDLE_TIMEOUT).await {
                Ok(Some(Ok(chunk))) => {
                    if !chunk.is_empty() {
                        timing.first_chunk();
                    }
                    let remaining = MAX_PROVIDER_ERROR_BYTES.saturating_sub(collected.len());
                    if remaining == 0 {
                        break;
                    }
                    let take = chunk.len().min(remaining);
                    collected.extend_from_slice(&chunk[..take]);
                    if collected.len() >= MAX_PROVIDER_ERROR_BYTES {
                        break;
                    }
                }
                Ok(Some(Err(error))) => {
                    return scrub_and_truncate(
                        &error.without_url().to_string(),
                        credential,
                        MAX_ERROR_DISPLAY_CHARS,
                    );
                }
                Err(error) => {
                    return scrub_and_truncate(
                        &error.to_string(),
                        credential,
                        MAX_ERROR_DISPLAY_CHARS,
                    );
                }
                Ok(None) => break,
            }
        }
        let body = String::from_utf8_lossy(&collected);
        scrub_and_truncate(&body, credential, MAX_ERROR_DISPLAY_CHARS)
    };
    match tokio::time::timeout(PROVIDER_STREAM_IDLE_TIMEOUT, drain).await {
        Ok(body) => body,
        Err(_) => PROVIDER_STREAM_IDLE_TIMEOUT_MESSAGE.to_owned(),
    }
}

/// Cumulative output-byte and distinct-tool-call budget for one SSE stream.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamBudget {
    used_bytes: usize,
    max_bytes: usize,
    max_tool_calls: usize,
}

impl StreamBudget {
    pub(crate) const fn new(max_bytes: usize, max_tool_calls: usize) -> Self {
        Self {
            used_bytes: 0,
            max_bytes,
            max_tool_calls,
        }
    }

    pub(crate) fn charge(&mut self, additional: usize) -> Result<(), ProviderError> {
        let next = self.used_bytes.saturating_add(additional);
        if next > self.max_bytes {
            return Err(ProviderError::Protocol(format!(
                "SSE stream accumulated output exceeded maximum size of {} bytes",
                self.max_bytes
            )));
        }
        self.used_bytes = next;
        Ok(())
    }

    pub(crate) fn replace(
        &mut self,
        previous_len: usize,
        new_len: usize,
    ) -> Result<(), ProviderError> {
        if new_len >= previous_len {
            self.charge(new_len - previous_len)
        } else {
            self.used_bytes = self.used_bytes.saturating_sub(previous_len - new_len);
            Ok(())
        }
    }

    pub(crate) fn check_tool_call_count(
        &self,
        current_len: usize,
        is_new: bool,
    ) -> Result<(), ProviderError> {
        if is_new && current_len >= self.max_tool_calls {
            return Err(ProviderError::Protocol(format!(
                "SSE stream exceeded maximum of {} tool calls",
                self.max_tool_calls
            )));
        }
        Ok(())
    }
}

pub(crate) fn exhausted_pool_error(pool: &CredentialPool, endpoint: &str) -> ProviderError {
    if let Some(retry_after) = pool.next_cooldown_remaining(endpoint) {
        ProviderError::RateLimited {
            message: "all credentials for this endpoint are cooling down after rate limiting"
                .to_owned(),
            retry_after: Some(retry_after),
        }
    } else {
        let summary = pool.summary();
        if summary.relogin_required {
            ProviderError::Auth("all credentials are dead and require re-login".to_owned())
        } else if summary.total > 0 && summary.dead == summary.total {
            ProviderError::Auth("all credentials are disabled or revoked".to_owned())
        } else {
            ProviderError::Auth(
                "no eligible credentials are available for this endpoint".to_owned(),
            )
        }
    }
}

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::needless_pass_by_value,
    clippy::field_reassign_with_default,
    dead_code
)]
mod tests {
    use std::collections::VecDeque;
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::Response;
    use axum::routing::post;
    use axum::{Json, Router};
    use hermes_core::{
        AuxiliaryRouteConfig, HermesConfig, HermesError, Message, SecretScope, TokenUsage, ToolCall,
    };
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;

    #[derive(Clone)]
    struct Reply {
        status: StatusCode,
        content_type: &'static str,
        body: String,
        retry_after: Option<Duration>,
    }

    #[derive(Debug)]
    struct CapturedRequest {
        uri: String,
        authorization: Option<String>,
        api_key: Option<String>,
        anthropic_version: Option<String>,
        body: Value,
    }

    #[derive(Clone)]
    struct MockState {
        replies: Arc<Mutex<VecDeque<Reply>>>,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
    }

    struct TestServer {
        address: SocketAddr,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
        task: JoinHandle<()>,
    }

    impl TestServer {
        fn base_url(&self, path: &str) -> String {
            format!("http://{}{path}", self.address)
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.requests.lock().unwrap().drain(..).collect()
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl CapturedRequest {
        fn clone_without_body(&self) -> Self {
            Self {
                uri: self.uri.clone(),
                authorization: self.authorization.clone(),
                api_key: self.api_key.clone(),
                anthropic_version: self.anthropic_version.clone(),
                body: Value::Null,
            }
        }
    }

    async fn mock_handler(
        State(state): State<MockState>,
        uri: axum::http::Uri,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Response {
        let header = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        state.requests.lock().unwrap().push(CapturedRequest {
            uri: uri.to_string(),
            authorization: header("authorization"),
            api_key: header("x-api-key"),
            anthropic_version: header("anthropic-version"),
            body,
        });
        let reply = {
            let mut replies = state.replies.lock().unwrap();
            if replies.len() == 1 {
                replies.front().cloned()
            } else {
                replies.pop_front()
            }
        };
        let reply = reply.unwrap_or_else(|| Reply {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            content_type: "application/json",
            body: json!({"error": "test server ran out of replies"}).to_string(),
            retry_after: None,
        });
        let mut response = Response::builder()
            .status(reply.status)
            .header("content-type", reply.content_type);
        if let Some(retry_after) = reply.retry_after {
            response = response.header("retry-after", retry_after.as_secs().to_string());
        }
        response.body(Body::from(reply.body)).unwrap()
    }

    async fn spawn_server(path: &str, replies: Vec<Reply>) -> TestServer {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            replies: Arc::new(Mutex::new(replies.into_iter().collect())),
            requests: Arc::clone(&requests),
        };
        let app = Router::new()
            .route(path, post(mock_handler))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        TestServer {
            address,
            requests,
            task,
        }
    }

    fn json_reply(value: Value) -> Reply {
        Reply {
            status: StatusCode::OK,
            content_type: "application/json",
            body: value.to_string(),
            retry_after: None,
        }
    }

    fn status_reply(status: StatusCode, body: &str) -> Reply {
        Reply {
            status,
            content_type: "application/json",
            body: body.to_owned(),
            retry_after: None,
        }
    }

    fn long_rate_limit_reply() -> Reply {
        Reply {
            retry_after: Some(Duration::from_secs(600)),
            ..status_reply(StatusCode::TOO_MANY_REQUESTS, "limited")
        }
    }

    fn sse_reply(body: &str) -> Reply {
        Reply {
            status: StatusCode::OK,
            content_type: "text/event-stream",
            body: body.to_owned(),
            retry_after: None,
        }
    }

    fn assert_strict_anthropic_alternation(messages: &[Value]) {
        let roles = messages
            .iter()
            .filter_map(|message| message.get("role").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(roles.first().copied(), Some("user"));
        for pair in roles.windows(2) {
            assert_ne!(pair[0], pair[1], "adjacent messages repeated a role");
        }
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: Some(128),
            stream,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        }
    }

    fn pool(keys: &[&str]) -> CredentialPool {
        CredentialPool::new(
            keys.iter()
                .map(|key| Zeroizing::new((*key).to_owned()))
                .collect(),
        )
    }

    #[test]
    fn exhausted_pool_error_distinguishes_relogin_disabled_and_endpoint_scarcity() {
        const ENDPOINT: &str = "https://api.example.test/v1";

        let relogin = pool(&["dead-relogin"]);
        assert!(relogin.mark_dead(0, "revoked", true));
        let error = exhausted_pool_error(&relogin, ENDPOINT);
        assert!(matches!(&error, ProviderError::Auth(_)), "{error:?}");
        assert!(error.to_string().contains("re-login"), "{error}");

        let disabled = pool(&["dead-terminal"]);
        assert!(disabled.mark_dead(0, "disabled", false));
        let error = exhausted_pool_error(&disabled, ENDPOINT);
        assert!(matches!(&error, ProviderError::Auth(_)), "{error:?}");
        assert!(error.to_string().contains("disabled or revoked"), "{error}");

        let empty = pool(&[]);
        let error = exhausted_pool_error(&empty, ENDPOINT);
        assert!(matches!(&error, ProviderError::Auth(_)), "{error:?}");
        assert!(
            error.to_string().contains("no eligible credentials"),
            "{error}"
        );

        let mixed = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new("dead-a".to_owned()))
                .with_base_url("https://a.example.test/v1"),
            PooledCredential::new(Zeroizing::new("active-b".to_owned()))
                .with_base_url("https://b.example.test/v1"),
        ]);
        assert!(mixed.mark_dead(0, "revoked", true));
        let error = exhausted_pool_error(&mixed, "https://a.example.test/v1");
        assert!(matches!(&error, ProviderError::Auth(_)), "{error:?}");
        assert!(
            error.to_string().contains("no eligible credentials"),
            "{error}"
        );

        let cooling = pool(&["cooling"]);
        cooling.mark_rate_limited("cooling", Duration::from_secs(600));
        let error = exhausted_pool_error(&cooling, ENDPOINT);
        assert!(
            matches!(
                &error,
                ProviderError::RateLimited {
                    retry_after: Some(_),
                    ..
                }
            ),
            "{error:?}"
        );
    }

    fn retry() -> RetryConfig {
        RetryConfig {
            max_retries: 2,
            ..RetryConfig::default()
        }
    }

    fn openai(server: &TestServer, keys: &[&str]) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            "openai-test",
            &server.base_url("/v1"),
            true,
            pool(keys),
            retry(),
        )
        .unwrap()
    }

    fn anthropic(server: &TestServer, keys: &[&str]) -> AnthropicProvider {
        AnthropicProvider::new(&server.base_url("/v1"), true, pool(keys), retry()).unwrap()
    }

    fn openai_json(content: &str) -> Value {
        json!({
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}
        })
    }

    #[tokio::test]
    async fn openai_json_parses_content_reasoning_tools_and_usage() {
        let response = json!({
            "choices": [{"message": {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "because",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"rust\"}"}
                }]
            }}],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2}
            }
        });
        let server = spawn_server("/v1/chat/completions", vec![json_reply(response)]).await;
        let provider = openai(&server, &["sk-json-abcdefghijklmnop"]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "answer");
        assert_eq!(result.message.reasoning.as_deref(), Some("because"));
        assert_eq!(result.message.tool_calls[0].name, "lookup");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
        assert_eq!(result.usage.input_tokens, 11);
        assert_eq!(result.usage.output_tokens, 7);
        assert_eq!(result.usage.cache_read_tokens, 3);
        assert_eq!(result.usage.reasoning_tokens, 2);
    }

    #[tokio::test]
    async fn openai_preserves_tool_result_id_and_name() {
        let server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let provider = openai(&server, &["sk-tool-abcdefghijklmnop"]);
        let mut req = request(false);
        req.messages = vec![
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "call_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "a.txt"}),
                }],
            ),
            Message::tool_result("call_9", "read_file", "contents"),
        ];
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        let messages = requests[0].body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["tool_calls"][0]["id"], "call_9");
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            "{\"path\":\"a.txt\"}"
        );
        assert_eq!(messages[1]["role"], "tool");
        assert_eq!(messages[1]["tool_call_id"], "call_9");
        assert_eq!(messages[1]["name"], "read_file");
        assert_eq!(messages[1]["content"], "contents");
    }

    #[tokio::test]
    async fn openai_serializes_tool_definitions() {
        let server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let provider = openai(&server, &["sk-schema-abcdefghijklmnop"]);
        let mut req = request(false);
        req.tools.push(ToolDefinition {
            name: "weather".to_owned(),
            description: "Read weather".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
        });
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].body["tools"][0]["type"], "function");
        assert_eq!(requests[0].body["tools"][0]["function"]["name"], "weather");
        assert_eq!(requests[0].body["stream"], false);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some("Bearer sk-schema-abcdefghijklmnop")
        );
    }

    #[tokio::test]
    async fn openai_sse_streams_text_reasoning_and_usage() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\",\"reasoning_content\":\"think\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        );
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(body)]).await;
        let provider = openai(&server, &["sk-stream-abcdefghijklmnop"]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let result = provider.complete(&request(true), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "Hello");
        assert_eq!(result.message.reasoning.as_deref(), Some("think"));
        assert_eq!(result.usage.input_tokens, 5);
        let mut deltas = String::new();
        let mut reasoning = String::new();
        let mut done = false;
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::TextDelta(t) => deltas.push_str(&t),
                StreamChunk::ReasoningDelta(r) => reasoning.push_str(&r),
                StreamChunk::Done { .. } => done = true,
                _ => {}
            }
        }
        assert_eq!(deltas, "Hello");
        assert_eq!(reasoning, "think");
        assert!(done);
        let requests = server.requests();
        assert_eq!(requests[0].body["stream_options"]["include_usage"], true);
    }

    async fn openai_thought_stream(
        delta: Value,
        key: &str,
    ) -> (ChatResponse, Vec<StreamChunk>, diagnostics::TurnTrace) {
        let body = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"choices": [{"delta": delta}]})
        );
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&body)]).await;
        let provider = openai(&server, &[key]);
        let trace = diagnostics::TurnTrace::new("thought-delta-test");
        let guard = diagnostics::TurnTraceGuard::from_trace(trace.clone());
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let response = diagnostics::scope_turn_trace(
            trace.clone(),
            provider.complete(&request(true), Some(tx)),
        )
        .await
        .unwrap();
        drop(guard);
        let mut chunks = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            chunks.push(chunk);
        }
        (response, chunks, trace)
    }

    fn stream_text_and_reasoning(chunks: &[StreamChunk]) -> (String, String) {
        let mut text = String::new();
        let mut reasoning = String::new();
        for chunk in chunks {
            match chunk {
                StreamChunk::TextDelta(delta) => text.push_str(delta),
                StreamChunk::ReasoningDelta(delta) => reasoning.push_str(delta),
                _ => {}
            }
        }
        (text, reasoning)
    }

    #[tokio::test]
    async fn openai_stream_routes_nested_google_thought_content_to_reasoning() {
        let delta = json!({
            "content": "nested thought",
            "extra_content": {"google": {"thought": true}}
        });
        let (response, chunks, trace) =
            openai_thought_stream(delta, "sk-thought-nested-abcdefghijklmnop").await;

        assert_eq!(response.message.content, "");
        assert_eq!(
            response.message.reasoning.as_deref(),
            Some("nested thought")
        );
        let (text, reasoning) = stream_text_and_reasoning(&chunks);
        assert_eq!(text, "");
        assert_eq!(reasoning, "nested thought");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Reasoning)
        );
    }

    #[tokio::test]
    async fn openai_stream_routes_flat_google_thought_content_to_reasoning() {
        let delta = json!({
            "content": "flat thought",
            "extra_content": {"thought": true}
        });
        let (response, chunks, trace) =
            openai_thought_stream(delta, "sk-thought-flat-abcdefghijklmnop").await;

        assert_eq!(response.message.content, "");
        assert_eq!(response.message.reasoning.as_deref(), Some("flat thought"));
        let (text, reasoning) = stream_text_and_reasoning(&chunks);
        assert_eq!(text, "");
        assert_eq!(reasoning, "flat thought");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Reasoning)
        );
    }

    #[tokio::test]
    async fn openai_stream_joins_reasoning_content_and_thought_content_in_order() {
        for delta in [
            json!({
                "reasoning_content": "leading reasoning ",
                "content": "follow-up thought",
                "extra_content": {"google": {"thought": true}}
            }),
            json!({
                "reasoning": "leading reasoning ",
                "content": "follow-up thought",
                "extra_content": {"google": {"thought": true}}
            }),
        ] {
            let (response, chunks, trace) =
                openai_thought_stream(delta, "sk-thought-join-abcdefghijklmnop").await;

            assert_eq!(response.message.content, "");
            assert_eq!(
                response.message.reasoning.as_deref(),
                Some("leading reasoning follow-up thought")
            );
            let (text, reasoning) = stream_text_and_reasoning(&chunks);
            assert_eq!(text, "");
            assert_eq!(reasoning, "leading reasoning follow-up thought");
            assert_eq!(
                trace.recorded_first_output(),
                Some(diagnostics::FirstOutputKind::Reasoning)
            );
        }
    }

    #[tokio::test]
    async fn openai_stream_keeps_visible_content_for_non_boolean_or_false_thought_markers() {
        for delta in [
            json!({
                "content": "visible",
                "extra_content": {"google": {"thought": "true"}}
            }),
            json!({
                "content": "visible",
                "extra_content": {"google": {"thought": false}}
            }),
            json!({
                "content": "visible",
                "extra_content": {"google": {"thought": 1}}
            }),
            json!({
                "content": "visible",
                "extra_content": {"thought": "true"}
            }),
            json!({
                "content": "visible",
                "extra_content": {"thought": false}
            }),
        ] {
            let (response, chunks, trace) =
                openai_thought_stream(delta, "sk-thought-negative-abcdefghijklmnop").await;

            assert_eq!(response.message.content, "visible");
            assert!(response.message.reasoning.is_none());
            let (text, reasoning) = stream_text_and_reasoning(&chunks);
            assert_eq!(text, "visible");
            assert_eq!(reasoning, "");
            assert_eq!(
                trace.recorded_first_output(),
                Some(diagnostics::FirstOutputKind::Text)
            );
        }
    }

    #[tokio::test]
    async fn openai_json_routes_google_thought_content_to_reasoning() {
        for (message, expected_reasoning) in [
            (
                json!({
                    "content": "stream summary",
                    "extra_content": {"google": {"thought": true}}
                }),
                "stream summary",
            ),
            (
                json!({
                    "reasoning_content": "prior ",
                    "content": "stream summary",
                    "extra_content": {"google": {"thought": true}}
                }),
                "prior stream summary",
            ),
        ] {
            let response = json!({
                "choices": [{"message": message, "finish_reason": "stop"}]
            });
            let server = spawn_server("/v1/chat/completions", vec![json_reply(response)]).await;
            let provider = openai(&server, &["sk-thought-json-abcdefghijklmnop"]);
            let result = provider.complete(&request(false), None).await.unwrap();

            assert_eq!(result.message.content, "");
            assert_eq!(
                result.message.reasoning.as_deref(),
                Some(expected_reasoning)
            );
        }
    }

    #[tokio::test]
    async fn openai_sse_assembles_fragmented_tool_calls() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_\",\"arguments\":\"{\\\"path\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"file\",\"arguments\":\":\\\"a.txt\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(body)]).await;
        let provider = openai(&server, &["sk-fragments-abcdefghijklmnop"]);
        let result = provider.complete(&request(true), None).await.unwrap();
        assert_eq!(result.message.tool_calls.len(), 1);
        assert_eq!(result.message.tool_calls[0].id, "call_1");
        assert_eq!(result.message.tool_calls[0].name, "read_file");
        assert_eq!(
            result.message.tool_calls[0].arguments,
            json!({"path": "a.txt"})
        );
    }

    #[tokio::test]
    async fn openai_rejects_oversized_newline_less_sse_frame() {
        let body = "x".repeat(4 * 1024 * 1024 + 1);
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&body)]).await;
        let provider = openai(&server, &["sk-oversized-abcdefghijklmnop"]);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)));
        assert!(error.to_string().contains("maximum buffer size"));
    }

    #[tokio::test]
    async fn openai_retries_429_and_rotates_the_key() {
        let first = "sk-first-abcdefghijklmnop";
        let second = "sk-second-abcdefghijklmnop";
        let replies = vec![
            status_reply(StatusCode::TOO_MANY_REQUESTS, "{\"error\":\"limited\"}"),
            json_reply(openai_json("rotated")),
        ];
        let server = spawn_server("/v1/chat/completions", replies).await;
        let provider = openai(&server, &[first, second]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {first}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {second}").as_str())
        );
    }

    #[tokio::test]
    async fn first_long_429_keeps_the_only_usable_endpoint_key_selectable() {
        let current = "sk-azure-abcdefghijklmnop";
        let server = spawn_server(
            "/v1/chat/completions",
            vec![long_rate_limit_reply(), json_reply(openai_json("retried"))],
        )
        .await;
        let base_url = server.base_url("/v1");
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new(current.to_owned())).with_base_url(&base_url),
            PooledCredential::new(Zeroizing::new("sk-public-abcdefghijklmnop".to_owned()))
                .with_base_url("https://public.example.test/v1"),
        ]);
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            pool,
            RetryConfig {
                max_retries: 1,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "retried");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests.iter().all(|request| {
            request.authorization.as_deref() == Some(format!("Bearer {current}").as_str())
        }));
    }

    #[tokio::test]
    async fn first_long_429_rotates_only_to_a_usable_endpoint_sibling() {
        let current = "sk-current-abcdefghijklmnop";
        let sibling = "sk-sibling-abcdefghijklmnop";
        let server = spawn_server(
            "/v1/chat/completions",
            vec![long_rate_limit_reply(), json_reply(openai_json("rotated"))],
        )
        .await;
        let base_url = server.base_url("/v1");
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new(current.to_owned())).with_base_url(&base_url),
            PooledCredential::new(Zeroizing::new(sibling.to_owned())).with_base_url(&base_url),
        ]);
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            pool,
            RetryConfig {
                max_retries: 1,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {current}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {sibling}").as_str())
        );
    }

    #[tokio::test]
    async fn openai_does_not_retry_400_and_redacts_error_secrets() {
        let secret = "sk-leaked-abcdefghijklmnop";
        let body = json!({"error": format!("bad credential {secret}")}).to_string();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![status_reply(StatusCode::BAD_REQUEST, &body)],
        )
        .await;
        let provider = openai(&server, &["sk-request-abcdefghijklmnop"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(!error.to_string().contains(secret));
        assert!(error.to_string().contains("[REDACTED]"));
        assert_eq!(server.requests().len(), 1);
    }

    fn write_private_key_file(path: &std::path::Path, contents: impl AsRef<[u8]>) {
        std::fs::write(path, contents).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    #[tokio::test]
    async fn openai_401_rotated_file_key_succeeds_on_one_immediate_retry() {
        let stale = "sk-stale-file-abcdefghijklmnop";
        let rotated = "sk-rotated-file-abcdefghijklmnop";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        write_private_key_file(&path, format!("{rotated}\n"));
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("rotated successfully")),
            ],
        )
        .await;
        let provider = openai(&server, &[stale]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
        ));

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated successfully");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {stale}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {rotated}").as_str())
        );
    }

    #[tokio::test]
    async fn openai_401_unchanged_file_key_fails_without_retrying() {
        let stale = "sk-unchanged-file-abcdefghijklmnop";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        write_private_key_file(&path, stale);
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &[stale]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
        ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn openai_401_empty_file_key_fails_without_retrying() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        write_private_key_file(&path, "\n");
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-nonempty-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        assert_eq!(server.requests().len(), 1);
    }

    struct CancelOnReload {
        cancel: tokio::sync::watch::Sender<bool>,
        replacement: Zeroizing<String>,
    }

    impl std::fmt::Debug for CancelOnReload {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("CancelOnReload([REDACTED])")
        }
    }

    #[async_trait::async_trait]
    impl CredentialReload for CancelOnReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            self.cancel.send_replace(true);
            Ok(Some(self.replacement.clone()))
        }
    }

    #[tokio::test]
    async fn openai_401_cancelled_turn_does_not_retry() {
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let reload = CancelOnReload {
            cancel: cancel_tx,
            replacement: Zeroizing::new("sk-cancel-reload-abcdefghijklmnop".to_owned()),
        };
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-cancel-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(reload));

        let error = provider
            .complete_with_cancellation(&request(false), None, cancel_rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn openai_401_retry_stays_on_the_approved_endpoint() {
        let approved = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("approved route")),
            ],
        )
        .await;
        let decoy = spawn_server(
            "/v1/chat/completions",
            vec![json_reply(openai_json("wrong route"))],
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        write_private_key_file(&path, "sk-route-rotated-abcdefghijklmnop");
        let provider = openai(&approved, &["sk-route-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));
        let approved_endpoint = provider.endpoint().to_owned();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "approved route");
        assert_eq!(provider.endpoint(), approved_endpoint);
        let requests = approved.requests();
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|request| request.uri == "/v1/chat/completions")
        );
        assert!(decoy.requests().is_empty());
    }

    #[tokio::test]
    async fn openai_401_rotated_retry_is_strictly_bounded_to_one() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        write_private_key_file(&path, "sk-second-rejected-abcdefghijklmnop");
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "first rejected"),
                status_reply(StatusCode::UNAUTHORIZED, "second rejected"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-first-rejected-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some("Bearer sk-second-rejected-abcdefghijklmnop")
        );
    }

    #[tokio::test]
    async fn anthropic_401_rotated_file_key_retries_once_on_same_route() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("anthropic-key");
        write_private_key_file(&path, "anthropic-rotated-file-key\n");
        let server = spawn_server(
            "/v1/messages",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(json!({"content": [{"type": "text", "text": "rotated"}]})),
            ],
        )
        .await;
        let provider = anthropic(&server, &["anthropic-stale-file-key"]).with_credential_reload(
            Arc::new(FileCredentialReload::new(&path, "ANTHROPIC_API_KEY").unwrap()),
        );

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].api_key.as_deref(),
            Some("anthropic-stale-file-key")
        );
        assert_eq!(
            requests[1].api_key.as_deref(),
            Some("anthropic-rotated-file-key")
        );
        assert!(requests.iter().all(|request| request.uri == "/v1/messages"));
    }

    #[tokio::test]
    async fn streaming_401_rotates_once_without_duplicate_chunks_on_openai_and_anthropic() {
        let directory = tempfile::tempdir().unwrap();
        let openai_path = directory.path().join("openai-stream-key");
        write_private_key_file(&openai_path, "openai-stream-rotated\n");
        let openai_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"stream\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let openai_server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                sse_reply(openai_sse),
            ],
        )
        .await;
        let openai_provider = openai(&openai_server, &["openai-stream-stale"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&openai_path, "OPENAI_API_KEY").unwrap(),
            ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let response = openai_provider
            .complete(&request(true), Some(tx))
            .await
            .unwrap();
        assert_eq!(response.message.content, "hello stream");
        let mut openai_deltas = Vec::new();
        while let Some(chunk) = rx.recv().await {
            if let StreamChunk::TextDelta(text) = chunk {
                openai_deltas.push(text);
            }
        }
        assert_eq!(openai_deltas, vec!["hello ", "stream"]);
        assert_eq!(openai_server.requests().len(), 2);

        let anthropic_path = directory.path().join("anthropic-stream-key");
        write_private_key_file(&anthropic_path, "anthropic-stream-rotated\n");
        let anthropic_sse = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"alpha \"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"beta\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        let anthropic_server = spawn_server(
            "/v1/messages",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                sse_reply(anthropic_sse),
            ],
        )
        .await;
        let anthropic_provider = anthropic(&anthropic_server, &["anthropic-stream-stale"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&anthropic_path, "ANTHROPIC_API_KEY").unwrap(),
            ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let response = anthropic_provider
            .complete(&request(true), Some(tx))
            .await
            .unwrap();
        assert_eq!(response.message.content, "alpha beta");
        let mut anthropic_deltas = Vec::new();
        while let Some(chunk) = rx.recv().await {
            if let StreamChunk::TextDelta(text) = chunk {
                anthropic_deltas.push(text);
            }
        }
        assert_eq!(anthropic_deltas, vec!["alpha ", "beta"]);
        assert_eq!(anthropic_server.requests().len(), 2);
    }

    #[tokio::test]
    async fn isolated_profile_never_attaches_ambient_file_reload_and_local_reads_its_own_key_file()
    {
        use crate::router::resolve_file_credential_reload;

        let directory = tempfile::tempdir().unwrap();
        let openai_file = directory.path().join("openai-key");
        let local_file = directory.path().join("local-key");
        std::fs::write(&openai_file, "ambient-openai-key\n").unwrap();
        std::fs::write(&local_file, "rotated-local-key\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&openai_file, std::fs::Permissions::from_mode(0o600)).unwrap();
            std::fs::set_permissions(&local_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }

        let isolated = SecretScope::load(&directory.path().join("isolated.env"), false).unwrap();
        let attached = resolve_file_credential_reload("openai", "OPENAI_API_KEY", &isolated, |k| {
            (k == "OPENAI_API_KEY_FILE").then(|| openai_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(attached.is_none());

        let default_scope = SecretScope::load(&directory.path().join("default.env"), true).unwrap();
        let local_reload =
            resolve_file_credential_reload("local", "LOCAL_API_KEY", &default_scope, |k| {
                (k == "LOCAL_API_KEY_FILE").then(|| local_file.as_os_str().to_os_string())
            })
            .unwrap()
            .expect("local provider should read LOCAL_API_KEY_FILE");
        let loaded = local_reload.reload().await.unwrap().unwrap();
        assert_eq!(loaded.as_str(), "rotated-local-key");
    }

    #[tokio::test]
    async fn in_flight_credential_reload_cancels_immediately_when_stop_fires() {
        #[derive(Debug)]
        struct BlockingReload {
            started: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl CredentialReload for BlockingReload {
            async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
                self.started.notify_one();
                std::future::pending().await
            }
        }

        let started = Arc::new(tokio::sync::Notify::new());
        let reload: Arc<dyn CredentialReload> = Arc::new(BlockingReload {
            started: Arc::clone(&started),
        });
        let server = spawn_server(
            "/v1/chat/completions",
            vec![status_reply(StatusCode::UNAUTHORIZED, "stale")],
        )
        .await;
        let provider = openai(&server, &["stale-key"]).with_credential_reload(reload);
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let cancel_task = tokio::spawn(async move {
            started.notified().await;
            let _ = cancel_tx.send(true);
        });
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            provider.complete_with_cancellation(&request(false), None, cancel_rx),
        )
        .await
        .expect("reload cancellation must not hang");
        cancel_task.await.unwrap();
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("cancelled"),
            "expected cancellation error, got: {error}"
        );
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn openai_rejects_private_urls_without_explicit_opt_in() {
        let result = OpenAiCompatibleProvider::new(
            "unsafe",
            "http://127.0.0.1:1234/v1",
            false,
            pool(&[]),
            RetryConfig::default(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn openai_accepts_an_already_resolved_endpoint() {
        let provider = OpenAiCompatibleProvider::new(
            "full",
            "https://example.com/v1/chat/completions",
            false,
            pool(&[]),
            RetryConfig::default(),
        )
        .unwrap();
        assert_eq!(
            provider.endpoint(),
            "https://example.com/v1/chat/completions"
        );
    }

    #[tokio::test]
    async fn anthropic_json_parses_tool_use_and_cache_usage() {
        let response = json!({
            "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "text", "text": "I'll look."},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "rust"}}
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 4,
                "cache_read_input_tokens": 8,
                "cache_creation_input_tokens": 2
            }
        });
        let server = spawn_server("/v1/messages", vec![json_reply(response)]).await;
        let provider = anthropic(&server, &["anthropic-json-key"]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "I'll look.");
        assert_eq!(result.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(result.message.tool_calls[0].id, "toolu_1");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
        assert_eq!(result.usage.cache_read_tokens, 8);
        assert_eq!(result.usage.cache_write_tokens, 2);
    }

    #[tokio::test]
    async fn anthropic_lifts_system_and_sets_cache_control_and_headers() {
        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(
                json!({"content": [{"type": "text", "text": "ok"}]}),
            )],
        )
        .await;
        let key = "anthropic-cache-key";
        let provider = anthropic(&server, &[key]);
        let mut req = request(false);
        req.messages = vec![
            Message::system("first"),
            Message::system("second"),
            Message::user("hi"),
        ];
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].api_key.as_deref(), Some(key));
        assert_eq!(requests[0].anthropic_version.as_deref(), Some("2023-06-01"));
        assert_eq!(requests[0].body["system"][0]["text"], "first\n\nsecond");
        assert_eq!(
            requests[0].body["system"][0]["cache_control"]["type"],
            "ephemeral"
        );
        assert_eq!(requests[0].body["messages"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn anthropic_maps_tool_calls_and_tool_results() {
        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(
                json!({"content": [{"type": "text", "text": "ok"}]}),
            )],
        )
        .await;
        let provider = anthropic(&server, &["anthropic-tools-key"]);
        let mut req = request(false);
        req.messages = vec![
            Message::assistant(
                "checking",
                None,
                vec![ToolCall {
                    id: "toolu_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "b.txt"}),
                }],
            ),
            Message::tool_result("toolu_9", "read_file", "contents"),
        ];
        req.tools.push(ToolDefinition {
            name: "read_file".to_owned(),
            description: "Read a file".to_owned(),
            parameters: json!({"type": "object"}),
        });
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        let messages = requests[0].body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"][1]["type"], "tool_use");
        assert_eq!(messages[0]["content"][1]["input"]["path"], "b.txt");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"][0]["type"], "tool_result");
        assert_eq!(messages[1]["content"][0]["tool_use_id"], "toolu_9");
        assert_eq!(
            requests[0].body["tools"][0]["input_schema"]["type"],
            "object"
        );
    }

    #[test]
    fn anthropic_coalesces_parallel_tool_results_into_one_user_message() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("run both reads"),
            Message::assistant(
                "",
                None,
                vec![
                    ToolCall {
                        id: "toolu_1".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: json!({"path": "a.txt"}),
                    },
                    ToolCall {
                        id: "toolu_2".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: json!({"path": "b.txt"}),
                    },
                ],
            ),
            Message::tool_result("toolu_1", "read_file", "one"),
            Message::tool_result("toolu_2", "read_file", "two"),
        ];
        let body = anthropic::request_body(&req).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[2]["role"], "user");
        let blocks = messages[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.iter().all(|block| block["type"] == "tool_result"));
        assert_eq!(blocks[0]["tool_use_id"], "toolu_1");
        assert_eq!(blocks[1]["tool_use_id"], "toolu_2");
    }

    #[test]
    fn anthropic_coalesces_tool_result_and_steer_into_one_user_message() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("inspect the file"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "toolu_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "a.txt"}),
                }],
            ),
            Message::tool_result("toolu_9", "read_file", "contents"),
            Message::user("/steer inspect b.txt instead"),
        ];
        let body = anthropic::request_body(&req).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[2]["role"], "user");
        let blocks = messages[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "tool_result");
        assert_eq!(blocks[0]["tool_use_id"], "toolu_9");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "/steer inspect b.txt instead");
    }

    #[test]
    fn anthropic_coalesces_consecutive_user_messages() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("first"),
            Message::user("second"),
            Message::assistant("acknowledged", None, Vec::new()),
        ];
        let body = anthropic::request_body(&req).unwrap();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[0]["role"], "user");
        let blocks = messages[0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "first");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "second");
    }

    #[tokio::test]
    async fn anthropic_rejects_oversized_newline_less_sse_frame() {
        let body = "x".repeat(4 * 1024 * 1024 + 1);
        let server = spawn_server("/v1/messages", vec![sse_reply(&body)]).await;
        let provider = anthropic(&server, &["anthropic-oversized-key"]);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)));
        assert!(error.to_string().contains("maximum buffer size"));
    }

    #[tokio::test]
    async fn anthropic_sse_handles_deltas_message_delta_and_stop() {
        let body = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = spawn_server("/v1/messages", vec![sse_reply(body)]).await;
        let provider = anthropic(&server, &["anthropic-stream-key"]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let result = provider.complete(&request(true), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "Hello");
        assert_eq!(result.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(result.usage.input_tokens, 12);
        assert_eq!(result.usage.output_tokens, 3);
        let mut saw_done = false;
        while let Ok(chunk) = rx.try_recv() {
            if matches!(chunk, StreamChunk::Done { .. }) {
                saw_done = true;
            }
        }
        assert!(saw_done);
    }

    #[tokio::test]
    async fn anthropic_sse_assembles_input_json_deltas() {
        let body = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"rust\\\"}\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = spawn_server("/v1/messages", vec![sse_reply(body)]).await;
        let provider = anthropic(&server, &["anthropic-tool-stream-key"]);
        let result = provider.complete(&request(true), None).await.unwrap();
        assert_eq!(result.message.tool_calls[0].id, "toolu_1");
        assert_eq!(result.message.tool_calls[0].name, "lookup");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
    }

    #[tokio::test]
    async fn anthropic_retries_429_and_redacts_terminal_errors() {
        let replies = vec![
            status_reply(StatusCode::TOO_MANY_REQUESTS, "limited"),
            status_reply(StatusCode::BAD_REQUEST, "api_key = abcdefghijkl"),
        ];
        let server = spawn_server("/v1/messages", replies).await;
        let provider = anthropic(&server, &["anthropic-first", "anthropic-second"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(!error.to_string().contains("abcdefghijkl"));
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].api_key.as_deref(), Some("anthropic-first"));
        assert_eq!(requests[1].api_key.as_deref(), Some("anthropic-second"));
    }

    #[test]
    fn anthropic_rejects_ssrf_targets() {
        let result = AnthropicProvider::new(
            "http://169.254.169.254/v1",
            false,
            pool(&[]),
            RetryConfig::default(),
        );
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn invalid_success_json_is_a_protocol_error() {
        let server = spawn_server(
            "/v1/chat/completions",
            vec![json_reply(json!({"unexpected": true}))],
        )
        .await;
        let provider = openai(&server, &["sk-invalid-abcdefghijklmnop"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("choices"));
    }

    #[test]
    fn catalog_contains_models_and_estimates_cost() {
        let catalog = ModelCatalog::default();
        assert!(catalog.lookup("gpt-4o").is_some());
        let cost = catalog.estimate_cost_usd(
            "gpt-4o",
            TokenUsage {
                input_tokens: 1_000_000,
                output_tokens: 1_000_000,
                ..TokenUsage::default()
            },
        );
        assert!(cost > 0.0);
    }

    #[test]
    fn deepseek_1214_is_discoverable_through_openrouter_and_nous() {
        const MODEL_ID: &str = "deepseek/deepseek-v4.1-flash-1214";
        let catalog = ModelCatalog::default();

        for provider in ["openrouter", "nous"] {
            let models = catalog.list(Some(provider));
            let matching: Vec<_> = models
                .into_iter()
                .filter(|model| model.id == MODEL_ID)
                .collect();
            assert_eq!(matching.len(), 1, "missing {provider} catalog entry");
            let model = matching[0];
            assert_eq!(model.provider, provider);
            assert_eq!(model.context_window, 1_048_576);
            assert!(model.supports_tools);
            assert!(model.supports_reasoning);
            assert_eq!(model.input_cost_per_mtok, 0.0);
            assert_eq!(model.output_cost_per_mtok, 0.0);

            let qualified = format!("{provider}/{MODEL_ID}");
            let Some(discovered) = catalog.lookup(&qualified) else {
                panic!("failed to look up {qualified}");
            };
            assert_eq!(discovered, model);
        }
        assert_eq!(catalog.context_window_for(MODEL_ID), 1_048_576);
    }

    #[test]
    fn auxiliary_routes_honor_provider_and_model_overrides() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("small-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("openrouter".to_owned(), "small-model".to_owned())
        );
    }

    #[test]
    fn auxiliary_routes_fall_back_to_compression_and_primary_models() {
        let mut cfg = HermesConfig::default();
        cfg.model = "main-model".to_owned();
        cfg.compression.model = Some("compress-model".to_owned());
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression),
            ("openai".to_owned(), "compress-model".to_owned())
        );
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openai".to_owned(), "main-model".to_owned())
        );
        assert_eq!(router.primary().name(), "openai");
        assert!(std::ptr::eq(router.catalog(), router.catalog()));
    }

    #[tokio::test]
    async fn mock_provider_returns_and_records_a_response() {
        let response = ChatResponse {
            message: Message::assistant("mock answer", Some("mock reason".to_owned()), Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "test-model".to_owned(),
        };
        let provider = MockProvider::new(vec![response.clone()]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result, response);
        assert_eq!(provider.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn mock_provider_emits_stream_chunks() {
        let response = ChatResponse {
            message: Message::assistant("stream me", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "test-model".to_owned(),
        };
        let provider = MockProvider::new(vec![response]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        provider.complete(&request(true), Some(tx)).await.unwrap();
        let first = rx.try_recv().unwrap();
        assert_eq!(first, StreamChunk::TextDelta("stream me".to_owned()));
        let second = rx.try_recv().unwrap();
        assert!(matches!(second, StreamChunk::Done { .. }));
    }

    async fn complete_with_trace(
        provider: &dyn LlmProvider,
        request: &ChatRequest,
    ) -> (diagnostics::TurnTrace, Result<ChatResponse, HermesError>) {
        let trace = diagnostics::TurnTrace::new("refusal-test");
        let guard = diagnostics::TurnTraceGuard::from_trace(trace.clone());
        let result =
            diagnostics::scope_turn_trace(trace.clone(), provider.complete(request, None)).await;
        drop(guard);
        (trace, result)
    }

    #[tokio::test]
    async fn openai_refusal_only_json_and_streams_emit_one_turn_timing() {
        let stream = sse_reply(concat!(
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"declined\"}}]}\n\n",
            "data: [DONE]\n\n",
        ));
        let server = spawn_server("/v1/chat/completions", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&openai(&server, &["stream-refusal-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);

        for body in [
            json!({"choices": [{
                "finish_reason": "content_filter",
                "message": {"role": "assistant", "content": null}
            }]}),
            json!({"choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": null, "refusal": "declined"}
            }]}),
        ] {
            let server = spawn_server("/v1/chat/completions", vec![json_reply(body)]).await;
            let (trace, result) =
                complete_with_trace(&openai(&server, &["json-refusal-key"]), &request(false)).await;
            assert_eq!(result.unwrap().message.content, "");
            assert_eq!(
                trace.recorded_first_output(),
                Some(diagnostics::FirstOutputKind::Refusal)
            );
            assert_eq!(trace.log_count(), 1);
        }
    }

    #[tokio::test]
    async fn anthropic_refusal_only_json_and_stream_emit_one_turn_timing() {
        let stream = sse_reply(concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{}}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        let server = spawn_server("/v1/messages", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&anthropic(&server, &["stream-refusal-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);

        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(json!({"content": [], "stop_reason": "refusal"}))],
        )
        .await;
        let (trace, result) =
            complete_with_trace(&anthropic(&server, &["json-refusal-key"]), &request(false)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);
    }

    #[tokio::test]
    async fn openai_empty_tool_delta_does_not_stamp_before_text() {
        let stream = sse_reply(concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"visible\"}}]}\n\n",
            "data: [DONE]\n\n",
        ));
        let server = spawn_server("/v1/chat/completions", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&openai(&server, &["empty-tool-delta-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "visible");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Text)
        );
        assert_eq!(trace.log_count(), 1);
    }

    #[test]
    fn hardened_client_builds_with_the_bounded_keepalive_policy() {
        assert_eq!(PROVIDER_POOL_IDLE_TIMEOUT, Duration::from_secs(20));
        assert_eq!(PROVIDER_TCP_KEEPALIVE, Duration::from_secs(20));
        assert_eq!(PROVIDER_POOL_MAX_IDLE_PER_HOST, 20);
        let client = build_hardened_client().unwrap();
        drop(client);
    }

    #[test]
    fn crate_version_is_not_empty_and_public_types_are_reexported() {
        assert!(!CRATE_VERSION.is_empty());
        let _: Option<ModelInfo> = None;
        let _: Option<StreamChunk> = None;
        let _: Option<ChunkSender> = None;
        let _: Option<ProviderError> = None;
        let _: Option<Arc<dyn LlmProvider>> = None;
    }

    #[test]
    fn provider_base_url_rejects_query_fragment_metadata_and_plaintext_non_loopback() {
        for bad in [
            "https://api.example.com/v1?api_key=leak",
            "https://api.example.com/v1?",
            "https://api.example.com/v1#frag",
            "https://api.example.com/v1#",
        ] {
            let err =
                AnthropicProvider::new(bad, false, pool(&[]), RetryConfig::default()).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{bad}: {err}");
            assert!(!err.to_string().contains("leak"), "{bad}: {err}");
            let err = OpenAiCompatibleProvider::new(
                "openai",
                bad,
                true,
                pool(&[]),
                RetryConfig::default(),
            )
            .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{bad}: {err}");
        }

        // Plaintext HTTP on non-loopback is rejected when !allow_private or when credentials exist.
        assert!(matches!(
            OpenAiCompatibleProvider::new(
                "openai",
                "http://api.example.com/v1",
                false,
                pool(&[]),
                RetryConfig::default(),
            ),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            AnthropicProvider::new(
                "http://api.example.com/v1",
                false,
                pool(&["sk-ant-secret"]),
                RetryConfig::default(),
            ),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            OpenAiCompatibleProvider::new(
                "local",
                "http://10.0.0.5:8080/v1",
                true,
                pool(&["local-secret"]),
                RetryConfig::default(),
            ),
            Err(HermesError::Validation(_))
        ));
        // Unauthenticated private RFC1918 HTTP and authenticated HTTPS / loopback HTTP remain valid.
        assert!(
            OpenAiCompatibleProvider::new(
                "local",
                "http://10.0.0.5:11434/v1",
                true,
                pool(&[]),
                RetryConfig::default(),
            )
            .is_ok()
        );
        assert!(
            OpenAiCompatibleProvider::new(
                "local",
                "https://10.0.0.5:8443/v1",
                true,
                pool(&["local-secret"]),
                RetryConfig::default(),
            )
            .is_ok()
        );
        assert!(
            OpenAiCompatibleProvider::new(
                "local",
                "http://127.0.0.1:11434/v1",
                true,
                pool(&["local-secret"]),
                RetryConfig::default(),
            )
            .is_ok()
        );
        assert!(
            OpenAiCompatibleProvider::new(
                "local",
                "http://[::1]:11434/v1",
                true,
                pool(&["local-secret"]),
                RetryConfig::default(),
            )
            .is_ok()
        );

        // Link-local and cloud metadata endpoints are rejected even when allow_private is true.
        for blocked in [
            "https://169.254.169.254/v1",
            "https://169.254.10.20/v1",
            "https://[fd00:ec2::254]/v1",
            "https://[fe80::1]/v1",
            "https://[::ffff:169.254.169.254]/v1",
            "https://[64:ff9b::169.254.169.254]/v1",
            "https://100.100.100.200/v1",
            "https://metadata.google.internal/v1",
            "https://metadata.goog/v1",
        ] {
            let err = OpenAiCompatibleProvider::new(
                "local",
                blocked,
                true,
                pool(&[]),
                RetryConfig::default(),
            )
            .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{blocked}: {err}");
        }
    }

    #[tokio::test]
    async fn local_and_compatible_never_fall_back_to_openai_api_key() {
        let server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("OPENAI_API_KEY", "sk-must-never-exfiltrate-12345")
            .unwrap();

        for (provider_name, allow_private) in [("local", false), ("compatible", true)] {
            let mut cfg = HermesConfig::default();
            cfg.provider = provider_name.to_owned();
            cfg.api_mode = "chat_completions".to_owned();
            cfg.base_url = Some(server.base_url("/v1"));
            let router = ProviderRouter::from_config(&cfg, &secrets, allow_private).unwrap();
            let response = router
                .primary()
                .complete(&request(false), None)
                .await
                .unwrap();
            assert_eq!(response.message.content, "ok");
            let requests = server.requests();
            assert_eq!(requests.len(), 1);
            assert_eq!(
                requests[0].authorization, None,
                "{provider_name} leaked OPENAI_API_KEY"
            );
        }

        // A configured local HTTPS endpoint with LOCAL_API_KEY succeeds with allow_private=false.
        let mut local_secrets = SecretScope::in_memory();
        local_secrets
            .set("LOCAL_API_KEY", "local-scoped-token")
            .unwrap();
        let mut local_cfg = HermesConfig::default();
        local_cfg.provider = "local".to_owned();
        local_cfg.api_mode = "chat_completions".to_owned();
        local_cfg.base_url =
            Some("https://llm-router.inference.svc.cluster.local:443/v1".to_owned());
        assert!(ProviderRouter::from_config(&local_cfg, &local_secrets, false).is_ok());

        // local still rejects cloud metadata even though it sets effective_allow_private = true.
        local_cfg.base_url = Some("https://169.254.169.254/v1".to_owned());
        assert!(matches!(
            ProviderRouter::from_config(&local_cfg, &local_secrets, false),
            Err(HermesError::Security(_))
        ));
    }

    #[tokio::test]
    async fn error_body_redacts_before_truncating_and_scrubs_explicit_credential() {
        let prefix = "x".repeat(MAX_ERROR_DISPLAY_CHARS - 8);
        let boundary_secret = "sk-boundarysecret1234567890abcdef";
        let custom_cred = "opaque_custom_provider_key_99887766";
        let body = format!("{prefix}{boundary_secret} trailing {custom_cred}");

        for is_anthropic in [false, true] {
            let path = if is_anthropic {
                "/v1/messages"
            } else {
                "/v1/chat/completions"
            };
            let server =
                spawn_server(path, vec![status_reply(StatusCode::BAD_REQUEST, &body)]).await;
            let err = if is_anthropic {
                anthropic(&server, &[custom_cred])
                    .complete(&request(false), None)
                    .await
                    .unwrap_err()
            } else {
                openai(&server, &[custom_cred])
                    .complete(&request(false), None)
                    .await
                    .unwrap_err()
            };
            let rendered = err.to_string();
            assert!(!rendered.contains("boundarysecret"), "{rendered}");
            assert!(!rendered.contains("sk-bound"), "{rendered}");
            assert!(!rendered.contains(custom_cred), "{rendered}");
            assert!(rendered.chars().count() <= MAX_ERROR_DISPLAY_CHARS + 64);

            // Also verify explicit opaque credential placed near the start is scrubbed.
            let near_server = spawn_server(
                path,
                vec![status_reply(
                    StatusCode::BAD_REQUEST,
                    &format!("rejected key {custom_cred}"),
                )],
            )
            .await;
            let near_err = if is_anthropic {
                anthropic(&near_server, &[custom_cred])
                    .complete(&request(false), None)
                    .await
                    .unwrap_err()
            } else {
                openai(&near_server, &[custom_cred])
                    .complete(&request(false), None)
                    .await
                    .unwrap_err()
            };
            assert!(!near_err.to_string().contains(custom_cred));
            assert!(near_err.to_string().contains("[REDACTED]"));
        }
    }

    #[tokio::test]
    async fn oversized_json_and_error_bodies_are_bounded() {
        // Error body > 64 KiB is truncated safely after redaction without failing OOM.
        let huge_error = format!("err: {}", "e".repeat(MAX_PROVIDER_ERROR_BYTES + 16_384));
        let err_server = spawn_server(
            "/v1/chat/completions",
            vec![status_reply(StatusCode::BAD_REQUEST, &huge_error)],
        )
        .await;
        let err = openai(&err_server, &["custom-key"])
            .complete(&request(false), None)
            .await
            .unwrap_err();
        assert!(err.to_string().chars().count() <= MAX_ERROR_DISPLAY_CHARS + 64);

        // Success JSON body > 16 MiB is rejected as a protocol error on both providers.
        let huge_json = format!(
            "{{\"choices\":[{{\"message\":{{\"content\":\"{}\"}}}}]}}",
            "a".repeat(MAX_PROVIDER_JSON_BYTES + 16)
        );
        let openai_server = spawn_server(
            "/v1/chat/completions",
            vec![Reply {
                status: StatusCode::OK,
                content_type: "application/json",
                body: huge_json.clone(),
                retry_after: None,
            }],
        )
        .await;
        let err = openai(&openai_server, &["custom-key"])
            .complete(&request(false), None)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");

        let anthropic_server = spawn_server(
            "/v1/messages",
            vec![Reply {
                status: StatusCode::OK,
                content_type: "application/json",
                body: huge_json,
                retry_after: None,
            }],
        )
        .await;
        let err = anthropic(&anthropic_server, &["custom-key"])
            .complete(&request(false), None)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");
    }

    #[tokio::test]
    async fn sse_caps_accumulated_bytes_tool_call_count_and_truncates_error_snippets() {
        let custom_cred = "opaque_sse_secret_44556677";

        // 1) OpenAI SSE error event and trailing unprocessed event are scrubbed and truncated.
        let big_msg = format!("{custom_cred} {}", "z".repeat(4_096));
        let sse_err = format!("data: {{\"error\":{{\"message\":\"{big_msg}\"}}}}\n\n");
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&sse_err)]).await;
        let err = openai(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(!err.to_string().contains(custom_cred));
        assert!(err.to_string().chars().count() <= MAX_SSE_EVENT_ERROR_CHARS + 64);

        let trailing_sse = format!("data: {{\"partial\":\"{big_msg}\"}}");
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&trailing_sse)]).await;
        let err = openai(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(!err.to_string().contains(custom_cred));
        assert!(err.to_string().chars().count() <= MAX_SSE_EVENT_ERROR_CHARS + 128);

        // 2) Anthropic SSE error event is scrubbed and truncated.
        let ant_err =
            format!("data: {{\"type\":\"error\",\"error\":{{\"message\":\"{big_msg}\"}}}}\n\n");
        let server = spawn_server("/v1/messages", vec![sse_reply(&ant_err)]).await;
        let err = anthropic(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(!err.to_string().contains(custom_cred));
        assert!(err.to_string().chars().count() <= MAX_SSE_EVENT_ERROR_CHARS + 64);

        // 3) Pending tool-call count cap (256) enforced on both wires.
        let mut openai_tools = String::new();
        let mut anthropic_tools = String::new();
        for idx in 0..=MAX_PENDING_TOOL_CALLS {
            let _ = std::fmt::Write::write_fmt(
                &mut openai_tools,
                format_args!(
                    "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"id\":\"c{idx}\",\"function\":{{\"name\":\"t\",\"arguments\":\"{{}}\"}}}}]}}}}]}}\n"
                ),
            );
            let _ = std::fmt::Write::write_fmt(
                &mut anthropic_tools,
                format_args!(
                    "data: {{\"type\":\"content_block_start\",\"index\":{idx},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"c{idx}\",\"name\":\"t\",\"input\":{{}}}}}}\n"
                ),
            );
        }
        openai_tools.push_str("data: [DONE]\n");
        anthropic_tools.push_str("data: {\"type\":\"message_stop\"}\n");

        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&openai_tools)]).await;
        let err = openai(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");

        let server = spawn_server("/v1/messages", vec![sse_reply(&anthropic_tools)]).await;
        let err = anthropic(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");

        // 4) Cumulative byte cap (16 MiB) enforced via StreamBudget and end-to-end on SSE.
        let mut budget = StreamBudget::new(16, 2);
        assert!(budget.charge(10).is_ok());
        assert!(budget.charge(6).is_ok());
        assert!(matches!(budget.charge(1), Err(ProviderError::Protocol(_))));
        assert!(budget.replace(6, 4).is_ok());
        assert!(budget.charge(2).is_ok());
        assert!(matches!(
            budget.check_tool_call_count(2, true),
            Err(ProviderError::Protocol(_))
        ));
        assert!(budget.check_tool_call_count(2, false).is_ok());

        let chunk_payload = "m".repeat(1024 * 1024);
        let mut openai_big = String::new();
        for _ in 0..17 {
            let _ = std::fmt::Write::write_fmt(
                &mut openai_big,
                format_args!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{chunk_payload}\"}}}}]}}\n"
                ),
            );
        }
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&openai_big)]).await;
        let err = openai(&server, &[custom_cred])
            .complete(&request(true), None)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");
    }

    #[tokio::test]
    async fn cooling_down_pool_never_sends_unauthenticated_requests() {
        let openai_server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let cooling_openai = pool(&["key-1", "key-2"]);
        cooling_openai.mark_rate_limited("key-1", Duration::from_secs(60));
        cooling_openai.mark_rate_limited("key-2", Duration::from_secs(60));
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &openai_server.base_url("/v1"),
            true,
            cooling_openai,
            RetryConfig {
                max_retries: 2,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let err = provider.complete(&request(false), None).await.unwrap_err();
        assert!(err.to_string().contains("cooling down"), "{err}");
        assert_eq!(openai_server.requests().len(), 0);

        let anthropic_server = spawn_server(
            "/v1/messages",
            vec![json_reply(
                json!({"content": [{"type": "text", "text": "ok"}]}),
            )],
        )
        .await;
        let cooling_anthropic = pool(&["ant-1"]);
        cooling_anthropic.mark_rate_limited("ant-1", Duration::from_secs(60));
        let provider = AnthropicProvider::new(
            &anthropic_server.base_url("/v1"),
            true,
            cooling_anthropic,
            RetryConfig {
                max_retries: 2,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let err = provider.complete(&request(false), None).await.unwrap_err();
        assert!(err.to_string().contains("cooling down"), "{err}");
        assert_eq!(anthropic_server.requests().len(), 0);
    }

    #[tokio::test]
    async fn transport_errors_omit_request_url_and_dns_lookup_is_bounded() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);
        let provider = AnthropicProvider::new(
            &format!("http://{closed_addr}/v1"),
            true,
            pool(&["opaque_cred_123"]),
            RetryConfig {
                max_retries: 0,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();
        let err = provider.complete(&request(false), None).await.unwrap_err();
        let rendered = err.to_string();
        assert!(!rendered.contains("/v1/messages"), "{rendered}");
        assert!(!rendered.contains("opaque_cred_123"), "{rendered}");

        let sem = Arc::new(Semaphore::new(1));
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let timed_out = run_bounded_dns_lookup(&sem, Duration::from_millis(50), move || {
            let _ = release_rx.recv();
            Ok(())
        })
        .await;
        assert!(matches!(timed_out, Err(HermesError::Timeout(_))));
        assert_eq!(sem.available_permits(), 0);
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(2), async {
            while sem.available_permits() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    struct ChunkedStreamServer {
        address: SocketAddr,
        task: JoinHandle<()>,
    }

    impl Drop for ChunkedStreamServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) {
        let mut buffered = Vec::new();
        let mut chunk = [0_u8; 1024];
        loop {
            let read = socket.read(&mut chunk).await.unwrap();
            if read == 0 {
                return;
            }
            buffered.extend_from_slice(&chunk[..read]);
            if buffered.windows(4).any(|window| window == b"\r\n\r\n") {
                return;
            }
        }
    }

    /// Serve one chunked HTTP response, optionally stalling before the final chunk.
    async fn spawn_chunked_stream_server(
        chunks: Vec<(Vec<u8>, Duration)>,
        stall_before_terminator: Option<Duration>,
    ) -> ChunkedStreamServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_http_request(&mut socket).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            socket.flush().await.unwrap();
            for (chunk, delay) in chunks {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                let header = format!("{:x}\r\n", chunk.len());
                socket.write_all(header.as_bytes()).await.unwrap();
                socket.write_all(&chunk).await.unwrap();
                socket.write_all(b"\r\n").await.unwrap();
                socket.flush().await.unwrap();
            }
            if let Some(stall) = stall_before_terminator {
                tokio::time::sleep(stall).await;
            }
            socket.write_all(b"0\r\n\r\n").await.unwrap();
            socket.flush().await.unwrap();
        });
        ChunkedStreamServer { address, task }
    }

    async fn open_test_stream(address: SocketAddr) -> reqwest::Response {
        build_hardened_streaming_client()
            .unwrap()
            .get(format!("http://{address}/stream"))
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn idle_provider_stream_times_out_after_idle_period() {
        let server = spawn_chunked_stream_server(
            vec![(b"data: first\n\n".to_vec(), Duration::ZERO)],
            Some(Duration::from_millis(500)),
        )
        .await;
        let response = open_test_stream(server.address).await;
        let idle_timeout = Duration::from_millis(100);
        let mut bytes = response.bytes_stream();
        let first = next_chunk_with_timeout(&mut bytes, idle_timeout)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(&first[..], b"data: first\n\n");

        let started = tokio::time::Instant::now();
        let error = next_chunk_with_timeout(&mut bytes, idle_timeout)
            .await
            .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "idle deadline fired too slowly: {:?}",
            started.elapsed()
        );
        assert!(
            error
                .to_string()
                .contains("provider stream timed out after idle period"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn healthy_provider_stream_outlives_idle_timeout() {
        let chunks = (0..5)
            .map(|index| {
                (
                    format!("data: chunk-{index}\n\n").into_bytes(),
                    if index == 0 {
                        Duration::ZERO
                    } else {
                        Duration::from_millis(40)
                    },
                )
            })
            .collect::<Vec<_>>();
        let expected = chunks
            .iter()
            .flat_map(|(chunk, _)| chunk.iter().copied())
            .collect::<Vec<_>>();
        let server = spawn_chunked_stream_server(chunks, None).await;
        let response = open_test_stream(server.address).await;
        let idle_timeout = Duration::from_millis(100);
        let started = tokio::time::Instant::now();
        let mut bytes = response.bytes_stream();
        let mut collected = Vec::new();
        while let Some(item) = next_chunk_with_timeout(&mut bytes, idle_timeout)
            .await
            .unwrap()
        {
            collected.extend_from_slice(&item.unwrap());
        }
        assert!(
            started.elapsed() > idle_timeout,
            "stream finished too quickly to exercise the idle deadline: {:?}",
            started.elapsed()
        );
        assert_eq!(collected, expected);
    }
}
