//! SSRF-guarded web fetching and optionally configured web search tools.

use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use regex::Regex;
use reqwest::{Client, Response, redirect::Policy};
use serde_json::{Value, json};
use url::Url;

use crate::bounded_compact_json;
use crate::trait_def::{Tool, ToolContext, ToolResult};

/// Maximum response body retained by either web tool.
pub const MAX_WEB_BODY_BYTES: usize = 256 * 1024;

/// HTTP request deadline used by the web tools.
pub const WEB_REQUEST_TIMEOUT_SECS: u64 = 30;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);
const SEARCH_QUERY_PLACEHOLDER_SENTINEL: &str = "hermes-query-placeholder";

static DNS_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(DNS_LOOKUP_CONCURRENCY)));

pub(crate) async fn resolve_and_validate_url_bounded(
    raw_url: String,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let permit = tokio::time::timeout(
        DNS_LOOKUP_TIMEOUT,
        Arc::clone(&DNS_SEMAPHORE).acquire_owned(),
    )
    .await
    .map_err(|_| HermesError::Timeout("timed out waiting for a DNS lookup slot".to_owned()))?
    .map_err(|error| HermesError::Tool(format!("DNS lookup semaphore failed: {error}")))?;
    let lookup = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private)
            .map_err(|error| sanitize_url_error(error, &raw_url))
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, lookup)
        .await
        .map_err(|_| HermesError::Timeout("DNS lookup timed out".to_owned()))?
        .map_err(|error| HermesError::Tool(format!("URL resolution task failed: {error}")))?
}

fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    if raw_url.is_empty() {
        return error;
    }
    let replacement = Url::parse(raw_url).map_or_else(
        |_| "[REDACTED_URL]".to_owned(),
        |url| {
            if url.cannot_be_a_base() || url.host_str().is_none() {
                "[REDACTED_URL]".to_owned()
            } else {
                sanitized_endpoint_for_output(&url)
            }
        },
    );
    match error {
        HermesError::Security(message) => {
            HermesError::Security(message.replace(raw_url, &replacement))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(message.replace(raw_url, &replacement))
        }
        other => other,
    }
}

/// Fetch one web page and return its readable text content.
#[derive(Debug, Clone, Default)]
pub struct WebFetchTool {
    allow_private: bool,
}

impl WebFetchTool {
    /// Construct a fetcher that refuses private and local destinations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allow_private: false,
        }
    }

    /// Construct a fetcher that also permits private destinations.
    ///
    /// This is intended for loopback unit tests and explicitly trusted local tools.
    #[must_use]
    pub const fn new_allow_private() -> Self {
        Self {
            allow_private: true,
        }
    }

    /// Whether this fetcher permits private and loopback destinations.
    #[must_use]
    pub const fn allow_private(&self) -> bool {
        self.allow_private
    }
}

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        "web_fetch"
    }

    fn description(&self) -> &str {
        "Fetch a public HTTP(S) URL and return at most 256 KiB of response converted to readable text."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Absolute HTTP(S) URL to fetch"}
            },
            "required": ["url"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let url = required_string(&args, "url")?;
        let (validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded(url.to_owned(), self.allow_private).await?;
        let client = web_client(&validated_url, &pinned_addrs, Some(ctx.secrets.as_ref()))?;
        let response = client
            .get(validated_url.clone())
            .send()
            .await
            .map_err(|error| request_error(error, Some(ctx.secrets.as_ref())))?
            .error_for_status()
            .map_err(|error| request_error(error, Some(ctx.secrets.as_ref())))?;
        let status = response.status().as_u16();
        let content_type = match response.headers().get(reqwest::header::CONTENT_TYPE) {
            Some(value) => Some(
                value
                    .to_str()
                    .map_err(|_| {
                        HermesError::Validation(
                            "web fetch response has non-UTF-8 Content-Type header".to_owned(),
                        )
                    })?
                    .to_owned(),
            ),
            None => None,
        };
        let media_type = content_type.as_deref().and_then(|value| {
            value
                .split(';')
                .next()
                .map(|part| part.trim().to_ascii_lowercase())
        });
        if let Some(ref media) = media_type
            && !is_supported_fetch_media_type(media)
        {
            let safe_media: String = media
                .chars()
                .filter(|character| !character.is_control())
                .take(128)
                .collect();
            return Err(HermesError::Validation(format!(
                "unsupported web fetch Content-Type '{safe_media}'"
            )));
        }
        let body = read_bounded_response(response, Some(ctx.secrets.as_ref())).await?;
        let decoded = String::from_utf8_lossy(&body.bytes);
        let text = if is_html_media_type(media_type.as_deref()) {
            html_to_text(&decoded)?
        } else {
            decoded.into_owned()
        };
        bounded_fetch_output(
            validated_url.as_str(),
            status,
            content_type.as_deref(),
            &text,
            body.bytes.len(),
            body.truncated,
        )
    }
}

/// Search through an explicitly configured HTTP(S) endpoint.
#[derive(Debug, Clone, Default)]
pub struct WebSearchTool {
    search_endpoint: Option<String>,
    allow_private: bool,
}

impl WebSearchTool {
    /// Construct a search tool with an optional endpoint.
    ///
    /// With no endpoint, execution returns offline setup guidance rather than an error.
    #[must_use]
    pub fn new(search_endpoint: Option<String>) -> Self {
        Self {
            search_endpoint,
            allow_private: false,
        }
    }

    /// Construct a search tool that permits a private endpoint, for local tests.
    #[must_use]
    pub fn new_allow_private(search_endpoint: Option<String>) -> Self {
        Self {
            search_endpoint,
            allow_private: true,
        }
    }

    /// Configured search endpoint, if any.
    #[must_use]
    pub fn search_endpoint(&self) -> Option<&str> {
        self.search_endpoint.as_deref()
    }

    async fn endpoint_for_query(&self, query: &str) -> HermesResult<(Url, Vec<SocketAddr>)> {
        let Some(endpoint) = self
            .search_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|endpoint| !endpoint.is_empty())
        else {
            return Err(HermesError::Config(
                "web search endpoint is not configured".to_owned(),
            ));
        };
        let (raw, has_placeholder) = expand_search_endpoint(endpoint, query)?;
        let (mut validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded(raw, self.allow_private).await?;
        if !has_placeholder {
            validated_url.query_pairs_mut().append_pair("q", query);
        }
        Ok((validated_url, pinned_addrs))
    }
}

fn expand_search_endpoint(endpoint: &str, query: &str) -> HermesResult<(String, bool)> {
    if !endpoint.contains("{query}") {
        return Ok((endpoint.to_owned(), false));
    }
    let path_end = endpoint.find(['?', '#']).unwrap_or(endpoint.len());
    let (before_query, query_and_fragment) = endpoint.split_at(path_end);
    let query_encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();

    let expanded_before_query = if let Some(placeholder) = before_query.find("{query}") {
        let scheme_end = before_query.find("://").ok_or_else(|| {
            HermesError::Validation("web search endpoint has no URL authority".to_owned())
        })?;
        let authority_start = scheme_end + 3;
        let path_start = before_query[authority_start..]
            .find(['/', '\\'])
            .map(|offset| authority_start + offset)
            .ok_or_else(|| {
                HermesError::Validation(
                    "web search {query} placeholder must not be in the URL authority".to_owned(),
                )
            })?;
        if placeholder < path_start || before_query.as_bytes().get(path_start) == Some(&b'\\') {
            return Err(HermesError::Validation(
                "web search {query} placeholder must not be in the URL authority".to_owned(),
            ));
        }
        if query == "." || query == ".." || query.contains('/') || query.contains('\\') {
            return Err(HermesError::Validation(
                "web search query must not contain path traversal segments or separators"
                    .to_owned(),
            ));
        }
        let sentinel = unique_query_placeholder_sentinel(before_query);
        let path_encoded = query_encoded.replace('.', "%2E");
        let expanded_path = before_query.replace("{query}", &path_encoded);
        let template_path = before_query.replace("{query}", &sentinel);
        let template_url = Url::parse(&template_path).map_err(|error| {
            HermesError::Validation(format!("invalid web search endpoint: {error}"))
        })?;
        let expanded_url = Url::parse(&expanded_path).map_err(|error| {
            HermesError::Validation(format!("invalid expanded web search endpoint: {error}"))
        })?;
        validate_expanded_path(&template_url, &expanded_url, &sentinel, &path_encoded)?;
        expanded_path
    } else {
        before_query.to_owned()
    };

    let expanded_tail = query_and_fragment.replace("{query}", &query_encoded);
    Ok((format!("{expanded_before_query}{expanded_tail}"), true))
}

fn unique_query_placeholder_sentinel(before_query: &str) -> String {
    if !before_query.contains(SEARCH_QUERY_PLACEHOLDER_SENTINEL) {
        return SEARCH_QUERY_PLACEHOLDER_SENTINEL.to_owned();
    }
    let mut suffix = 1_usize;
    loop {
        let candidate = format!("{SEARCH_QUERY_PLACEHOLDER_SENTINEL}-{suffix}");
        if !before_query.contains(&candidate) {
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

fn validate_expanded_path(
    template: &Url,
    expanded: &Url,
    sentinel: &str,
    encoded_query: &str,
) -> HermesResult<()> {
    let same_origin = template.scheme() == expanded.scheme()
        && template.username() == expanded.username()
        && template.password() == expanded.password()
        && template.host_str() == expanded.host_str()
        && template.port() == expanded.port();
    let expected: Vec<&str> = template.path_segments().map_or_default(Iterator::collect);
    let actual: Vec<&str> = expanded.path_segments().map_or_default(Iterator::collect);
    let preserved = same_origin
        && expected.len() == actual.len()
        && expected
            .iter()
            .zip(&actual)
            .all(|(expected, actual)| expected.replace(sentinel, encoded_query) == *actual);
    if !preserved {
        return Err(HermesError::Validation(
            "expanded web search query changes the configured URL path".to_owned(),
        ));
    }
    Ok(())
}

fn sanitized_endpoint_for_output(url: &Url) -> String {
    let mut output = format!("{}://{}", url.scheme(), url.host_str().unwrap_or(""));
    if let Some(port) = url.port() {
        let _ = std::fmt::Write::write_fmt(&mut output, format_args!(":{port}"));
    }
    output.push_str(url.path());
    output
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web through a configured endpoint, or explain how to enable search when offline."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Non-empty web search query"}
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = required_string(&args, "query")?;
        if self.search_endpoint.is_none()
            || self
                .search_endpoint
                .as_deref()
                .is_some_and(|endpoint| endpoint.trim().is_empty())
        {
            return json_output(json!({
                "query": query,
                "status": "offline",
                "results": [],
                "guidance": "Web search is not configured. Set a search endpoint with a {query} placeholder or an HTTP endpoint that accepts a q query parameter; until then, use local sources or provide a direct URL to web_fetch."
            }));
        }

        let (endpoint, pinned_addrs) = self.endpoint_for_query(query).await?;
        let secrets = Some(ctx.secrets.as_ref());
        let client = web_client(&endpoint, &pinned_addrs, secrets)?;
        let response = client
            .get(endpoint.clone())
            .send()
            .await
            .map_err(|error| request_error(error, secrets))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets))?;
        let status = response.status().as_u16();
        let body = read_bounded_response(response, secrets).await?;
        let text = String::from_utf8_lossy(&body.bytes);
        let payload = serde_json::from_slice::<Value>(&body.bytes)
            .unwrap_or_else(|_| json!({"text": text.trim()}));
        json_output(json!({
            "query": query,
            "status": "ok",
            "http_status": status,
            "endpoint": sanitized_endpoint_for_output(&endpoint),
            "response": payload,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
    }
}

fn is_supported_fetch_media_type(media_type: &str) -> bool {
    media_type
        .strip_prefix("text/")
        .is_some_and(|sub| !sub.is_empty())
        || matches!(
            media_type,
            "application/json"
                | "application/xhtml+xml"
                | "application/xml"
                | "application/javascript"
                | "application/ecmascript"
        )
        || media_type
            .strip_prefix("application/")
            .and_then(|sub| {
                sub.strip_suffix("+json")
                    .or_else(|| sub.strip_suffix("+xml"))
            })
            .is_some_and(|sub| !sub.is_empty())
}

fn is_html_media_type(media_type: Option<&str>) -> bool {
    matches!(media_type, Some("text/html" | "application/xhtml+xml"))
}

struct BoundedBody {
    bytes: Vec<u8>,
    truncated: bool,
}

async fn read_bounded_response(
    mut response: Response,
    secrets: Option<&SecretScope>,
) -> HermesResult<BoundedBody> {
    let mut bytes = Vec::new();
    let content_length = response.content_length();
    let mut truncated = content_length.is_some_and(|length| length > MAX_WEB_BODY_BYTES as u64);
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| request_error(error, secrets))?
    {
        let remaining = MAX_WEB_BODY_BYTES.saturating_sub(bytes.len());
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
        // When `Content-Length` is absent (e.g. chunked transfer), continue polling once at the
        // cap so an exact-cap body reports `truncated: false` and `cap + 1` reports `true`.
        if bytes.len() == MAX_WEB_BODY_BYTES
            && (truncated || content_length == Some(MAX_WEB_BODY_BYTES as u64))
        {
            break;
        }
    }
    Ok(BoundedBody { bytes, truncated })
}

fn web_client(
    validated_url: &Url,
    pinned_addrs: &[SocketAddr],
    secrets: Option<&SecretScope>,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy();
    if let Some(url::Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, pinned_addrs);
    }
    builder
        .timeout(Duration::from_secs(WEB_REQUEST_TIMEOUT_SECS))
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| request_error(error, secrets))
}

fn request_error(error: reqwest::Error, secrets: Option<&SecretScope>) -> HermesError {
    let message = format!("web request failed: {}", error.without_url());
    HermesError::Tool(Redactor::redact_text(&message, secrets))
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn bounded_fetch_output(
    url: &str,
    status: u16,
    content_type: Option<&str>,
    text: &str,
    bytes_read: usize,
    mut truncated: bool,
) -> HermesResult<ToolResult> {
    let mut end = text.len();
    let mut trimmed_to_budget = false;
    loop {
        let candidate = json!({
            "url": url,
            "status": status,
            "content_type": content_type,
            "text": &text[..end],
            "bytes_read": bytes_read,
            "truncated": truncated,
        });
        if let Ok(output) = bounded_compact_json(&candidate, MAX_WEB_BODY_BYTES, "web fetch output")
        {
            return Ok(ToolResult {
                output,
                is_error: false,
                metadata: candidate,
            });
        }
        if end == 0 {
            return Err(HermesError::Serialization(format!(
                "web fetch output exceeds the {MAX_WEB_BODY_BYTES}-byte compact JSON limit"
            )));
        }
        truncated = true;
        let next = if trimmed_to_budget {
            end / 2
        } else {
            let empty = json!({
                "url": url,
                "status": status,
                "content_type": content_type,
                "text": "",
                "bytes_read": bytes_read,
                "truncated": true,
            });
            let base_len =
                bounded_compact_json(&empty, MAX_WEB_BODY_BYTES, "web fetch output")?.len();
            let budget = MAX_WEB_BODY_BYTES.saturating_sub(base_len);
            trimmed_to_budget = true;
            end.saturating_sub(1).min(budget)
        };
        end = text.floor_char_boundary(next);
    }
}

fn json_output(value: Value) -> HermesResult<ToolResult> {
    let output = bounded_compact_json(&value, MAX_WEB_BODY_BYTES, "web tool output")?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}

static HTML_SCRIPT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script\s*>").ok());
static HTML_STYLE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style\s*>").ok());
static HTML_UNCLOSED_BLOCK_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<(?:script|style)\b[^>]*>.*$").ok());
static HTML_COMMENT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)<!--.*?-->").ok());
static HTML_BREAK_TAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"(?i)</?(?:address|article|aside|blockquote|br|dd|div|dl|dt|fieldset|figcaption|figure|footer|form|h[1-6]|header|hr|li|main|nav|ol|p|pre|section|table|tbody|td|tfoot|th|thead|tr|ul)\b[^>]*>").ok()
});
static HTML_TAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").ok());

fn html_to_text(input: &str) -> HermesResult<String> {
    let without_scripts = replace_pattern(input, &HTML_SCRIPT_RE, "")?;
    let without_styles = replace_pattern(&without_scripts, &HTML_STYLE_RE, "")?;
    let without_unclosed_blocks = replace_pattern(&without_styles, &HTML_UNCLOSED_BLOCK_RE, "")?;
    let without_comments = replace_pattern(&without_unclosed_blocks, &HTML_COMMENT_RE, "")?;
    let with_breaks = replace_pattern(&without_comments, &HTML_BREAK_TAG_RE, "\n")?;
    let without_tags = replace_pattern(&with_breaks, &HTML_TAG_RE, "")?;
    let decoded = decode_html_entities(&without_tags);
    Ok(normalize_text(&decoded))
}

fn replace_pattern(
    input: &str,
    pattern: &LazyLock<Option<Regex>>,
    replacement: &str,
) -> HermesResult<String> {
    let expression = pattern
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    Ok(expression.replace_all(input, replacement).into_owned())
}

fn decode_html_entities(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(ampersand) = rest.find('&') {
        output.push_str(&rest[..ampersand]);
        let candidate = &rest[ampersand..];
        let Some(semicolon) = candidate.find(';').filter(|offset| *offset <= 16) else {
            output.push('&');
            rest = &rest[ampersand + 1..];
            continue;
        };
        let entity = &candidate[1..semicolon];
        let replacement = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" | "#160" => Some(' '),
            _ => decode_numeric_entity(entity),
        };
        if let Some(character) = replacement {
            output.push(character);
            rest = &candidate[semicolon + 1..];
        } else {
            output.push_str(&candidate[..=semicolon]);
            rest = &candidate[semicolon + 1..];
        }
    }
    output.push_str(rest);
    output
}

fn decode_numeric_entity(entity: &str) -> Option<char> {
    let digits = entity.strip_prefix('#')?;
    let code = if let Some(hex) = digits
        .strip_prefix('x')
        .or_else(|| digits.strip_prefix('X'))
    {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        digits.parse::<u32>().ok()?
    };
    let character = char::from_u32(code)?;
    if (character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
        || crate::mcp::is_dangerous_invisible(character)
    {
        return None;
    }
    Some(character)
}

fn normalize_text(input: &str) -> String {
    let mut lines = Vec::new();
    for line in input.lines() {
        let compact = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if compact.is_empty() && (lines.last().is_some_and(String::is_empty) || lines.is_empty()) {
            continue;
        }
        lines.push(compact);
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn test_context(root: &std::path::Path, secrets: SecretScope) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    #[test]
    fn sanitized_endpoint_strips_userinfo_query_and_fragment() {
        let url =
            Url::parse("https://user:pass@api.example.com:8443/v1/search?apikey=secret&q=rust#top")
                .unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&url),
            "https://api.example.com:8443/v1/search"
        );
        let ipv6 = Url::parse("http://[::1]:8080/search?key=xyz").unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&ipv6),
            "http://[::1]:8080/search"
        );
        let default_port = Url::parse("https://api.example.com:443/search?q=1").unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&default_port),
            "https://api.example.com/search"
        );
    }

    #[test]
    fn expand_search_endpoint_rejects_authority_placeholders_and_path_traversal() {
        for bad_endpoint in [
            "{query}://api.example.com/search",
            "https://{query}@api.example.com/search",
            "https://{query}.example.com/search",
            "https://api.example.com:{query}/search",
            "https://api.example.com\\{query}",
            "https://api.example.com\\{query}/items",
        ] {
            let err = expand_search_endpoint(bad_endpoint, "rust").unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "{bad_endpoint}: {err}"
            );
        }

        for endpoint in [
            "https://api.example.com/v1/search/{query}/items",
            "https://api.example.com/v1/search/{query}",
            "https://api.example.com/{query}",
        ] {
            for bad_query in ["..", ".", "../x", "a/b", "a\\b"] {
                let err = expand_search_endpoint(endpoint, bad_query).unwrap_err();
                assert!(
                    matches!(err, HermesError::Validation(_)),
                    "{endpoint} with {bad_query:?}: {err}"
                );
            }
        }

        // Valid path queries preserve segment structure and encode dots/spaces.
        let (expanded, has_placeholder) =
            expand_search_endpoint("https://api.example.com/v1/search/{query}/items", "v1.2")
                .unwrap();
        assert!(has_placeholder);
        assert_eq!(expanded, "https://api.example.com/v1/search/v1%2E2/items");
        let (embedded, _) =
            expand_search_endpoint("https://api.example.com/v1/pre-{query}-post", "rust").unwrap();
        assert_eq!(embedded, "https://api.example.com/v1/pre-rust-post");

        // Literal sentinel text in the configured path does not collide with placeholder checks.
        let (literal_sentinel, _) = expand_search_endpoint(
            "https://api.example.com/v1/hermes-query-placeholder/{query}",
            "rust",
        )
        .unwrap();
        assert_eq!(
            literal_sentinel,
            "https://api.example.com/v1/hermes-query-placeholder/rust"
        );

        // Query-string placeholders still allow slashes and dots (form-encoded).
        let (in_query, _) = expand_search_endpoint(
            "https://api.example.com/search?apikey=secret&q={query}",
            "a/b",
        )
        .unwrap();
        assert_eq!(
            in_query,
            "https://api.example.com/search?apikey=secret&q=a%2Fb"
        );
    }

    #[tokio::test]
    async fn web_search_output_strips_query_and_request_error_redacts_url_and_secrets() {
        use axum::{Json, Router, http::StatusCode, routing::get};

        let app = Router::new()
            .route("/search", get(|| async { Json(json!({"results": []})) }))
            .route("/fail", get(|| async { StatusCode::BAD_GATEWAY }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("SEARCH_API_KEY", "synthetic-search-secret-999")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let tool = WebSearchTool::new_allow_private(Some(format!(
            "http://{addr}/search?apikey=synthetic-search-secret-999&q={{query}}#frag"
        )));
        let result = tool.execute(json!({"query": "rust"}), &ctx).await.unwrap();
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("synthetic-search-secret-999"));
        assert!(!result.output.contains("apikey="));
        assert!(!result.output.contains("#frag"));

        let failing_tool = WebSearchTool::new_allow_private(Some(format!(
            "http://{addr}/fail?apikey=synthetic-search-secret-999&q={{query}}"
        )));
        let err = failing_tool
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("synthetic-search-secret-999"), "{err}");
        assert!(!err.contains("apikey="), "{err}");
        assert!(!err.contains(&format!("http://{addr}/fail")), "{err}");
    }

    #[tokio::test]
    async fn resolve_and_validate_url_bounded_sanitizes_urls_in_errors() {
        for raw in [
            "http://127.0.0.1/?apikey=supersecret",
            "http://user:superpass@127.0.0.1/?apikey=supersecret",
            "http://[::1/?apikey=supersecret",
        ] {
            let err = resolve_and_validate_url_bounded(raw.to_owned(), false)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{raw}: {err}");
            let rendered = err.to_string();
            assert!(!rendered.contains("supersecret"), "{raw}: {rendered}");
            assert!(!rendered.contains("superpass"), "{raw}: {rendered}");
            assert!(!rendered.contains("apikey="), "{raw}: {rendered}");
        }

        let empty_dns = sanitize_url_error(
            HermesError::Security(
                "SSRF policy violation: URL 'https://api.example.com/search?apikey=supersecret' resolved to no addresses".to_owned(),
            ),
            "https://api.example.com/search?apikey=supersecret",
        );
        assert!(matches!(empty_dns, HermesError::Security(_)));
        assert_eq!(
            empty_dns.to_string(),
            "security refusal: SSRF policy violation: URL 'https://api.example.com/search' resolved to no addresses"
        );
    }

    #[test]
    fn html_numeric_entities_reject_controls_and_dangerous_invisible_scalars() {
        for blocked in ["#0", "#x1b", "#x7f", "#x85", "#x200b", "#x202e", "#xe0001"] {
            assert_eq!(decode_numeric_entity(blocked), None, "{blocked}");
        }
        assert_eq!(decode_numeric_entity("#10"), Some('\n'));
        assert_eq!(decode_numeric_entity("#9"), Some('\t'));
        assert_eq!(decode_numeric_entity("#32"), Some(' '));
        assert_eq!(decode_numeric_entity("#65"), Some('A'));
        let rendered = html_to_text("<p>a&#0;&#x1b;&#x202e;&#65;b</p>").unwrap();
        assert!(!rendered.contains('\0'));
        assert!(!rendered.contains('\x1b'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(rendered.contains("Ab"), "{rendered}");
    }

    #[tokio::test]
    async fn web_fetch_validates_content_type_and_preserves_json_and_exact_chunked_cap() {
        use axum::{Router, http::header, routing::get};
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let app = Router::new()
            .route(
                "/bin",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        vec![0_u8, 1, 2],
                    )
                }),
            )
            .route(
                "/pdf",
                get(|| async { ([(header::CONTENT_TYPE, "application/pdf")], "pdf") }),
            )
            .route(
                "/json",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
                        r#"{"html":"<b>hi</b>"}"#,
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();

        for path in ["/bin", "/pdf"] {
            let err = tool
                .execute(json!({"url": format!("http://{addr}{path}")}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{path}: {err}");
        }

        let json_res = tool
            .execute(json!({"url": format!("http://{addr}/json")}), &ctx)
            .await
            .unwrap();
        assert_eq!(json_res.metadata["text"], r#"{"html":"<b>hi</b>"}"#);

        // Exact-cap chunked response -> truncated: false; cap + 1 -> truncated: true.
        for (total_len, expect_truncated) in
            [(MAX_WEB_BODY_BYTES, false), (MAX_WEB_BODY_BYTES + 1, true)]
        {
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let tcp_addr = tcp.local_addr().unwrap();
            let _srv = tokio::spawn(async move {
                let (mut stream, _) = tcp.accept().await.unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                let stream = reader.into_inner();
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n",
                    )
                    .await
                    .unwrap();
                let payload = vec![b'a'; total_len];
                for part in payload.chunks(65_536) {
                    let header = format!("{:x}\r\n", part.len());
                    if stream.write_all(header.as_bytes()).await.is_err()
                        || stream.write_all(part).await.is_err()
                        || stream.write_all(b"\r\n").await.is_err()
                    {
                        return;
                    }
                }
                let _ = stream.write_all(b"0\r\n\r\n").await;
                let _ = stream.flush().await;
            });
            let response = Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .get(format!("http://{tcp_addr}/"))
                .send()
                .await
                .unwrap();
            let body = read_bounded_response(response, None).await.unwrap();
            assert_eq!(body.bytes.len(), MAX_WEB_BODY_BYTES);
            assert_eq!(body.truncated, expect_truncated, "total_len={total_len}");
        }
    }
}
