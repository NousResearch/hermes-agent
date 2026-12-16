//! SSRF-guarded web fetching and optionally configured web search tools.

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::SsrfPolicy;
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

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        let url = required_string(&args, "url")?;
        let (validated_url, pinned_addrs) = resolve_url(url, self.allow_private).await?;
        let client = web_client(&validated_url, &pinned_addrs)?;
        let response = client
            .get(validated_url.clone())
            .send()
            .await
            .map_err(|err| request_error(&err))?
            .error_for_status()
            .map_err(|err| request_error(&err))?;
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let body = read_bounded_response(response).await?;
        let decoded = String::from_utf8_lossy(&body.bytes);
        let text = html_to_text(&decoded)?;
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

    async fn endpoint_for_query(
        &self,
        query: &str,
    ) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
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
        let has_placeholder = endpoint.contains("{query}");
        let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
        let raw = if has_placeholder {
            endpoint.replace("{query}", &encoded)
        } else {
            endpoint.to_owned()
        };
        let (mut validated_url, pinned_addrs) = resolve_url(&raw, self.allow_private).await?;
        if !has_placeholder {
            validated_url.query_pairs_mut().append_pair("q", query);
        }
        Ok((validated_url, pinned_addrs))
    }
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

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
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
        let client = web_client(&endpoint, &pinned_addrs)?;
        let response = client
            .get(endpoint.clone())
            .send()
            .await
            .map_err(|err| request_error(&err))?
            .error_for_status()
            .map_err(|err| request_error(&err))?;
        let status = response.status().as_u16();
        let body = read_bounded_response(response).await?;
        let text = String::from_utf8_lossy(&body.bytes);
        let payload = serde_json::from_slice::<Value>(&body.bytes)
            .unwrap_or_else(|_| json!({"text": text.trim()}));
        json_output(json!({
            "query": query,
            "status": "ok",
            "http_status": status,
            "endpoint": endpoint.as_str(),
            "response": payload,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
    }
}

struct BoundedBody {
    bytes: Vec<u8>,
    truncated: bool,
}

async fn read_bounded_response(mut response: Response) -> HermesResult<BoundedBody> {
    let mut bytes = Vec::new();
    let mut truncated = response
        .content_length()
        .is_some_and(|length| length > MAX_WEB_BODY_BYTES as u64);
    while let Some(chunk) = response.chunk().await.map_err(|err| request_error(&err))? {
        let remaining = MAX_WEB_BODY_BYTES.saturating_sub(bytes.len());
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
        if bytes.len() == MAX_WEB_BODY_BYTES {
            truncated = truncated
                || response
                    .content_length()
                    .is_none_or(|length| length > bytes.len() as u64);
            if truncated {
                break;
            }
        }
    }
    Ok(BoundedBody { bytes, truncated })
}

async fn resolve_url(
    raw_url: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
    let raw_url = raw_url.to_owned();
    tokio::task::spawn_blocking(move || {
        SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private)
    })
    .await
    .map_err(|error| HermesError::Tool(format!("web URL resolution task failed: {error}")))?
}

fn web_client(validated_url: &Url, pinned_addrs: &[std::net::SocketAddr]) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy();
    if let Some(url::Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, pinned_addrs);
    }
    builder
        .timeout(std::time::Duration::from_secs(WEB_REQUEST_TIMEOUT_SECS))
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| request_error(&err))
}

fn request_error(error: &reqwest::Error) -> HermesError {
    HermesError::Tool(format!("web request failed: {error}"))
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

fn html_to_text(input: &str) -> HermesResult<String> {
    let without_scripts = replace_pattern(input, r"(?is)<script\b[^>]*>.*?</script\s*>", "")?;
    let without_styles =
        replace_pattern(&without_scripts, r"(?is)<style\b[^>]*>.*?</style\s*>", "")?;
    let without_unclosed_blocks =
        replace_pattern(&without_styles, r"(?is)<(?:script|style)\b[^>]*>.*$", "")?;
    let without_comments = replace_pattern(&without_unclosed_blocks, r"(?s)<!--.*?-->", "")?;
    let with_breaks = replace_pattern(
        &without_comments,
        r"(?i)</?(?:address|article|aside|blockquote|br|dd|div|dl|dt|fieldset|figcaption|figure|footer|form|h[1-6]|header|hr|li|main|nav|ol|p|pre|section|table|tbody|td|tfoot|th|thead|tr|ul)\b[^>]*>",
        "\n",
    )?;
    let without_tags = replace_pattern(&with_breaks, r"(?s)<[^>]+>", "")?;
    let decoded = decode_html_entities(&without_tags);
    Ok(normalize_text(&decoded))
}

fn replace_pattern(input: &str, pattern: &str, replacement: &str) -> HermesResult<String> {
    let expression = Regex::new(pattern)
        .map_err(|error| HermesError::Tool(format!("invalid HTML cleanup pattern: {error}")))?;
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
    char::from_u32(code)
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
