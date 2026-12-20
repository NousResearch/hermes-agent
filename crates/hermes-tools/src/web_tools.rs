//! SSRF-guarded web fetching (single or batch, text or markdown) and configured
//! or secret-backed web search tools.

use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use regex::Regex;
use reqwest::{Client, RequestBuilder, Response, redirect::Policy};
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

/// Maximum number of URLs accepted by one `web_fetch` batch call.
pub const MAX_FETCH_URLS: usize = 5;

/// Maximum number of results returned by one `web_search` call.
pub const MAX_SEARCH_RESULTS: usize = 10;

const DEFAULT_SEARCH_RESULTS: usize = 5;
const SECRET_CUSTOM_ENDPOINT: &str = "HERMES_WEB_SEARCH_ENDPOINT";
const SECRET_CUSTOM_API_KEY: &str = "HERMES_WEB_SEARCH_API_KEY";
const SECRET_SEARXNG_URL: &str = "SEARXNG_URL";
const SECRET_SEARXNG_API_KEY: &str = "SEARXNG_API_KEY";
const SECRET_BRAVE_API_KEY: &str = "BRAVE_API_KEY";
const SECRET_TAVILY_API_KEY: &str = "TAVILY_API_KEY";
const SECRET_EXA_API_KEY: &str = "EXA_API_KEY";
const BRAVE_SEARCH_URL: &str = "https://api.search.brave.com/res/v1/web/search";
const TAVILY_SEARCH_URL: &str = "https://api.tavily.com/search";
const EXA_SEARCH_URL: &str = "https://api.exa.ai/search";
const SEARXNG_SEARCH_SEGMENT: &str = "search";
const EXA_TEXT_MAX_CHARACTERS: u32 = 500;
const MAX_RESULT_TITLE_CHARS: usize = 512;
const MAX_RESULT_SNIPPET_CHARS: usize = 2048;
const MAX_RESULT_URL_CHARS: usize = 2048;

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

/// Fetch one web page (or a small batch) and return readable text or markdown.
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

/// Output text format requested for a `web_fetch` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    /// Plain readable text extracted from the markup.
    Text,
    /// Lightweight markdown preserving headings, lists, code, and safe links.
    Markdown,
}

/// One successfully fetched page rendered for tool output.
struct FetchedPage {
    url: String,
    status: u16,
    content_type: Option<String>,
    text: String,
    bytes_read: usize,
    truncated: bool,
}

/// Which URLs a single `web_fetch` invocation should retrieve.
enum FetchTarget {
    /// One URL, keeping the historical single-result response shape.
    Single(String),
    /// Between one and [`MAX_FETCH_URLS`] URLs returned as one batch.
    Batch(Vec<String>),
}

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        "web_fetch"
    }

    fn description(&self) -> &str {
        "Fetch up to 5 public HTTP(S) URLs and return at most 256 KiB of response converted to readable text or lightweight markdown."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Absolute HTTP(S) URL to fetch"},
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_FETCH_URLS,
                    "description": "Between 1 and 5 absolute HTTP(S) URLs fetched as one batch"
                },
                "format": {
                    "type": "string",
                    "enum": ["text", "markdown"],
                    "description": "Output format: readable text (default) or lightweight markdown"
                }
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let format = output_format_from_args(&args)?;
        let secrets = Some(ctx.secrets.as_ref());
        match fetch_target_from_args(&args)? {
            FetchTarget::Single(raw_url) => {
                let page = self.fetch_page(&raw_url, format, secrets).await?;
                bounded_fetch_output(
                    &page.url,
                    page.status,
                    page.content_type.as_deref(),
                    &page.text,
                    page.bytes_read,
                    page.truncated,
                )
            }
            FetchTarget::Batch(url_list) => self.execute_batch(&url_list, format, secrets).await,
        }
    }
}

impl WebFetchTool {
    async fn fetch_page(
        &self,
        raw_url: &str,
        format: OutputFormat,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<FetchedPage> {
        let (validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded(raw_url.to_owned(), self.allow_private).await?;
        let client = web_client(&validated_url, &pinned_addrs, secrets)?;
        let response = client
            .get(validated_url.clone())
            .send()
            .await
            .map_err(|error| request_error(error, secrets))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets))?;
        let status = response.status().as_u16();
        let content_type = response_content_type(response.headers())?;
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
        let body = read_bounded_response(response, secrets).await?;
        let decoded = String::from_utf8_lossy(&body.bytes);
        let text = if is_html_media_type(media_type.as_deref()) {
            match format {
                OutputFormat::Text => html_to_text(&decoded)?,
                OutputFormat::Markdown => html_to_markdown(&decoded)?,
            }
        } else {
            decoded.into_owned()
        };
        Ok(FetchedPage {
            url: validated_url.to_string(),
            status,
            content_type,
            text,
            bytes_read: body.bytes.len(),
            truncated: body.truncated,
        })
    }

    async fn execute_batch(
        &self,
        url_list: &[String],
        format: OutputFormat,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
        // Running shared budget: every URL gets an equal slice of whatever is left,
        // so a batch of 5 cannot multiply the single-URL output ceiling.
        let mut remaining_bytes = MAX_WEB_BODY_BYTES;
        let mut entries = Vec::with_capacity(url_list.len());
        for (index, raw_url) in url_list.iter().enumerate() {
            let budget = remaining_bytes / (url_list.len() - index);
            match self.fetch_page(raw_url, format, secrets).await {
                Ok(page) => {
                    let (text, truncated) =
                        truncate_text_to_budget(&page.text, budget, page.truncated);
                    remaining_bytes = remaining_bytes.saturating_sub(text.len());
                    entries.push(json!({
                        "url": page.url,
                        "ok": true,
                        "status": page.status,
                        "content_type": page.content_type,
                        "text": text,
                        "bytes_read": page.bytes_read,
                        "truncated": truncated,
                    }));
                }
                Err(error) => entries.push(json!({
                    "url": raw_url,
                    "ok": false,
                    "error": error.to_string(),
                })),
            }
        }
        bounded_batch_output(entries)
    }
}

fn output_format_from_args(args: &Value) -> HermesResult<OutputFormat> {
    let Some(value) = args.get("format").filter(|value| !value.is_null()) else {
        return Ok(OutputFormat::Text);
    };
    let Some(text) = value.as_str() else {
        return Err(HermesError::Validation(
            "'format' must be one of 'text' or 'markdown'".to_owned(),
        ));
    };
    match text.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(OutputFormat::Text),
        "markdown" => Ok(OutputFormat::Markdown),
        _ => Err(HermesError::Validation(
            "'format' must be one of 'text' or 'markdown'".to_owned(),
        )),
    }
}

fn fetch_target_from_args(args: &Value) -> HermesResult<FetchTarget> {
    let single = args.get("url").filter(|value| !value.is_null());
    let batch = args.get("urls").filter(|value| !value.is_null());
    match (single, batch) {
        (Some(_), Some(_)) => Err(HermesError::Validation(
            "'url' and 'urls' are mutually exclusive".to_owned(),
        )),
        (None, None) => Err(HermesError::Validation(
            "one of 'url' or 'urls' is required".to_owned(),
        )),
        (Some(_), None) => Ok(FetchTarget::Single(
            required_string(args, "url")?.to_owned(),
        )),
        (None, Some(_)) => Ok(FetchTarget::Batch(urls_from_args(args)?)),
    }
}

fn urls_from_args(args: &Value) -> HermesResult<Vec<String>> {
    let raw = args.get("urls").and_then(Value::as_array).ok_or_else(|| {
        HermesError::Validation("'urls' must be an array of URL strings".to_owned())
    })?;
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "'urls' must contain at least one URL".to_owned(),
        ));
    }
    if raw.len() > MAX_FETCH_URLS {
        return Err(HermesError::Validation(format!(
            "'urls' must contain at most {MAX_FETCH_URLS} URLs"
        )));
    }
    raw.iter()
        .map(|item| {
            item.as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    HermesError::Validation(
                        "'urls' must contain only non-empty string URLs".to_owned(),
                    )
                })
        })
        .collect()
}

fn truncate_text_to_budget(
    text: &str,
    budget_bytes: usize,
    already_truncated: bool,
) -> (String, bool) {
    if text.len() <= budget_bytes {
        return (text.to_owned(), already_truncated);
    }
    let cutoff = text.floor_char_boundary(budget_bytes);
    (text[..cutoff].to_owned(), true)
}

fn bounded_batch_output(entries: Vec<Value>) -> HermesResult<ToolResult> {
    let mut candidate = json!({"results": Value::Array(entries)});
    loop {
        if let Ok(output) =
            bounded_compact_json(&candidate, MAX_WEB_BODY_BYTES, "web fetch batch output")
        {
            return Ok(ToolResult {
                output,
                is_error: false,
                metadata: candidate,
            });
        }
        let shrunk = candidate
            .get_mut("results")
            .and_then(Value::as_array_mut)
            .is_some_and(|results| shrink_longest_batch_text(results.as_mut_slice()));
        if !shrunk {
            return Err(HermesError::Serialization(format!(
                "web fetch batch output exceeds the {MAX_WEB_BODY_BYTES}-byte compact JSON limit"
            )));
        }
    }
}

fn shrink_longest_batch_text(entries: &mut [Value]) -> bool {
    let mut longest_index = None;
    let mut longest_len = 0_usize;
    for (index, entry) in entries.iter().enumerate() {
        if entry.get("ok").and_then(Value::as_bool) != Some(true) {
            continue;
        }
        let Some(text) = entry.get("text").and_then(Value::as_str) else {
            continue;
        };
        if text.len() > longest_len {
            longest_len = text.len();
            longest_index = Some(index);
        }
    }
    let Some(index) = longest_index else {
        return false;
    };
    let Some(object) = entries[index].as_object_mut() else {
        return false;
    };
    let Some(kept) = object.get("text").and_then(Value::as_str).map(|text| {
        let kept = &text[..text.floor_char_boundary(longest_len / 2)];
        kept.to_owned()
    }) else {
        return false;
    };
    if kept.len() >= longest_len {
        return false;
    }
    object.insert("text".to_owned(), Value::String(kept));
    object.insert("truncated".to_owned(), Value::Bool(true));
    true
}

fn response_content_type(headers: &reqwest::header::HeaderMap) -> HermesResult<Option<String>> {
    headers
        .get(reqwest::header::CONTENT_TYPE)
        .map(|value| {
            value.to_str().map(str::to_owned).map_err(|_| {
                HermesError::Validation(
                    "web fetch response has non-UTF-8 Content-Type header".to_owned(),
                )
            })
        })
        .transpose()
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
    /// With no explicit endpoint, execution checks secret-scoped search backends (custom endpoint,
    /// SearXNG, Brave, Tavily, Exa) before returning offline setup guidance rather than an error.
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
        endpoint: &str,
        query: &str,
    ) -> HermesResult<(Url, Vec<SocketAddr>)> {
        let (raw, has_placeholder) = expand_search_endpoint(endpoint, query)?;
        let (mut validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded(raw, self.allow_private).await?;
        if !has_placeholder {
            validated_url.query_pairs_mut().append_pair("q", query);
        }
        Ok((validated_url, pinned_addrs))
    }

    /// Execute against an explicitly configured endpoint, echoing the raw JSON
    /// payload (historical response shape).
    async fn execute_configured_endpoint(
        &self,
        endpoint: &str,
        query: &str,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let (endpoint_url, pinned_addrs) = self.endpoint_for_query(endpoint, query).await?;
        let secrets = Some(ctx.secrets.as_ref());
        let client = web_client(&endpoint_url, &pinned_addrs, secrets)?;
        let response = client
            .get(endpoint_url.clone())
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
            "endpoint": sanitized_endpoint_for_output(&endpoint_url),
            "response": payload,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
    }

    /// Execute a secret-scoped backend plan, returning parsed and sanitized results.
    async fn run_search_plan(
        &self,
        plan: &SearchPlan,
        query: &str,
        limit: usize,
        secrets: &SecretScope,
    ) -> HermesResult<ToolResult> {
        if let Ok(parsed) = Url::parse(&plan.url) {
            reject_cleartext_api_key(plan.provider, &parsed, secrets)?;
        }
        let (validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded(plan.url.clone(), self.allow_private).await?;
        reject_cleartext_api_key(plan.provider, &validated_url, secrets)?;
        let secrets_ref = Some(secrets);
        let client = web_client(&validated_url, &pinned_addrs, secrets_ref)?;
        let mut request = match plan.body.as_ref() {
            Some(body) => client.post(validated_url.clone()).json(body),
            None => client.get(validated_url.clone()),
        };
        request = apply_search_auth(request, plan.provider, secrets);
        let response = request
            .send()
            .await
            .map_err(|error| request_error(error, secrets_ref))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets_ref))?;
        let status = response.status().as_u16();
        let body = read_bounded_response(response, secrets_ref).await?;
        let payload = serde_json::from_slice::<Value>(&body.bytes).map_err(|_| {
            HermesError::Tool(format!(
                "{} search response was not valid JSON",
                plan.provider.tag()
            ))
        })?;
        let hits = plan.provider.parse_results(&payload, limit)?;
        let results: Vec<Value> = hits
            .iter()
            .map(|hit| {
                json!({
                    "title": hit.title,
                    "url": hit.url,
                    "snippet": hit.snippet,
                })
            })
            .collect();
        let result_count = results.len();
        json_output(json!({
            "query": query,
            "status": "ok",
            "provider": plan.provider.tag(),
            "http_status": status,
            "endpoint": sanitized_endpoint_for_output(&validated_url),
            "results": results,
            "result_count": result_count,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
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

/// A search backend wired through the session secret scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchProvider {
    /// Generic JSON endpoint configured through `HERMES_WEB_SEARCH_ENDPOINT`.
    Custom,
    /// Self-hosted SearXNG instance configured through `SEARXNG_URL`.
    SearxNg,
    /// Brave Search API keyed by `BRAVE_API_KEY`.
    Brave,
    /// Tavily search API keyed by `TAVILY_API_KEY`.
    Tavily,
    /// Exa search API keyed by `EXA_API_KEY`.
    Exa,
}

impl SearchProvider {
    fn tag(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::SearxNg => "searxng",
            Self::Brave => "brave",
            Self::Tavily => "tavily",
            Self::Exa => "exa",
        }
    }

    fn result_entries(self, payload: &Value) -> HermesResult<&[Value]> {
        let entries = match self {
            Self::Custom => payload
                .get("results")
                .and_then(Value::as_array)
                .or_else(|| payload.as_array()),
            Self::SearxNg | Self::Tavily | Self::Exa => {
                payload.get("results").and_then(Value::as_array)
            }
            Self::Brave => payload
                .get("web")
                .and_then(|web| web.get("results"))
                .and_then(Value::as_array),
        };
        entries.map(Vec::as_slice).ok_or_else(|| {
            HermesError::Tool(format!(
                "{} search response did not contain a results array",
                self.tag()
            ))
        })
    }

    fn url_keys(self) -> &'static [&'static str] {
        match self {
            Self::Custom => &["url", "link"],
            _ => &["url"],
        }
    }

    fn snippet_keys(self) -> &'static [&'static str] {
        match self {
            Self::Custom => &["snippet", "content", "description", "text"],
            Self::SearxNg | Self::Tavily => &["content", "snippet", "description"],
            Self::Brave => &["description", "snippet", "content"],
            Self::Exa => &["text", "snippet", "content"],
        }
    }

    fn parse_results(self, payload: &Value, limit: usize) -> HermesResult<Vec<SearchHit>> {
        let entries = self.result_entries(payload)?;
        Ok(entries
            .iter()
            .take(limit)
            .filter_map(|entry| search_hit_from_entry(entry, self.url_keys(), self.snippet_keys()))
            .collect())
    }
}

/// One sanitized search result rendered into tool output.
#[derive(Debug)]
struct SearchHit {
    title: String,
    url: String,
    snippet: String,
}

/// A fully planned backend request: URL before SSRF validation plus an optional
/// POST JSON body (Tavily carries its API key inside the body).
struct SearchPlan {
    provider: SearchProvider,
    url: String,
    body: Option<Value>,
}

fn plan_secret_search(
    secrets: &SecretScope,
    query: &str,
    limit: usize,
) -> HermesResult<Option<SearchPlan>> {
    if let Some(endpoint) = non_empty_secret(secrets, SECRET_CUSTOM_ENDPOINT) {
        let (raw, has_placeholder) = expand_search_endpoint(&endpoint, query)?;
        let url = with_default_query_parameter(raw, has_placeholder, query);
        if let Ok(parsed) = Url::parse(&url) {
            reject_cleartext_api_key(SearchProvider::Custom, &parsed, secrets)?;
        }
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Custom,
            url,
            body: None,
        }));
    }
    if let Some(base_url) = non_empty_secret(secrets, SECRET_SEARXNG_URL) {
        let plan = build_searxng_plan(&base_url, query)?;
        if let Ok(parsed) = Url::parse(&plan.url) {
            reject_cleartext_api_key(SearchProvider::SearxNg, &parsed, secrets)?;
        }
        return Ok(Some(plan));
    }
    if non_empty_secret(secrets, SECRET_BRAVE_API_KEY).is_some() {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Brave,
            url: brave_search_url(query, limit),
            body: None,
        }));
    }
    if let Some(api_key) = non_empty_secret(secrets, SECRET_TAVILY_API_KEY) {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Tavily,
            url: TAVILY_SEARCH_URL.to_owned(),
            body: Some(json!({
                "api_key": api_key.as_str(),
                "query": query,
                "max_results": limit,
            })),
        }));
    }
    if non_empty_secret(secrets, SECRET_EXA_API_KEY).is_some() {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Exa,
            url: EXA_SEARCH_URL.to_owned(),
            body: Some(json!({
                "query": query,
                "numResults": limit,
                "contents": {"text": {"maxCharacters": EXA_TEXT_MAX_CHARACTERS}},
            })),
        }));
    }
    Ok(None)
}

fn non_empty_secret(secrets: &SecretScope, key: &str) -> Option<zeroize::Zeroizing<String>> {
    secrets
        .get(key)
        .filter(|value| !value.trim().is_empty())
        .map(|value| zeroize::Zeroizing::new(value.trim().to_owned()))
}

fn with_default_query_parameter(raw: String, has_placeholder: bool, query: &str) -> String {
    if has_placeholder {
        return raw;
    }
    match Url::parse(&raw) {
        Ok(mut url) => {
            url.query_pairs_mut().append_pair("q", query);
            url.to_string()
        }
        Err(_) => raw,
    }
}

fn is_loopback_host(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

fn reject_cleartext_api_key(
    provider: SearchProvider,
    url: &Url,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let has_api_key = match provider {
        SearchProvider::Custom => non_empty_secret(secrets, SECRET_CUSTOM_API_KEY).is_some(),
        SearchProvider::SearxNg => non_empty_secret(secrets, SECRET_SEARXNG_API_KEY).is_some(),
        SearchProvider::Brave | SearchProvider::Tavily | SearchProvider::Exa => false,
    };
    if has_api_key && url.scheme() == "http" && !is_loopback_host(url) {
        return Err(HermesError::Validation(format!(
            "refusing to send {} API key over cleartext HTTP to a non-loopback host",
            provider.tag()
        )));
    }
    Ok(())
}

fn build_searxng_plan(base_url: &str, query: &str) -> HermesResult<SearchPlan> {
    let mut url = Url::parse(base_url.trim())
        .map_err(|error| HermesError::Validation(format!("invalid SEARXNG_URL: {error}")))?;
    if url.cannot_be_a_base() || url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "SEARXNG_URL must be a hierarchical base URL without query or fragment".to_owned(),
        ));
    }
    let already_search = url
        .path_segments()
        .and_then(|segments| segments.rev().find(|segment| !segment.is_empty()))
        == Some(SEARXNG_SEARCH_SEGMENT);
    {
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "SEARXNG_URL cannot be a base URL".to_owned(),
            ));
        };
        segments.pop_if_empty();
        if !already_search {
            segments.push(SEARXNG_SEARCH_SEGMENT);
        }
    }
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("format", "json");
        pairs.append_pair("q", query);
        pairs.append_pair("categories", "general");
    }
    Ok(SearchPlan {
        provider: SearchProvider::SearxNg,
        url: url.to_string(),
        body: None,
    })
}

fn brave_search_url(query: &str, limit: usize) -> String {
    let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    format!("{BRAVE_SEARCH_URL}?q={encoded}&count={limit}")
}

fn apply_search_auth(
    request: RequestBuilder,
    provider: SearchProvider,
    secrets: &SecretScope,
) -> RequestBuilder {
    let read_secret = |key: &str| non_empty_secret(secrets, key);
    match provider {
        SearchProvider::Custom => {
            if let Some(key) = read_secret(SECRET_CUSTOM_API_KEY) {
                return request.bearer_auth(key.as_str());
            }
        }
        SearchProvider::SearxNg => {
            if let Some(key) = read_secret(SECRET_SEARXNG_API_KEY) {
                return request.header("X-API-Key", key.as_str());
            }
        }
        SearchProvider::Brave => {
            if let Some(key) = read_secret(SECRET_BRAVE_API_KEY) {
                return request
                    .header("X-Subscription-Token", key.as_str())
                    .header(reqwest::header::ACCEPT, "application/json");
            }
        }
        SearchProvider::Tavily => {}
        SearchProvider::Exa => {
            if let Some(key) = read_secret(SECRET_EXA_API_KEY) {
                return request.header("x-api-key", key.as_str());
            }
        }
    }
    request
}

fn search_limit_from_args(args: &Value) -> HermesResult<usize> {
    let Some(value) = args.get("limit").filter(|value| !value.is_null()) else {
        return Ok(DEFAULT_SEARCH_RESULTS);
    };
    let Some(number) = value.as_u64() else {
        return Err(HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        )));
    };
    if number == 0 || number > MAX_SEARCH_RESULTS as u64 {
        return Err(HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        )));
    }
    usize::try_from(number).map_err(|_| {
        HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        ))
    })
}

fn search_hit_from_entry(
    entry: &Value,
    url_keys: &[&str],
    snippet_keys: &[&str],
) -> Option<SearchHit> {
    let raw_url = url_keys
        .iter()
        .find_map(|key| entry.get(*key).and_then(Value::as_str))?;
    let url = sanitize_result_url(raw_url)?;
    let title = entry
        .get("title")
        .and_then(Value::as_str)
        .map_or_else(String::new, |text| {
            sanitize_result_text(text, MAX_RESULT_TITLE_CHARS)
        });
    let snippet = snippet_keys
        .iter()
        .find_map(|key| entry.get(*key).and_then(Value::as_str))
        .map_or_else(String::new, |text| {
            sanitize_result_text(text, MAX_RESULT_SNIPPET_CHARS)
        });
    Some(SearchHit {
        title,
        url,
        snippet,
    })
}

fn scrub_inline_text(input: &str) -> String {
    let mapped = input
        .chars()
        .map(|character| {
            if matches!(character, '\n' | '\r' | '\t') {
                ' '
            } else {
                character
            }
        })
        .filter(|character| {
            !character.is_control() && !crate::mcp::is_dangerous_invisible(*character)
        })
        .collect::<String>();
    mapped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sanitize_result_text(input: &str, max_chars: usize) -> String {
    let cleaned = scrub_inline_text(input);
    cleaned.chars().take(max_chars).collect()
}

fn sanitize_result_url(raw: &str) -> Option<String> {
    let cleaned = raw
        .chars()
        .filter(|character| {
            !character.is_control() && !crate::mcp::is_dangerous_invisible(*character)
        })
        .collect::<String>();
    let mut url = Url::parse(&cleaned).ok()?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return None;
    }
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_fragment(None);
    let serialized = url.to_string();
    (serialized.len() <= MAX_RESULT_URL_CHARS).then_some(serialized)
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web through a configured endpoint or a secret-scoped backend (SearXNG, Brave, Tavily, Exa), or explain how to enable search when offline."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Non-empty web search query"},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_RESULTS,
                    "description": "Maximum number of results to return (1-10, default 5)"
                }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = required_string(&args, "query")?;
        let limit = search_limit_from_args(&args)?;
        let explicit_endpoint = self
            .search_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|endpoint| !endpoint.is_empty());
        if let Some(endpoint) = explicit_endpoint {
            return self.execute_configured_endpoint(endpoint, query, ctx).await;
        }
        if let Some(plan) = plan_secret_search(ctx.secrets.as_ref(), query, limit)? {
            return self
                .run_search_plan(&plan, query, limit, ctx.secrets.as_ref())
                .await;
        }
        json_output(json!({
            "query": query,
            "status": "offline",
            "results": [],
            "guidance": "Web search is not configured. Set a search endpoint with a {query} placeholder or an HTTP endpoint that accepts a q query parameter; until then, use local sources or provide a direct URL to web_fetch."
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
        let window_end = candidate.floor_char_boundary(candidate.len().min(17));
        let Some(semicolon) = candidate[..window_end].find(';') else {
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

static MD_NAV_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<nav\b[^>]*>.*?</nav\s*>").ok());
static MD_FOOTER_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<footer\b[^>]*>.*?</footer\s*>").ok());
static MD_ASIDE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<aside\b[^>]*>.*?</aside\s*>").ok());
static MD_NOSCRIPT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<noscript\b[^>]*>.*?</noscript\s*>").ok());
static MD_SVG_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<svg\b[^>]*>.*?</svg\s*>").ok());
static MD_UNCLOSED_BLOCK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"(?is)<(?:script|style|nav|footer|aside|noscript|svg)\b[^>]*>.*$").ok()
});
static MD_COMMENT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)<!--.*?-->|<!--.*$").ok());
static MD_PRE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<pre\b[^>]*>(.*?)</pre\s*>").ok());
static MD_CODE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<code\b[^>]*>(.*?)</code\s*>").ok());
static MD_LINK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r#"(?is)<a\b[^>]*?\s+href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]+))[^>]*>(.*?)</a\s*>"#,
    )
    .ok()
});
static MD_HEADING_OPEN_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<h([1-6])\b[^>]*>").ok());
static MD_HEADING_CLOSE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</h[1-6]\s*>").ok());
static MD_LIST_OPEN_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<li\b[^>]*>").ok());
static MD_LIST_CLOSE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</li\s*>").ok());
static MD_PARA_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</?p\b[^>]*>").ok());
static MD_BREAK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"(?is)<br\s*/?>").ok());
static MD_BOUNDARY_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?is)</?(?:address|article|aside|blockquote|dd|div|dl|dt|fieldset|figcaption|figure|form|header|hr|main|ol|section|table|tbody|td|tfoot|th|thead|tr|ul)\b[^>]*>",
    )
    .ok()
});

fn html_to_markdown(input: &str) -> HermesResult<String> {
    // Strip NUL bytes first so `\0M<index>\0` placeholders cannot collide with input
    // (`decode_numeric_entity` also rejects NUL), avoiding double-decoding of stashed tokens.
    let without_nul = input.replace('\0', "");
    let without_comments = replace_pattern(&without_nul, &MD_COMMENT_RE, "")?;
    let without_blocks = strip_markdown_blocks(&without_comments)?;
    let mut tokens = Vec::new();
    let with_pre = replace_pre_blocks(&without_blocks, &mut tokens)?;
    let with_code = replace_code_spans(&with_pre, &mut tokens)?;
    let with_links = replace_links(&with_code, &mut tokens)?;
    let with_heading_closes = replace_pattern(&with_links, &MD_HEADING_CLOSE_RE, "\n\n")?;
    let with_heading_opens = replace_heading_opens(&with_heading_closes)?;
    let with_list_closes = replace_pattern(&with_heading_opens, &MD_LIST_CLOSE_RE, "")?;
    let with_list_opens = replace_pattern(&with_list_closes, &MD_LIST_OPEN_RE, "\n- ")?;
    let with_paras = replace_pattern(&with_list_opens, &MD_PARA_RE, "\n\n")?;
    let with_breaks = replace_pattern(&with_paras, &MD_BREAK_RE, "\n")?;
    let with_boundaries = replace_pattern(&with_breaks, &MD_BOUNDARY_RE, "\n")?;
    let without_tags = replace_pattern(&with_boundaries, &HTML_TAG_RE, "")?;
    let decoded = decode_and_restore_tokens(&without_tags, &tokens);
    Ok(normalize_markdown_text(&decoded))
}

fn strip_markdown_blocks(input: &str) -> HermesResult<String> {
    let mut current = input.to_owned();
    for pattern in [
        &HTML_SCRIPT_RE,
        &HTML_STYLE_RE,
        &MD_NOSCRIPT_RE,
        &MD_SVG_RE,
        &MD_ASIDE_RE,
        &MD_FOOTER_RE,
        &MD_NAV_RE,
    ] {
        current = replace_pattern(&current, pattern, "")?;
    }
    replace_pattern(&current, &MD_UNCLOSED_BLOCK_RE, "")
}

fn stash_markdown_token(tokens: &mut Vec<String>, rendered: String) -> String {
    let index = tokens.len();
    tokens.push(rendered);
    format!("\0M{index}\0")
}

fn decode_and_restore_tokens(input: &str, tokens: &[String]) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find('\0') {
        output.push_str(&decode_html_entities(&rest[..start]));
        let after_nul = &rest[start + 1..];
        if let Some(after_tag) = after_nul.strip_prefix('M')
            && let Some(end) = after_tag.find('\0')
            && let Ok(index) = after_tag[..end].parse::<usize>()
            && let Some(token) = tokens.get(index)
        {
            output.push_str(token);
            rest = &after_tag[end + 1..];
            continue;
        }
        rest = after_nul;
    }
    output.push_str(&decode_html_entities(rest));
    output
}

fn replace_pre_blocks(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_PRE_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let content = captures.get(1).map_or("", |matched| matched.as_str());
        let decoded = decode_html_entities(&strip_html_tags(content));
        let text = scrub_markdown_block(&decoded);
        let fence = backtick_fence(&text);
        stash_markdown_token(tokens, format!("\n\n{fence}\n{text}\n{fence}\n\n"))
    });
    Ok(replaced.into_owned())
}

fn replace_code_spans(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_CODE_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let content = captures.get(1).map_or("", |matched| matched.as_str());
        let decoded = decode_html_entities(&strip_html_tags(content));
        let text = scrub_inline_text(&decoded);
        stash_markdown_token(tokens, inline_code_span(&text))
    });
    Ok(replaced.into_owned())
}

fn replace_links(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_LINK_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let raw_href = captures
            .get(1)
            .or_else(|| captures.get(2))
            .or_else(|| captures.get(3))
            .map_or("", |matched| matched.as_str());
        let raw_label = captures.get(4).map_or("", |matched| matched.as_str());
        let href = decode_html_entities(raw_href);
        let decoded_label = decode_and_restore_tokens(&strip_html_tags(raw_label), tokens);
        let label = scrub_inline_text(&decoded_label);
        // Only http(s) destinations survive; other schemes degrade to bare text.
        let rendered = if let Some(url) = sanitize_result_url(&href) {
            let escaped_url = url.replace(')', "%29");
            if label.is_empty() {
                escaped_url
            } else {
                let escaped_label = label.replace('[', "\\[").replace(']', "\\]");
                format!("[{escaped_label}]({escaped_url})")
            }
        } else {
            label
        };
        stash_markdown_token(tokens, rendered)
    });
    Ok(replaced.into_owned())
}

fn replace_heading_opens(input: &str) -> HermesResult<String> {
    let expression = MD_HEADING_OPEN_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let level = captures.get(1).map_or("1", |matched| matched.as_str());
        let hashes = "#".repeat(level.parse::<usize>().unwrap_or(1).clamp(1, 6));
        format!("\n\n{hashes} ")
    });
    Ok(replaced.into_owned())
}

fn strip_html_tags(input: &str) -> String {
    match HTML_TAG_RE.as_ref() {
        Some(expression) => expression.replace_all(input, "").into_owned(),
        None => input.to_owned(),
    }
}

fn longest_backtick_run(content: &str) -> usize {
    let mut longest_run = 0_usize;
    let mut current_run = 0_usize;
    for character in content.chars() {
        if character == '`' {
            current_run += 1;
            longest_run = longest_run.max(current_run);
        } else {
            current_run = 0;
        }
    }
    longest_run
}

fn backtick_fence(content: &str) -> String {
    "`".repeat(longest_backtick_run(content).max(2) + 1)
}

fn inline_code_span(text: &str) -> String {
    let ticks = "`".repeat(longest_backtick_run(text) + 1);
    if text.starts_with('`') || text.ends_with('`') {
        format!("{ticks} {text} {ticks}")
    } else {
        format!("{ticks}{text}{ticks}")
    }
}

fn fence_backtick_count(trimmed: &str) -> Option<usize> {
    let count = trimmed.bytes().take_while(|byte| *byte == b'`').count();
    (count >= 3).then_some(count)
}

fn scrub_markdown_block(input: &str) -> String {
    let unified_newlines = input.replace("\r\n", "\n").replace('\r', "\n");
    unified_newlines
        .chars()
        .filter(|character| {
            matches!(character, '\n' | '\t')
                || (!character.is_control()
                    && !matches!(character, '\u{2028}' | '\u{2029}')
                    && !crate::mcp::is_dangerous_invisible(*character))
        })
        .collect()
}

fn normalize_markdown_text(input: &str) -> String {
    let scrubbed = scrub_markdown_block(input);
    let mut kept: Vec<&str> = Vec::new();
    let mut open_fence: Option<usize> = None;
    let mut previous_blank = false;
    for line in scrubbed.lines() {
        let trimmed = line.trim_end();
        if let Some(ticks) = fence_backtick_count(trimmed) {
            match open_fence {
                None => open_fence = Some(ticks),
                Some(expected) if ticks == expected && trimmed.len() == ticks => {
                    open_fence = None;
                }
                Some(_) => {}
            }
            kept.push(trimmed);
            previous_blank = false;
        } else if open_fence.is_some() {
            kept.push(trimmed);
        } else if trimmed.is_empty() {
            if !previous_blank && !kept.is_empty() {
                kept.push(trimmed);
            }
            previous_blank = true;
        } else {
            kept.push(trimmed);
            previous_blank = false;
        }
    }
    let start = kept
        .iter()
        .position(|line| !line.is_empty())
        .unwrap_or(kept.len());
    let end = kept
        .iter()
        .rposition(|line| !line.is_empty())
        .map_or(0, |index| index + 1);
    if start >= end {
        return String::new();
    }
    kept[start..end].join("\n")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::extract::State;
    use axum::{Json, Router};

    /// Request line, auth headers, and POST body captured by the offline
    /// search-backend stub server.
    #[derive(Default)]
    struct RecordedSearchRequest {
        uri: String,
        authorization: Option<String>,
        subscription_token: Option<String>,
        api_key_header: Option<String>,
        accept: Option<String>,
        body: String,
    }

    /// Offline stub for every wired search backend: records the incoming request
    /// and answers with a small provider-shaped JSON payload.
    async fn search_backend_stub(
        State(state): State<Arc<Mutex<RecordedSearchRequest>>>,
        uri: axum::http::Uri,
        headers: axum::http::HeaderMap,
        body: String,
    ) -> Json<Value> {
        let mut record = state.lock().unwrap();
        record.uri = uri.to_string();
        record.authorization = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.subscription_token = headers
            .get("x-subscription-token")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.api_key_header = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.accept = headers
            .get("accept")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.body = body;
        let response = match uri.path() {
            "/search" => json!({
                "results": [{"title": "Sear hit", "url": "https://sear.example/one", "content": "sear snippet"}]
            }),
            "/brave" => json!({
                "web": {"results": [{"title": "Brave hit", "url": "https://brave.example/one", "description": "brave snippet"}]}
            }),
            "/tavily" => json!({
                "results": [{"title": "Tavily hit", "url": "https://tavily.example/one", "content": "tavily snippet"}]
            }),
            "/exa" => json!({
                "results": [{"title": "Exa hit", "url": "https://exa.example/one", "text": "exa snippet"}]
            }),
            _ => json!({"results": []}),
        };
        Json(response)
    }

    fn test_context(root: &std::path::Path, secrets: SecretScope) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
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
        use axum::{http::StatusCode, routing::get};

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
        use axum::{http::header, routing::get};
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

    #[test]
    fn search_backend_parsers_extract_fields_and_drop_unsafe_entries() {
        let searxng = json!({
            "results": [
                {"title": "Rust", "url": "https://rust-lang.org", "content": "systems language"},
                {"title": "Script", "url": "javascript:alert(1)"},
                {"title": "No URL", "content": "dropped"},
                {"url": "https://no-title.example", "content": "kept without title"},
                {"title": "C\u{202e}tl", "url": "https://rtl.example", "content": "s\u{200b}nippet"}
            ]
        });
        let hits = SearchProvider::SearxNg.parse_results(&searxng, 10).unwrap();
        assert_eq!(hits.len(), 3, "{hits:?}");
        assert_eq!(hits[0].title, "Rust");
        assert_eq!(hits[0].url, "https://rust-lang.org/");
        assert_eq!(hits[0].snippet, "systems language");
        assert_eq!(hits[1].title, "");
        assert_eq!(hits[1].url, "https://no-title.example/");
        assert_eq!(hits[2].title, "Ctl");
        assert_eq!(hits[2].snippet, "snippet");

        let brave = json!({
            "web": {
                "results": [
                    {"title": "B1", "url": "https://b1.example/x?y=1#z", "description": "d1"},
                    {"title": "B2", "url": "https://b2.example", "description": "d2"},
                    {"title": "B3", "url": "https://b3.example", "description": "d3"}
                ]
            }
        });
        let brave_hits = SearchProvider::Brave.parse_results(&brave, 2).unwrap();
        assert_eq!(brave_hits.len(), 2, "{brave_hits:?}");
        assert_eq!(brave_hits[0].url, "https://b1.example/x?y=1");
        assert_eq!(brave_hits[0].snippet, "d1");
        assert_eq!(brave_hits[1].title, "B2");

        let tavily =
            json!({"results": [{"title": "T", "url": "https://t.example", "content": "c"}]});
        let tavily_hits = SearchProvider::Tavily.parse_results(&tavily, 5).unwrap();
        assert_eq!(tavily_hits.len(), 1);
        assert_eq!(tavily_hits[0].snippet, "c");

        let exa = json!({"results": [{"title": "E", "url": "https://e.example", "text": "body"}]});
        let exa_hits = SearchProvider::Exa.parse_results(&exa, 5).unwrap();
        assert_eq!(exa_hits.len(), 1);
        assert_eq!(exa_hits[0].snippet, "body");

        let custom =
            json!({"results": [{"title": "C", "link": "https://c.example", "snippet": "s"}]});
        let custom_hits = SearchProvider::Custom.parse_results(&custom, 5).unwrap();
        assert_eq!(custom_hits.len(), 1);
        assert_eq!(custom_hits[0].url, "https://c.example/");
        assert_eq!(custom_hits[0].snippet, "s");

        let top_level = json!([{"title": "A", "url": "https://a.example", "description": "d"}]);
        let top_hits = SearchProvider::Custom.parse_results(&top_level, 5).unwrap();
        assert_eq!(top_hits.len(), 1);
        assert_eq!(top_hits[0].snippet, "d");
    }

    #[test]
    fn search_backend_parsers_reject_malformed_payloads_and_apply_caps() {
        for (provider, payload) in [
            (SearchProvider::SearxNg, json!({"nope": 1})),
            (SearchProvider::Brave, json!({"results": []})),
            (SearchProvider::Tavily, json!("not an object")),
            (SearchProvider::Exa, json!({})),
            (SearchProvider::Custom, json!({"count": 3})),
        ] {
            let error = provider.parse_results(&payload, 5).unwrap_err();
            assert!(matches!(error, HermesError::Tool(_)), "{error}");
        }

        let credentialed = json!({"results": [{"title": "X", "url": "http://user:pass@evil.example/p", "content": "c"}]});
        let cred_hits = SearchProvider::Tavily
            .parse_results(&credentialed, 5)
            .unwrap();
        assert_eq!(cred_hits.len(), 1);
        assert_eq!(cred_hits[0].url, "http://evil.example/p");

        let long = json!({"results": [{"title": "t".repeat(600), "url": "https://l.example", "content": "c"}]});
        let long_hits = SearchProvider::Tavily.parse_results(&long, 5).unwrap();
        assert_eq!(long_hits[0].title.chars().count(), MAX_RESULT_TITLE_CHARS);

        let oversized = json!({"results": [{"title": "t", "url": format!("https://h.example/{}", "a".repeat(3000)), "content": "c"}]});
        let oversized_hits = SearchProvider::Tavily.parse_results(&oversized, 5).unwrap();
        assert_eq!(oversized_hits.len(), 0);
    }

    #[test]
    fn secret_backend_selection_follows_priority_order() {
        let empty = SecretScope::in_memory();
        assert!(plan_secret_search(&empty, "rust", 5).unwrap().is_none());

        let mut secrets = SecretScope::in_memory();
        secrets.set(SECRET_EXA_API_KEY, "exa-key").unwrap();
        let exa_plan = plan_secret_search(&secrets, "rust", 3).unwrap().unwrap();
        assert_eq!(exa_plan.provider, SearchProvider::Exa);
        assert_eq!(exa_plan.url, EXA_SEARCH_URL);
        let exa_body = exa_plan.body.as_ref().unwrap();
        assert_eq!(exa_body["query"], "rust");
        assert_eq!(exa_body["numResults"], 3);
        assert_eq!(exa_body["contents"]["text"]["maxCharacters"], 500);

        secrets.set(SECRET_TAVILY_API_KEY, "tavily-key").unwrap();
        let tavily_plan = plan_secret_search(&secrets, "rust", 4).unwrap().unwrap();
        assert_eq!(tavily_plan.provider, SearchProvider::Tavily);
        let tavily_body = tavily_plan.body.as_ref().unwrap();
        assert_eq!(tavily_body["api_key"], "tavily-key");
        assert_eq!(tavily_body["max_results"], 4);

        secrets.set(SECRET_BRAVE_API_KEY, "brave-key").unwrap();
        let brave_plan = plan_secret_search(&secrets, "rust lang", 5)
            .unwrap()
            .unwrap();
        assert_eq!(brave_plan.provider, SearchProvider::Brave);
        assert_eq!(
            brave_plan.url,
            format!("{BRAVE_SEARCH_URL}?q=rust+lang&count=5")
        );
        assert!(brave_plan.body.is_none());

        secrets
            .set(SECRET_SEARXNG_URL, "https://searxng.example.invalid")
            .unwrap();
        let searxng_plan = plan_secret_search(&secrets, "rust", 5).unwrap().unwrap();
        assert_eq!(searxng_plan.provider, SearchProvider::SearxNg);
        assert_eq!(
            searxng_plan.url,
            "https://searxng.example.invalid/search?format=json&q=rust&categories=general"
        );

        secrets
            .set(
                SECRET_CUSTOM_ENDPOINT,
                "https://custom.example.invalid/search?q={query}",
            )
            .unwrap();
        let custom_plan = plan_secret_search(&secrets, "rust", 5).unwrap().unwrap();
        assert_eq!(custom_plan.provider, SearchProvider::Custom);
        assert_eq!(
            custom_plan.url,
            "https://custom.example.invalid/search?q=rust"
        );

        let mut unkeyed = SecretScope::in_memory();
        unkeyed.set(SECRET_SEARXNG_URL, "   ").unwrap();
        assert!(plan_secret_search(&unkeyed, "rust", 5).unwrap().is_none());
        unkeyed
            .set(
                SECRET_CUSTOM_ENDPOINT,
                "https://custom.example.invalid/no-placeholder",
            )
            .unwrap();
        let appended = plan_secret_search(&unkeyed, "rust lang", 5)
            .unwrap()
            .unwrap();
        assert_eq!(
            appended.url,
            "https://custom.example.invalid/no-placeholder?q=rust+lang"
        );
    }

    #[tokio::test]
    async fn web_search_without_secrets_returns_offline_guidance() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let result = WebSearchTool::new(None)
            .execute(json!({"query": "rust async"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "offline");
        assert_eq!(result.metadata["results"].as_array().unwrap().len(), 0);
        assert!(
            result.metadata["guidance"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
    }

    #[tokio::test]
    async fn web_search_validates_limit_argument() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        for bad in [
            json!({"query": "rust", "limit": 0}),
            json!({"query": "rust", "limit": 11}),
            json!({"query": "rust", "limit": "5"}),
            json!({"query": "rust", "limit": 1.5}),
            json!({"query": "rust", "limit": true}),
        ] {
            let error = WebSearchTool::new(None)
                .execute(bad.clone(), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn web_search_uses_searxng_from_secrets_and_sends_api_key() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/search", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_SEARXNG_URL, format!("http://{addr}"))
            .unwrap();
        secrets
            .set(SECRET_SEARXNG_API_KEY, "synthetic-searxng-key-777")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let result = WebSearchTool::new_allow_private(None)
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "ok");
        assert_eq!(result.metadata["provider"], "searxng");
        assert_eq!(result.metadata["result_count"], 1);
        assert_eq!(result.metadata["results"][0]["title"], "Sear hit");
        assert_eq!(
            result.metadata["results"][0]["url"],
            "https://sear.example/one"
        );
        assert_eq!(result.metadata["results"][0]["snippet"], "sear snippet");
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("synthetic-searxng-key-777"));
        let record = recorded.lock().unwrap();
        assert_eq!(record.uri, "/search?format=json&q=rust&categories=general");
        assert_eq!(
            record.api_key_header.as_deref(),
            Some("synthetic-searxng-key-777")
        );
    }

    #[tokio::test]
    async fn web_search_uses_custom_endpoint_and_bearer_key_from_secrets() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/search", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(
                SECRET_CUSTOM_ENDPOINT,
                format!("http://{addr}/search?q={{query}}&token=secret-token-value"),
            )
            .unwrap();
        secrets
            .set(SECRET_CUSTOM_API_KEY, "synthetic-custom-key-123")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let result = WebSearchTool::new_allow_private(None)
            .execute(json!({"query": "hermes"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "ok");
        assert_eq!(result.metadata["provider"], "custom");
        assert_eq!(result.metadata["results"][0]["title"], "Sear hit");
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("secret-token-value"));
        assert!(!result.output.contains("synthetic-custom-key-123"));
        let record = recorded.lock().unwrap();
        assert_eq!(record.uri, "/search?q=hermes&token=secret-token-value");
        assert_eq!(
            record.authorization.as_deref(),
            Some("Bearer synthetic-custom-key-123")
        );
    }

    #[tokio::test]
    async fn web_search_executes_brave_tavily_and_exa_plans_against_local_mocks() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/brave", axum::routing::any(search_backend_stub))
            .route("/tavily", axum::routing::any(search_backend_stub))
            .route("/exa", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_BRAVE_API_KEY, "synthetic-brave-key-555")
            .unwrap();
        secrets
            .set(SECRET_TAVILY_API_KEY, "synthetic-tavily-key-666")
            .unwrap();
        secrets
            .set(SECRET_EXA_API_KEY, "synthetic-exa-key-888")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);
        let tool = WebSearchTool::new_allow_private(None);

        let brave_plan = SearchPlan {
            provider: SearchProvider::Brave,
            url: format!("http://{addr}/brave?q=rust&count=5"),
            body: None,
        };
        let brave = tool
            .run_search_plan(&brave_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(brave.metadata["provider"], "brave");
        assert_eq!(brave.metadata["results"][0]["title"], "Brave hit");
        assert_eq!(brave.metadata["results"][0]["snippet"], "brave snippet");
        assert!(!brave.output.contains("synthetic-brave-key-555"));
        {
            let record = recorded.lock().unwrap();
            assert_eq!(
                record.subscription_token.as_deref(),
                Some("synthetic-brave-key-555")
            );
            assert_eq!(record.accept.as_deref(), Some("application/json"));
        }

        let tavily_plan = SearchPlan {
            provider: SearchProvider::Tavily,
            url: format!("http://{addr}/tavily"),
            body: Some(json!({
                "api_key": "synthetic-tavily-key-666",
                "query": "rust",
                "max_results": 5
            })),
        };
        let tavily = tool
            .run_search_plan(&tavily_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(tavily.metadata["provider"], "tavily");
        assert_eq!(tavily.metadata["results"][0]["snippet"], "tavily snippet");
        assert!(!tavily.output.contains("synthetic-tavily-key-666"));
        {
            let record = recorded.lock().unwrap();
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["api_key"], "synthetic-tavily-key-666");
            assert_eq!(sent["query"], "rust");
            assert_eq!(sent["max_results"], 5);
        }

        let exa_plan = SearchPlan {
            provider: SearchProvider::Exa,
            url: format!("http://{addr}/exa"),
            body: Some(json!({
                "query": "rust",
                "numResults": 5,
                "contents": {"text": {"maxCharacters": 500}}
            })),
        };
        let exa = tool
            .run_search_plan(&exa_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(exa.metadata["provider"], "exa");
        assert_eq!(exa.metadata["results"][0]["snippet"], "exa snippet");
        assert!(!exa.output.contains("synthetic-exa-key-888"));
        {
            let record = recorded.lock().unwrap();
            assert_eq!(
                record.api_key_header.as_deref(),
                Some("synthetic-exa-key-888")
            );
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["numResults"], 5);
            assert_eq!(sent["contents"]["text"]["maxCharacters"], 500);
        }
    }

    #[tokio::test]
    async fn web_fetch_validates_url_urls_and_format_arguments() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();
        for bad in [
            json!({}),
            json!({"url": "http://a.example", "urls": ["http://b.example"]}),
            json!({"url": "   "}),
            json!({"urls": []}),
            json!({"urls": ["http://a.example", "http://b.example", "http://c.example", "http://d.example", "http://e.example", "http://f.example"]}),
            json!({"urls": "http://a.example"}),
            json!({"urls": [42]}),
            json!({"urls": ["   "]}),
            json!({"url": "http://a.example", "format": "html"}),
            json!({"url": "http://a.example", "format": 7}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn web_fetch_batch_isolates_failures_and_shares_output_budget() {
        use axum::response::Html;
        use axum::routing::get;

        let app = Router::new()
            .route(
                "/page",
                get(|| async { Html("<html><body><p>hello batch</p></body></html>") }),
            )
            .route(
                "/big",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain")],
                        "x".repeat(300_000),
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

        // One blocked URL reports ok:false without aborting the valid one.
        let mixed = tool
            .execute(
                json!({"urls": [format!("http://{addr}/page"), "ftp://blocked.example/file"]}),
                &ctx,
            )
            .await
            .unwrap();
        let parsed: Value = serde_json::from_str(&mixed.output).unwrap();
        let entries = parsed["results"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["ok"], true);
        assert_eq!(entries[0]["status"], 200);
        assert!(entries[0]["text"].as_str().unwrap().contains("hello batch"));
        assert_eq!(entries[1]["ok"], false);
        let failure = entries[1]["error"].as_str().unwrap();
        assert!(failure.contains("scheme"), "{failure}");
        assert!(!failure.contains("blocked.example/file"), "{failure}");

        // Two oversized pages share one output budget; the serialized JSON envelope
        // stays within MAX_WEB_BODY_BYTES after shrinking the longest entry.
        let capped = tool
            .execute(
                json!({"urls": [format!("http://{addr}/big"), format!("http://{addr}/big")]}),
                &ctx,
            )
            .await
            .unwrap();
        let parsed_cap: Value = serde_json::from_str(&capped.output).unwrap();
        let capped_entries = parsed_cap["results"].as_array().unwrap();
        assert_eq!(capped_entries.len(), 2);
        let mut total_text_bytes = 0_usize;
        for entry in capped_entries {
            assert_eq!(entry["ok"], true);
            let len = entry["text"].as_str().unwrap().len();
            assert!(len > 0 && len <= MAX_WEB_BODY_BYTES / 2, "len={len}");
            total_text_bytes += len;
            assert_eq!(entry["truncated"], true);
        }
        assert!(total_text_bytes < MAX_WEB_BODY_BYTES);
        assert!(capped.output.len() <= MAX_WEB_BODY_BYTES);
    }

    #[tokio::test]
    async fn web_fetch_markdown_mode_strips_noise_and_preserves_structure() {
        use axum::response::Html;
        use axum::routing::get;

        let page = concat!(
            "<html><head><style>hidden-css</style><script>hidden-js</script></head><body>",
            "<nav>nav-noise</nav><footer>footer-noise</footer><aside>aside-noise</aside>",
            "<noscript>noscript-noise</noscript><svg>svg-noise</svg>",
            "<h1>Main Title</h1><h3>Sub Title</h3>",
            "<p>Intro <a href=\"https://example.com/docs\">docs</a> and <a href=\"javascript:alert(1)\">evil</a> links.</p>",
            "<ul><li>alpha</li><li>beta</li></ul>",
            "<pre>line1 &lt;b&gt; line2</pre>",
            "<p>tail <code>x &amp; y</code> done</p>",
            "</body></html>"
        );
        let app = Router::new().route("/doc", get(move || async move { Html(page) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let value: Value = serde_json::from_str(
            &WebFetchTool::new_allow_private()
                .execute(
                    json!({"url": format!("http://{addr}/doc"), "format": "markdown"}),
                    &ctx,
                )
                .await
                .unwrap()
                .output,
        )
        .unwrap();
        let text = value["text"].as_str().unwrap();
        assert!(text.contains("# Main Title"), "{text}");
        assert!(text.contains("### Sub Title"), "{text}");
        assert!(text.contains("[docs](https://example.com/docs)"), "{text}");
        assert!(text.contains("evil"), "{text}");
        assert!(!text.contains("javascript:"), "{text}");
        assert!(text.contains("- alpha"), "{text}");
        assert!(text.contains("- beta"), "{text}");
        assert!(text.contains("```\nline1 <b> line2\n```"), "{text}");
        assert!(text.contains("`x & y`"), "{text}");
        for noise in [
            "hidden-css",
            "hidden-js",
            "nav-noise",
            "footer-noise",
            "aside-noise",
            "noscript-noise",
            "svg-noise",
        ] {
            assert!(!text.contains(noise), "{noise} leaked: {text}");
        }
        // Single-URL response schema is unchanged in markdown mode.
        assert_eq!(value["status"], 200);
        assert!(
            value["content_type"]
                .as_str()
                .unwrap()
                .starts_with("text/html")
        );
        assert_eq!(value["truncated"], false);
    }

    #[test]
    fn html_to_markdown_escapes_labels_and_neutralizes_unsafe_links() {
        let markdown = html_to_markdown(concat!(
            "<h2>Re\u{202e}port</h2>",
            "<p><a href=\"https://example.com/a(b)\">ta]ble [x</a> ",
            "<a href=\"ftp://host/file\">file</a></p>",
            "<pre>code `with` ticks</pre>",
            "<p>line\u{2028}sep</p>"
        ))
        .unwrap();
        assert!(markdown.contains("## Report"), "{markdown}");
        assert!(
            markdown.contains("[ta\\]ble \\[x](https://example.com/a(b%29)"),
            "{markdown}"
        );
        assert!(markdown.contains("file"), "{markdown}");
        assert!(!markdown.contains("ftp://"), "{markdown}");
        assert_eq!(markdown.matches("```").count(), 2, "{markdown}");
        assert!(markdown.contains("code `with` ticks"), "{markdown}");
        assert!(!markdown.contains('\u{202e}'), "{markdown}");
        assert!(!markdown.contains('\u{2028}'), "{markdown}");
    }

    #[test]
    fn bounded_batch_output_handles_multibyte_utf8_without_looping() {
        let mut tiny = vec![json!({"ok": true, "text": "é", "truncated": false})];
        assert!(shrink_longest_batch_text(&mut tiny));
        assert_eq!(tiny[0]["text"].as_str().unwrap().len(), 0);
        assert!(!shrink_longest_batch_text(&mut tiny));

        let entries = vec![
            json!({"ok": true, "text": "é".repeat(MAX_WEB_BODY_BYTES), "truncated": false}),
            json!({"ok": true, "text": "😀".repeat(MAX_WEB_BODY_BYTES), "truncated": false}),
        ];
        let result = bounded_batch_output(entries).unwrap();
        assert!(result.output.len() <= MAX_WEB_BODY_BYTES);
        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        for entry in parsed["results"].as_array().unwrap() {
            assert_eq!(entry["truncated"], true);
        }
    }

    #[test]
    fn html_to_markdown_blocks_cross_tag_leaks_and_entity_breakouts() {
        let cross_tag =
            html_to_markdown("<script>a<nav>b</nav>LEAKED</script><p>safe</p>").unwrap();
        assert!(!cross_tag.contains("LEAKED"), "{cross_tag}");
        assert!(cross_tag.contains("safe"), "{cross_tag}");

        let unclosed_comment = html_to_markdown("<p>before</p><!-- unclosed secret").unwrap();
        assert!(!unclosed_comment.contains("secret"), "{unclosed_comment}");
        assert!(unclosed_comment.contains("before"), "{unclosed_comment}");

        let pre =
            html_to_markdown("<pre>&#96;&#96;&#96;\n\n\ninjected\n&#96;&#96;&#96;</pre>").unwrap();
        assert_eq!(pre, "````\n```\n\n\ninjected\n```\n````");

        let link =
            html_to_markdown("<a href=\"https://ok.example\">x&#93;(javascript:alert(1))</a>")
                .unwrap();
        assert_eq!(link, "[x\\](javascript:alert(1))](https://ok.example/)");

        let encoded_js =
            html_to_markdown("<a href=\"&#106;avascript:alert(1)\">no-js</a>").unwrap();
        assert_eq!(encoded_js, "no-js");

        let data_href =
            html_to_markdown("<a data-href=\"https://evil.example\">no link</a>").unwrap();
        assert_eq!(data_href, "no link");

        let inline_code = html_to_markdown("<code>a `b` c</code>").unwrap();
        assert_eq!(inline_code, "``a `b` c``");

        let edge_code = html_to_markdown("<code>&#96;edge&#96;</code>").unwrap();
        assert_eq!(edge_code, "`` `edge` ``");

        let nested_code =
            html_to_markdown("<a href=\"https://ok.example/p\">see <code>x &amp; y</code></a>")
                .unwrap();
        assert_eq!(nested_code, "[see `x & y`](https://ok.example/p)");

        let literal_tag = html_to_markdown("<p>&lt;script&gt;literal&lt;/script&gt;</p>").unwrap();
        assert_eq!(literal_tag, "<script>literal</script>");

        let no_double_decode = html_to_markdown("<pre>&amp;amp;</pre>").unwrap();
        assert_eq!(no_double_decode, "```\n&amp;\n```");

        let many_amps = "&".repeat(4096);
        assert_eq!(decode_html_entities(&many_amps), many_amps);
    }

    #[test]
    fn searxng_plan_and_cleartext_api_key_validation() {
        assert_eq!(
            build_searxng_plan("https://searx.example/sub/", "rust lang")
                .unwrap()
                .url,
            "https://searx.example/sub/search?format=json&q=rust+lang&categories=general"
        );
        assert_eq!(
            build_searxng_plan("https://searx.example/search", "rust")
                .unwrap()
                .url,
            "https://searx.example/search?format=json&q=rust&categories=general"
        );
        assert_eq!(
            build_searxng_plan("https://searx.example/search/", "rust")
                .unwrap()
                .url,
            "https://searx.example/search?format=json&q=rust&categories=general"
        );
        for bad in [
            "data:text/plain,hi",
            "https://searx.example?x=1",
            "https://searx.example#frag",
        ] {
            assert!(
                matches!(
                    build_searxng_plan(bad, "rust"),
                    Err(HermesError::Validation(_))
                ),
                "expected validation error for {bad}"
            );
        }

        let mut custom_http = SecretScope::in_memory();
        custom_http
            .set(SECRET_CUSTOM_ENDPOINT, "http://search.example/s?q={query}")
            .unwrap();
        assert!(
            plan_secret_search(&custom_http, "rust", 5)
                .unwrap()
                .is_some()
        );
        custom_http
            .set(SECRET_CUSTOM_API_KEY, "cleartext-secret")
            .unwrap();
        assert!(matches!(
            plan_secret_search(&custom_http, "rust", 5),
            Err(HermesError::Validation(_))
        ));

        let mut searx_http = SecretScope::in_memory();
        searx_http
            .set(SECRET_SEARXNG_URL, "http://searx.example")
            .unwrap();
        searx_http
            .set(SECRET_SEARXNG_API_KEY, "cleartext-secret")
            .unwrap();
        assert!(matches!(
            plan_secret_search(&searx_http, "rust", 5),
            Err(HermesError::Validation(_))
        ));

        for loopback in [
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            let mut local = SecretScope::in_memory();
            local.set(SECRET_SEARXNG_URL, loopback).unwrap();
            local.set(SECRET_SEARXNG_API_KEY, "local-secret").unwrap();
            assert!(
                plan_secret_search(&local, "rust", 5).unwrap().is_some(),
                "loopback {loopback} should be allowed"
            );
        }
    }
}
