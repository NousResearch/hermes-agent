//! Asynchronous Chrome DevTools Protocol transport and page operations.

use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use hermes_core::{HermesError, HermesResult};
use hermes_security::SsrfPolicy;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::protocol::{Message, WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, client_async_with_config};
use url::{Host, Url};

use crate::ValidatedBrowserUrl;

/// Default maximum inbound or outbound CDP message size (4 MiB).
pub const DEFAULT_MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Default CDP operation and discovery timeout.
pub const DEFAULT_CDP_TIMEOUT: Duration = Duration::from_secs(30);

/// Largest DOM snapshot accepted by the high-level page helpers.
pub const MAX_DOM_SNAPSHOT_CHARS: usize = 1024 * 1024;

/// Browser executable suggested when Hermes launches or discovers a browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum BrowserBinary {
    /// Chromium open-source browser.
    #[default]
    Chromium,
    /// Google Chrome stable browser.
    GoogleChrome,
    /// Lightpanda headless browser.
    Lightpanda,
}

impl BrowserBinary {
    /// Return the ordinary executable name for this hint.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chromium => "chromium",
            Self::GoogleChrome => "google-chrome",
            Self::Lightpanda => "lightpanda",
        }
    }
}

/// Configuration for CDP HTTP discovery and WebSocket commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpConfig {
    /// HTTP(S) browser discovery endpoint, normally `http://127.0.0.1:9222`.
    pub endpoint: String,
    /// Deadline applied independently to discovery and each CDP command.
    #[serde(with = "duration_millis")]
    pub timeout: Duration,
    /// Maximum WebSocket message and discovery body size, capped at 4 MiB.
    pub max_payload_bytes: usize,
    /// Whether an administrator-launched browser should run headlessly.
    pub headless: bool,
    /// Browser executable hint retained for launcher integrations.
    pub binary_hint: BrowserBinary,
    /// Whether loopback WebSocket and discovery targets are permitted even
    /// when the configured `endpoint` is not itself loopback.
    ///
    /// Loopback is always allowed when the configured endpoint is a literal
    /// loopback address or a `localhost` hostname; this flag is the explicit
    /// operator opt-in for everything else.
    #[serde(default)]
    pub allow_loopback: bool,
}

impl Default for CdpConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:9222".to_owned(),
            timeout: DEFAULT_CDP_TIMEOUT,
            max_payload_bytes: DEFAULT_MAX_PAYLOAD_BYTES,
            headless: true,
            binary_hint: BrowserBinary::Chromium,
            allow_loopback: false,
        }
    }
}

impl CdpConfig {
    /// Construct a configuration with safe defaults for `endpoint`.
    #[must_use]
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            ..Self::default()
        }
    }

    /// Validate static configuration fields and the literal endpoint URL.
    ///
    /// DNS resolution and IP admission are performed by [`CdpClient::connect`]
    /// and the discovery methods before any network connection is attempted.
    pub fn validate(&self) -> HermesResult<()> {
        if self.timeout.is_zero() {
            return Err(HermesError::Config(
                "CDP timeout must be greater than zero".to_owned(),
            ));
        }
        if self.max_payload_bytes == 0 || self.max_payload_bytes > DEFAULT_MAX_PAYLOAD_BYTES {
            return Err(HermesError::Config(format!(
                "CDP max payload must be between 1 and {DEFAULT_MAX_PAYLOAD_BYTES} bytes"
            )));
        }
        validate_http_endpoint(&self.endpoint).map(|_| ())
    }
}

/// Browser-level information returned by `/json/version`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpVersion {
    /// Browser product and version string.
    #[serde(rename = "Browser", default)]
    pub browser: String,
    /// CDP protocol version string.
    #[serde(rename = "Protocol-Version", default)]
    pub protocol_version: String,
    /// Browser-level WebSocket debugger URL.
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

/// A page or other target returned by `/json/list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpTarget {
    /// Stable browser target identifier.
    pub id: String,
    /// Target kind, usually `page`, `iframe`, `worker`, or `browser`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Last known target title.
    #[serde(default)]
    pub title: String,
    /// Last known target URL.
    #[serde(default)]
    pub url: String,
    /// Target-level WebSocket debugger URL.
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

type CdpSocket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// A real CDP client backed by one bounded, sequential WebSocket connection.
///
/// Commands are serialized through an asynchronous mutex. This preserves
/// request/response correlation while allowing protocol events to be skipped,
/// and avoids interleaved frames from concurrent callers.
pub struct CdpClient {
    config: CdpConfig,
    socket: Mutex<Option<CdpSocket>>,
    next_id: AtomicU64,
}

impl std::fmt::Debug for CdpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpClient")
            .field("config", &self.config)
            .field("next_id", &self.next_id.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CdpClient {
    /// Discover a page target and open its real asynchronous CDP WebSocket.
    ///
    /// The discovered `webSocketDebuggerUrl` — whether it originates from
    /// `/json/list` or the `/json/version` fallback — must target the exact
    /// host and port of the configured endpoint, and loopback is only
    /// permitted when the endpoint itself is loopback (or explicitly allowed
    /// via [`CdpConfig::allow_loopback`]). Cross-host, cross-port, and
    /// remote-to-loopback pivots are refused with [`HermesError::Security`].
    pub async fn connect(config: CdpConfig) -> HermesResult<Self> {
        config.validate()?;
        let targets = list_targets(&config).await?;
        let socket_url = match targets
            .iter()
            .find(|target| target.kind == "page")
            .and_then(|target| target.web_socket_debugger_url.clone())
        {
            Some(url) => url,
            None => discover_version(&config)
                .await?
                .web_socket_debugger_url
                .ok_or_else(|| {
                    HermesError::NotFound(
                        "CDP endpoint exposes no page WebSocket debugger URL".to_owned(),
                    )
                })?,
        };
        Self::connect_websocket(config, &socket_url).await
    }

    /// Open a validated target WebSocket without performing HTTP discovery.
    ///
    /// Loopback targets are accepted only when the configured endpoint is
    /// itself loopback or [`CdpConfig::allow_loopback`] is set. The socket URL
    /// is additionally pinned to the exact host and port of the configured
    /// endpoint, so a discovery response pivoting the connection onto another
    /// origin — including loopback — is refused with
    /// [`HermesError::Security`] before any network connection is attempted.
    /// Remote targets must pass the same SSRF and resolved-address validation
    /// as other outbound requests. Plain `ws` sockets are connected to the
    /// exact validated addresses. Secure `wss` upgrade is refused cleanly
    /// unless the build supplies a TLS transport.
    pub async fn connect_websocket(config: CdpConfig, socket_url: &str) -> HermesResult<Self> {
        config.validate()?;
        let socket_url = socket_url.trim();
        let mut websocket = Url::parse(socket_url)
            .map_err(|error| HermesError::Config(format!("invalid CDP WebSocket URL: {error}")))?;
        if websocket.scheme() != "ws" {
            return Err(HermesError::Security(format!(
                "CDP WebSocket scheme '{}' is not supported by the pinned plain transport; use ws:// for a loopback browser",
                websocket.scheme()
            )));
        }
        if !websocket.username().is_empty() || websocket.password().is_some() {
            return Err(HermesError::Security(
                "CDP WebSocket URL must not contain credentials".to_owned(),
            ));
        }
        let endpoint = Url::parse(config.endpoint.as_str())
            .map_err(|error| HermesError::Config(format!("invalid CDP endpoint: {error}")))?;
        pin_websocket_origin(&endpoint, &websocket)?;
        websocket.set_scheme("http").map_err(|()| {
            HermesError::Protocol("cannot convert CDP WebSocket URL to HTTP".to_owned())
        })?;
        let checked = resolve_cdp_url(websocket.as_str(), loopback_permitted(&config)).await?;
        websocket.set_scheme("ws").map_err(|()| {
            HermesError::Protocol("cannot restore CDP WebSocket URL scheme".to_owned())
        })?;
        let ws_config = WebSocketConfig::default()
            .max_message_size(Some(config.max_payload_bytes))
            .max_frame_size(Some(config.max_payload_bytes));
        let connect = async {
            let stream = TcpStream::connect(checked.addresses.as_slice())
                .await
                .map_err(|error| {
                    HermesError::Io(std::io::Error::new(
                        error.kind(),
                        format!("CDP WebSocket TCP connection failed: {error}"),
                    ))
                })?;
            let (socket, _) = client_async_with_config(
                websocket.as_str(),
                MaybeTlsStream::Plain(stream),
                Some(ws_config),
            )
            .await
            .map_err(|error| {
                HermesError::Protocol(format!("CDP WebSocket handshake failed: {error}"))
            })?;
            Ok::<CdpSocket, HermesError>(socket)
        };
        let socket = timeout(config.timeout, connect)
            .await
            .map_err(|_| HermesError::Timeout("CDP WebSocket connection".to_owned()))??;
        Ok(Self {
            config,
            socket: Mutex::new(Some(socket)),
            next_id: AtomicU64::new(1),
        })
    }

    /// Return the immutable client configuration.
    #[must_use]
    pub const fn config(&self) -> &CdpConfig {
        &self.config
    }

    /// Query `/json/version` using this client's endpoint policy.
    pub async fn discover_version(&self) -> HermesResult<CdpVersion> {
        discover_version(&self.config).await
    }

    /// Query `/json/list` using this client's endpoint policy.
    pub async fn list_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        list_targets(&self.config).await
    }

    /// Send one correlated CDP JSON-RPC command.
    pub async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        <Self as CdpTransport>::command(self, method, params).await
    }

    /// Navigate the connected page.
    pub async fn navigate(&self, url: &str) -> HermesResult<Value> {
        <Self as CdpTransport>::navigate(self, url).await
    }

    /// Evaluate JavaScript with promises awaited and values returned directly.
    pub async fn evaluate_js(&self, expression: &str) -> HermesResult<Value> {
        <Self as CdpTransport>::evaluate_js(self, expression).await
    }

    /// Capture a character-bounded DOM snapshot.
    pub async fn dom_snapshot(&self, max_chars: usize) -> HermesResult<String> {
        <Self as CdpTransport>::dom_snapshot(self, max_chars).await
    }

    /// Capture a PNG screenshot as base64.
    pub async fn screenshot_png_base64(&self, full_page: bool) -> HermesResult<String> {
        <Self as CdpTransport>::screenshot_png_base64(self, full_page).await
    }

    /// Dispatch a primary-button click at viewport coordinates.
    pub async fn click(&self, x: f64, y: f64) -> HermesResult<()> {
        <Self as CdpTransport>::click(self, x, y).await
    }

    /// Scroll a selector into view and click its center.
    pub async fn click_selector(&self, selector: &str) -> HermesResult<()> {
        <Self as CdpTransport>::click_selector(self, selector).await
    }

    /// Insert text into the focused element.
    pub async fn type_text(&self, text: &str) -> HermesResult<()> {
        <Self as CdpTransport>::type_text(self, text).await
    }

    /// Accept or dismiss the current JavaScript dialog.
    pub async fn handle_dialog(&self, accept: bool, prompt_text: Option<&str>) -> HermesResult<()> {
        <Self as CdpTransport>::handle_dialog(self, accept, prompt_text).await
    }

    /// Close the WebSocket without terminating other browser targets.
    pub async fn close(&self) -> HermesResult<()> {
        <Self as CdpTransport>::close(self).await
    }

    async fn command_inner(&self, method: &str, params: Value) -> HermesResult<Value> {
        if method.trim().is_empty() || method.len() > 256 {
            return Err(HermesError::Validation(
                "CDP method must contain between 1 and 256 bytes".to_owned(),
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let request = json!({"id": id, "method": method, "params": params});
        let encoded = serde_json::to_string(&request)?;
        if encoded.len() > self.config.max_payload_bytes {
            return Err(HermesError::Validation(format!(
                "outbound CDP message exceeds {} bytes",
                self.config.max_payload_bytes
            )));
        }
        let mut guard = self.socket.lock().await;
        let socket = guard
            .as_mut()
            .ok_or_else(|| HermesError::Cancelled("CDP WebSocket is already closed".to_owned()))?;
        socket
            .send(Message::Text(encoded.into()))
            .await
            .map_err(websocket_error)?;
        loop {
            let message = socket
                .next()
                .await
                .ok_or_else(|| {
                    HermesError::Protocol(
                        "CDP WebSocket ended before a response arrived".to_owned(),
                    )
                })?
                .map_err(websocket_error)?;
            match message {
                Message::Text(text) => {
                    ensure_bounded(text.len(), self.config.max_payload_bytes)?;
                    if let Some(result) = parse_response(text.as_str(), id)? {
                        return Ok(result);
                    }
                }
                Message::Binary(bytes) => {
                    ensure_bounded(bytes.len(), self.config.max_payload_bytes)?;
                    let text = std::str::from_utf8(&bytes).map_err(|error| {
                        HermesError::Protocol(format!("CDP binary response is not UTF-8: {error}"))
                    })?;
                    if let Some(result) = parse_response(text, id)? {
                        return Ok(result);
                    }
                }
                Message::Ping(payload) => socket
                    .send(Message::Pong(payload))
                    .await
                    .map_err(websocket_error)?,
                Message::Pong(_) | Message::Frame(_) => {}
                Message::Close(frame) => {
                    return Err(HermesError::Cancelled(format!(
                        "CDP WebSocket closed by peer: {frame:?}"
                    )));
                }
            }
        }
    }
}

/// Object-safe transport shared by real CDP clients and deterministic mocks.
#[async_trait]
pub trait CdpTransport: Send + Sync {
    /// Execute one CDP method and return its `result` object.
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value>;

    /// Close this transport. Implementations should make repeated closes harmless.
    async fn close(&self) -> HermesResult<()>;

    /// Navigate the current page to `url`.
    async fn navigate(&self, url: &str) -> HermesResult<Value> {
        self.command("Page.navigate", json!({"url": url})).await
    }

    /// Evaluate JavaScript and return the complete `Runtime.evaluate` result.
    async fn evaluate_js(&self, expression: &str) -> HermesResult<Value> {
        self.command(
            "Runtime.evaluate",
            json!({
                "expression": expression,
                "awaitPromise": true,
                "returnByValue": true,
                "userGesture": true
            }),
        )
        .await
    }

    /// Return the page DOM truncated to at most `max_chars` Unicode characters.
    async fn dom_snapshot(&self, max_chars: usize) -> HermesResult<String> {
        if max_chars == 0 || max_chars > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "DOM snapshot size must be between 1 and {MAX_DOM_SNAPSHOT_CHARS} characters"
            )));
        }
        let response = self
            .evaluate_js("document.documentElement ? document.documentElement.outerHTML : ''")
            .await?;
        let html = evaluation_string(&response)?;
        Ok(truncate_chars(&html, max_chars))
    }

    /// Capture a PNG and return its base64 payload without a data-URL prefix.
    async fn screenshot_png_base64(&self, full_page: bool) -> HermesResult<String> {
        let result = self
            .command(
                "Page.captureScreenshot",
                json!({
                    "format": "png",
                    "fromSurface": true,
                    "captureBeyondViewport": full_page
                }),
            )
            .await?;
        let data = result
            .get("data")
            .and_then(Value::as_str)
            .filter(|data| !data.is_empty())
            .ok_or_else(|| {
                HermesError::Protocol("CDP screenshot response has no PNG data".to_owned())
            })?;
        base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|error| {
                HermesError::Protocol(format!("CDP screenshot data is not valid base64: {error}"))
            })?;
        Ok(data.to_owned())
    }

    /// Dispatch a primary-button click at viewport coordinates.
    async fn click(&self, x: f64, y: f64) -> HermesResult<()> {
        validate_coordinate(x, "x")?;
        validate_coordinate(y, "y")?;
        for event_type in ["mousePressed", "mouseReleased"] {
            self.command(
                "Input.dispatchMouseEvent",
                json!({
                    "type": event_type,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1
                }),
            )
            .await?;
        }
        Ok(())
    }

    /// Find a CSS selector, scroll it into view, and click its center.
    async fn click_selector(&self, selector: &str) -> HermesResult<()> {
        if selector.trim().is_empty() {
            return Err(HermesError::Validation(
                "CSS selector must not be empty".to_owned(),
            ));
        }
        let selector = serde_json::to_string(selector)?;
        let expression = format!(
            "(()=>{{const e=document.querySelector({selector});if(!e)return null;e.scrollIntoView({{block:'center',inline:'center'}});const r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}};}})()"
        );
        let response = self.evaluate_js(&expression).await?;
        let point = evaluation_value(&response)?;
        if point.is_null() {
            return Err(HermesError::NotFound(format!(
                "no element matches CSS selector {selector}"
            )));
        }
        let x = point.get("x").and_then(Value::as_f64).ok_or_else(|| {
            HermesError::Protocol("selector click result has no numeric x coordinate".to_owned())
        })?;
        let y = point.get("y").and_then(Value::as_f64).ok_or_else(|| {
            HermesError::Protocol("selector click result has no numeric y coordinate".to_owned())
        })?;
        self.click(x, y).await
    }

    /// Insert Unicode text into the focused element without synthesizing shortcuts.
    async fn type_text(&self, text: &str) -> HermesResult<()> {
        if text.len() > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(
                "browser text input exceeds 1 MiB".to_owned(),
            ));
        }
        self.command("Input.insertText", json!({"text": text}))
            .await?;
        Ok(())
    }

    /// Accept or dismiss a JavaScript alert, confirmation, or prompt.
    async fn handle_dialog(&self, accept: bool, prompt_text: Option<&str>) -> HermesResult<()> {
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.command("Page.handleJavaScriptDialog", params).await?;
        Ok(())
    }
}

#[async_trait]
impl CdpTransport for CdpClient {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        if let Ok(result) = timeout(self.config.timeout, self.command_inner(method, params)).await {
            return result;
        }
        // The outstanding request may still be answered after the deadline;
        // drop the desynchronized socket so the next command fails cleanly as
        // closed instead of correlating against a stale response id. Dropping
        // the WebSocket closes its TCP connection immediately, without
        // awaiting an unresponsive peer.
        drop(self.socket.lock().await.take());
        Err(HermesError::Timeout(format!("CDP command '{method}'")))
    }

    async fn close(&self) -> HermesResult<()> {
        let mut guard = self.socket.lock().await;
        let Some(mut socket) = guard.take() else {
            return Ok(());
        };
        socket.close(None).await.map_err(websocket_error)
    }
}

/// Query browser version information with redirects disabled.
pub async fn discover_version(config: &CdpConfig) -> HermesResult<CdpVersion> {
    let value = discovery_get(config, "/json/version").await?;
    serde_json::from_value(value).map_err(|error| {
        HermesError::Protocol(format!("invalid CDP /json/version response: {error}"))
    })
}

/// Query browser targets with redirects disabled.
pub async fn list_targets(config: &CdpConfig) -> HermesResult<Vec<CdpTarget>> {
    let value = discovery_get(config, "/json/list").await?;
    serde_json::from_value(value)
        .map_err(|error| HermesError::Protocol(format!("invalid CDP /json/list response: {error}")))
}

async fn discovery_get(config: &CdpConfig, path: &str) -> HermesResult<Value> {
    config.validate()?;
    let checked = resolve_cdp_url(&config.endpoint, loopback_permitted(config)).await?;
    let mut request_url = checked.url.clone();
    request_url.set_path(path);
    request_url.set_query(None);
    request_url.set_fragment(None);
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(config.timeout)
        .user_agent(concat!("hermes-browser/", env!("CARGO_PKG_VERSION")));
    if let Some(Host::Domain(domain)) = request_url.host() {
        builder = builder.resolve_to_addrs(domain, &checked.addresses);
    }
    let client = builder.build().map_err(|error| {
        HermesError::Provider(format!("cannot construct CDP HTTP client: {error}"))
    })?;
    let mut response = client
        .get(request_url)
        .send()
        .await
        .map_err(cdp_http_error)?;
    if !response.status().is_success() {
        return Err(HermesError::Protocol(format!(
            "CDP discovery endpoint returned HTTP {}",
            response.status()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > config.max_payload_bytes as u64)
    {
        return Err(HermesError::Protocol(
            "CDP discovery body exceeds configured payload limit".to_owned(),
        ));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(cdp_http_error)? {
        if bytes.len().saturating_add(chunk.len()) > config.max_payload_bytes {
            return Err(HermesError::Protocol(
                "CDP discovery body exceeds configured payload limit".to_owned(),
            ));
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|error| {
        HermesError::Protocol(format!("CDP discovery returned invalid JSON: {error}"))
    })
}

#[allow(clippy::needless_pass_by_value)]
fn cdp_http_error(error: reqwest::Error) -> HermesError {
    if error.is_timeout() {
        HermesError::Timeout(format!("CDP HTTP discovery: {error}"))
    } else if error.is_redirect() {
        HermesError::Security(format!("CDP HTTP redirect was refused: {error}"))
    } else {
        HermesError::Provider(format!("CDP HTTP discovery failed: {error}"))
    }
}

fn validate_http_endpoint(raw: &str) -> HermesResult<Url> {
    let parsed = SsrfPolicy::validate_url(raw.trim(), true)?;
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(HermesError::Config(
            "CDP endpoint must not include a query string or fragment".to_owned(),
        ));
    }
    Ok(parsed)
}

async fn resolve_cdp_url(raw: &str, allow_loopback: bool) -> HermesResult<ValidatedBrowserUrl> {
    let raw = raw.trim().to_owned();
    tokio::task::spawn_blocking(move || resolve_cdp_url_blocking(&raw, allow_loopback))
        .await
        .map_err(|error| HermesError::Tool(format!("CDP DNS resolution task failed: {error}")))?
}

/// Resolve and validate a CDP HTTP(S) target on a blocking DNS worker.
///
/// Loopback destinations are admitted only when `allow_loopback` is set,
/// which callers derive from the configured endpoint (loopback endpoints
/// stay usable) or an explicit [`CdpConfig::allow_loopback`] opt-in. This
/// prevents a remote discovery response or DNS rebinding from pivoting the
/// connection onto the agent host's loopback interface. All non-loopback
/// destinations must pass [`SsrfPolicy::validate_ip`] on every resolved
/// address, which also rejects private, link-local, and metadata ranges.
fn resolve_cdp_url_blocking(raw: &str, allow_loopback: bool) -> HermesResult<ValidatedBrowserUrl> {
    let url = validate_http_endpoint(raw)?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP endpoint has no usable port".to_owned()))?;
    let addresses = match url.host() {
        Some(Host::Ipv4(address)) => vec![SocketAddr::new(IpAddr::V4(address), port)],
        Some(Host::Ipv6(address)) => vec![SocketAddr::new(IpAddr::V6(address), port)],
        Some(Host::Domain(domain)) => (domain, port)
            .to_socket_addrs()
            .map_err(|error| {
                HermesError::Provider(format!("cannot resolve CDP host '{domain}': {error}"))
            })?
            .collect::<Vec<_>>(),
        None => {
            return Err(HermesError::Security(
                "CDP endpoint has no destination host".to_owned(),
            ));
        }
    };
    if addresses.is_empty() {
        return Err(HermesError::Security(
            "CDP endpoint resolved to no addresses".to_owned(),
        ));
    }
    if addresses.iter().all(|address| address.ip().is_loopback()) {
        if !allow_loopback {
            return Err(HermesError::Security(
                "CDP target resolves to loopback, which the configured endpoint does not permit"
                    .to_owned(),
            ));
        }
    } else {
        for address in &addresses {
            SsrfPolicy::validate_ip(address.ip())?;
        }
    }
    Ok(ValidatedBrowserUrl { url, addresses })
}

/// Whether the configured endpoint permits loopback destinations.
///
/// The endpoint's own literal authority grants loopback: an endpoint such as
/// `http://127.0.0.1:9222` or `http://localhost:9222` is an explicit operator
/// choice to talk to a local browser. Every other endpoint — including
/// remote hostnames that rebind to loopback — refuses loopback targets
/// unless [`CdpConfig::allow_loopback`] is set.
fn loopback_permitted(config: &CdpConfig) -> bool {
    config.allow_loopback || endpoint_host_is_loopback(&config.endpoint)
}

/// Whether the endpoint URL names a loopback destination by its literal
/// authority: a loopback IP literal or a `localhost` hostname.
fn endpoint_host_is_loopback(endpoint: &str) -> bool {
    let Ok(url) = Url::parse(endpoint.trim()) else {
        return false;
    };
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

/// Refuse a discovered WebSocket URL that does not target the configured
/// endpoint's exact origin (same host and effective port).
///
/// A compromised or malicious remote CDP endpoint can otherwise steer the
/// WebSocket connection anywhere by returning a crafted
/// `webSocketDebuggerUrl`; pinning the origin closes that redirect channel
/// before DNS resolution or any network connection is attempted.
fn pin_websocket_origin(endpoint: &Url, websocket: &Url) -> HermesResult<()> {
    let endpoint_port = endpoint
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP endpoint has no usable port".to_owned()))?;
    let websocket_port = websocket
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP WebSocket URL has no usable port".to_owned()))?;
    if websocket.host() != endpoint.host() || websocket_port != endpoint_port {
        return Err(HermesError::Security(format!(
            "CDP WebSocket URL '{websocket}' does not match the configured endpoint origin '{endpoint}'"
        )));
    }
    Ok(())
}

fn ensure_bounded(actual: usize, maximum: usize) -> HermesResult<()> {
    if actual > maximum {
        return Err(HermesError::Protocol(format!(
            "CDP message of {actual} bytes exceeds {maximum}-byte limit"
        )));
    }
    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn websocket_error(error: tokio_tungstenite::tungstenite::Error) -> HermesError {
    HermesError::Protocol(format!("CDP WebSocket failure: {error}"))
}

#[derive(Debug, Deserialize)]
struct RawCdpResponse {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<RawCdpError>,
}

#[derive(Debug, Deserialize)]
struct RawCdpError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<Value>,
}

fn parse_response(text: &str, expected_id: u64) -> HermesResult<Option<Value>> {
    let response: RawCdpResponse = serde_json::from_str(text)
        .map_err(|error| HermesError::Protocol(format!("invalid CDP JSON response: {error}")))?;
    let Some(id) = response.id else {
        return Ok(None);
    };
    if id < expected_id {
        // Late answer to a command whose caller already abandoned the wait.
        // Skip it and keep reading for the outstanding response id.
        return Ok(None);
    }
    if id != expected_id {
        return Err(HermesError::Protocol(format!(
            "CDP response id {id} does not match outstanding request {expected_id}"
        )));
    }
    if let Some(error) = response.error {
        return Err(HermesError::Protocol(format!(
            "CDP error {}: {} ({})",
            error.code,
            error.message,
            error
                .data
                .map_or_else(|| "no details".to_owned(), |data| data.to_string())
        )));
    }
    response.result.map(Some).ok_or_else(|| {
        HermesError::Protocol(format!(
            "CDP response {id} contains neither result nor error"
        ))
    })
}

fn evaluation_value(response: &Value) -> HermesResult<Value> {
    if let Some(details) = response.get("exceptionDetails") {
        return Err(HermesError::Tool(format!(
            "browser JavaScript evaluation failed: {details}"
        )));
    }
    response
        .get("result")
        .and_then(|result| result.get("value"))
        .cloned()
        .ok_or_else(|| {
            HermesError::Protocol(
                "CDP evaluation response contains no return-by-value value".to_owned(),
            )
        })
}

fn evaluation_string(response: &Value) -> HermesResult<String> {
    evaluation_value(response)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Protocol("CDP evaluation did not return a string".to_owned()))
}

fn validate_coordinate(value: f64, name: &str) -> HermesResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(HermesError::Validation(format!(
            "browser {name} coordinate must be finite and non-negative"
        )));
    }
    Ok(())
}

fn truncate_chars(input: &str, maximum: usize) -> String {
    const MARKER: &str = "\n…[truncated]";

    let count = input.chars().count();
    if count <= maximum {
        return input.to_owned();
    }
    let marker_len = MARKER.chars().count();
    if maximum <= marker_len {
        return MARKER.chars().take(maximum).collect();
    }
    let mut output = input
        .chars()
        .take(maximum.saturating_sub(marker_len))
        .collect::<String>();
    output.push_str(MARKER);
    output
}

mod duration_millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u64(duration.as_millis().try_into().unwrap_or(u64::MAX))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Duration, D::Error>
    where
        D: Deserializer<'de>,
    {
        u64::deserialize(deserializer).map(Duration::from_millis)
    }
}

/// Share a client behind a reference-counted transport trait object.
#[must_use]
pub fn shared_transport(client: CdpClient) -> Arc<dyn CdpTransport> {
    Arc::new(client)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn cdp_config_has_bounded_defaults_and_rejects_bad_endpoints() {
        let config = CdpConfig::default();
        assert_eq!(config.max_payload_bytes, DEFAULT_MAX_PAYLOAD_BYTES);
        assert_eq!(config.binary_hint.as_str(), "chromium");
        for raw in ["file:///tmp/cdp", "http://user:pass@127.0.0.1:9222"] {
            assert!(CdpConfig::new(raw).validate().is_err());
        }
        let mut bad = config;
        bad.max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES + 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn response_correlation_and_errors_are_explicit() {
        let result = parse_response(r#"{"id":7,"result":{"ok":true}}"#, 7)
            .unwrap()
            .unwrap();
        assert_eq!(result, json!({"ok": true}));
        assert!(
            parse_response(r#"{"method":"Runtime.consoleAPICalled"}"#, 7)
                .unwrap()
                .is_none()
        );
        assert!(parse_response(r#"{"id":8,"result":{}}"#, 7).is_err());
        assert!(parse_response(r#"{"id":7,"error":{"code":-1,"message":"bad"}}"#, 7).is_err());
    }

    #[test]
    fn dom_truncation_preserves_utf8_and_limit() {
        let text = truncate_chars(&"é".repeat(100), 20);
        assert_eq!(text.chars().count(), 20);
        assert!(text.contains("truncated"));
    }

    #[test]
    fn cdp_config_defaults_disallow_loopback_for_remote_endpoints() {
        let config = CdpConfig::default();
        assert!(!config.allow_loopback);
        assert!(loopback_permitted(&config));
        let mut remote = CdpConfig::new("http://browser.example.test:9222");
        assert!(!loopback_permitted(&remote));
        remote.allow_loopback = true;
        assert!(loopback_permitted(&remote));
    }

    #[test]
    fn endpoint_authority_decides_loopback_permission() {
        for endpoint in [
            "http://127.0.0.1:9222",
            "http://127.8.8.8:9222",
            "http://[::1]:9222",
            "http://localhost:9222",
            "http://browser.localhost:9222",
        ] {
            assert!(endpoint_host_is_loopback(endpoint), "{endpoint}");
        }
        for endpoint in [
            "http://192.168.1.5:9222",
            "http://10.0.0.5:9222",
            "http://browser.example.test:9222",
            "http://127.0.0.1.example.test:9222",
            "http://localhost.example.test:9222",
        ] {
            assert!(!endpoint_host_is_loopback(endpoint), "{endpoint}");
        }
    }

    #[test]
    fn loopback_resolution_requires_explicit_permission() {
        let error = resolve_cdp_url_blocking("http://127.0.0.1:9222/json/list", false).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let checked = resolve_cdp_url_blocking("http://127.0.0.1:9222/json/list", true).unwrap();
        assert!(checked.addresses.iter().all(|a| a.ip().is_loopback()));
        // The permission only covers loopback: private addresses stay blocked.
        let private = resolve_cdp_url_blocking("http://10.0.0.5:9222/json/list", true).unwrap_err();
        assert!(matches!(private, HermesError::Security(_)), "{private}");
        // Public destinations remain valid without loopback permission.
        let public = resolve_cdp_url_blocking("http://8.8.8.8:9222/json/list", false).unwrap();
        assert_eq!(public.addresses[0].ip().to_string(), "8.8.8.8");
    }

    #[test]
    fn stale_response_ids_are_skipped_not_fatal() {
        assert!(
            parse_response(r#"{"id":6,"result":{}}"#, 7)
                .unwrap()
                .is_none()
        );
        assert!(
            parse_response(r#"{"id":7,"result":{}}"#, 7)
                .unwrap()
                .is_some()
        );
        // Future or unknown ids still fail loudly: the protocol desynchronized.
        assert!(parse_response(r#"{"id":8,"result":{}}"#, 7).is_err());
    }
}
