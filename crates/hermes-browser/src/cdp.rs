//! Asynchronous Chrome DevTools Protocol transport and page operations.

use std::collections::{BTreeSet, HashMap};
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::time::{Instant, timeout, timeout_at};
use tokio_tungstenite::tungstenite::protocol::{Message, WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, client_async_with_config};
use url::{Host, Url};

use crate::{BrowserUrlPolicy, ValidatedBrowserUrl};

/// Default maximum inbound or outbound CDP message size (4 MiB).
pub const DEFAULT_MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Default CDP operation and discovery timeout.
pub const DEFAULT_CDP_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum accepted CDP operation and discovery timeout.
pub const MAX_CDP_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum length of sanitized diagnostics returned by a CDP peer.
const MAX_CDP_ERROR_CHARS: usize = 1_024;

/// Upper bound applied to closing a CDP target, context, or WebSocket.
pub(crate) const CDP_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// Upper bound applied to validating a paused `Fetch.requestPaused` URL.
const FETCH_POLICY_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum `Fetch.requestPaused` events processed while awaiting one command.
const MAX_FETCH_INTERCEPTIONS_PER_COMMAND: usize = 4_096;

/// Largest DOM snapshot accepted by the high-level page helpers.
pub const MAX_DOM_SNAPSHOT_CHARS: usize = 1024 * 1024;

/// JavaScript expression evaluated to capture the serialized page DOM.
const DOM_SNAPSHOT_EXPRESSION: &str =
    "document.documentElement ? document.documentElement.outerHTML : ''";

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
///
/// # Security limitation (DNS rebinding on `Fetch.continueRequest`)
///
/// Managed connections ([`CdpClient::connect`] and [`BrowserTool`](crate::BrowserTool))
/// enable both browser-level (`sessionId` omitted) and per-target `Fetch` interception
/// and re-validate every paused request URL (and any 3xx `Location` redirect target)
/// via [`BrowserUrlPolicy::resolve_and_validate_url`] immediately before calling
/// `Fetch.continueRequest`. However, CDP's `Fetch.continueRequest` cannot pin the
/// resolved TCP IP address inside Chromium: a DNS-rebinding server can still return a
/// public address during validation and a private/loopback address when Chromium opens
/// the socket. Full DNS-rebinding immunity requires launching Chromium with
/// `--host-resolver-rules` or routing browser egress through a DNS-pinning proxy or
/// isolated network namespace.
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
        if self.timeout > MAX_CDP_TIMEOUT {
            return Err(HermesError::Config(format!(
                "CDP timeout must not exceed {} seconds",
                MAX_CDP_TIMEOUT.as_secs()
            )));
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

#[derive(Debug)]
struct OwnedTarget {
    target_id: String,
    browser_context_id: String,
}

/// A real CDP client backed by one bounded, sequential WebSocket connection.
///
/// Commands are serialized through an asynchronous mutex. This preserves
/// request/response correlation while intercepting `Fetch.requestPaused`
/// events and skipping unrelated protocol events, and avoids interleaved
/// frames from concurrent callers.
pub struct CdpClient {
    config: CdpConfig,
    socket: Mutex<Option<CdpSocket>>,
    next_id: AtomicU64,
    closed: AtomicBool,
    browser_fetch_enabled: AtomicBool,
    browser_fetch_lock: Mutex<()>,
    default_session_id: Option<String>,
    owned_target: Mutex<Option<OwnedTarget>>,
    url_policy: Option<BrowserUrlPolicy>,
}

impl std::fmt::Debug for CdpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpClient")
            .field("config", &self.config)
            .field("next_id", &self.next_id.load(Ordering::Relaxed))
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CdpClient {
    /// Discover the browser-level WebSocket (`/json/version`), open it, and
    /// allocate a dedicated incognito browser context and attached target with
    /// flattened session routing and default URL-policy `Fetch` interception
    /// (enabled both at the browser level for ServiceWorkers, SharedWorkers,
    /// popups, and downloads and on the attached target and auto-attached children).
    ///
    /// The discovered `webSocketDebuggerUrl` must target the exact host and
    /// port of the configured endpoint, and loopback is only permitted when
    /// the endpoint itself is loopback (or explicitly allowed via
    /// [`CdpConfig::allow_loopback`]). Closing the client closes its target,
    /// disposes its browser context, and closes the WebSocket within a bounded
    /// timeout.
    pub async fn connect(config: CdpConfig) -> HermesResult<Self> {
        let mut client =
            Self::connect_browser_with_policy(config, Some(BrowserUrlPolicy::new())).await?;
        let browser_context_id = match create_browser_context(&client).await {
            Ok(id) => id,
            Err(error) => {
                let _ = client.close().await;
                return Err(error);
            }
        };
        let (target_id, session_id) =
            match create_and_attach_target(&client, &browser_context_id, true).await {
                Ok(attached) => attached,
                Err(error) => {
                    dispose_context_best_effort(&client, &browser_context_id, None).await;
                    return Err(error);
                }
            };
        client.default_session_id = Some(session_id);
        client.owned_target = Mutex::new(Some(OwnedTarget {
            target_id,
            browser_context_id,
        }));
        Ok(client)
    }

    /// Connect to the browser-level CDP WebSocket advertised by `/json/version`
    /// without creating a browser context or target.
    pub(crate) async fn connect_browser_with_policy(
        config: CdpConfig,
        url_policy: Option<BrowserUrlPolicy>,
    ) -> HermesResult<Self> {
        config.validate()?;
        let socket_url = discover_version(&config)
            .await?
            .web_socket_debugger_url
            .ok_or_else(|| {
                HermesError::NotFound(
                    "CDP /json/version exposes no browser WebSocket debugger URL".to_owned(),
                )
            })?;
        Self::connect_websocket_inner(config, &socket_url, url_policy).await
    }

    /// Open a validated raw WebSocket without performing HTTP discovery or
    /// creating a browser context.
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
        Self::connect_websocket_inner(config, socket_url, None).await
    }

    /// Attach a [`BrowserUrlPolicy`] used to adjudicate `Fetch.requestPaused`
    /// events arriving on this socket (failing closed when violated).
    #[must_use]
    pub fn with_url_policy(mut self, policy: BrowserUrlPolicy) -> Self {
        self.url_policy = Some(policy);
        self
    }

    async fn connect_websocket_inner(
        config: CdpConfig,
        socket_url: &str,
        url_policy: Option<BrowserUrlPolicy>,
    ) -> HermesResult<Self> {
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
        let allow_loopback = loopback_permitted(&config);
        let ws_config = WebSocketConfig::default()
            .max_message_size(Some(config.max_payload_bytes))
            .max_frame_size(Some(config.max_payload_bytes));
        let connect = async {
            websocket.set_scheme("http").map_err(|()| {
                HermesError::Protocol("cannot convert CDP WebSocket URL to HTTP".to_owned())
            })?;
            let checked = resolve_cdp_url(websocket.as_str(), allow_loopback).await?;
            websocket.set_scheme("ws").map_err(|()| {
                HermesError::Protocol("cannot restore CDP WebSocket URL scheme".to_owned())
            })?;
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
                let detail = sanitize_cdp_error_text(&error.to_string());
                HermesError::Protocol(format!("CDP WebSocket handshake failed: {detail}"))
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
            closed: AtomicBool::new(false),
            browser_fetch_enabled: AtomicBool::new(false),
            browser_fetch_lock: Mutex::new(()),
            default_session_id: None,
            owned_target: Mutex::new(None),
            url_policy,
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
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

    pub(crate) async fn command_with_session(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
    ) -> HermesResult<Value> {
        self.command_with_session_timeout(session_id, method, params, self.config.timeout)
            .await
    }

    pub(crate) async fn command_with_session_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> HermesResult<Value> {
        self.command_with_session_timeout_no_drop_on_lock_timeout(
            session_id, method, params, budget,
        )
        .await
    }

    /// Execute one CDP command under `budget`, acquiring `self.socket` before
    /// considering the transport desynchronized.
    ///
    /// If acquiring the mutex times out (or the budget expires before anything
    /// is written to the wire), this returns [`HermesError::Timeout`] without
    /// dropping the shared WebSocket so a sibling tab's long-running valid CDP
    /// command and shared browser context stay intact. Only a timeout after the
    /// send/receive phase begins drops the locked socket.
    pub(crate) async fn command_with_session_timeout_no_drop_on_lock_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> HermesResult<Value> {
        if budget.is_zero() {
            return Err(HermesError::Timeout(format!("CDP command '{method}'")));
        }
        if method.trim().is_empty() || method.len() > 256 {
            return Err(HermesError::Validation(
                "CDP method must contain between 1 and 256 bytes".to_owned(),
            ));
        }
        let deadline = Instant::now()
            .checked_add(budget)
            .unwrap_or_else(Instant::now);
        let Ok(mut guard) = timeout_at(deadline, self.socket.lock()).await else {
            return Err(HermesError::Timeout(format!("CDP command '{method}'")));
        };
        if remaining_until(deadline).is_zero() {
            return Err(HermesError::Timeout(format!("CDP command '{method}'")));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut request = json!({"id": id, "method": method, "params": params});
        if let Some(session_id) = session_id {
            request["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&request)?;
        if encoded.len() > self.config.max_payload_bytes {
            return Err(HermesError::Validation(format!(
                "outbound CDP message exceeds {} bytes",
                self.config.max_payload_bytes
            )));
        }
        let Some(socket) = guard.as_mut() else {
            return Err(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            ));
        };
        if let Ok(result) = timeout_at(deadline, self.command_inner(socket, id, encoded)).await {
            return result;
        }
        // The outstanding request may still be answered after the deadline;
        // drop the desynchronized socket while still holding the lock so the
        // next command fails cleanly as closed instead of correlating against
        // a stale response id.
        self.closed.store(true, Ordering::SeqCst);
        drop(guard.take());
        drop(guard);
        Err(HermesError::Timeout(format!("CDP command '{method}'")))
    }

    async fn close_socket_by(&self, deadline: Instant) -> HermesResult<()> {
        self.closed.store(true, Ordering::SeqCst);
        let socket = match timeout_at(deadline, self.socket.lock()).await {
            Ok(mut guard) => guard.take(),
            Err(_) => {
                return Err(HermesError::Timeout("CDP WebSocket close lock".to_owned()));
            }
        };
        let Some(mut socket) = socket else {
            return Ok(());
        };
        match timeout_at(deadline, socket.close(None)).await {
            Ok(result) => result.map_err(websocket_error),
            Err(_) => Err(HermesError::Timeout("CDP WebSocket close".to_owned())),
        }
    }

    async fn command_inner(
        &self,
        socket: &mut CdpSocket,
        id: u64,
        encoded: String,
    ) -> HermesResult<Value> {
        socket
            .send(Message::Text(encoded.into()))
            .await
            .map_err(websocket_error)?;
        let mut fetch_reply_ids = BTreeSet::new();
        let mut fetch_interceptions = 0_usize;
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
            let text_payload = match message {
                Message::Text(text) => {
                    ensure_bounded(text.len(), self.config.max_payload_bytes)?;
                    text.to_string()
                }
                Message::Binary(bytes) => {
                    ensure_bounded(bytes.len(), self.config.max_payload_bytes)?;
                    std::str::from_utf8(&bytes)
                        .map_err(|error| {
                            HermesError::Protocol(format!(
                                "CDP binary response is not UTF-8: {error}"
                            ))
                        })?
                        .to_owned()
                }
                Message::Ping(payload) => {
                    socket
                        .send(Message::Pong(payload))
                        .await
                        .map_err(websocket_error)?;
                    continue;
                }
                Message::Pong(_) | Message::Frame(_) => continue,
                Message::Close(frame) => {
                    return Err(websocket_close_error(frame.as_ref()));
                }
            };
            match parse_inbound_message(&text_payload, id, &mut fetch_reply_ids)? {
                InboundMessage::Response(result) => return Ok(result),
                InboundMessage::FetchPaused(paused) => {
                    if fetch_interceptions >= MAX_FETCH_INTERCEPTIONS_PER_COMMAND {
                        return Err(HermesError::Protocol(format!(
                            "CDP Fetch.requestPaused exceeded {MAX_FETCH_INTERCEPTIONS_PER_COMMAND} events in one command"
                        )));
                    }
                    fetch_interceptions += 1;
                    self.handle_fetch_paused(socket, paused, &mut fetch_reply_ids)
                        .await?;
                }
                InboundMessage::TargetAttached {
                    session_id: child_session_id,
                } => {
                    if fetch_interceptions >= MAX_FETCH_INTERCEPTIONS_PER_COMMAND {
                        return Err(HermesError::Protocol(format!(
                            "CDP Target.attachedToTarget exceeded {MAX_FETCH_INTERCEPTIONS_PER_COMMAND} events in one command"
                        )));
                    }
                    fetch_interceptions += 1;
                    self.handle_target_attached(socket, &child_session_id, &mut fetch_reply_ids)
                        .await?;
                }
                InboundMessage::Ignored => {}
            }
        }
    }

    async fn send_mid_command(
        &self,
        socket: &mut CdpSocket,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        fetch_reply_ids: &mut BTreeSet<u64>,
    ) -> HermesResult<()> {
        let reply_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        fetch_reply_ids.insert(reply_id);
        let mut request = json!({
            "id": reply_id,
            "method": method,
            "params": params,
        });
        if let Some(session_id) = session_id {
            request["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&request)?;
        ensure_bounded(encoded.len(), self.config.max_payload_bytes)?;
        socket
            .send(Message::Text(encoded.into()))
            .await
            .map_err(websocket_error)
    }

    /// Enable browser-level `Fetch` interception (`sessionId` omitted) at most
    /// once per WebSocket connection so targets outside an already-attached page
    /// session (ServiceWorkers, SharedWorkers, popups, downloads) cannot issue
    /// uninspected requests.
    async fn ensure_browser_fetch_enabled(&self) -> HermesResult<()> {
        if self.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let Ok(_guard) = timeout(self.config.timeout, self.browser_fetch_lock.lock()).await else {
            return Err(HermesError::Timeout(
                "CDP command 'Fetch.enable'".to_owned(),
            ));
        };
        if self.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        self.command_with_session(None, "Fetch.enable", fetch_enable_params())
            .await?;
        self.browser_fetch_enabled.store(true, Ordering::Release);
        Ok(())
    }

    async fn handle_target_attached(
        &self,
        socket: &mut CdpSocket,
        child_session_id: &str,
        fetch_reply_ids: &mut BTreeSet<u64>,
    ) -> HermesResult<()> {
        self.send_mid_command(
            socket,
            Some(child_session_id),
            "Fetch.enable",
            fetch_enable_params(),
            fetch_reply_ids,
        )
        .await?;
        self.send_mid_command(
            socket,
            Some(child_session_id),
            "Target.setAutoAttach",
            json!({
                "autoAttach": true,
                "waitForDebuggerOnStart": true,
                "flatten": true,
            }),
            fetch_reply_ids,
        )
        .await?;
        self.send_mid_command(
            socket,
            Some(child_session_id),
            "Runtime.runIfWaitingForDebugger",
            json!({}),
            fetch_reply_ids,
        )
        .await
    }

    async fn validate_fetch_url(&self, policy: &BrowserUrlPolicy, url: &str) -> bool {
        if policy.validate_url(url).is_err() {
            return false;
        }
        let budget = self.config.timeout.min(FETCH_POLICY_TIMEOUT);
        matches!(
            timeout(budget, policy.resolve_and_validate_url(url)).await,
            Ok(Ok(_))
        )
    }

    /// Adjudicate one `Fetch.requestPaused` event (either browser-level with
    /// `session_id == None` or scoped to an attached target session) and echo
    /// its exact `sessionId` on the reply.
    ///
    /// Both `request.url` (which carries the destination URL on `Request`-stage
    /// redirects with `redirectedRequestId`) and any 3xx `Location` header
    /// resolved against `request.url` are validated synchronously (including DNS
    /// resolution) against `self.url_policy`. Any missing URL, missing policy,
    /// policy refusal, DNS error, or timeout fails closed with
    /// `Fetch.failRequest` (`BlockedByClient`).
    ///
    /// # Protocol limitation
    ///
    /// CDP's `Fetch.continueRequest` cannot pin Chromium's outbound TCP socket
    /// to the IP address validated here, so a TOCTOU DNS-rebinding window remains
    /// between `Fetch.requestPaused` and Chromium's connect unless Chromium is
    /// launched with `--host-resolver-rules` or routed through a pinned proxy.
    /// Fulfilling requests via `Fetch.fulfillRequest` is intentionally avoided
    /// because it breaks browser cookies, CORS, TLS client certs, and streaming.
    async fn handle_fetch_paused(
        &self,
        socket: &mut CdpSocket,
        paused: FetchPausedEvent,
        fetch_reply_ids: &mut BTreeSet<u64>,
    ) -> HermesResult<()> {
        let mut allowed = false;
        if let (Some(policy), Some(url)) = (&self.url_policy, paused.url.as_deref())
            && self.validate_fetch_url(policy, url).await
        {
            allowed = true;
            for redirect_url in &paused.redirect_urls {
                if !self.validate_fetch_url(policy, redirect_url).await {
                    allowed = false;
                    break;
                }
            }
        }
        let (method, params) = if allowed {
            (
                "Fetch.continueRequest",
                json!({"requestId": paused.request_id}),
            )
        } else {
            (
                "Fetch.failRequest",
                json!({
                    "requestId": paused.request_id,
                    "errorReason": "BlockedByClient",
                }),
            )
        };
        self.send_mid_command(
            socket,
            paused.session_id.as_deref(),
            method,
            params,
            fetch_reply_ids,
        )
        .await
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
    ///
    /// This low-level helper truncates without redacting secrets; callers that
    /// expose snapshots to models or users must redact before truncating.
    async fn dom_snapshot(&self, max_chars: usize) -> HermesResult<String> {
        if max_chars == 0 || max_chars > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "DOM snapshot size must be between 1 and {MAX_DOM_SNAPSHOT_CHARS} characters"
            )));
        }
        let response = self.evaluate_js(DOM_SNAPSHOT_EXPRESSION).await?;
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
        self.command_with_session(self.default_session_id.as_deref(), method, params)
            .await
    }

    async fn close(&self) -> HermesResult<()> {
        let deadline = close_deadline();
        if let Ok(mut guard) = timeout_at(deadline, self.owned_target.lock()).await
            && let Some(owned) = guard.take()
        {
            drop(guard);
            close_target_best_effort(self, &owned.target_id, deadline).await;
            dispose_context_only_best_effort(self, &owned.browser_context_id, deadline).await;
        }
        self.close_socket_by(deadline).await
    }
}

fn close_deadline() -> Instant {
    Instant::now()
        .checked_add(CDP_CLOSE_TIMEOUT)
        .unwrap_or_else(Instant::now)
}

fn remaining_until(deadline: Instant) -> Duration {
    deadline.saturating_duration_since(Instant::now())
}

async fn create_browser_context(client: &CdpClient) -> HermesResult<String> {
    let response = client
        .command_with_session(None, "Target.createBrowserContext", json!({}))
        .await?;
    extract_non_empty_id(&response, "browserContextId", "Target.createBrowserContext")
}

fn fetch_enable_params() -> Value {
    json!({
        "patterns": [{"urlPattern": "*", "requestStage": "Request"}],
    })
}

async fn create_and_attach_target(
    client: &CdpClient,
    browser_context_id: &str,
    enable_fetch: bool,
) -> HermesResult<(String, String)> {
    if enable_fetch {
        client.ensure_browser_fetch_enabled().await?;
    }
    let created = client
        .command_with_session(
            None,
            "Target.createTarget",
            json!({
                "url": "about:blank",
                "browserContextId": browser_context_id,
            }),
        )
        .await?;
    let target_id = extract_non_empty_id(&created, "targetId", "Target.createTarget")?;
    let attached = match client
        .command_with_session(
            None,
            "Target.attachToTarget",
            json!({
                "targetId": target_id,
                "flatten": true,
            }),
        )
        .await
    {
        Ok(value) => value,
        Err(error) => {
            close_target_best_effort(client, &target_id, close_deadline()).await;
            return Err(error);
        }
    };
    let session_id = match extract_non_empty_id(&attached, "sessionId", "Target.attachToTarget") {
        Ok(id) => id,
        Err(error) => {
            close_target_best_effort(client, &target_id, close_deadline()).await;
            return Err(error);
        }
    };
    if enable_fetch {
        if let Err(error) = client
            .command_with_session(Some(&session_id), "Fetch.enable", fetch_enable_params())
            .await
        {
            close_target_best_effort(client, &target_id, close_deadline()).await;
            return Err(error);
        }
        if let Err(error) = client
            .command_with_session(
                Some(&session_id),
                "Target.setAutoAttach",
                json!({
                    "autoAttach": true,
                    "waitForDebuggerOnStart": true,
                    "flatten": true,
                }),
            )
            .await
        {
            close_target_best_effort(client, &target_id, close_deadline()).await;
            return Err(error);
        }
    }
    Ok((target_id, session_id))
}

fn extract_non_empty_id(response: &Value, field: &str, method: &str) -> HermesResult<String> {
    response
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Protocol(format!("CDP {method} response returned no {field}")))
}

async fn close_target_best_effort(client: &CdpClient, target_id: &str, deadline: Instant) {
    let budget = remaining_until(deadline);
    if budget.is_zero() || client.is_closed() {
        return;
    }
    // Never tear down the shared multi-tab socket if `Target.closeTarget` only
    // timed out waiting on a sibling tab's lock before anything was sent.
    if let Err(error) = client
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.closeTarget",
            json!({"targetId": target_id}),
            budget,
        )
        .await
    {
        tracing::warn!(%error, target_id, "failed to close CDP target");
    }
}

async fn dispose_context_only_best_effort(
    client: &CdpClient,
    browser_context_id: &str,
    deadline: Instant,
) {
    let budget = remaining_until(deadline);
    if budget.is_zero() || client.is_closed() {
        return;
    }
    if let Err(error) = client
        .command_with_session_timeout(
            None,
            "Target.disposeBrowserContext",
            json!({"browserContextId": browser_context_id}),
            budget,
        )
        .await
    {
        tracing::warn!(%error, browser_context_id, "failed to dispose CDP browser context");
    }
}

async fn dispose_context_best_effort(
    client: &CdpClient,
    browser_context_id: &str,
    target_id: Option<&str>,
) {
    let deadline = close_deadline();
    if let Some(target_id) = target_id {
        close_target_best_effort(client, target_id, deadline).await;
    }
    dispose_context_only_best_effort(client, browser_context_id, deadline).await;
    if let Err(error) = client.close_socket_by(deadline).await {
        tracing::warn!(%error, browser_context_id, "failed to close CDP browser WebSocket");
    }
}

struct ContextState {
    active_tabs: usize,
    disposed: bool,
}

struct CdpBrowserContext {
    session_id: String,
    browser_context_id: String,
    client: Arc<CdpClient>,
    state: StdMutex<ContextState>,
    registry: Weak<BrowserContextRegistry>,
}

impl CdpBrowserContext {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, ContextState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn try_reserve_tab(&self) -> bool {
        let mut state = self.lock_state();
        if state.disposed || self.client.is_closed() {
            return false;
        }
        state.active_tabs = state.active_tabs.saturating_add(1);
        true
    }

    /// Release one tab reservation and return `true` if this was the last tab
    /// and the caller must dispose `browser_context_id` and close `client`.
    fn release_tab(self: &Arc<Self>) -> bool {
        let dispose = {
            let mut state = self.lock_state();
            state.active_tabs = state.active_tabs.saturating_sub(1);
            if state.active_tabs == 0 && !state.disposed {
                state.disposed = true;
                true
            } else {
                false
            }
        };
        if dispose && let Some(registry) = self.registry.upgrade() {
            registry.remove_context(&self.session_id, self);
        }
        dispose
    }
}

struct CdpTargetTransport {
    context: Arc<CdpBrowserContext>,
    target_id: String,
    cdp_session_id: String,
    closed: AtomicBool,
}

#[async_trait]
impl CdpTransport for CdpTargetTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        self.context
            .client
            .command_with_session(Some(&self.cdp_session_id), method, params)
            .await
    }

    async fn close(&self) -> HermesResult<()> {
        if self.closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        // Release the tab reference synchronously before awaiting so a
        // cancelled or timed-out close cannot leak the context entry.
        let dispose_context = self.context.release_tab();
        let deadline = close_deadline();
        close_target_best_effort(&self.context.client, &self.target_id, deadline).await;
        if dispose_context {
            dispose_context_only_best_effort(
                &self.context.client,
                &self.context.browser_context_id,
                deadline,
            )
            .await;
            return self.context.client.close_socket_by(deadline).await;
        }
        Ok(())
    }
}

/// Manages one isolated incognito CDP `browserContextId` (and browser-level
/// WebSocket) per agent `session_id`, allocating a dedicated attached target
/// for each tab and disposing the context when its last tab closes or expires.
#[derive(Default)]
pub(crate) struct BrowserContextRegistry {
    contexts: StdMutex<HashMap<String, Arc<CdpBrowserContext>>>,
    session_locks: StdMutex<HashMap<String, Weak<Mutex<()>>>>,
}

impl std::fmt::Debug for BrowserContextRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserContextRegistry")
            .finish_non_exhaustive()
    }
}

impl BrowserContextRegistry {
    fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        let mut locks = match self.session_locks.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        locks.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = locks.get(session_id).and_then(Weak::upgrade) {
            return existing;
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(session_id.to_owned(), Arc::downgrade(&lock));
        lock
    }

    fn remove_context(&self, session_id: &str, target: &Arc<CdpBrowserContext>) {
        let mut contexts = match self.contexts.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if contexts
            .get(session_id)
            .is_some_and(|existing| Arc::ptr_eq(existing, target))
        {
            contexts.remove(session_id);
        }
    }

    async fn acquire_context(
        self: &Arc<Self>,
        session_id: &str,
        config: &CdpConfig,
        policy: &BrowserUrlPolicy,
    ) -> HermesResult<Arc<CdpBrowserContext>> {
        let lock = self.session_lock(session_id);
        let _guard = lock.lock().await;
        {
            let contexts = match self.contexts.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(existing) = contexts.get(session_id)
                && existing.try_reserve_tab()
            {
                return Ok(Arc::clone(existing));
            }
        }
        let client = Arc::new(
            CdpClient::connect_browser_with_policy(config.clone(), Some(policy.clone())).await?,
        );
        let browser_context_id = match create_browser_context(&client).await {
            Ok(id) => id,
            Err(error) => {
                let _ = client.close_socket_by(close_deadline()).await;
                return Err(error);
            }
        };
        let context = Arc::new(CdpBrowserContext {
            session_id: session_id.to_owned(),
            browser_context_id,
            client,
            state: StdMutex::new(ContextState {
                active_tabs: 1,
                disposed: false,
            }),
            registry: Arc::downgrade(self),
        });
        let mut contexts = match self.contexts.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        contexts.insert(session_id.to_owned(), Arc::clone(&context));
        Ok(context)
    }

    pub(crate) async fn open_tab(
        self: &Arc<Self>,
        session_id: &str,
        config: &CdpConfig,
        policy: &BrowserUrlPolicy,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        let context = self.acquire_context(session_id, config, policy).await?;
        let (target_id, cdp_session_id) = match create_and_attach_target(
            &context.client,
            &context.browser_context_id,
            true,
        )
        .await
        {
            Ok(attached) => attached,
            Err(error) => {
                if context.release_tab() {
                    dispose_context_best_effort(&context.client, &context.browser_context_id, None)
                        .await;
                }
                return Err(error);
            }
        };
        Ok(Arc::new(CdpTargetTransport {
            context,
            target_id,
            cdp_session_id,
            closed: AtomicBool::new(false),
        }))
    }
}

/// Query browser version information with redirects disabled.
pub async fn discover_version(config: &CdpConfig) -> HermesResult<CdpVersion> {
    let value = discovery_get(config, "/json/version").await?;
    serde_json::from_value(value).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP /json/version response: {detail}"))
    })
}

/// Query browser targets with redirects disabled.
pub async fn list_targets(config: &CdpConfig) -> HermesResult<Vec<CdpTarget>> {
    let value = discovery_get(config, "/json/list").await?;
    serde_json::from_value(value).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP /json/list response: {detail}"))
    })
}

async fn discovery_get(config: &CdpConfig, path: &str) -> HermesResult<Value> {
    config.validate()?;
    let request = async {
        let checked = resolve_cdp_url(&config.endpoint, loopback_permitted(config)).await?;
        let mut request_url = checked.url.clone();
        request_url.set_path(path);
        request_url.set_query(None);
        request_url.set_fragment(None);
        let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(config.timeout)
            .user_agent(concat!("hermes-browser/", env!("CARGO_PKG_VERSION")));
        if let Some(Host::Domain(domain)) = request_url.host() {
            builder = builder.resolve_to_addrs(domain, &checked.addresses);
        }
        let client = builder.build().map_err(|error| {
            let detail = sanitize_cdp_error_text(&error.without_url().to_string());
            HermesError::Provider(format!("cannot construct CDP HTTP client: {detail}"))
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
            let detail = sanitize_cdp_error_text(&error.to_string());
            HermesError::Protocol(format!("CDP discovery returned invalid JSON: {detail}"))
        })
    };
    timeout(config.timeout, request)
        .await
        .map_err(|_| HermesError::Timeout("CDP discovery request".to_owned()))?
}

fn sanitize_cdp_error_text(input: &str) -> String {
    Redactor::redact_text(input, None)
        .chars()
        .filter_map(|character| match character {
            '\r' | '\n' => Some(' '),
            '\t' => Some(character),
            _ if character.is_control() => None,
            _ => Some(character),
        })
        .take(MAX_CDP_ERROR_CHARS)
        .collect()
}

#[allow(clippy::needless_pass_by_value)]
fn cdp_http_error(error: reqwest::Error) -> HermesError {
    let is_timeout = error.is_timeout();
    let is_redirect = error.is_redirect();
    let detail = sanitize_cdp_error_text(&error.without_url().to_string());
    if is_timeout {
        HermesError::Timeout(format!("CDP HTTP discovery: {detail}"))
    } else if is_redirect {
        HermesError::Security(format!("CDP HTTP redirect was refused: {detail}"))
    } else {
        HermesError::Provider(format!("CDP HTTP discovery failed: {detail}"))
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
    crate::url_policy::run_bounded_dns_lookup("CDP", move || {
        resolve_cdp_url_blocking(&raw, allow_loopback)
            .map_err(|error| crate::url_policy::sanitize_url_error(error, &raw))
    })
    .await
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
    let expected_scheme = match endpoint.scheme() {
        "http" => "ws",
        "https" => "wss",
        other => {
            return Err(HermesError::Config(format!(
                "CDP endpoint scheme '{other}' is not supported for WebSocket pinning"
            )));
        }
    };
    if websocket.scheme() != expected_scheme {
        return Err(HermesError::Security(format!(
            "CDP WebSocket URL scheme '{}' does not match configured endpoint scheme '{}' (expected '{expected_scheme}')",
            websocket.scheme(),
            endpoint.scheme()
        )));
    }
    let endpoint_port = endpoint
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP endpoint has no usable port".to_owned()))?;
    let websocket_port = websocket
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP WebSocket URL has no usable port".to_owned()))?;
    if websocket.host() != endpoint.host() || websocket_port != endpoint_port {
        return Err(HermesError::Security(format!(
            "CDP WebSocket URL '{}' does not match the configured endpoint origin '{}'",
            crate::url_policy::sanitize_url_message(websocket.as_str(), websocket.as_str()),
            crate::url_policy::sanitize_url_message(endpoint.as_str(), endpoint.as_str()),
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
    let detail = sanitize_cdp_error_text(&error.to_string());
    HermesError::Protocol(format!("CDP WebSocket failure: {detail}"))
}

fn websocket_close_error(
    frame: Option<&tokio_tungstenite::tungstenite::protocol::CloseFrame>,
) -> HermesError {
    let detail = sanitize_cdp_error_text(&format!("{frame:?}"));
    HermesError::Cancelled(format!("CDP WebSocket closed by peer: {detail}"))
}

#[derive(Debug, Deserialize)]
struct RawCdpMessage {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    method: Option<String>,
    #[serde(rename = "sessionId", default)]
    session_id: Option<String>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<RawCdpError>,
}

#[derive(Debug)]
struct FetchPausedEvent {
    request_id: String,
    url: Option<String>,
    redirect_urls: Vec<String>,
    session_id: Option<String>,
}

#[derive(Debug)]
enum InboundMessage {
    Response(Value),
    FetchPaused(FetchPausedEvent),
    TargetAttached { session_id: String },
    Ignored,
}

#[derive(Debug, Deserialize)]
struct RawCdpError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<Value>,
}

fn parse_inbound_message(
    text: &str,
    expected_id: u64,
    ignored_ids: &mut BTreeSet<u64>,
) -> HermesResult<InboundMessage> {
    let message: RawCdpMessage = serde_json::from_str(text).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP JSON response: {detail}"))
    })?;
    let Some(id) = message.id else {
        if message.method.as_deref() == Some("Fetch.requestPaused")
            && let Some(params) = message.params.as_ref()
            && let Some(request_id) = params.get("requestId").and_then(Value::as_str)
        {
            let url = params
                .get("request")
                .and_then(|request| request.get("url"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let redirect_urls = extract_redirect_urls(params, url.as_deref());
            let session_id = message.session_id.filter(|sid| !sid.trim().is_empty());
            return Ok(InboundMessage::FetchPaused(FetchPausedEvent {
                request_id: request_id.to_owned(),
                url,
                redirect_urls,
                session_id,
            }));
        }
        if message.method.as_deref() == Some("Target.attachedToTarget")
            && let Some(child_session_id) = message
                .params
                .as_ref()
                .and_then(|params| params.get("sessionId"))
                .and_then(Value::as_str)
                .filter(|sid| !sid.trim().is_empty())
        {
            return Ok(InboundMessage::TargetAttached {
                session_id: child_session_id.to_owned(),
            });
        }
        return Ok(InboundMessage::Ignored);
    };
    if id < expected_id || ignored_ids.remove(&id) {
        // Late answer to an abandoned command or an acknowledgement for a
        // mid-command Fetch/Target reply (continueRequest/failRequest/enable/resume).
        return Ok(InboundMessage::Ignored);
    }
    if id != expected_id {
        return Err(HermesError::Protocol(format!(
            "CDP response id {id} does not match outstanding request {expected_id}"
        )));
    }
    if let Some(error) = message.error {
        let details = error
            .data
            .map_or_else(|| "no details".to_owned(), |data| data.to_string());
        let rendered = format!("CDP error {}: {} ({details})", error.code, error.message);
        return Err(HermesError::Protocol(sanitize_cdp_error_text(&rendered)));
    }
    message.result.map(InboundMessage::Response).ok_or_else(|| {
        HermesError::Protocol(format!(
            "CDP response {id} contains neither result nor error"
        ))
    })
}

fn extract_redirect_urls(params: &Value, request_url: Option<&str>) -> Vec<String> {
    let is_redirect = params
        .get("responseStatusCode")
        .and_then(Value::as_u64)
        .is_some_and(|code| (300..400).contains(&code));
    if !is_redirect {
        return Vec::new();
    }
    let Some(headers) = params.get("responseHeaders").and_then(Value::as_array) else {
        return Vec::new();
    };
    let base = request_url.and_then(|url| Url::parse(url).ok());
    let mut targets = Vec::new();
    for entry in headers {
        let is_location = entry
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| name.eq_ignore_ascii_case("location"));
        if !is_location {
            continue;
        }
        if let Some(raw) = entry
            .get("value")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            let resolved = base
                .as_ref()
                .and_then(|base_url| base_url.join(raw).ok())
                .map_or_else(|| raw.to_owned(), |joined| joined.as_str().to_owned());
            targets.push(resolved);
        }
    }
    targets
}

#[cfg(test)]
fn parse_response(text: &str, expected_id: u64) -> HermesResult<Option<Value>> {
    let mut ignored = BTreeSet::new();
    match parse_inbound_message(text, expected_id, &mut ignored)? {
        InboundMessage::Response(value) => Ok(Some(value)),
        InboundMessage::FetchPaused(_)
        | InboundMessage::TargetAttached { .. }
        | InboundMessage::Ignored => Ok(None),
    }
}

fn evaluation_value(response: &Value) -> HermesResult<Value> {
    if let Some(details) = response.get("exceptionDetails") {
        let details = sanitize_cdp_error_text(&details.to_string());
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

/// Fetch the untruncated page DOM so tool adapters can redact secrets before truncating.
pub(crate) async fn dom_snapshot_untruncated(transport: &dyn CdpTransport) -> HermesResult<String> {
    let response = transport.evaluate_js(DOM_SNAPSHOT_EXPRESSION).await?;
    evaluation_string(&response)
}

pub(crate) fn truncate_chars_checked(input: &str, maximum: usize) -> (String, bool) {
    const MARKER: &str = "\n…[truncated]";

    let count = input.chars().count();
    if count <= maximum {
        return (input.to_owned(), false);
    }
    let marker_len = MARKER.chars().count();
    if maximum <= marker_len {
        return (MARKER.chars().take(maximum).collect(), true);
    }
    let mut output = input
        .chars()
        .take(maximum.saturating_sub(marker_len))
        .collect::<String>();
    output.push_str(MARKER);
    (output, true)
}

fn truncate_chars(input: &str, maximum: usize) -> String {
    truncate_chars_checked(input, maximum).0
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
    fn cdp_config_rejects_timeout_above_upper_bound() {
        let mut config = CdpConfig {
            timeout: MAX_CDP_TIMEOUT,
            ..CdpConfig::default()
        };
        assert!(config.validate().is_ok());

        config.timeout = MAX_CDP_TIMEOUT + Duration::from_millis(1);
        let error = config.validate().unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains("300 seconds"), "{error}");
    }

    #[test]
    fn cdp_errors_are_redacted_sanitized_and_bounded() {
        let payload = json!({
            "id": 7,
            "error": {
                "code": -1,
                "message": "bad\r\n\u{1b}[31m sk-abcdefghijklmnop\u{85}",
                "data": "Bearer abcdefghijklmnop"
            }
        });
        let error = parse_response(&payload.to_string(), 7).unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("CDP error -1: bad"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("sk-abcdefghijklmnop"), "{rendered}");
        assert!(!rendered.contains("Bearer abcdefghijklmnop"), "{rendered}");
        assert!(!rendered.chars().any(char::is_control));

        let payload = json!({
            "id": 7,
            "error": {"code": -1, "message": "é".repeat(3 * 1024)}
        });
        let error = parse_response(&payload.to_string(), 7).unwrap_err();
        if let HermesError::Protocol(rendered) = &error {
            assert_eq!(rendered.chars().count(), MAX_CDP_ERROR_CHARS);
        } else {
            panic!("unexpected error variant: {error}");
        }
    }

    #[test]
    fn websocket_and_close_errors_are_sanitized_and_bounded() {
        let secret = "sk-abcdefghijklmnop";
        let reason = format!("bad\r\n\u{1b}[31m {secret} {}", "é".repeat(3 * 1024));
        let frame = tokio_tungstenite::tungstenite::protocol::CloseFrame {
            code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Normal,
            reason: reason.clone().into(),
        };
        let close_error = websocket_close_error(Some(&frame));
        let socket_error = websocket_error(tokio_tungstenite::tungstenite::Error::Io(
            std::io::Error::other(reason),
        ));

        assert!(matches!(&close_error, HermesError::Cancelled(_)));
        assert!(matches!(&socket_error, HermesError::Protocol(_)));
        for error in [&close_error, &socket_error] {
            let rendered = error.to_string();
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
            assert!(!rendered.contains(secret), "{rendered}");
            assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
            assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 64);
        }
    }

    #[test]
    fn evaluation_exceptions_are_redacted_and_bounded() {
        let secret = "sk-abcdefghijklmnop";
        let response = json!({
            "exceptionDetails": {
                "text": format!("boom\r\n{secret} {}", "x".repeat(3 * 1024))
            }
        });
        let error = evaluation_value(&response).unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.chars().any(char::is_control));
        assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 64);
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

    #[test]
    fn target_attached_event_parses_child_session_and_ignores_missing_session_id() {
        let mut ignored = BTreeSet::new();
        let attached = parse_inbound_message(
            r#"{"method":"Target.attachedToTarget","sessionId":"parent-1","params":{"sessionId":"child-1","waitingForDebugger":true}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            attached,
            InboundMessage::TargetAttached { session_id } if session_id == "child-1"
        ));

        for malformed in [
            r#"{"method":"Target.attachedToTarget","params":{}}"#,
            r#"{"method":"Target.attachedToTarget","params":{"sessionId":"   "}}"#,
            r#"{"method":"Target.attachedToTarget"}"#,
        ] {
            let parsed = parse_inbound_message(malformed, 7, &mut ignored).unwrap();
            assert!(
                matches!(parsed, InboundMessage::Ignored),
                "{malformed}: {parsed:?}"
            );
        }
    }

    #[tokio::test]
    async fn sibling_tab_lock_timeout_does_not_drop_shared_socket_or_context() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use tokio::sync::Notify;

        #[derive(Clone, Default)]
        struct ServerState {
            commands: Arc<Mutex<Vec<String>>>,
            slow_started: Arc<Notify>,
            release_slow: Arc<Notify>,
        }

        async fn upgrade(
            State(state): State<ServerState>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: ServerState) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap().to_owned();
                state.commands.lock().await.push(method.clone());
                if method == "Hermes.slow" {
                    state.slow_started.notify_one();
                    state.release_slow.notified().await;
                }
                let reply = json!({"id": id, "result": {"ok": true}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let state = ServerState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(state.clone());
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let config = CdpConfig::new(format!("http://{address}"));
        let client = Arc::new(
            CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );
        let registry = Arc::new(BrowserContextRegistry::default());
        let context = Arc::new(CdpBrowserContext {
            session_id: "sess-1".to_owned(),
            browser_context_id: "ctx-1".to_owned(),
            client: Arc::clone(&client),
            state: StdMutex::new(ContextState {
                active_tabs: 2,
                disposed: false,
            }),
            registry: Arc::downgrade(&registry),
        });
        let tab_a = Arc::new(CdpTargetTransport {
            context: Arc::clone(&context),
            target_id: "target-a".to_owned(),
            cdp_session_id: "sid-a".to_owned(),
            closed: AtomicBool::new(false),
        });

        let tab_a_task = {
            let tab_a = Arc::clone(&tab_a);
            tokio::spawn(async move { tab_a.command("Hermes.slow", json!({})).await })
        };
        state.slow_started.notified().await;

        // Tab B releases its reservation and attempts to close its target with a
        // short deadline while Tab A holds the socket mutex.
        let dispose_on_b = context.release_tab();
        assert!(!dispose_on_b);
        close_target_best_effort(
            &client,
            "target-b",
            Instant::now() + Duration::from_millis(50),
        )
        .await;
        // A regular command timing out on lock acquisition must also leave the socket open.
        let lock_err = client
            .command_with_session_timeout(
                Some("sid-b"),
                "Runtime.evaluate",
                json!({}),
                Duration::from_millis(50),
            )
            .await
            .unwrap_err();
        assert!(matches!(lock_err, HermesError::Timeout(_)), "{lock_err}");
        assert!(
            !client.is_closed(),
            "lock-acquisition timeout must not drop the shared multi-tab socket"
        );

        // Release Tab A's slow command; it succeeds and Tab A's close disposes the context.
        state.release_slow.notify_one();
        let tab_a_result = tab_a_task.await.unwrap().unwrap();
        assert_eq!(tab_a_result, json!({"ok": true}));

        tab_a.close().await.unwrap();
        let commands = state.commands.lock().await.clone();
        assert!(commands.contains(&"Hermes.slow".to_owned()), "{commands:?}");
        assert!(
            commands.contains(&"Target.closeTarget".to_owned()),
            "{commands:?}"
        );
        assert!(
            commands.contains(&"Target.disposeBrowserContext".to_owned()),
            "{commands:?}"
        );
        server_task.abort();
    }

    #[test]
    fn pin_websocket_origin_rejects_scheme_downgrade_and_mismatch() {
        let tls_endpoint = Url::parse("https://browser.example.com:9222").unwrap();
        let downgrade = Url::parse("ws://browser.example.com:9222/devtools/browser/1").unwrap();
        let tls_socket = Url::parse("wss://browser.example.com:9222/devtools/browser/1").unwrap();
        assert!(matches!(
            pin_websocket_origin(&tls_endpoint, &downgrade),
            Err(HermesError::Security(_))
        ));
        assert!(pin_websocket_origin(&tls_endpoint, &tls_socket).is_ok());

        let plain_endpoint = Url::parse("http://127.0.0.1:9222").unwrap();
        let upgraded = Url::parse("wss://127.0.0.1:9222/devtools/browser/1").unwrap();
        let plain_socket = Url::parse("ws://127.0.0.1:9222/devtools/browser/1").unwrap();
        assert!(matches!(
            pin_websocket_origin(&plain_endpoint, &upgraded),
            Err(HermesError::Security(_))
        ));
        assert!(pin_websocket_origin(&plain_endpoint, &plain_socket).is_ok());
    }
}
