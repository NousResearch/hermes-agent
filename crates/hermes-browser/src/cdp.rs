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

pub use crate::dialog::{DialogQueue, MAX_DIALOG_TEXT_BYTES, MAX_PENDING_DIALOGS, PendingDialog};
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
type CdpSocketSink = futures_util::stream::SplitSink<CdpSocket, Message>;
type CdpSocketStream = futures_util::stream::SplitStream<CdpSocket>;
type PendingCommands = HashMap<u64, tokio::sync::oneshot::Sender<CdpCommandResult<Value>>>;

const MAX_IN_FLIGHT_COMMANDS: usize = 128;
const MAX_CHILD_SESSIONS_PER_TARGET: usize = 128;
const MAX_ATTACHED_PARENTS: usize = 128;
const MAX_AUTO_DISMISSED_TARGETS: usize = 128;
const MAX_CONCURRENT_EVENT_TASKS: usize = 64;

#[derive(Debug)]
struct OwnedTarget {
    target_id: String,
    browser_context_id: String,
}

struct DialogRegistryBinding {
    session_id: String,
    registry: Weak<crate::dialog::DialogRegistry>,
}

struct CdpShared {
    config: CdpConfig,
    writer: Mutex<Option<CdpSocketSink>>,
    pending: StdMutex<PendingCommands>,
    next_id: AtomicU64,
    closed: AtomicBool,
    browser_fetch_enabled: AtomicBool,
    browser_fetch_lock: Mutex<()>,
    default_session_id: StdMutex<Option<String>>,
    url_policy: StdMutex<Option<BrowserUrlPolicy>>,
    dialog_queue: StdMutex<DialogQueue>,
    auto_dismissed_dialogs: StdMutex<HashMap<String, u64>>,
    attached_sessions: StdMutex<HashMap<String, BTreeSet<String>>>,
    dialog_registry: StdMutex<Option<DialogRegistryBinding>>,
    next_dialog_id: AtomicU64,
    event_task_permits: Arc<tokio::sync::Semaphore>,
}

/// A concurrent CDP client with one locked write half and one background reader.
///
/// The writer mutex is held only while encoding and sending a frame. A background
/// reader routes responses by request ID through bounded one-shot channels and
/// dispatches events without awaiting another command's response, so dialog
/// supervision can unblock a suspended `Runtime.evaluate` call.
pub struct CdpClient {
    shared: Arc<CdpShared>,
    default_session_id: Option<String>,
    owned_target: Mutex<Option<OwnedTarget>>,
}

#[derive(Debug)]
struct CdpCommandError {
    error: HermesError,
    request_may_have_been_sent: bool,
    transport_closed: bool,
}

impl CdpCommandError {
    fn before_send(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: false,
            transport_closed: false,
        }
    }

    fn sent(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: true,
            transport_closed: false,
        }
    }

    fn transport(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: true,
            transport_closed: true,
        }
    }

    fn into_error(self) -> HermesError {
        self.error
    }
}

type CdpCommandResult<T> = Result<T, CdpCommandError>;

impl std::fmt::Debug for CdpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpClient")
            .field("config", &self.shared.config)
            .field("next_id", &self.shared.next_id.load(Ordering::Relaxed))
            .field("closed", &self.shared.closed.load(Ordering::Relaxed))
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
            match create_and_attach_target(&client, &browser_context_id, true, false).await {
                Ok(attached) => attached,
                Err(error) => {
                    dispose_context_best_effort(&client, &browser_context_id, None).await;
                    return Err(error);
                }
            };
        *match client.shared.default_session_id.lock() {
            Ok(session) => session,
            Err(poisoned) => poisoned.into_inner(),
        } = Some(session_id.clone());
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
    pub fn with_url_policy(self, policy: BrowserUrlPolicy) -> Self {
        let mut current = match self.shared.url_policy.lock() {
            Ok(current) => current,
            Err(poisoned) => poisoned.into_inner(),
        };
        *current = Some(policy);
        drop(current);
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
            let stream = TcpStream::connect(checked.addresses())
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
        let (writer, reader) = socket.split();
        let shared = Arc::new(CdpShared {
            config,
            writer: Mutex::new(Some(writer)),
            pending: StdMutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            browser_fetch_enabled: AtomicBool::new(false),
            browser_fetch_lock: Mutex::new(()),
            default_session_id: StdMutex::new(None),
            url_policy: StdMutex::new(url_policy),
            dialog_queue: StdMutex::new(DialogQueue::new()),
            auto_dismissed_dialogs: StdMutex::new(HashMap::new()),
            attached_sessions: StdMutex::new(HashMap::new()),
            dialog_registry: StdMutex::new(None),
            next_dialog_id: AtomicU64::new(1),
            event_task_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EVENT_TASKS)),
        });
        drop(tokio::spawn(read_socket(reader, Arc::downgrade(&shared))));
        Ok(Self {
            shared,
            default_session_id: None,
            owned_target: Mutex::new(None),
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    /// Return the immutable client configuration.
    #[must_use]
    pub fn config(&self) -> &CdpConfig {
        &self.shared.config
    }

    /// Query `/json/version` using this client's endpoint policy.
    pub async fn discover_version(&self) -> HermesResult<CdpVersion> {
        discover_version(&self.shared.config).await
    }

    /// Query `/json/list` using this client's endpoint policy.
    pub async fn list_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        list_targets(&self.shared.config).await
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

    /// Clone every CDP-reported dialog currently waiting in this client's queue.
    #[must_use]
    pub fn pending_dialogs(&self) -> Vec<PendingDialog> {
        self.shared.pending_dialogs()
    }

    /// Drain every CDP-reported dialog currently waiting in this client's queue.
    pub fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.take_pending_dialogs_for_target(None)
    }

    /// Queue a dialog captured by an out-of-band event source.
    pub fn enqueue_dialog(&self, dialog: PendingDialog) -> HermesResult<()> {
        self.shared.enqueue_dialog(dialog)
    }

    /// Drain dialogs for an owning tab and all of its auto-attached child sessions.
    pub(crate) fn take_pending_dialogs_for_target(
        &self,
        target_id: Option<&str>,
    ) -> Vec<PendingDialog> {
        self.shared.take_pending_dialogs_for_target(target_id)
    }

    pub(crate) fn owns_dialog_target(&self, root: &str, target: &str) -> bool {
        self.shared.owns_dialog_target(root, target)
    }

    pub(crate) fn attach_dialog_registry(
        &self,
        session_id: &str,
        registry: &Arc<crate::dialog::DialogRegistry>,
    ) {
        self.shared.attach_dialog_registry(session_id, registry);
    }

    pub(crate) fn reap_target(&self, root: &str) {
        self.shared.reap_target(root);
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
        self.command_with_session_timeout(session_id, method, params, self.shared.config.timeout)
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
        .map_err(CdpCommandError::into_error)
    }

    /// Execute one command without holding the writer lock while awaiting its response.
    ///
    /// A writer-acquisition timeout occurs before anything is sent and leaves the
    /// shared socket intact. A send or response timeout closes the connection so
    /// no later caller can observe a response whose outcome was uncertain.
    async fn command_with_session_timeout_no_drop_on_lock_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> CdpCommandResult<Value> {
        self.shared
            .command_with_session_timeout(session_id, method, params, budget)
            .await
    }

    async fn close_socket_by(&self, deadline: Instant) -> HermesResult<()> {
        self.shared.close_socket_by(deadline).await
    }

    /// Enable browser-level `Fetch` interception (`sessionId` omitted) at most
    /// once per WebSocket connection so targets outside an already-attached page
    /// session cannot issue uninspected requests.
    async fn ensure_browser_fetch_enabled(&self) -> HermesResult<()> {
        if self.shared.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let Ok(_guard) = timeout(
            self.shared.config.timeout,
            self.shared.browser_fetch_lock.lock(),
        )
        .await
        else {
            return Err(HermesError::Timeout(
                "CDP command 'Fetch.enable'".to_owned(),
            ));
        };
        if self.shared.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        self.command_with_session(None, "Fetch.enable", fetch_enable_params())
            .await?;
        self.shared
            .browser_fetch_enabled
            .store(true, Ordering::Release);
        Ok(())
    }
}

impl CdpShared {
    fn remove_pending(&self, id: u64) {
        let mut pending = match self.pending.lock() {
            Ok(pending) => pending,
            Err(poisoned) => poisoned.into_inner(),
        };
        pending.remove(&id);
    }

    fn fail_pending(&self, error: &CdpCommandError) {
        let senders = {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *pending)
                .into_values()
                .collect::<Vec<_>>()
        };
        for sender in senders {
            let _ = sender.send(Err(clone_command_error(error)));
        }
    }

    fn terminate(&self, error: HermesError) {
        self.closed.store(true, Ordering::SeqCst);
        self.fail_pending(&CdpCommandError::transport(error));
        drop(self.take_pending_dialogs_for_target(None));
        let binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(binding) = binding.as_ref()
            && let Some(registry) = binding.registry.upgrade()
        {
            registry.clear(&binding.session_id);
        }
        drop(binding);
        if let Ok(mut writer) = self.writer.try_lock() {
            writer.take();
        }
    }

    async fn command_with_session_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> CdpCommandResult<Value> {
        if budget.is_zero() {
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        }
        if method.trim().is_empty() || method.len() > 256 {
            return Err(CdpCommandError::before_send(HermesError::Validation(
                "CDP method must contain between 1 and 256 bytes".to_owned(),
            )));
        }
        if self.closed.load(Ordering::SeqCst) {
            return Err(CdpCommandError::before_send(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            )));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut request = json!({"id": id, "method": method, "params": params});
        if let Some(session_id) = session_id {
            request["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&request).map_err(CdpCommandError::before_send)?;
        if encoded.len() > self.config.max_payload_bytes {
            return Err(CdpCommandError::before_send(HermesError::Validation(
                format!(
                    "outbound CDP message exceeds {} bytes",
                    self.config.max_payload_bytes
                ),
            )));
        }
        let deadline = Instant::now()
            .checked_add(budget)
            .unwrap_or_else(Instant::now);
        let (sender, response) = tokio::sync::oneshot::channel();
        {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
            if self.closed.load(Ordering::SeqCst) {
                return Err(CdpCommandError::before_send(HermesError::Cancelled(
                    "CDP WebSocket is already closed".to_owned(),
                )));
            }
            if pending.len() >= MAX_IN_FLIGHT_COMMANDS {
                return Err(CdpCommandError::before_send(HermesError::Conflict(
                    "too many concurrent CDP commands".to_owned(),
                )));
            }
            pending.insert(id, sender);
        }

        let Ok(mut guard) = timeout_at(deadline, self.writer.lock()).await else {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        };
        if remaining_until(deadline).is_zero() {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        }
        let Some(socket) = guard.as_mut() else {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            )));
        };
        match timeout_at(deadline, socket.send(Message::Text(encoded.into()))).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                self.remove_pending(id);
                drop(guard);
                let error = websocket_error(error);
                self.terminate(clone_hermes_error(&error));
                return Err(CdpCommandError::transport(error));
            }
            Err(_) => {
                self.remove_pending(id);
                drop(guard);
                self.terminate(HermesError::Cancelled(
                    "CDP WebSocket closed after a send timeout".to_owned(),
                ));
                return Err(CdpCommandError::sent(HermesError::Timeout(format!(
                    "CDP command '{method}'"
                ))));
            }
        }
        drop(guard);

        match timeout_at(deadline, response).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(CdpCommandError::transport(HermesError::Protocol(
                "CDP response channel ended before a response arrived".to_owned(),
            ))),
            Err(_) => {
                self.remove_pending(id);
                self.terminate(HermesError::Cancelled(
                    "CDP WebSocket closed after a command timeout".to_owned(),
                ));
                Err(CdpCommandError::sent(HermesError::Timeout(format!(
                    "CDP command '{method}'"
                ))))
            }
        }
    }

    async fn close_socket_by(&self, deadline: Instant) -> HermesResult<()> {
        self.closed.store(true, Ordering::SeqCst);
        self.fail_pending(&CdpCommandError::transport(HermesError::Cancelled(
            "CDP WebSocket is closed".to_owned(),
        )));
        let socket = match timeout_at(deadline, self.writer.lock()).await {
            Ok(mut guard) => guard.take(),
            Err(_) => {
                return Err(HermesError::Timeout("CDP WebSocket close lock".to_owned()));
            }
        };
        let Some(mut socket) = socket else {
            return Ok(());
        };
        match timeout_at(deadline, socket.close()).await {
            Ok(result) => result.map_err(websocket_error),
            Err(_) => Err(HermesError::Timeout("CDP WebSocket close".to_owned())),
        }
    }
}

fn clone_command_error(error: &CdpCommandError) -> CdpCommandError {
    CdpCommandError {
        error: clone_hermes_error(&error.error),
        request_may_have_been_sent: error.request_may_have_been_sent,
        transport_closed: error.transport_closed,
    }
}

fn clone_hermes_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Config(message) => HermesError::Config(message.clone()),
        HermesError::Io(error) => {
            HermesError::Io(std::io::Error::new(error.kind(), error.to_string()))
        }
        HermesError::Serialization(message) => HermesError::Serialization(message.clone()),
        HermesError::NotFound(message) => HermesError::NotFound(message.clone()),
        HermesError::Security(message) => HermesError::Security(message.clone()),
        HermesError::Provider(message) => HermesError::Provider(message.clone()),
        HermesError::Tool(message) => HermesError::Tool(message.clone()),
        HermesError::Storage(message) => HermesError::Storage(message.clone()),
        HermesError::Conflict(message) => HermesError::Conflict(message.clone()),
        HermesError::Protocol(message) => HermesError::Protocol(message.clone()),
        HermesError::Validation(message) => HermesError::Validation(message.clone()),
        HermesError::Cancelled(message) => HermesError::Cancelled(message.clone()),
        HermesError::Timeout(message) => HermesError::Timeout(message.clone()),
    }
}

impl CdpShared {
    fn pending_dialogs(&self) -> Vec<PendingDialog> {
        match self.dialog_queue.lock() {
            Ok(queue) => queue.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        }
    }

    fn enqueue_dialog(&self, dialog: PendingDialog) -> HermesResult<()> {
        let mut queue = match self.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        queue.push(dialog)
    }

    fn dialog_targets(&self, root: &str) -> BTreeSet<String> {
        let sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut targets = BTreeSet::new();
        let mut pending = vec![root.to_owned()];
        while let Some(target) = pending.pop() {
            if targets.insert(target.clone())
                && let Some(children) = sessions.get(&target)
            {
                pending.extend(children.iter().cloned());
            }
        }
        targets
    }

    fn owns_dialog_target(&self, root: &str, target: &str) -> bool {
        self.dialog_targets(root).contains(target)
    }

    fn take_pending_dialogs_for_target(&self, target_id: Option<&str>) -> Vec<PendingDialog> {
        let targets = target_id.map(|target| self.dialog_targets(target));
        let mut queue = match self.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        let all = queue.drain();
        let mut selected = Vec::new();
        for dialog in all {
            if targets
                .as_ref()
                .is_none_or(|targets| targets.contains(&dialog.target_id))
            {
                selected.push(dialog);
            } else if let Err(error) = queue.push(dialog) {
                tracing::warn!(%error, "dropping CDP dialog while restoring a sibling target");
            }
        }
        selected
    }

    fn note_auto_dismissed(&self, target_id: &str) {
        let mut dismissed = match self.auto_dismissed_dialogs.lock() {
            Ok(dismissed) => dismissed,
            Err(poisoned) => poisoned.into_inner(),
        };
        increment_auto_dismissed(&mut dismissed, target_id);
    }

    fn spawn_event_task<F>(&self, task: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Ok(permit) = Arc::clone(&self.event_task_permits).try_acquire_owned() else {
            tracing::warn!("CDP event task limit reached; failing closed by dropping the event");
            return;
        };
        drop(tokio::spawn(async move {
            let _permit = permit;
            task.await;
        }));
    }

    fn record_dialog_opening(&self, opened: DialogOpenedEvent) -> Option<String> {
        let DialogOpenedEvent {
            dialog_type,
            message,
            default_prompt,
            url,
            session_id,
        } = opened;
        let default_session = match self.default_session_id.lock() {
            Ok(session) => session.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let target_id = session_id
            .filter(|session_id| !session_id.trim().is_empty())
            .or(default_session)
            .unwrap_or_default();
        let sequence = self.next_dialog_id.fetch_add(1, Ordering::SeqCst);
        let dialog = PendingDialog::new(
            format!("d-{sequence}"),
            dialog_type,
            message,
            default_prompt,
            url,
            target_id.clone(),
        );
        let result = {
            let mut queue = match self.dialog_queue.lock() {
                Ok(queue) => queue,
                Err(poisoned) => poisoned.into_inner(),
            };
            queue.push(dialog)
        };
        if let Err(error) = result {
            if target_id.is_empty() {
                tracing::warn!(
                    %error,
                    "ignoring an unqueueable CDP JavaScript dialog with no session"
                );
                return None;
            }
            tracing::warn!(%error, "auto-dismissing an unqueueable CDP JavaScript dialog");
            let mut dismissed = match self.auto_dismissed_dialogs.lock() {
                Ok(dismissed) => dismissed,
                Err(poisoned) => poisoned.into_inner(),
            };
            increment_auto_dismissed(&mut dismissed, &target_id);
            return Some(target_id);
        }
        None
    }

    fn record_dialog_closed(&self, session_id: Option<&str>) {
        if let Some(target_id) = session_id {
            let auto_dismissed = {
                let mut dismissed = match self.auto_dismissed_dialogs.lock() {
                    Ok(dismissed) => dismissed,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(count) = dismissed.get_mut(target_id)
                    && *count > 0
                {
                    *count -= 1;
                    if *count == 0 {
                        dismissed.remove(target_id);
                    }
                    true
                } else {
                    false
                }
            };
            if auto_dismissed {
                return;
            }
        }
        let default_session = if session_id.is_none() {
            match self.default_session_id.lock() {
                Ok(session) => session.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        } else {
            None
        };
        let removed = {
            let mut queue = match self.dialog_queue.lock() {
                Ok(queue) => queue,
                Err(poisoned) => poisoned.into_inner(),
            };
            queue.remove_first_matching(|dialog| match session_id {
                Some(session) => dialog.target_id == session,
                None => {
                    dialog.target_id.is_empty()
                        || default_session
                            .as_deref()
                            .is_some_and(|session| dialog.target_id == session)
                }
            })
        };
        if let Some(dialog) = removed {
            self.close_registered_dialog(&dialog.target_id);
        } else {
            tracing::debug!(
                session_id = session_id.unwrap_or_default(),
                "CDP dialog closed event matched no queued dialog"
            );
            if let Some(target_id) = session_id {
                self.close_registered_dialog(target_id);
            }
        }
    }

    fn attach_dialog_registry(
        &self,
        session_id: &str,
        registry: &Arc<crate::dialog::DialogRegistry>,
    ) {
        let mut binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        *binding = Some(DialogRegistryBinding {
            session_id: session_id.to_owned(),
            registry: Arc::downgrade(registry),
        });
    }

    fn close_registered_dialog(&self, target_id: &str) {
        let binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(binding) = binding.as_ref()
            && let Some(registry) = binding.registry.upgrade()
        {
            registry.close_target(&binding.session_id, target_id);
        }
    }

    fn record_attached_session(&self, parent: Option<&str>, child: &str) {
        let Some(parent) = parent else {
            return;
        };
        let mut sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !sessions.contains_key(parent) && sessions.len() >= MAX_ATTACHED_PARENTS {
            tracing::warn!(parent, "auto-attached CDP parent target limit reached");
            return;
        }
        let children = sessions.entry(parent.to_owned()).or_default();
        if children.contains(child) || children.len() < MAX_CHILD_SESSIONS_PER_TARGET {
            children.insert(child.to_owned());
        } else {
            tracing::warn!(parent, "auto-attached CDP child session limit reached");
        }
    }

    fn reap_target(&self, root: &str) {
        let targets = self.dialog_targets(root);
        drop(self.take_pending_dialogs_for_target(Some(root)));
        let mut sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        for target in &targets {
            sessions.remove(target);
        }
        drop(sessions);
        for target in targets {
            self.close_registered_dialog(&target);
        }
    }
}

fn increment_auto_dismissed(dismissed: &mut HashMap<String, u64>, target_id: &str) {
    if let Some(count) = dismissed.get_mut(target_id) {
        *count = count.saturating_add(1);
        return;
    }
    dismissed.retain(|_, count| *count > 0);
    if dismissed.len() >= MAX_AUTO_DISMISSED_TARGETS {
        tracing::warn!(
            target_id,
            "auto-dismissed CDP dialog tracking limit reached"
        );
        return;
    }
    dismissed.insert(target_id.to_owned(), 1);
}

async fn configure_attached_target(
    shared: Arc<CdpShared>,
    parent_session_id: Option<String>,
    child_session_id: String,
) {
    shared.record_attached_session(parent_session_id.as_deref(), &child_session_id);
    for (method, params) in [
        ("Page.enable", json!({})),
        ("Fetch.enable", fetch_enable_params()),
        (
            "Target.setAutoAttach",
            json!({
                "autoAttach": true,
                "waitForDebuggerOnStart": true,
                "flatten": true,
            }),
        ),
    ] {
        let result = shared
            .command_with_session_timeout(
                Some(&child_session_id),
                method,
                params,
                shared.config.timeout,
            )
            .await
            .map_err(CdpCommandError::into_error);
        if let Err(error) = result {
            tracing::warn!(%error, method, child_session_id, "failed to initialize auto-attached CDP session");
            return;
        }
    }
    // Sent only after Fetch interception is armed on the child session: any
    // earlier failure must leave the child target paused (fail closed) rather
    // than letting it run without URL-policy request interception.
    let result = shared
        .command_with_session_timeout(
            Some(&child_session_id),
            "Runtime.runIfWaitingForDebugger",
            json!({}),
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(%error, method = "Runtime.runIfWaitingForDebugger", child_session_id, "failed to initialize auto-attached CDP session");
    }
}

async fn dismiss_untracked_dialog(shared: Arc<CdpShared>, target_id: String) {
    let result = shared
        .command_with_session_timeout(
            (!target_id.is_empty()).then_some(target_id.as_str()),
            "Page.handleJavaScriptDialog",
            json!({"accept": false}),
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(%error, "failed to auto-dismiss an unqueueable CDP JavaScript dialog");
    }
}

async fn validate_fetch_url(shared: &CdpShared, policy: &BrowserUrlPolicy, url: &str) -> bool {
    if policy.validate_url(url).is_err() {
        return false;
    }
    let budget = shared.config.timeout.min(FETCH_POLICY_TIMEOUT);
    matches!(
        timeout(budget, policy.resolve_and_validate_url(url)).await,
        Ok(Ok(_))
    )
}

async fn handle_fetch_event(shared: Arc<CdpShared>, paused: FetchPausedEvent) {
    let policy = match shared.url_policy.lock() {
        Ok(policy) => policy.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let mut allowed = false;
    if let (Some(policy), Some(url)) = (policy.as_ref(), paused.url.as_deref())
        && validate_fetch_url(&shared, policy, url).await
    {
        allowed = true;
        for redirect_url in &paused.redirect_urls {
            if !validate_fetch_url(&shared, policy, redirect_url).await {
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
    let result = shared
        .command_with_session_timeout(
            paused.session_id.as_deref(),
            method,
            params,
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(%error, method, "failed to settle a paused CDP request");
    }
}

async fn read_socket(mut reader: CdpSocketStream, shared: Weak<CdpShared>) {
    loop {
        let inbound = reader.next().await;
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let message = match inbound {
            Some(Ok(message)) => message,
            Some(Err(error)) => {
                shared.terminate(websocket_error(error));
                return;
            }
            None => {
                shared.terminate(HermesError::Protocol(
                    "CDP WebSocket ended before a response arrived".to_owned(),
                ));
                return;
            }
        };
        let text = match message {
            Message::Text(text) => {
                if let Err(error) = ensure_bounded(text.len(), shared.config.max_payload_bytes) {
                    shared.fail_pending(&CdpCommandError::sent(error));
                    continue;
                }
                text.to_string()
            }
            Message::Binary(bytes) => {
                if let Err(error) = ensure_bounded(bytes.len(), shared.config.max_payload_bytes) {
                    shared.fail_pending(&CdpCommandError::sent(error));
                    continue;
                }
                match std::str::from_utf8(&bytes) {
                    Ok(text) => text.to_owned(),
                    Err(error) => {
                        shared.fail_pending(&CdpCommandError::sent(HermesError::Protocol(
                            format!("CDP binary response is not UTF-8: {error}"),
                        )));
                        continue;
                    }
                }
            }
            Message::Ping(payload) => {
                let pong = async {
                    let mut guard = shared.writer.lock().await;
                    let Some(socket) = guard.as_mut() else {
                        return Ok(());
                    };
                    socket
                        .send(Message::Pong(payload))
                        .await
                        .map_err(websocket_error)
                };
                match timeout(shared.config.timeout, pong).await {
                    Ok(Ok(())) => continue,
                    Ok(Err(error)) => shared.terminate(error),
                    Err(_) => {
                        shared.terminate(HermesError::Timeout("CDP WebSocket pong".to_owned()));
                    }
                }
                return;
            }
            Message::Pong(_) | Message::Frame(_) => continue,
            Message::Close(frame) => {
                shared.terminate(websocket_close_error(frame.as_ref()));
                return;
            }
        };
        match parse_socket_message(&text) {
            Ok(SocketMessage::Response { id, result }) => {
                let sender = {
                    let mut pending = match shared.pending.lock() {
                        Ok(pending) => pending,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    pending.remove(&id)
                };
                if let Some(sender) = sender {
                    let _ = sender.send(result.map_err(CdpCommandError::sent));
                } else if id >= shared.next_id.load(Ordering::SeqCst) {
                    shared.fail_pending(&CdpCommandError::sent(HermesError::Protocol(format!(
                        "CDP response id {id} does not match any outstanding request"
                    ))));
                }
            }
            Ok(SocketMessage::Event(InboundMessage::FetchPaused(paused))) => {
                shared.spawn_event_task(handle_fetch_event(Arc::clone(&shared), paused));
            }
            Ok(SocketMessage::Event(InboundMessage::TargetAttached {
                session_id,
                parent_session_id,
            })) => {
                let parent_session_id =
                    parent_session_id.or_else(|| match shared.default_session_id.lock() {
                        Ok(session) => session.clone(),
                        Err(poisoned) => poisoned.into_inner().clone(),
                    });
                shared.record_attached_session(parent_session_id.as_deref(), &session_id);
                shared.spawn_event_task(configure_attached_target(
                    Arc::clone(&shared),
                    parent_session_id,
                    session_id,
                ));
            }
            Ok(SocketMessage::Event(InboundMessage::DialogOpened(opened))) => {
                if let Some(target_id) = shared.record_dialog_opening(opened) {
                    shared
                        .spawn_event_task(dismiss_untracked_dialog(Arc::clone(&shared), target_id));
                }
            }
            Ok(SocketMessage::Event(InboundMessage::DialogClosed { session_id })) => {
                shared.record_dialog_closed(session_id.as_deref());
            }
            Ok(SocketMessage::Event(InboundMessage::Ignored | InboundMessage::Response(_))) => {}
            Err(error) => shared.fail_pending(&CdpCommandError::sent(error)),
        }
    }
}

/// Object-safe transport shared by real CDP clients and deterministic mocks.
#[async_trait]
pub trait CdpTransport: Send + Sync {
    /// Execute one CDP method and return its `result` object.
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value>;

    /// Whether this transport is already closed and cannot accept commands.
    ///
    /// Scripted transports default to alive unless they explicitly track closure.
    fn is_closed(&self) -> bool {
        false
    }

    /// Close this transport. Implementations should make repeated closes harmless.
    async fn close(&self) -> HermesResult<()>;

    /// Drain dialogs captured by native `Page.javascriptDialogOpening` events.
    ///
    /// Scripted transports default to an empty queue; real CDP clients retain
    /// at most [`MAX_PENDING_DIALOGS`] entries per connection.
    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        Vec::new()
    }

    /// Return the attached CDP target/session identifier for dialog routing.
    fn dialog_target_id(&self) -> Option<&str> {
        None
    }

    /// Whether this transport owns the root or auto-attached child dialog target.
    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.dialog_target_id()
            .is_some_and(|owner| owner == target_id)
    }

    /// Respond on the exact root or child session that opened the dialog.
    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        if !self.owns_dialog_target(target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        self.handle_dialog(accept, prompt_text).await
    }

    /// Dismiss a dialog rejected by a bounded queue and track its eventual close event.
    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.handle_dialog_for_target(target_id, false, None).await
    }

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

    fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.take_pending_dialogs_for_target(None)
    }

    fn dialog_target_id(&self) -> Option<&str> {
        self.default_session_id.as_deref()
    }

    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.default_session_id
            .as_deref()
            .is_some_and(|root| self.shared.owns_dialog_target(root, target_id))
    }

    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        if self.is_closed() || !<Self as CdpTransport>::owns_dialog_target(self, target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.command_with_session(Some(target_id), "Page.handleJavaScriptDialog", params)
            .await?;
        Ok(())
    }

    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.shared.note_auto_dismissed(target_id);
        self.handle_dialog_for_target(target_id, false, None).await
    }

    async fn close(&self) -> HermesResult<()> {
        let deadline = close_deadline();
        if let Ok(mut guard) = timeout_at(deadline, self.owned_target.lock()).await
            && let Some(owned) = guard.take()
        {
            drop(guard);
            cleanup_owned_target(
                self,
                Some(&owned.target_id),
                Some(&owned.browser_context_id),
                deadline,
            )
            .await;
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

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTargetInfos {
    target_infos: Vec<RawTargetInfo>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTargetInfo {
    target_id: String,
    browser_context_id: Option<String>,
    opener_id: Option<String>,
    #[serde(rename = "type")]
    kind: String,
}

async fn create_and_attach_target(
    client: &CdpClient,
    browser_context_id: &str,
    enable_fetch: bool,
    recover_lost_create: bool,
) -> HermesResult<(String, String)> {
    if enable_fetch {
        client.ensure_browser_fetch_enabled().await?;
    }
    let targets_before = if recover_lost_create {
        Some(target_snapshot(client, browser_context_id).await?)
    } else {
        None
    };
    let target_id =
        create_target_outcome(client, browser_context_id, targets_before.as_ref()).await?;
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
    if let Err(error) = client
        .command_with_session(Some(&session_id), "Page.enable", json!({}))
        .await
    {
        close_target_best_effort(client, &target_id, close_deadline()).await;
        return Err(error);
    }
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

/// Return a successfully created target without retrying uncertain creation.
///
/// When the request may have been sent but its outcome is uncertain, recovery
/// only reclaims an attributable new target. The original error is returned and
/// no second target is created or attached.
async fn create_target_outcome(
    client: &CdpClient,
    browser_context_id: &str,
    targets_before: Option<&BTreeSet<String>>,
) -> HermesResult<String> {
    let created = match client
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.createTarget",
            json!({
                "url": "about:blank",
                "browserContextId": browser_context_id,
            }),
            client.shared.config.timeout,
        )
        .await
    {
        Ok(created) => created,
        Err(error) => {
            if let Some(targets_before) = targets_before
                && error.request_may_have_been_sent
                && (matches!(&error.error, HermesError::Timeout(_)) || error.transport_closed)
            {
                recover_lost_target(client, browser_context_id, targets_before, close_deadline())
                    .await;
            }
            return Err(error.into_error());
        }
    };
    extract_non_empty_id(&created, "targetId", "Target.createTarget")
}

async fn target_snapshot(
    client: &CdpClient,
    browser_context_id: &str,
) -> HermesResult<BTreeSet<String>> {
    let response = client
        .command_with_session(None, "Target.getTargets", json!({}))
        .await?;
    target_ids_for_context(response, browser_context_id)
}

fn target_ids_for_context(
    response: Value,
    browser_context_id: &str,
) -> HermesResult<BTreeSet<String>> {
    let infos: RawTargetInfos = serde_json::from_value(response).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP Target.getTargets response: {detail}"))
    })?;
    let mut seen = BTreeSet::new();
    let mut context_targets = BTreeSet::new();
    for info in infos.target_infos {
        if info.target_id.trim().is_empty() {
            return Err(HermesError::Protocol(
                "CDP Target.getTargets returned an empty targetId".to_owned(),
            ));
        }
        if !seen.insert(info.target_id.clone()) {
            let detail = sanitize_cdp_error_text(&info.target_id);
            return Err(HermesError::Protocol(format!(
                "CDP Target.getTargets returned duplicate targetId '{detail}'"
            )));
        }
        if info.kind == "page"
            && info.browser_context_id.as_deref() == Some(browser_context_id)
            && info.opener_id.as_deref().is_none_or(str::is_empty)
        {
            context_targets.insert(info.target_id);
        }
    }
    Ok(context_targets)
}

fn extract_non_empty_id(response: &Value, field: &str, method: &str) -> HermesResult<String> {
    response
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Protocol(format!("CDP {method} response returned no {field}")))
}

enum CleanupClient<'a> {
    Connected(&'a CdpClient),
    Reconnected(Box<CdpClient>),
}

impl CleanupClient<'_> {
    fn as_ref(&self) -> &CdpClient {
        match self {
            Self::Connected(client) => client,
            Self::Reconnected(client) => client,
        }
    }
}

async fn cleanup_connection(client: &CdpClient, deadline: Instant) -> Option<CleanupClient<'_>> {
    if !client.is_closed() {
        return Some(CleanupClient::Connected(client));
    }
    reconnect_cleanup_connection(client, deadline)
        .await
        .map(|client| CleanupClient::Reconnected(Box::new(client)))
}

async fn reconnect_cleanup_connection(client: &CdpClient, deadline: Instant) -> Option<CdpClient> {
    if remaining_until(deadline).is_zero() {
        return None;
    }
    let url_policy = match client.shared.url_policy.lock() {
        Ok(policy) => policy.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let reconnect =
        CdpClient::connect_browser_with_policy(client.shared.config.clone(), url_policy);
    match timeout_at(deadline, reconnect).await {
        Ok(Ok(reconnected)) => Some(reconnected),
        Ok(Err(error)) => {
            tracing::warn!(%error, "failed to reconnect for CDP cleanup");
            None
        }
        Err(_) => {
            tracing::warn!("CDP cleanup reconnect timed out");
            None
        }
    }
}

async fn close_cleanup_connection(connection: CleanupClient<'_>, deadline: Instant) {
    if let CleanupClient::Reconnected(client) = connection
        && let Err(error) = client.close_socket_by(deadline).await
    {
        tracing::warn!(%error, "failed to close reconnected CDP cleanup WebSocket");
    }
}

async fn close_target_on_client(client: &CdpClient, target_id: &str, deadline: Instant) {
    let budget = remaining_until(deadline);
    if budget.is_zero() {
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
        .map_err(CdpCommandError::into_error)
    {
        tracing::warn!(
            %error,
            target_id = %sanitize_cdp_error_text(target_id),
            "failed to close CDP target"
        );
    }
}

async fn dispose_context_on_client(
    client: &CdpClient,
    browser_context_id: &str,
    deadline: Instant,
) {
    let budget = remaining_until(deadline);
    if budget.is_zero() {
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
        tracing::warn!(%error, browser_context_id = %sanitize_cdp_error_text(browser_context_id), "failed to dispose CDP browser context");
    }
}

async fn cleanup_owned_target(
    client: &CdpClient,
    target_id: Option<&str>,
    browser_context_id: Option<&str>,
    deadline: Instant,
) {
    if remaining_until(deadline).is_zero() {
        return;
    }
    let Some(mut connection) = cleanup_connection(client, deadline).await else {
        return;
    };
    if let Some(target_id) = target_id {
        close_target_on_client(connection.as_ref(), target_id, deadline).await;
    }
    if let Some(browser_context_id) = browser_context_id {
        if connection.as_ref().is_closed() {
            let reconnected = reconnect_cleanup_connection(connection.as_ref(), deadline).await;
            close_cleanup_connection(connection, deadline).await;
            let Some(reconnected) = reconnected else {
                return;
            };
            connection = CleanupClient::Reconnected(Box::new(reconnected));
        }
        dispose_context_on_client(connection.as_ref(), browser_context_id, deadline).await;
    }
    close_cleanup_connection(connection, deadline).await;
}

async fn recover_lost_target(
    client: &CdpClient,
    browser_context_id: &str,
    targets_before: &BTreeSet<String>,
    deadline: Instant,
) {
    let Some(connection) = cleanup_connection(client, deadline).await else {
        return;
    };
    let recovery = connection.as_ref();
    let response = match recovery
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.getTargets",
            json!({}),
            remaining_until(deadline),
        )
        .await
        .map_err(CdpCommandError::into_error)
    {
        Ok(response) => response,
        Err(error) => {
            tracing::warn!(
                %error,
                browser_context_id = %sanitize_cdp_error_text(browser_context_id),
                "failed to inspect uncertain CDP target creation"
            );
            close_cleanup_connection(connection, deadline).await;
            return;
        }
    };
    let targets_after = match target_ids_for_context(response, browser_context_id) {
        Ok(targets) => targets,
        Err(error) => {
            tracing::warn!(
                %error,
                browser_context_id = %sanitize_cdp_error_text(browser_context_id),
                "cannot attribute uncertain CDP target creation"
            );
            close_cleanup_connection(connection, deadline).await;
            return;
        }
    };
    let new_targets = targets_after.difference(targets_before).collect::<Vec<_>>();
    let [target_id] = new_targets.as_slice() else {
        tracing::warn!(
            browser_context_id = %sanitize_cdp_error_text(browser_context_id),
            new_target_count = new_targets.len(),
            "cannot attribute uncertain CDP target creation; leaving targets untouched"
        );
        close_cleanup_connection(connection, deadline).await;
        return;
    };
    close_target_on_client(recovery, target_id, deadline).await;
    close_cleanup_connection(connection, deadline).await;
}

async fn close_target_best_effort(client: &CdpClient, target_id: &str, deadline: Instant) {
    cleanup_owned_target(client, Some(target_id), None, deadline).await;
}

async fn dispose_context_best_effort(
    client: &CdpClient,
    browser_context_id: &str,
    target_id: Option<&str>,
) {
    let deadline = close_deadline();
    cleanup_owned_target(client, target_id, Some(browser_context_id), deadline).await;
    if let Err(error) = client.close_socket_by(deadline).await {
        tracing::warn!(%error, browser_context_id = %sanitize_cdp_error_text(browser_context_id), "failed to close CDP browser WebSocket");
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
    target_open_lock: Mutex<()>,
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

/// Production tab-ownership integration for [`ExecTabOwnership`](crate::exec_harness::ExecTabOwnership).
///
/// `target_open_lock` serializes creation within the shared browser context,
/// and `target_id` is retained directly from the positive `Target.createTarget`
/// response, never inferred from a target-set difference. `BrowserSessionManager`
/// owns this transport, and the atomic close guard consumes that exact ID at
/// most once, including manual-close and teardown races.
struct CdpTargetTransport {
    context: Arc<CdpBrowserContext>,
    target_id: String,
    cdp_session_id: String,
    closed: AtomicBool,
}

#[async_trait]
impl CdpTransport for CdpTargetTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        self.context
            .client
            .command_with_session(Some(&self.cdp_session_id), method, params)
            .await
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst) || self.context.client.is_closed()
    }

    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.context
            .client
            .take_pending_dialogs_for_target(Some(&self.cdp_session_id))
    }

    fn dialog_target_id(&self) -> Option<&str> {
        Some(&self.cdp_session_id)
    }

    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.context
            .client
            .owns_dialog_target(&self.cdp_session_id, target_id)
    }

    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        if self.is_closed() || !<Self as CdpTransport>::owns_dialog_target(self, target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.context
            .client
            .command_with_session(Some(target_id), "Page.handleJavaScriptDialog", params)
            .await?;
        Ok(())
    }

    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.context.client.shared.note_auto_dismissed(target_id);
        self.handle_dialog_for_target(target_id, false, None).await
    }

    async fn close(&self) -> HermesResult<()> {
        if self.closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.context.client.reap_target(&self.cdp_session_id);
        // Release the tab reference synchronously before awaiting so a
        // cancelled or timed-out close cannot leak the context entry.
        let dispose_context = self.context.release_tab();
        let deadline = close_deadline();
        cleanup_owned_target(
            &self.context.client,
            Some(&self.target_id),
            dispose_context.then_some(self.context.browser_context_id.as_str()),
            deadline,
        )
        .await;
        if dispose_context {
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
    ) -> HermesResult<(Arc<CdpBrowserContext>, bool)> {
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
                return Ok((Arc::clone(existing), false));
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
            target_open_lock: Mutex::new(()),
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
        Ok((context, true))
    }

    pub(crate) async fn open_tab(
        self: &Arc<Self>,
        session_id: &str,
        config: &CdpConfig,
        policy: &BrowserUrlPolicy,
        dialogs: Option<Arc<crate::dialog::DialogRegistry>>,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        let (context, _) = self.acquire_context(session_id, config, policy).await?;
        if let Some(dialogs) = dialogs {
            context.client.attach_dialog_registry(session_id, &dialogs);
        }
        let created = {
            let _open_guard = context.target_open_lock.lock().await;
            create_and_attach_target(&context.client, &context.browser_context_id, true, true).await
        };
        let (target_id, cdp_session_id) = match created {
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
        let mut request_url = checked.url().clone();
        request_url.set_path(path);
        request_url.set_query(None);
        request_url.set_fragment(None);
        let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(config.timeout)
            .user_agent(concat!("hermes-browser/", env!("CARGO_PKG_VERSION")));
        if let Some(Host::Domain(domain)) = request_url.host() {
            builder = builder.resolve_to_addrs(domain, checked.addresses());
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
    sanitize_cdp_error_text_with_secrets(input, None)
}

fn sanitize_cdp_error_text_with_secrets(
    input: &str,
    secrets: Option<&hermes_core::SecretScope>,
) -> String {
    let redacted = Redactor::redact_text(input, secrets);
    redacted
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
    ValidatedBrowserUrl::from_parts(url, addresses)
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
struct DialogOpenedEvent {
    dialog_type: String,
    message: String,
    default_prompt: String,
    url: String,
    session_id: Option<String>,
}

#[derive(Debug)]
enum InboundMessage {
    #[cfg_attr(not(test), allow(dead_code))]
    Response(Value),
    FetchPaused(FetchPausedEvent),
    TargetAttached {
        session_id: String,
        parent_session_id: Option<String>,
    },
    DialogOpened(DialogOpenedEvent),
    DialogClosed {
        session_id: Option<String>,
    },
    Ignored,
}

#[derive(Debug)]
enum SocketMessage {
    Response {
        id: u64,
        result: HermesResult<Value>,
    },
    Event(InboundMessage),
}

#[derive(Debug, Deserialize)]
struct RawCdpError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<Value>,
}

fn parse_socket_message(text: &str) -> HermesResult<SocketMessage> {
    let message: RawCdpMessage = serde_json::from_str(text).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP JSON response: {detail}"))
    })?;
    if let Some(id) = message.id {
        if let Some(error) = message.error {
            let details = error
                .data
                .map_or_else(|| "no details".to_owned(), |data| data.to_string());
            let rendered = format!("CDP error {}: {} ({details})", error.code, error.message);
            return Ok(SocketMessage::Response {
                id,
                result: Err(HermesError::Protocol(sanitize_cdp_error_text(&rendered))),
            });
        }
        let result = message.result.ok_or_else(|| {
            HermesError::Protocol(format!(
                "CDP response {id} contains neither result nor error"
            ))
        });
        return Ok(SocketMessage::Response { id, result });
    }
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
        return Ok(SocketMessage::Event(InboundMessage::FetchPaused(
            FetchPausedEvent {
                request_id: request_id.to_owned(),
                url,
                redirect_urls,
                session_id,
            },
        )));
    }
    if message.method.as_deref() == Some("Page.javascriptDialogOpening") {
        let params = message.params.as_ref();
        let session_id = message
            .session_id
            .filter(|session_id| !session_id.trim().is_empty());
        return Ok(SocketMessage::Event(InboundMessage::DialogOpened(
            DialogOpenedEvent {
                dialog_type: params
                    .and_then(|params| params.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                message: params
                    .and_then(|params| params.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                default_prompt: params
                    .and_then(|params| params.get("defaultPrompt"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                url: params
                    .and_then(|params| params.get("url"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                session_id,
            },
        )));
    }
    if message.method.as_deref() == Some("Page.javascriptDialogClosed") {
        return Ok(SocketMessage::Event(InboundMessage::DialogClosed {
            session_id: message
                .session_id
                .filter(|session_id| !session_id.trim().is_empty()),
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
        return Ok(SocketMessage::Event(InboundMessage::TargetAttached {
            session_id: child_session_id.to_owned(),
            parent_session_id: message
                .session_id
                .filter(|session_id| !session_id.trim().is_empty()),
        }));
    }
    Ok(SocketMessage::Event(InboundMessage::Ignored))
}

#[cfg(test)]
fn parse_inbound_message(
    text: &str,
    expected_id: u64,
    ignored_ids: &mut BTreeSet<u64>,
) -> HermesResult<InboundMessage> {
    match parse_socket_message(text)? {
        SocketMessage::Response { id, result } => {
            if id < expected_id || ignored_ids.remove(&id) {
                return Ok(InboundMessage::Ignored);
            }
            if id != expected_id {
                return Err(HermesError::Protocol(format!(
                    "CDP response id {id} does not match outstanding request {expected_id}"
                )));
            }
            result.map(InboundMessage::Response)
        }
        SocketMessage::Event(event) => Ok(event),
    }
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
        | InboundMessage::DialogOpened(_)
        | InboundMessage::DialogClosed { .. }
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

/// Fetch the untruncated page DOM so tool adapters can redact secrets before
/// truncating.
///
/// The raw HTML is rejected with [`HermesError::Protocol`] when it exceeds
/// `max_raw_bytes`, bounding memory and CPU before any caller-side redaction
/// scan or truncation clone can run. Callers must size the cap so a secret
/// straddling the eventual truncation point still lies fully inside the
/// accepted read and therefore redacts in full.
pub(crate) async fn dom_snapshot_untruncated(
    transport: &dyn CdpTransport,
    max_raw_bytes: usize,
) -> HermesResult<String> {
    let response = transport.evaluate_js(DOM_SNAPSHOT_EXPRESSION).await?;
    let html = evaluation_string(&response)?;
    if html.len() > max_raw_bytes {
        return Err(HermesError::Protocol(format!(
            "DOM snapshot of {} bytes exceeds the {max_raw_bytes}-byte pre-redaction cap",
            html.len()
        )));
    }
    Ok(html)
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
    fn target_snapshots_are_context_scoped_and_validate_ids() {
        let snapshot = json!({
            "targetInfos": [
                {"targetId": "page-a", "type": "page", "browserContextId": "ctx-a"},
                {"targetId": "popup-a", "type": "page", "browserContextId": "ctx-a", "openerId": "page-a"},
                {"targetId": "page-b", "type": "page", "browserContextId": "ctx-b"},
                {"targetId": "worker-a", "type": "worker", "browserContextId": "ctx-a"}
            ]
        });
        let ids = target_ids_for_context(snapshot, "ctx-a").unwrap();
        assert_eq!(ids, BTreeSet::from(["page-a".to_owned()]));

        for malformed in [
            json!({"targetInfos": [{"targetId": "", "type": "page"}]}),
            json!({"targetInfos": [
                {"targetId": "duplicate", "type": "page"},
                {"targetId": "duplicate", "type": "page"}
            ]}),
            json!({"targetInfos": [{"type": "page", "browserContextId": "ctx-a"}]}),
        ] {
            assert!(target_ids_for_context(malformed, "ctx-a").is_err());
        }

        let secret = "sk-abcdefghijklmnop";
        let duplicate = format!("{secret}\r\n\u{1b}[31m{}", "é".repeat(3 * 1024));
        let error = target_ids_for_context(
            json!({"targetInfos": [
                {"targetId": duplicate.clone(), "type": "page"},
                {"targetId": duplicate.clone(), "type": "page"}
            ]}),
            "ctx-a",
        )
        .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
        assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 80);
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
        assert!(checked.addresses().iter().all(|a| a.ip().is_loopback()));
        // The permission only covers loopback: private addresses stay blocked.
        let private = resolve_cdp_url_blocking("http://10.0.0.5:9222/json/list", true).unwrap_err();
        assert!(matches!(private, HermesError::Security(_)), "{private}");
        // Public destinations remain valid without loopback permission.
        let public = resolve_cdp_url_blocking("http://8.8.8.8:9222/json/list", false).unwrap();
        assert_eq!(public.addresses()[0].ip().to_string(), "8.8.8.8");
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
            InboundMessage::TargetAttached {
                session_id,
                parent_session_id: Some(parent_session_id),
            } if session_id == "child-1" && parent_session_id == "parent-1"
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

    #[test]
    fn javascript_dialog_events_parse_with_session_and_optional_text() {
        let mut ignored = BTreeSet::new();
        let opened = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogOpening","sessionId":"child-1","params":{"type":"prompt","message":"Name?","defaultPrompt":"Ada","url":"https://example.test/","targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            opened,
            InboundMessage::DialogOpened(DialogOpenedEvent {
                dialog_type,
                message,
                default_prompt,
                url,
                session_id: Some(session_id),
            }) if dialog_type == "prompt"
                && message == "Name?"
                && default_prompt == "Ada"
                && url == "https://example.test/"
                && session_id == "child-1"
        ));

        let opened = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogOpening","params":{"type":"alert","targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            opened,
            InboundMessage::DialogOpened(DialogOpenedEvent {
                dialog_type,
                message,
                default_prompt,
                url,
                session_id: None,
            }) if dialog_type == "alert"
                && message.is_empty()
                && default_prompt.is_empty()
                && url.is_empty()
        ));

        let closed = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogClosed","sessionId":"child-1","params":{"result":true,"userInput":""}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            closed,
            InboundMessage::DialogClosed {
                session_id: Some(session_id)
            } if session_id == "child-1"
        ));
    }

    fn shared_for_dialog_routing() -> CdpShared {
        CdpShared {
            config: CdpConfig::default(),
            writer: Mutex::new(None),
            pending: StdMutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            browser_fetch_enabled: AtomicBool::new(false),
            browser_fetch_lock: Mutex::new(()),
            default_session_id: StdMutex::new(None),
            url_policy: StdMutex::new(None),
            dialog_queue: StdMutex::new(DialogQueue::new()),
            auto_dismissed_dialogs: StdMutex::new(HashMap::new()),
            attached_sessions: StdMutex::new(HashMap::new()),
            dialog_registry: StdMutex::new(None),
            next_dialog_id: AtomicU64::new(1),
            event_task_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EVENT_TASKS)),
        }
    }

    fn queue_dialog(shared: &CdpShared, id: &str, target_id: &str) {
        let mut queue = match shared.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        queue
            .push(PendingDialog::new(
                id,
                "alert",
                "Queued",
                "",
                "https://example.test/",
                target_id,
            ))
            .unwrap();
    }

    fn dialog_opened_event(session_id: Option<&str>) -> DialogOpenedEvent {
        DialogOpenedEvent {
            dialog_type: "alert".to_owned(),
            message: "Dialog".to_owned(),
            default_prompt: String::new(),
            url: "https://example.test/".to_owned(),
            session_id: session_id.map(str::to_owned),
        }
    }

    #[test]
    fn dialog_closed_without_session_spares_attached_tab_dialogs() {
        let shared = shared_for_dialog_routing();
        shared.record_attached_session(Some("tab-1"), "child-1");
        queue_dialog(&shared, "d-tab", "child-1");
        queue_dialog(&shared, "d-unattributed", "");
        shared.record_dialog_closed(None);
        let remaining = shared.pending_dialogs();
        assert_eq!(remaining.len(), 1, "{remaining:?}");
        assert_eq!(remaining[0].id, "d-tab");

        let direct = shared_for_dialog_routing();
        *direct.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        queue_dialog(&direct, "d-default", "session-direct");
        direct.record_dialog_closed(None);
        assert_eq!(direct.pending_dialogs(), Vec::<PendingDialog>::new());
    }

    #[test]
    fn dialog_opening_adopts_session_ids_only_never_target_ids() {
        let shared = shared_for_dialog_routing();
        let unattributed = shared.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(unattributed, None);
        let pending = shared.pending_dialogs();
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].target_id, "");

        let direct = shared_for_dialog_routing();
        *direct.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        let attributed = direct.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(attributed, None);
        let pending = direct.pending_dialogs();
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].target_id, "session-direct");

        let overflow = shared_for_dialog_routing();
        *overflow.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&overflow, &format!("d-{index}"), "session-direct");
        }
        let dismissed = overflow.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(dismissed, Some("session-direct".to_owned()));

        let untracked = shared_for_dialog_routing();
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&untracked, &format!("d-{index}"), "");
        }
        let sessionless = untracked.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(sessionless, None);
    }

    #[test]
    fn attached_sessions_parent_cap_refuses_only_new_parents() {
        let shared = shared_for_dialog_routing();
        for index in 0..MAX_ATTACHED_PARENTS {
            shared.record_attached_session(Some(&format!("parent-{index}")), "child");
        }
        shared.record_attached_session(Some("parent-overflow"), "child");
        {
            let sessions = shared.attached_sessions.lock().unwrap();
            assert_eq!(sessions.len(), MAX_ATTACHED_PARENTS);
            assert!(!sessions.contains_key("parent-overflow"));
        }
        shared.record_attached_session(Some("parent-0"), "child-extra");
        let sessions = shared.attached_sessions.lock().unwrap();
        assert!(
            sessions
                .get("parent-0")
                .is_some_and(|children| children.contains("child-extra"))
        );
    }

    #[test]
    fn auto_dismissed_tracking_is_capped_and_prunes_zero_counts() {
        let shared = shared_for_dialog_routing();
        for index in 0..MAX_AUTO_DISMISSED_TARGETS {
            shared.note_auto_dismissed(&format!("target-{index}"));
        }
        shared.note_auto_dismissed("target-overflow");
        {
            let dismissed = shared.auto_dismissed_dialogs.lock().unwrap();
            assert_eq!(dismissed.len(), MAX_AUTO_DISMISSED_TARGETS);
            assert!(!dismissed.contains_key("target-overflow"));
        }
        shared.record_dialog_closed(Some("target-0"));
        shared.note_auto_dismissed("target-new");
        let dismissed = shared.auto_dismissed_dialogs.lock().unwrap();
        assert!(dismissed.contains_key("target-new"));
        assert!(!dismissed.contains_key("target-0"));
        assert_eq!(dismissed.get("target-1").copied(), Some(1), "{dismissed:?}");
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
            target_open_lock: Mutex::new(()),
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

        // Pin only the write half while Tab A awaits its response. Both timed-out
        // operations below must expire before sending without closing the reader.
        let write_guard = client.shared.writer.lock().await;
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

        drop(write_guard);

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

    #[tokio::test]
    async fn shared_create_lock_timeout_never_runs_lost_target_reclaim() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Commands = Arc<Mutex<Vec<String>>>;

        async fn upgrade(
            State(commands): State<Commands>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |mut socket| async move {
                while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                    let request: Value = serde_json::from_str(&text).unwrap();
                    let id = request["id"].as_u64().unwrap();
                    commands
                        .lock()
                        .await
                        .push(request["method"].as_str().unwrap().to_owned());
                    let reply = json!({"id": id, "result": {"ok": true}});
                    if socket
                        .send(WsMessage::Text(reply.to_string().into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            })
        }

        let commands = Commands::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(Arc::clone(&commands));
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        config.timeout = Duration::from_millis(50);
        let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
            .await
            .unwrap();
        let error = {
            let _socket_guard = client.shared.writer.lock().await;
            create_target_outcome(&client, "ctx-1", Some(&BTreeSet::new()))
                .await
                .unwrap_err()
        };
        assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
        assert!(error.to_string().contains("Target.createTarget"));
        assert!(!client.is_closed());
        assert!(commands.lock().await.is_empty());

        client
            .command_with_session(None, "Hermes.ping", json!({}))
            .await
            .unwrap();
        assert_eq!(commands.lock().await.as_slice(), ["Hermes.ping"]);
        client.close().await.unwrap();
        server_task.abort();
    }

    #[derive(Clone, Copy)]
    enum CreateTargetFailure {
        Timeout,
        Disconnect,
    }

    #[derive(Clone)]
    struct RecoveryServerState {
        socket_url: String,
        failure: CreateTargetFailure,
        commands: Arc<Mutex<Vec<Value>>>,
        targets: Arc<Mutex<Vec<Value>>>,
        create_target_seen: Arc<tokio::sync::Notify>,
        create_target_count: Arc<AtomicU64>,
    }

    struct RecoveryServer {
        endpoint: String,
        state: RecoveryServerState,
        task: tokio::task::JoinHandle<()>,
    }

    impl RecoveryServer {
        async fn start(failure: CreateTargetFailure) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let state = RecoveryServerState {
                socket_url: format!("ws://{address}/devtools/browser/hermes"),
                failure,
                commands: Arc::new(Mutex::new(Vec::new())),
                targets: Arc::new(Mutex::new(Vec::new())),
                create_target_seen: Arc::new(tokio::sync::Notify::new()),
                create_target_count: Arc::new(AtomicU64::new(0)),
            };
            let app = axum::Router::new()
                .route("/json/version", axum::routing::get(recovery_server_version))
                .route(
                    "/devtools/browser/hermes",
                    axum::routing::get(recovery_server_upgrade),
                )
                .with_state(state.clone());
            let task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            Self {
                endpoint: format!("http://{address}"),
                state,
                task,
            }
        }

        fn config(&self) -> CdpConfig {
            let mut config = CdpConfig::new(self.endpoint.clone());
            config.timeout = Duration::from_secs(1);
            config
        }

        async fn commands(&self) -> Vec<Value> {
            self.state.commands.lock().await.clone()
        }
    }

    impl Drop for RecoveryServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn recovery_server_version(
        axum::extract::State(state): axum::extract::State<RecoveryServerState>,
    ) -> axum::Json<Value> {
        axum::Json(json!({
            "Browser": "HermesRecoveryMock/1.0",
            "Protocol-Version": "1.3",
            "webSocketDebuggerUrl": state.socket_url,
        }))
    }

    async fn recovery_server_upgrade(
        axum::extract::State(state): axum::extract::State<RecoveryServerState>,
        websocket: axum::extract::ws::WebSocketUpgrade,
    ) -> impl axum::response::IntoResponse {
        websocket.on_upgrade(move |socket| serve_recovery_socket(socket, state))
    }

    async fn serve_recovery_socket(
        mut socket: axum::extract::ws::WebSocket,
        state: RecoveryServerState,
    ) {
        use axum::extract::ws::Message as WsMessage;

        while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
            let request: Value = serde_json::from_str(&text).unwrap();
            let id = request["id"].as_u64().unwrap();
            let method = request["method"].as_str().unwrap().to_owned();
            state.commands.lock().await.push(request.clone());
            if method == "Target.createTarget" {
                let sequence = state.create_target_count.fetch_add(1, Ordering::SeqCst);
                let target_id = if sequence == 0 {
                    "orphan-1".to_owned()
                } else {
                    format!("target-{sequence}")
                };
                state.targets.lock().await.push(json!({
                    "targetId": target_id,
                    "browserContextId": "ctx-1",
                    "type": "page",
                }));
                state.create_target_seen.notify_one();
                if sequence == 0 {
                    match state.failure {
                        CreateTargetFailure::Timeout => continue,
                        CreateTargetFailure::Disconnect => {
                            let _ = socket.send(WsMessage::Close(None)).await;
                            return;
                        }
                    }
                }
            }
            let result = match method.as_str() {
                "Target.createBrowserContext" => json!({"browserContextId": "ctx-1"}),
                "Target.getTargets" => {
                    json!({"targetInfos": state.targets.lock().await.clone()})
                }
                "Target.createTarget" => json!({"targetId": "target-1"}),
                "Target.attachToTarget" => json!({"sessionId": format!("sid-{id}")}),
                "Target.closeTarget" => {
                    let target_id = request["params"]["targetId"].as_str().unwrap();
                    state
                        .targets
                        .lock()
                        .await
                        .retain(|info| info["targetId"].as_str() != Some(target_id));
                    json!({"success": true})
                }
                _ => json!({}),
            };
            let response = json!({"id": id, "result": result});
            if socket
                .send(WsMessage::Text(response.to_string().into()))
                .await
                .is_err()
            {
                break;
            }
        }
    }

    #[tokio::test]
    async fn concurrent_fresh_opens_reclaim_creator_target_after_timeout() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let registry = Arc::new(BrowserContextRegistry::default());
        let first = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("fresh-session", &config, &policy, None)
                    .await
            })
        };
        server.state.create_target_seen.notified().await;

        let second = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("fresh-session", &config, &policy, None)
                    .await
            })
        };
        timeout(Duration::from_millis(500), async {
            loop {
                let sibling_reserved = {
                    let contexts = registry.contexts.lock().unwrap();
                    contexts
                        .get("fresh-session")
                        .is_some_and(|context| context.lock_state().active_tabs == 2)
                };
                if sibling_reserved {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        let Err(first_error) = first.await.unwrap() else {
            panic!("first open unexpectedly succeeded");
        };
        assert!(
            matches!(first_error, HermesError::Timeout(_)),
            "{first_error}"
        );
        let commands = server.commands().await;
        assert_eq!(
            commands
                .iter()
                .filter(|command| command["method"] == "Target.createBrowserContext")
                .count(),
            1,
            "the sibling must reserve the creator's context: {commands:?}"
        );
        assert!(
            commands.iter().any(|command| {
                command["method"] == "Target.closeTarget"
                    && command["params"]["targetId"] == "orphan-1"
            }),
            "the creator's uncertain target was not reclaimed: {commands:?}"
        );
        drop(second.await.unwrap());
    }

    #[tokio::test]
    async fn create_target_peer_disconnect_runs_lost_target_recovery() {
        let server = RecoveryServer::start(CreateTargetFailure::Disconnect).await;
        let client = CdpClient::connect_browser_with_policy(server.config(), None)
            .await
            .unwrap();
        let targets_before = target_snapshot(&client, "ctx-1").await.unwrap();

        let error = create_target_outcome(&client, "ctx-1", Some(&targets_before))
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Cancelled(_) | HermesError::Protocol(_)),
            "{error}"
        );

        let commands = server.commands().await;
        assert!(
            commands.iter().any(|command| {
                command["method"] == "Target.closeTarget"
                    && command["params"]["targetId"] == "orphan-1"
            }),
            "disconnect skipped lost-target recovery: {commands:?}"
        );
        assert!(server.state.targets.lock().await.is_empty());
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
