//! Named, session-scoped browser tab tracking and transport lifecycle.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::sync::RwLock;
use url::Url;

use crate::cdp::CDP_CLOSE_TIMEOUT;
use crate::{CdpTransport, DialogRegistry};

/// Smallest accepted viewport width or height.
pub const MIN_VIEWPORT_DIMENSION: u32 = 1;
/// Largest accepted viewport width or height.
pub const MAX_VIEWPORT_DIMENSION: u32 = 8_192;
/// Default idle lifetime for an untouched browser tab.
pub const DEFAULT_SESSION_IDLE_TTL: Duration = Duration::from_mins(30);
/// Default maximum number of simultaneously open sessions and tabs.
pub const DEFAULT_MAX_SESSIONS: usize = 64;
/// Default maximum number of active tabs within one session namespace.
pub const DEFAULT_MAX_TABS_PER_SESSION: usize = 8;
/// Default maximum number of URLs retained per tab.
pub const DEFAULT_MAX_URL_HISTORY: usize = 100;
/// Maximum UTF-8 byte length of one URL retained in navigation history.
pub const MAX_HISTORY_URL_BYTES: usize = 4_096;
/// Maximum UTF-8 byte length of stored titles and dialog text fields.
pub const MAX_SESSION_TEXT_BYTES: usize = 4_096;

/// Bounded browser or desktop viewport dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Viewport {
    /// Width in CSS pixels.
    pub width: u32,
    /// Height in CSS pixels.
    pub height: u32,
}

impl Viewport {
    /// Construct dimensions within the inclusive `1..=8192` bounds.
    pub fn new(width: u32, height: u32) -> HermesResult<Self> {
        if !(MIN_VIEWPORT_DIMENSION..=MAX_VIEWPORT_DIMENSION).contains(&width)
            || !(MIN_VIEWPORT_DIMENSION..=MAX_VIEWPORT_DIMENSION).contains(&height)
        {
            return Err(HermesError::Validation(format!(
                "viewport dimensions {width}x{height} exceed the supported 1..=8192 bounds"
            )));
        }
        Ok(Self { width, height })
    }

    /// Whether finite coordinates identify a pixel inside this viewport.
    #[must_use]
    pub fn contains(self, x: f64, y: f64) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= 0.0
            && y >= 0.0
            && x < f64::from(self.width)
            && y < f64::from(self.height)
    }
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            width: 1_280,
            height: 720,
        }
    }
}

/// Observable JavaScript dialog state for a browser tab.
///
/// Text fields are redacted and byte-bounded before they are stored, and the
/// same redaction is re-applied on serialization so credential shapes, URL
/// userinfo, query parameters, and fragments can never reach stored or
/// serialized session metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DialogState {
    /// Whether an alert, confirmation, prompt, or before-unload dialog is open.
    pub open: bool,
    /// CDP dialog kind when known.
    #[serde(serialize_with = "serialize_capped_text")]
    pub kind: Option<String>,
    /// Redacted dialog message when known.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub message: Option<String>,
    /// Redacted initial prompt value when known.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub default_prompt: Option<String>,
}

impl DialogState {
    /// Return this state with bounded, redacted observable text.
    fn sanitized(self) -> Self {
        Self {
            open: self.open,
            kind: self.kind.map(|kind| cap_session_text(&kind)),
            message: self.message.map(|message| redact_session_text(&message)),
            default_prompt: self
                .default_prompt
                .map(|prompt| redact_session_text(&prompt)),
        }
    }
}

/// Serializable information about one managed browser tab.
///
/// Stored history, title, and dialog text are sanitized on write and again on
/// serialization (see [`DialogState`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserSessionInfo {
    /// Owning agent session namespace.
    pub session_id: String,
    /// Caller-provided tab name within the namespace.
    pub tab: String,
    /// Bounded chronological navigation history with userinfo, query, and
    /// fragment stripped.
    #[serde(serialize_with = "serialize_history_urls")]
    pub url_history: Vec<String>,
    /// Most recently observed document title.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub last_title: Option<String>,
    /// Last known JavaScript dialog state.
    pub dialog: DialogState,
    /// Bounds used to validate coordinate actions.
    pub viewport: Viewport,
    /// Creation timestamp.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Most recent transport or metadata activity.
    #[serde(with = "time::serde::rfc3339")]
    pub last_activity: OffsetDateTime,
}

/// Administrative limits for [`BrowserSessionManager`].
#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    /// Maximum duration for which a tab may remain idle.
    pub idle_ttl: Duration,
    /// Viewport initially assigned to each new tab.
    pub viewport: Viewport,
    /// Maximum total open tabs across all namespaces.
    pub max_sessions: usize,
    /// Maximum active tabs within one session namespace.
    pub max_tabs_per_session: usize,
    /// Maximum URL entries retained per tab.
    pub max_url_history: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            idle_ttl: DEFAULT_SESSION_IDLE_TTL,
            viewport: Viewport::default(),
            max_sessions: DEFAULT_MAX_SESSIONS,
            max_tabs_per_session: DEFAULT_MAX_TABS_PER_SESSION,
            max_url_history: DEFAULT_MAX_URL_HISTORY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SessionKey {
    session_id: String,
    tab: String,
}

struct BrowserSession {
    info: BrowserSessionInfo,
    transport: Arc<dyn CdpTransport>,
    last_used: Instant,
}

impl BrowserSession {
    fn touch(&mut self) {
        self.last_used = Instant::now();
        self.info.last_activity = OffsetDateTime::now_utc();
    }

    fn info(&self) -> BrowserSessionInfo {
        self.info.clone()
    }
}

/// Thread-safe registry for browser tabs, URL history, and transport cleanup.
pub struct BrowserSessionManager {
    sessions: RwLock<BTreeMap<SessionKey, BrowserSession>>,
    config: SessionConfig,
    dialogs: StdMutex<Arc<DialogRegistry>>,
}

impl std::fmt::Debug for BrowserSessionManager {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserSessionManager")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Default for BrowserSessionManager {
    fn default() -> Self {
        Self {
            sessions: RwLock::new(BTreeMap::new()),
            dialogs: StdMutex::new(Arc::new(DialogRegistry::new())),
            config: SessionConfig::default(),
        }
    }
}

impl BrowserSessionManager {
    /// Construct a manager with default limits and a custom idle TTL.
    ///
    /// A zero TTL is clamped to one millisecond so sessions cannot become
    /// immortal or overflow duration arithmetic.
    #[must_use]
    pub fn new(idle_ttl: Duration) -> Self {
        Self::with_config(SessionConfig {
            idle_ttl: idle_ttl.max(Duration::from_millis(1)),
            ..SessionConfig::default()
        })
    }

    /// Construct a manager with explicit administrative limits.
    #[must_use]
    pub fn with_config(config: SessionConfig) -> Self {
        Self {
            sessions: RwLock::new(BTreeMap::new()),
            dialogs: StdMutex::new(Arc::new(DialogRegistry::new())),
            config: SessionConfig {
                idle_ttl: config.idle_ttl.max(Duration::from_millis(1)),
                max_sessions: config.max_sessions.max(1),
                max_tabs_per_session: config.max_tabs_per_session.max(1),
                max_url_history: config.max_url_history.max(1),
                ..config
            },
        }
    }

    pub(crate) fn dialog_registry(&self) -> Arc<DialogRegistry> {
        let dialogs = match self.dialogs.lock() {
            Ok(dialogs) => dialogs,
            Err(poisoned) => poisoned.into_inner(),
        };
        Arc::clone(&dialogs)
    }

    pub(crate) fn set_dialog_registry(&self, dialogs: Arc<DialogRegistry>) {
        let mut current = match self.dialogs.lock() {
            Ok(current) => current,
            Err(poisoned) => poisoned.into_inner(),
        };
        *current = dialogs;
    }

    fn remove_dialog_transport(&self, session_id: &str, transport: &Arc<dyn CdpTransport>) {
        self.dialog_registry()
            .remove_transport(session_id, transport);
    }

    /// Open a uniquely named tab with an injected real or mock transport.
    ///
    /// Tabs whose idle deadline has passed or whose transport has closed are
    /// swept before the capacity checks, so unavailable entries never consume
    /// global or per-session quota slots or collide with a re-opened tab name.
    ///
    /// When the open is rejected, the injected transport is rolled back and
    /// closed best-effort so a failed open can never leak a live connection.
    /// A transport that is already registered under another tab (for example
    /// a shared CDP client) is left untouched for its remaining users.
    pub async fn open_session(
        &self,
        session_id: &str,
        tab: &str,
        transport: Arc<dyn CdpTransport>,
    ) -> HermesResult<BrowserSessionInfo> {
        match self
            .insert_session(session_id, tab, Arc::clone(&transport))
            .await
        {
            Ok(info) => Ok(info),
            Err(error) => {
                let shared = self
                    .sessions
                    .read()
                    .await
                    .values()
                    .any(|session| Arc::ptr_eq(&session.transport, &transport));
                if !shared {
                    close_transport_best_effort(transport).await;
                }
                Err(error)
            }
        }
    }

    /// Insert one tab after sweeping expired entries and enforcing both the
    /// global and the per-namespace capacity limits.
    async fn insert_session(
        &self,
        session_id: &str,
        tab: &str,
        transport: Arc<dyn CdpTransport>,
    ) -> HermesResult<BrowserSessionInfo> {
        self.cleanup_expired().await?;
        validate_component(session_id, "session id")?;
        validate_component(tab, "tab name")?;
        let key = SessionKey {
            session_id: session_id.to_owned(),
            tab: tab.to_owned(),
        };
        let now = OffsetDateTime::now_utc();
        let info = BrowserSessionInfo {
            session_id: key.session_id.clone(),
            tab: key.tab.clone(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: self.config.viewport,
            created_at: now,
            last_activity: now,
        };
        let session = BrowserSession {
            info: info.clone(),
            transport,
            last_used: Instant::now(),
        };
        let mut sessions = self.sessions.write().await;
        if sessions.contains_key(&key) {
            return Err(HermesError::Validation(format!(
                "browser tab '{tab}' already exists in session '{session_id}'"
            )));
        }
        if sessions.len() >= self.config.max_sessions {
            return Err(HermesError::Validation(format!(
                "browser session limit of {} tabs has been reached",
                self.config.max_sessions
            )));
        }
        let session_tabs = sessions
            .keys()
            .filter(|existing| existing.session_id == session_id)
            .count();
        if session_tabs >= self.config.max_tabs_per_session {
            return Err(HermesError::Validation(format!(
                "browser session '{session_id}' tab limit of {} has been reached",
                self.config.max_tabs_per_session
            )));
        }
        sessions.insert(key, session);
        Ok(info)
    }

    /// Return a live transport and refresh the tab's idle deadline.
    ///
    /// The lookup, expiry check, eviction, and touch happen under one
    /// continuous write-lock acquisition, so a tab cannot be replaced between
    /// the check and the mutation.
    pub async fn transport(
        &self,
        session_id: &str,
        tab: &str,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        self.mutate_live_tab(session_id, tab, |session| Arc::clone(&session.transport))
            .await
    }

    /// Record a successful navigation and optionally update the document title.
    ///
    /// The URL is parsed and must use `http`, `https`, or exactly `about:blank`;
    /// userinfo credentials, query parameters, and fragments are stripped, and
    /// control characters are rejected. The title is redacted and bounded
    /// before either is stored.
    pub async fn record_navigation(
        &self,
        session_id: &str,
        tab: &str,
        url: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        let url = sanitize_history_url(url)?;
        let title = title.map(|title| redact_session_text(&title));
        self.update(session_id, tab, |session| {
            session.info.url_history.push(url);
            let overflow = session
                .info
                .url_history
                .len()
                .saturating_sub(self.config.max_url_history);
            if overflow > 0 {
                session.info.url_history.drain(..overflow);
            }
            session.info.last_title = title;
        })
        .await
    }

    /// Update the last observed title after redacting and bounding it.
    pub async fn set_title(
        &self,
        session_id: &str,
        tab: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        let title = title.map(|title| redact_session_text(&title));
        self.update(session_id, tab, |session| {
            session.info.last_title = title;
        })
        .await
    }

    /// Replace the observable dialog state after bounding its text fields.
    pub async fn set_dialog(
        &self,
        session_id: &str,
        tab: &str,
        dialog: DialogState,
    ) -> HermesResult<()> {
        let dialog = dialog.sanitized();
        self.update(session_id, tab, |session| {
            session.info.dialog = dialog;
        })
        .await
    }

    /// Replace the viewport used for subsequent coordinate validation.
    pub async fn set_viewport(
        &self,
        session_id: &str,
        tab: &str,
        viewport: Viewport,
    ) -> HermesResult<()> {
        Viewport::new(viewport.width, viewport.height)?;
        self.update(session_id, tab, |session| {
            session.info.viewport = viewport;
        })
        .await
    }

    /// Retrieve one tab's metadata without exposing its transport.
    ///
    /// The idle touch and the metadata clone happen under one continuous
    /// write-lock acquisition.
    pub async fn info(&self, session_id: &str, tab: &str) -> HermesResult<BrowserSessionInfo> {
        self.mutate_live_tab(session_id, tab, |session| session.info())
            .await
    }

    /// List live metadata for exactly one session namespace in deterministic
    /// order.
    ///
    /// The namespace must be named explicitly: the manager never enumerates
    /// tabs across namespaces, so one agent session can never observe another
    /// namespace's URL history, titles, or dialog state.
    pub async fn list_sessions(&self, session_id: &str) -> Vec<BrowserSessionInfo> {
        self.sweep_unavailable().await;
        self.sessions
            .read()
            .await
            .values()
            .filter(|session| session.info.session_id == session_id)
            .map(BrowserSession::info)
            .collect()
    }

    /// Return every live transport in one session namespace in tab-name order.
    ///
    /// The returned clones let dialog supervision drain CDP events and route a
    /// response through the exact target that reported the dialog without
    /// exposing session metadata mutation.
    pub async fn transports_for_session(&self, session_id: &str) -> Vec<Arc<dyn CdpTransport>> {
        self.sweep_unavailable().await;
        self.sessions
            .read()
            .await
            .iter()
            .filter(|(key, _)| key.session_id == session_id)
            .map(|(_, session)| Arc::clone(&session.transport))
            .collect()
    }

    /// Close and remove one tab, returning whether it existed.
    ///
    /// Queued dialogs for the namespace are cleared when this was the last
    /// open tab of the session.
    pub async fn close_session(&self, session_id: &str, tab: &str) -> HermesResult<bool> {
        let removed = {
            let mut sessions = self.sessions.write().await;
            let removed = sessions.remove(&key(session_id, tab));
            if removed.is_some() {
                self.clear_namespace_dialogs_if_empty(&sessions, session_id);
            }
            removed
        };
        match removed {
            Some(session) => {
                self.remove_dialog_transport(session_id, &session.transport);
                close_transport_checked(session.transport).await?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Remove expired or closed tabs and close their transports concurrently
    /// with a bounded timeout, logging and ignoring individual close failures
    /// so one hung transport cannot stall or fail unrelated callers.
    ///
    /// Queued dialogs are cleared for every namespace whose last tab was
    /// removed here.
    pub async fn cleanup_expired(&self) -> HermesResult<usize> {
        Ok(self.sweep_unavailable().await)
    }

    async fn sweep_unavailable(&self) -> usize {
        let unavailable = {
            let mut sessions = self.sessions.write().await;
            let keys = sessions
                .iter()
                .filter(|(_, session)| self.is_expired(session) || session.transport.is_closed())
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>();
            let unavailable = keys
                .iter()
                .filter_map(|key| sessions.remove(key))
                .collect::<Vec<_>>();
            let affected = unavailable
                .iter()
                .map(|session| session.info.session_id.clone())
                .collect::<BTreeSet<_>>();
            for session_id in affected {
                self.clear_namespace_dialogs_if_empty(&sessions, &session_id);
            }
            unavailable
        };
        let count = unavailable.len();
        for session in &unavailable {
            self.remove_dialog_transport(&session.info.session_id, &session.transport);
        }
        if count > 0 {
            join_all(
                unavailable
                    .into_iter()
                    .map(|session| close_transport_best_effort(session.transport)),
            )
            .await;
        }
        count
    }

    /// Close every managed transport and clear all metadata and queued dialogs.
    pub async fn close_all(&self) -> HermesResult<usize> {
        let removed = {
            let mut sessions = self.sessions.write().await;
            std::mem::take(&mut *sessions)
                .into_values()
                .map(|session| (session.info.session_id, session.transport))
                .collect::<Vec<_>>()
        };
        let count = removed.len();
        let dialogs = self.dialog_registry();
        for (session_id, transport) in &removed {
            dialogs.remove_transport(session_id, transport);
            dialogs.clear(session_id);
        }
        close_transports(removed.into_iter().map(|(_, transport)| transport)).await?;
        Ok(count)
    }

    /// Return the current number of live, unexpired managed tabs.
    pub async fn session_count(&self) -> usize {
        self.sweep_unavailable().await;
        self.sessions.read().await.len()
    }

    /// Update a live tab. Idle-expired and closed tabs are removed and their
    /// transports closed instead of being resurrected by a touch, mirroring
    /// [`BrowserSessionManager::transport`].
    async fn update<F>(&self, session_id: &str, tab: &str, update: F) -> HermesResult<()>
    where
        F: FnOnce(&mut BrowserSession),
    {
        self.mutate_live_tab(session_id, tab, update).await
    }

    /// Apply `mutate` to one live tab under a single continuous write-lock
    /// acquisition.
    ///
    /// The lookup, expiry/closed check, eviction, touch, and mutation all
    /// happen while the same lock is held, eliminating the split-lock TOCTOU
    /// window in which a tab could be closed, expired, or replaced between
    /// the availability check and the state update. Evicted transports are
    /// closed and their dialog state dropped only after the lock is released,
    /// and queued dialogs for the namespace are cleared when the eviction
    /// removed the session's last tab. An unavailable or missing tab always
    /// fails with [`HermesError::NotFound`].
    async fn mutate_live_tab<T>(
        &self,
        session_id: &str,
        tab: &str,
        mutate: impl FnOnce(&mut BrowserSession) -> T,
    ) -> HermesResult<T> {
        let key = key(session_id, tab);
        let (evicted, reason) = {
            let mut sessions = self.sessions.write().await;
            let reason = sessions
                .get(&key)
                .and_then(|session| tab_unavailable_reason(session, self.config.idle_ttl));
            let Some(reason) = reason else {
                return match sessions.get_mut(&key) {
                    Some(session) => {
                        session.touch();
                        Ok(mutate(session))
                    }
                    None => Err(Self::not_found(session_id, tab)),
                };
            };
            let removed = sessions.remove(&key);
            self.clear_namespace_dialogs_if_empty(&sessions, session_id);
            match removed {
                Some(session) => (session, reason),
                None => return Err(Self::not_found(session_id, tab)),
            }
        };
        self.remove_dialog_transport(session_id, &evicted.transport);
        close_transport_best_effort(evicted.transport).await;
        Err(HermesError::NotFound(format!(
            "browser tab '{tab}' {reason} in session '{session_id}'"
        )))
    }

    /// Clear queued dialogs for `session_id` when the namespace no longer has
    /// any managed tabs, so dialog state cannot outlive every tab that could
    /// report or resolve it.
    ///
    /// Must be called while the sessions write lock is held so a concurrently
    /// re-opened tab cannot race the decision.
    fn clear_namespace_dialogs_if_empty(
        &self,
        sessions: &BTreeMap<SessionKey, BrowserSession>,
        session_id: &str,
    ) {
        if !sessions
            .keys()
            .any(|existing| existing.session_id == session_id)
        {
            self.dialog_registry().clear(session_id);
        }
    }

    fn is_expired(&self, session: &BrowserSession) -> bool {
        session.last_used.elapsed() >= self.config.idle_ttl
    }

    fn not_found(session_id: &str, tab: &str) -> HermesError {
        HermesError::NotFound(format!(
            "browser tab '{tab}' does not exist in session '{session_id}'"
        ))
    }
}

async fn close_transport_checked(transport: Arc<dyn CdpTransport>) -> HermesResult<()> {
    tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close())
        .await
        .map_err(|_| HermesError::Timeout("browser transport close".to_owned()))?
}

async fn close_transport_best_effort(transport: Arc<dyn CdpTransport>) {
    if let Err(error) = close_transport_checked(transport).await {
        tracing::warn!(%error, "failed to close unavailable browser transport");
    }
}

async fn close_transports<I>(transports: I) -> HermesResult<()>
where
    I: IntoIterator<Item = Arc<dyn CdpTransport>>,
{
    let results = join_all(transports.into_iter().map(close_transport_checked)).await;
    let mut first_error = None;
    for result in results {
        if let Err(error) = result
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

fn key(session_id: &str, tab: &str) -> SessionKey {
    SessionKey {
        session_id: session_id.to_owned(),
        tab: tab.to_owned(),
    }
}

/// Why a looked-up tab is unavailable and must be evicted instead of touched.
fn tab_unavailable_reason(session: &BrowserSession, idle_ttl: Duration) -> Option<&'static str> {
    if session.last_used.elapsed() >= idle_ttl {
        Some("expired")
    } else if session.transport.is_closed() {
        Some("is closed")
    } else {
        None
    }
}

/// Validate and sanitize one URL before it is recorded in navigation history.
///
/// The URL is parsed properly and must use the `http`/`https` scheme (or be
/// exactly `about:blank`); `javascript:`, `file:`, `data:`, and every other
/// scheme is rejected, as are control characters and unparseable input.
/// Userinfo credentials, query parameters, and fragments are stripped so
/// page-embedded tokens can never reach stored metadata, and the result is
/// truncated to [`MAX_HISTORY_URL_BYTES`] on a UTF-8 character boundary.
fn sanitize_history_url(url: &str) -> HermesResult<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "browser history URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "browser history URL contains control characters".to_owned(),
        ));
    }
    let mut parsed = Url::parse(trimmed).map_err(|error| {
        HermesError::Validation(format!("browser history URL is not parseable: {error}"))
    })?;
    match parsed.scheme() {
        "http" | "https" => {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
        }
        "about" => {
            if parsed.as_str() != "about:blank" {
                return Err(HermesError::Validation(
                    "browser history URLs accept only about:blank".to_owned(),
                ));
            }
        }
        scheme => {
            return Err(HermesError::Validation(format!(
                "browser history URL scheme '{scheme}' is not http, https, or about:blank"
            )));
        }
    }
    let redacted = Redactor::redact_text(parsed.as_str(), None);
    Ok(truncate_utf8_bounded(&redacted, MAX_HISTORY_URL_BYTES).to_owned())
}

/// Strip userinfo credentials, query parameters, and fragments from an
/// `http`/`https` URL or from every embedded `http`/`https` URL in prose.
///
/// The embedded scan is a bounded, linear pass over the input bytes. Malformed
/// embedded URLs that fail [`Url::parse`] still lose their userinfo, query, and
/// fragment so secrets cannot survive inside damaged URL tokens.
fn strip_url_sensitive_parts(text: &str) -> String {
    if let Ok(mut parsed) = Url::parse(text)
        && matches!(parsed.scheme(), "http" | "https")
    {
        strip_parsed_url_sensitive_parts(&mut parsed);
        return parsed.as_str().to_owned();
    }

    let bytes = text.as_bytes();
    let mut output = String::with_capacity(bytes.len());
    let mut cursor = 0;
    let mut index = 0;

    while index < bytes.len() {
        let Some(remaining) = bytes.get(index..) else {
            break;
        };
        let Some(prefix_len) = http_scheme_prefix_len(remaining) else {
            index += 1;
            continue;
        };

        let mut token_end = embedded_url_token_end(text, index);
        if let Some(extended_end) =
            malformed_url_continuation_end(text, index, token_end, prefix_len)
        {
            token_end = extended_end;
        }

        output.push_str(text.get(cursor..index).unwrap_or(""));
        let token = text.get(index..token_end).unwrap_or("");
        let (url_part, trailing) = trim_url_trailing_punctuation(token);
        output.push_str(&strip_url_token(url_part));
        output.push_str(trailing);
        cursor = token_end;
        index = token_end;
    }

    output.push_str(text.get(cursor..).unwrap_or(""));
    output
}

fn strip_parsed_url_sensitive_parts(parsed: &mut Url) {
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    parsed.set_query(None);
    parsed.set_fragment(None);
}

/// Length of a case-insensitive `http://` or `https://` prefix.
fn http_scheme_prefix_len(bytes: &[u8]) -> Option<usize> {
    if bytes
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"https://"))
    {
        Some(8)
    } else if bytes
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"http://"))
    {
        Some(7)
    } else {
        None
    }
}

/// Whether a character terminates an embedded URL token.
fn is_url_token_delimiter(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '<' | '>' | '`')
}

/// Whether `candidate` is the closing delimiter matching `opening`.
fn closes_url_token_delimiter(opening: char, candidate: char) -> bool {
    matches!(
        (opening, candidate),
        ('"', '"') | ('\'', '\'') | ('`', '`') | ('<', '>')
    )
}

/// End of an embedded URL token, stopping at whitespace or a delimiter.
fn embedded_url_token_end(text: &str, start: usize) -> usize {
    let Some(rest) = text.get(start..) else {
        return text.len();
    };
    for (offset, ch) in rest.char_indices() {
        if ch.is_whitespace() || is_url_token_delimiter(ch) {
            return start + offset;
        }
    }
    text.len()
}

/// Whether a token is only `http(s)://` plus an authority with no path, query,
/// or fragment, so a whitespace-split malformed authority may continue in the
/// next token.
fn is_bare_http_authority(token: &str, prefix_len: usize) -> bool {
    let Some(rest) = token.get(prefix_len..) else {
        return false;
    };
    !rest.is_empty() && !rest.bytes().any(|byte| matches!(byte, b'/' | b'?' | b'#'))
}

/// Extend a whitespace- or delimiter-split malformed URL token when the
/// following token looks like a host/port/path continuation carrying query or
/// fragment data.
fn malformed_url_continuation_end(
    text: &str,
    token_start: usize,
    token_end: usize,
    prefix_len: usize,
) -> Option<usize> {
    let token = text.get(token_start..token_end)?;
    if !is_bare_http_authority(token, prefix_len) {
        return None;
    }
    let preceding = text
        .get(..token_start)
        .and_then(|prefix| prefix.chars().next_back());
    let mut continuation_start = token_end;
    while let Some(ch) = text
        .get(continuation_start..)
        .and_then(|rest| rest.chars().next())
    {
        if ch.is_whitespace() {
            continuation_start += ch.len_utf8();
        } else if is_url_token_delimiter(ch) {
            if preceding.is_some_and(|opening| closes_url_token_delimiter(opening, ch)) {
                return None;
            }
            continuation_start += ch.len_utf8();
        } else {
            break;
        }
    }
    if continuation_start == token_end {
        return None;
    }
    let continuation_end = embedded_url_token_end(text, continuation_start);
    if continuation_end == continuation_start {
        return None;
    }
    let continuation = text.get(continuation_start..continuation_end)?;
    looks_like_malformed_url_continuation(continuation).then_some(continuation_end)
}

/// Whether a whitespace- or delimiter-split token continues a preceding bare
/// `http(s)://` authority that lost its host, path, query, or fragment.
///
/// A leading `@` marks userinfo split from its host and always continues into
/// a host-like authority: both `@localhost` and `@localhost?code=...` rejoin
/// the damaged URL so the userinfo, query, and fragment are stripped with it.
/// Without the `@`, the token must look unambiguously host-like: a bracketed
/// host literal, a dotted or `host:port` authority, or a single-label host
/// carrying a path with query or fragment markers, or a query or fragment with
/// content (`host?code=abc`, `host#frag`). A trailing prose question mark with
/// nothing after it (`why?`) never joins.
fn looks_like_malformed_url_continuation(token: &str) -> bool {
    let (has_at_prefix, body) = match token.strip_prefix('@') {
        Some(body) => (true, body),
        None => (false, token),
    };
    let Some(&first) = body.as_bytes().first() else {
        return false;
    };
    if !(first.is_ascii_alphanumeric() || first == b'[') {
        return false;
    }
    if !has_at_prefix && http_scheme_prefix_len(body.as_bytes()).is_some() {
        return false;
    }
    let segment_end = body.find(['/', '?', '#']);
    let authority = body.get(..segment_end.unwrap_or(body.len())).unwrap_or("");
    if has_at_prefix {
        return !authority.is_empty();
    }
    if segment_end.is_none() {
        return false;
    }
    if first == b'[' || authority.contains('.') {
        return true;
    }
    if authority
        .rsplit_once(':')
        .is_some_and(|(_, port)| !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return true;
    }
    (token.contains('/') && (token.contains('?') || token.contains('#')))
        || token
            .find(['?', '#'])
            .is_some_and(|delim| token.get(delim + 1..).is_some_and(|rest| !rest.is_empty()))
}

/// Split trailing sentence/enclosing punctuation from a URL token while keeping
/// closing brackets that balance an opening bracket inside the token.
fn trim_url_trailing_punctuation(token: &str) -> (&str, &str) {
    let bytes = token.as_bytes();
    let mut paren_open = 0_usize;
    let mut paren_close = 0_usize;
    let mut bracket_open = 0_usize;
    let mut bracket_close = 0_usize;
    let mut brace_open = 0_usize;
    let mut brace_close = 0_usize;
    for &byte in bytes {
        match byte {
            b'(' => paren_open += 1,
            b')' => paren_close += 1,
            b'[' => bracket_open += 1,
            b']' => bracket_close += 1,
            b'{' => brace_open += 1,
            b'}' => brace_close += 1,
            _ => {}
        }
    }

    let mut end = bytes.len();
    while let Some(byte) = end
        .checked_sub(1)
        .and_then(|index| bytes.get(index))
        .copied()
    {
        match byte {
            b'.' | b',' | b';' | b':' | b'!' | b'?' => end -= 1,
            b')' if paren_close > paren_open => {
                paren_close -= 1;
                end -= 1;
            }
            b']' if bracket_close > bracket_open => {
                bracket_close -= 1;
                end -= 1;
            }
            b'}' if brace_close > brace_open => {
                brace_close -= 1;
                end -= 1;
            }
            _ => break,
        }
    }

    match (token.get(..end), token.get(end..)) {
        (Some(url), Some(trailing)) => (url, trailing),
        _ => (token, ""),
    }
}

fn strip_url_token(url: &str) -> String {
    let Ok(mut parsed) = Url::parse(url) else {
        return strip_malformed_url_token(url);
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return strip_malformed_url_token(url);
    }
    strip_parsed_url_sensitive_parts(&mut parsed);
    parsed.as_str().to_owned()
}

/// Fail-closed sanitization for an embedded `http(s)://` token that does not
/// parse, stripping authority userinfo and truncating at the first query or
/// fragment delimiter.
fn strip_malformed_url_token(url: &str) -> String {
    let Some(prefix_len) = http_scheme_prefix_len(url.as_bytes()) else {
        return url.to_owned();
    };
    let Some(scheme) = url.get(..prefix_len) else {
        return url.to_owned();
    };
    let Some(rest) = url.get(prefix_len..) else {
        return url.to_owned();
    };
    let cut = rest.find(['?', '#']).unwrap_or(rest.len());
    let before_query = rest.get(..cut).unwrap_or(rest);
    let authority_end = before_query.find('/').unwrap_or(before_query.len());
    let authority = before_query.get(..authority_end).unwrap_or("");
    let without_userinfo = authority
        .rfind('@')
        .and_then(|at| before_query.get(at + 1..))
        .unwrap_or(before_query);
    let mut stripped = String::with_capacity(prefix_len + without_userinfo.len());
    stripped.push_str(scheme);
    stripped.push_str(without_userinfo);
    stripped
}

/// Redact credential shapes and embedded URL userinfo, queries, and fragments
/// from text stored in session metadata, bounded to
/// [`MAX_SESSION_TEXT_BYTES`].
fn redact_session_text(text: &str) -> String {
    let stripped = strip_url_sensitive_parts(text);
    let redacted = Redactor::redact_text(&stripped, None);
    truncate_utf8_bounded(&redacted, MAX_SESSION_TEXT_BYTES).to_owned()
}

/// Bound text to [`MAX_SESSION_TEXT_BYTES`] on a UTF-8 character boundary.
fn cap_session_text(text: &str) -> String {
    truncate_utf8_bounded(text, MAX_SESSION_TEXT_BYTES).to_owned()
}

/// Truncate to at most `maximum` bytes without splitting a UTF-8 character.
fn truncate_utf8_bounded(text: &str, maximum: usize) -> &str {
    if text.len() <= maximum {
        return text;
    }
    let mut end = maximum;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn serialize_history_urls<S>(urls: &[String], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.collect_seq(urls.iter().map(|url| {
        let stripped = strip_url_sensitive_parts(url);
        let redacted = Redactor::redact_text(&stripped, None);
        truncate_utf8_bounded(&redacted, MAX_HISTORY_URL_BYTES).to_owned()
    }))
}

#[allow(clippy::ref_option)]
fn serialize_redacted_text<S>(value: &Option<String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(text) => serializer.serialize_some(&redact_session_text(text)),
        None => serializer.serialize_none(),
    }
}

#[allow(clippy::ref_option)]
fn serialize_capped_text<S>(value: &Option<String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(text) => serializer.serialize_some(&cap_session_text(text)),
        None => serializer.serialize_none(),
    }
}

fn validate_component(value: &str, name: &str) -> HermesResult<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(HermesError::Validation(format!(
            "browser {name} must contain 1..=128 ASCII alphanumeric, '.', '_' or '-' characters"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use serde_json::{Value, json};

    use super::*;
    use hermes_core::HermesResult;

    #[derive(Default)]
    struct CountingTransport {
        closes: AtomicUsize,
    }

    impl CountingTransport {
        fn close_count(&self) -> usize {
            self.closes.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl CdpTransport for CountingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn per_session_tab_quota_leaves_capacity_for_other_sessions() {
        let sessions = BrowserSessionManager::default();
        for index in 0..DEFAULT_MAX_TABS_PER_SESSION {
            sessions
                .open_session(
                    "one",
                    &format!("tab-{index}"),
                    Arc::new(CountingTransport::default()),
                )
                .await
                .unwrap();
        }

        let error = sessions
            .open_session("one", "overflow", Arc::new(CountingTransport::default()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("tab limit of 8"), "{error}");

        sessions
            .set_title("one", "tab-0", Some("updated".to_owned()))
            .await
            .unwrap();
        sessions
            .open_session("two", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        assert_eq!(
            sessions.session_count().await,
            DEFAULT_MAX_TABS_PER_SESSION + 1
        );
        assert_eq!(
            sessions
                .info("one", "tab-0")
                .await
                .unwrap()
                .last_title
                .as_deref(),
            Some("updated")
        );
    }

    #[tokio::test]
    async fn history_urls_are_parsed_scheme_checked_and_stripped() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        // Userinfo, query parameters, and fragments are stripped before storage.
        sessions
            .record_navigation(
                "one",
                "main",
                "https://alice:top_secret_pw@example.test/private/path?token=tok_leak_99#frag",
                None,
            )
            .await
            .unwrap();
        sessions
            .record_navigation("one", "main", "about:blank", None)
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.url_history,
            ["https://example.test/private/path", "about:blank"]
        );

        // Dangerous schemes, control characters, and unparseable input are rejected.
        for rejected in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,hello",
            "chrome://settings",
            "about:config",
            "https://example.test/\0",
            "https://example.test/o\u{85}k",
            "   ",
            "not a url at all",
        ] {
            let error = sessions
                .record_navigation("one", "main", rejected, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{rejected}: {error}"
            );
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(info.url_history.len(), 2, "{:?}", info.url_history);
    }

    #[tokio::test]
    async fn history_urls_truncate_at_utf8_boundaries() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        let url = format!("https://example.test/{}", "é".repeat(MAX_HISTORY_URL_BYTES));
        sessions
            .record_navigation("one", "main", &url, None)
            .await
            .unwrap();

        let info = sessions.info("one", "main").await.unwrap();
        let recorded = info.url_history.first().unwrap();
        assert!(url.len() > MAX_HISTORY_URL_BYTES);
        assert!(recorded.len() <= MAX_HISTORY_URL_BYTES);
        assert!(recorded.starts_with("https://example.test/"));
        assert!(recorded.is_char_boundary(recorded.len()));
        // Also verify direct UTF-8 boundary truncation on raw multibyte strings.
        let multibyte = format!("https://example.test/{}", "é".repeat(MAX_HISTORY_URL_BYTES));
        let truncated = truncate_utf8_bounded(&multibyte, MAX_HISTORY_URL_BYTES);
        assert!(truncated.len() <= MAX_HISTORY_URL_BYTES);
        assert!(truncated.len() >= MAX_HISTORY_URL_BYTES - 1);
        assert!(truncated.ends_with('é'));
    }

    #[tokio::test]
    async fn titles_and_dialog_text_are_redacted_capped_and_re_redacted_on_serialization() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        // A title that is a bare URL loses its userinfo, query, and fragment.
        sessions
            .set_title(
                "one",
                "main",
                Some(
                    "https://alice:top_secret_pw@example.test/private?token=tok_leak_99#f"
                        .to_owned(),
                ),
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.last_title.as_deref(),
            Some("https://example.test/private")
        );

        // Mixed-text titles have credential shapes redacted.
        sessions
            .set_title(
                "one",
                "main",
                Some("Signed in with password=hunter2secret and sk-abcdefghijklmnop".to_owned()),
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        let stored_title = info.last_title.as_deref().unwrap();
        assert!(!stored_title.contains("hunter2secret"), "{stored_title}");
        assert!(
            !stored_title.contains("sk-abcdefghijklmnop"),
            "{stored_title}"
        );
        assert!(stored_title.contains("[REDACTED]"), "{stored_title}");

        // Titles, dialog messages, and default prompts are capped at 4_096 bytes.
        sessions
            .set_title("one", "main", Some("x".repeat(MAX_SESSION_TEXT_BYTES * 2)))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("k".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                    message: Some("m".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                    default_prompt: Some("p".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                },
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert!(
            info.last_title
                .as_deref()
                .is_some_and(|title| title.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .kind
                .as_deref()
                .is_some_and(|kind| kind.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .message
                .as_deref()
                .is_some_and(|message| message.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .default_prompt
                .as_deref()
                .is_some_and(|prompt| prompt.len() <= MAX_SESSION_TEXT_BYTES)
        );

        // Serialization re-applies the redaction even for hand-built values.
        let mut crafted = info.clone();
        crafted.last_title = Some("https://user:secret@example.test/?token=1#f".to_owned());
        crafted.url_history = vec!["https://user:secret@example.test/path?token=2#frag".to_owned()];
        crafted.dialog = DialogState {
            open: true,
            kind: Some("k".repeat(MAX_SESSION_TEXT_BYTES * 2)),
            message: Some("password=hunter2secret".to_owned()),
            default_prompt: None,
        };
        let serialized = serde_json::to_value(&crafted).unwrap();
        let rendered = serialized.to_string();
        assert!(!rendered.contains("secret"), "{rendered}");
        assert!(!rendered.contains("token=1"), "{rendered}");
        assert!(!rendered.contains("token=2"), "{rendered}");
        assert!(!rendered.contains("hunter2secret"), "{rendered}");
        assert!(rendered.contains("https://example.test/path"), "{rendered}");
        let dialog_kind = serialized["dialog"]["kind"].as_str().unwrap();
        assert!(dialog_kind.len() <= MAX_SESSION_TEXT_BYTES);
    }

    #[tokio::test]
    async fn embedded_url_secrets_are_stripped_from_titles_dialogs_and_serialized_info() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        let raw =
            "Continue at https://alice:s3cr3t@example.invalid/cb?code=one-time-secret#fragment";
        let expected = "Continue at https://example.invalid/cb";

        sessions
            .set_title("one", "main", Some(raw.to_owned()))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("alert".to_owned()),
                    message: Some(raw.to_owned()),
                    default_prompt: Some(raw.to_owned()),
                },
            )
            .await
            .unwrap();

        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(info.last_title.as_deref(), Some(expected));
        assert_eq!(info.dialog.message.as_deref(), Some(expected));
        assert_eq!(info.dialog.default_prompt.as_deref(), Some(expected));

        // Serialization re-sanitizes each field even for hand-built values.
        let mut crafted = info.clone();
        crafted.last_title = Some(raw.to_owned());
        crafted.dialog.message = Some(raw.to_owned());
        crafted.dialog.default_prompt = Some(raw.to_owned());
        let serialized = serde_json::to_value(&crafted).unwrap();
        let rendered = serialized.to_string();
        for secret in ["alice", "s3cr3t", "code=one-time-secret", "#fragment"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
        assert_eq!(serialized["last_title"].as_str(), Some(expected));
        assert_eq!(serialized["dialog"]["message"].as_str(), Some(expected));
        assert_eq!(
            serialized["dialog"]["default_prompt"].as_str(),
            Some(expected)
        );
    }

    #[test]
    fn embedded_urls_are_stripped_across_mixed_case_punctuation_and_multiple_occurrences() {
        assert_eq!(
            strip_url_sensitive_parts(
                "multiple URLs: http://a:b@one.test/p?q=1 and https://c:d@two.test/x#frag"
            ),
            "multiple URLs: http://one.test/p and https://two.test/x"
        );
        assert_eq!(
            strip_url_sensitive_parts("(see HTTPS://user:pass@example.test/path?token=abc#sec.)"),
            "(see https://example.test/path.)"
        );
        assert_eq!(
            strip_url_sensitive_parts("\"HTTPS://user:pass@example.test/path?token=abc#sec\"."),
            "\"https://example.test/path\"."
        );
        assert_eq!(
            strip_url_sensitive_parts(
                "balanced https://u:p@example.test/foo_(bar)?token=abc#frag and <http://x:y@other.test/z?q=1>!"
            ),
            "balanced https://example.test/foo_(bar) and <http://other.test/z>!"
        );
        assert_eq!(
            strip_url_sensitive_parts("Plain title: what? alice@example.test"),
            "Plain title: what? alice@example.test"
        );
    }

    #[test]
    fn enclosed_urls_preserve_matching_delimiters() {
        assert_eq!(
            strip_url_sensitive_parts("\"https://alice:pw@example.test/p?q=1\" next"),
            "\"https://example.test/p\" next"
        );
        assert_eq!(
            strip_url_sensitive_parts("<https://alice:pw@example.test/p?q=1>"),
            "<https://example.test/p>"
        );
        assert_eq!(
            strip_url_sensitive_parts("\"https://example.test\""),
            "\"https://example.test/\""
        );
        assert_eq!(
            strip_url_sensitive_parts("<https://example.test>"),
            "<https://example.test/>"
        );
        assert_eq!(
            strip_url_sensitive_parts("'https://example.test'"),
            "'https://example.test/'"
        );
        assert_eq!(
            strip_url_sensitive_parts("`https://example.test`"),
            "`https://example.test/`"
        );
    }

    #[test]
    fn malformed_embedded_http_urls_fail_closed_without_leaking_secrets() {
        let malformed_space =
            "Malformed https://alice:s3cr3t@bad host:99999/cb?code=one-time-secret#frag tail";
        assert_eq!(
            strip_url_sensitive_parts(malformed_space),
            "Malformed https://bad host:99999/cb tail"
        );
        assert_eq!(
            strip_url_sensitive_parts(
                "https://alice:s3cr3t@bad host:99999/cb?code=one-time-secret#frag"
            ),
            "https://bad host:99999/cb"
        );
        for malformed in [
            malformed_space,
            "Malformed https://alice:s3cr3t@bad.test:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@[::1/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad/path?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\r\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\u{00a0}host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\"host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@host.example/cb?code=one-time-secret#frag tail",
        ] {
            let stripped = strip_url_sensitive_parts(malformed);
            for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                assert!(!stripped.contains(secret), "{secret} leaked in {stripped}");
            }
            assert!(stripped.contains("Malformed https://"), "{stripped}");
            assert!(stripped.ends_with(" tail"), "{stripped}");
        }
    }

    #[tokio::test]
    async fn split_malformed_url_continuations_are_scrubbed_in_session_fields() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        for raw in [
            // Whitespace (LF, CRLF, NBSP) and stray quotes, angle brackets, and
            // backticks split the userinfo from its authority.
            "Malformed https://alice:s3cr3t@bad\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\r\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\u{00a0}host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\"host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad'host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad<host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad>host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad`host:99999/cb?code=one-time-secret#frag tail",
            // Split userinfo rejoins dotted and single-label hosts alike, with
            // or without a path, query, or fragment.
            "Malformed https://alice:s3cr3t\n@host.example/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@localhost?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@localhost tail",
            // A single-label host without an `@` still continues when it
            // carries a query or fragment without a slash.
            "Malformed https://alice:s3cr3t@bad\nhost?code=one-time-secret#frag tail",
        ] {
            sessions
                .set_title("one", "main", Some(raw.to_owned()))
                .await
                .unwrap();
            sessions
                .set_dialog(
                    "one",
                    "main",
                    DialogState {
                        open: true,
                        kind: Some("alert".to_owned()),
                        message: Some(raw.to_owned()),
                        default_prompt: Some(raw.to_owned()),
                    },
                )
                .await
                .unwrap();

            let info = sessions.info("one", "main").await.unwrap();
            for value in [
                info.last_title.as_deref().unwrap(),
                info.dialog.message.as_deref().unwrap(),
                info.dialog.default_prompt.as_deref().unwrap(),
            ] {
                for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                    assert!(!value.contains(secret), "{secret} leaked in {value:?}");
                }
                assert!(value.starts_with("Malformed "), "{value:?}");
                assert!(value.ends_with(" tail"), "{value:?}");
            }

            let mut crafted = info.clone();
            crafted.last_title = Some(raw.to_owned());
            crafted.dialog.kind = Some("alert".to_owned());
            crafted.dialog.message = Some(raw.to_owned());
            crafted.dialog.default_prompt = Some(raw.to_owned());
            let serialized = serde_json::to_value(&crafted).unwrap();
            for value in [
                serialized["last_title"].as_str().unwrap(),
                serialized["dialog"]["message"].as_str().unwrap(),
                serialized["dialog"]["default_prompt"].as_str().unwrap(),
            ] {
                for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                    assert!(!value.contains(secret), "{secret} leaked in {value:?}");
                }
                assert!(value.starts_with("Malformed "), "{value:?}");
                assert!(value.ends_with(" tail"), "{value:?}");
            }
        }

        // A bare valid URL followed by an ordinary prose question keeps the
        // question intact: the trailing `?` with nothing after it never looks
        // like a continuation.
        let prose = "See https://example.test why?";
        sessions
            .set_title("one", "main", Some(prose.to_owned()))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("alert".to_owned()),
                    message: Some(prose.to_owned()),
                    default_prompt: Some(prose.to_owned()),
                },
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        let expected = "See https://example.test/ why?";
        for value in [
            info.last_title.as_deref().unwrap(),
            info.dialog.message.as_deref().unwrap(),
            info.dialog.default_prompt.as_deref().unwrap(),
        ] {
            assert_eq!(value, expected);
        }

        let mut crafted = info.clone();
        crafted.last_title = Some(prose.to_owned());
        crafted.dialog.message = Some(prose.to_owned());
        crafted.dialog.default_prompt = Some(prose.to_owned());
        let serialized = serde_json::to_value(&crafted).unwrap();
        for value in [
            serialized["last_title"].as_str().unwrap(),
            serialized["dialog"]["message"].as_str().unwrap(),
            serialized["dialog"]["default_prompt"].as_str().unwrap(),
        ] {
            assert_eq!(value, expected);
        }
    }

    #[tokio::test]
    async fn list_sessions_never_enumerates_across_namespaces() {
        let sessions = BrowserSessionManager::default();
        for (namespace, tab) in [("one", "main"), ("one", "extra"), ("two", "main")] {
            sessions
                .open_session(namespace, tab, Arc::new(CountingTransport::default()))
                .await
                .unwrap();
        }
        let listed = sessions.list_sessions("one").await;
        assert_eq!(listed.len(), 2);
        assert!(listed.iter().all(|info| info.session_id == "one"));
        let two = sessions.list_sessions("two").await;
        assert_eq!(two.len(), 1);
        assert_eq!(two[0].session_id, "two");
        assert!(
            sessions.list_sessions("missing").await.is_empty(),
            "unknown namespaces list nothing"
        );
    }

    #[tokio::test]
    async fn expired_tabs_cannot_be_resurrected_by_update_or_info() {
        let transport = Arc::new(CountingTransport::default());
        let sessions = BrowserSessionManager::new(Duration::from_millis(1));
        sessions
            .open_session("one", "main", transport.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;

        let error = sessions
            .set_title("one", "main", Some("late".to_owned()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert!(error.to_string().contains("expired"), "{error}");
        for result in [
            sessions.info("one", "main").await.map(|_| ()),
            sessions
                .record_navigation("one", "main", "https://example.test/", None)
                .await,
            sessions
                .set_dialog("one", "main", DialogState::default())
                .await,
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        }

        assert_eq!(sessions.session_count().await, 0);
        assert_eq!(transport.close_count(), 1);
    }

    #[tokio::test]
    async fn expired_tabs_are_swept_before_capacity_enforcement() {
        let first = Arc::new(CountingTransport::default());
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            idle_ttl: Duration::from_millis(1),
            max_sessions: 1,
            ..SessionConfig::default()
        });
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;

        // The idle tab must not consume the single capacity slot.
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("two", "main", second.clone())
            .await
            .unwrap();
        assert_eq!(sessions.session_count().await, 1);
        assert_eq!(first.close_count(), 1);
        assert_eq!(second.close_count(), 0);

        // A live tab still enforces the limit.
        let error = sessions
            .open_session("three", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[tokio::test]
    async fn open_session_rejection_rolls_back_the_rejected_transport() {
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            max_sessions: 2,
            max_tabs_per_session: 1,
            ..SessionConfig::default()
        });
        let first = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();

        // A rejected duplicate open of the registered (shared) transport must
        // not tear down the live tab that still uses it.
        let error = sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(first.close_count(), 0);

        // The per-namespace limit is enforced alongside the global cap and
        // closes the freshly rejected transport.
        let namespace_rejected = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("one", "extra", namespace_rejected.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("tab limit"), "{error}");
        assert_eq!(namespace_rejected.close_count(), 1);

        // Invalid component names fail before insertion and roll back too.
        let invalid = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("bad name!", "main", invalid.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(invalid.close_count(), 1);

        // Filling the namespace pool makes the global limit reject a third
        // namespace, and that rejected transport is closed as well.
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("two", "main", second.clone())
            .await
            .unwrap();
        let global = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("three", "main", global.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("session limit"), "{error}");
        assert_eq!(global.close_count(), 1);
        assert_eq!(first.close_count(), 0);
        assert_eq!(second.close_count(), 0);
        assert_eq!(sessions.session_count().await, 2);
    }

    #[tokio::test]
    async fn closing_or_expiring_the_last_tab_clears_queued_dialogs() {
        let sessions = BrowserSessionManager::default();
        let first = Arc::new(CountingTransport::default());
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", second.clone())
            .await
            .unwrap();
        let dialogs = sessions.dialog_registry();
        dialogs
            .enqueue(
                "one",
                crate::PendingDialog::new(
                    "d-1",
                    "alert",
                    "Blocked",
                    "",
                    "https://example.test/",
                    "target-1",
                ),
            )
            .unwrap();
        assert_eq!(dialogs.len("one"), 1);

        // Closing one of two tabs retains the queued dialog.
        sessions.close_session("one", "aux").await.unwrap();
        assert_eq!(dialogs.len("one"), 1);

        // Closing the last tab clears the namespace dialog queue.
        sessions.close_session("one", "main").await.unwrap();
        assert_eq!(dialogs.len("one"), 0);
        assert!(dialogs.is_empty("one"));
        assert_eq!(first.close_count(), 1);
        assert_eq!(second.close_count(), 1);

        // Expiry-driven eviction clears the queue as well.
        let expiring = BrowserSessionManager::new(Duration::from_millis(1));
        let transport = Arc::new(CountingTransport::default());
        expiring
            .open_session("two", "main", transport.clone())
            .await
            .unwrap();
        let expiring_dialogs = expiring.dialog_registry();
        expiring_dialogs
            .enqueue(
                "two",
                crate::PendingDialog::new(
                    "d-2",
                    "confirm",
                    "Also blocked",
                    "",
                    "https://example.test/",
                    "target-2",
                ),
            )
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        let error = expiring
            .transport("two", "main")
            .await
            .err()
            .expect("expected expired error");
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert!(error.to_string().contains("expired"), "{error}");
        assert_eq!(expiring_dialogs.len("two"), 0);
        assert_eq!(transport.close_count(), 1);
    }

    #[tokio::test]
    async fn closed_tab_is_evicted_exactly_once_under_concurrent_entry_points() {
        let sessions = Arc::new(BrowserSessionManager::default());
        let transport = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", transport.clone())
            .await
            .unwrap();
        transport.peer_close();

        let mut tasks = Vec::new();
        for _ in 0..8 {
            let sessions = Arc::clone(&sessions);
            tasks.push(tokio::spawn(async move {
                let updated = sessions
                    .set_title("one", "main", Some("raced".to_owned()))
                    .await;
                let listed = sessions.list_sessions("one").await;
                (updated.is_ok(), listed.is_empty())
            }));
        }
        let results = join_all(tasks).await;
        for result in results {
            let (updated, listed_empty) = result.unwrap();
            assert!(!updated, "a closed tab must never be mutated");
            assert!(listed_empty, "a closed tab must never be listed");
        }
        // Exactly one eviction closed the transport; every other racer saw a
        // missing entry instead of touching stale state.
        assert_eq!(transport.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);
    }

    #[tokio::test]
    async fn concurrent_updates_of_a_live_tab_apply_atomically() {
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        let mut tasks = Vec::new();
        for index in 0..8 {
            let sessions = Arc::clone(&sessions);
            tasks.push(tokio::spawn(async move {
                for round in 0..4 {
                    sessions
                        .set_title("one", "main", Some(format!("title-{index}-{round}")))
                        .await
                        .unwrap();
                    let info = sessions.info("one", "main").await.unwrap();
                    assert_eq!(info.tab, "main");
                    assert!(
                        info.last_title
                            .as_deref()
                            .is_some_and(|title| title.starts_with("title-"))
                    );
                    sessions.transport("one", "main").await.unwrap();
                    assert_eq!(sessions.list_sessions("one").await.len(), 1);
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert!(
            info.last_title
                .as_deref()
                .is_some_and(|title| title.starts_with("title-"))
        );
    }

    #[derive(Default)]
    struct CloseAwareTransport {
        closed: std::sync::atomic::AtomicBool,
        closes: AtomicUsize,
    }

    impl CloseAwareTransport {
        fn peer_close(&self) {
            self.closed.store(true, Ordering::SeqCst);
        }

        fn close_count(&self) -> usize {
            self.closes.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl CdpTransport for CloseAwareTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::SeqCst)
        }

        async fn close(&self) -> HermesResult<()> {
            self.closed.store(true, Ordering::SeqCst);
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn closed_tabs_are_absent_from_every_session_entry_point() {
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            max_sessions: 1,
            ..SessionConfig::default()
        });

        let first = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        first.peer_close();
        let second = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", second.clone())
            .await
            .unwrap();
        assert_eq!(first.close_count(), 1);
        assert_eq!(sessions.session_count().await, 1);

        second.peer_close();
        assert_eq!(sessions.list_sessions("one").await.len(), 0);
        assert_eq!(second.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);

        let third = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", third.clone())
            .await
            .unwrap();
        third.peer_close();
        assert_eq!(sessions.cleanup_expired().await.unwrap(), 1);
        assert_eq!(third.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);
    }

    struct HungTransport;

    #[async_trait]
    impl CdpTransport for HungTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            std::future::pending::<()>().await;
            Ok(())
        }
    }

    struct FailingCloseTransport;

    #[async_trait]
    impl CdpTransport for FailingCloseTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Err(HermesError::Protocol("close exploded".to_owned()))
        }
    }

    #[tokio::test]
    async fn cleanup_expired_bounds_hung_and_failing_closes_concurrently() {
        let sessions = BrowserSessionManager::new(Duration::from_millis(1));
        for idx in 0..4 {
            sessions
                .open_session(&format!("hung-{idx}"), "main", Arc::new(HungTransport))
                .await
                .unwrap();
        }
        sessions
            .open_session("fail", "main", Arc::new(FailingCloseTransport))
            .await
            .unwrap();
        let healthy = Arc::new(CountingTransport::default());
        sessions
            .open_session("ok", "main", healthy.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;

        let started = Instant::now();
        let cleaned = sessions.cleanup_expired().await.unwrap();
        let elapsed = started.elapsed();
        assert_eq!(cleaned, 6);
        assert_eq!(sessions.session_count().await, 0);
        assert_eq!(healthy.close_count(), 1);
        // All 4 hung transports must time out concurrently within ~CDP_CLOSE_TIMEOUT, not 4x.
        assert!(
            elapsed < Duration::from_secs(4),
            "cleanup_expired took {elapsed:?}"
        );
    }
}
