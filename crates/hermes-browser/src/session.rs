//! Named, session-scoped browser tab tracking and transport lifecycle.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::sync::RwLock;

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DialogState {
    /// Whether an alert, confirmation, prompt, or before-unload dialog is open.
    pub open: bool,
    /// CDP dialog kind when known.
    pub kind: Option<String>,
    /// Redacted dialog message when known.
    pub message: Option<String>,
    /// Redacted initial prompt value when known.
    pub default_prompt: Option<String>,
}

/// Serializable information about one managed browser tab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserSessionInfo {
    /// Owning agent session namespace.
    pub session_id: String,
    /// Caller-provided tab name within the namespace.
    pub tab: String,
    /// Bounded chronological navigation history.
    pub url_history: Vec<String>,
    /// Most recently observed document title.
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
    pub async fn open_session(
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
    pub async fn transport(
        &self,
        session_id: &str,
        tab: &str,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        let key = key(session_id, tab);
        let unavailable = {
            let mut sessions = self.sessions.write().await;
            let reason = sessions.get(&key).and_then(|session| {
                if self.is_expired(session) {
                    Some("expired")
                } else if session.transport.is_closed() {
                    Some("is closed")
                } else {
                    None
                }
            });
            reason.and_then(|reason| sessions.remove(&key).map(|session| (session, reason)))
        };
        if let Some((session, reason)) = unavailable {
            self.remove_dialog_transport(session_id, &session.transport);
            close_transport_best_effort(session.transport).await;
            return Err(HermesError::NotFound(format!(
                "browser tab '{tab}' {reason} in session '{session_id}'"
            )));
        }
        let mut sessions = self.sessions.write().await;
        let session = sessions.get_mut(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "browser tab '{tab}' does not exist in session '{session_id}'"
            ))
        })?;
        session.touch();
        Ok(Arc::clone(&session.transport))
    }

    /// Record a successful navigation and optionally update the document title.
    pub async fn record_navigation(
        &self,
        session_id: &str,
        tab: &str,
        url: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        self.update(session_id, tab, |session| {
            session.info.url_history.push(sanitize_history_url(url));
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

    /// Update the last observed title.
    pub async fn set_title(
        &self,
        session_id: &str,
        tab: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        self.update(session_id, tab, |session| {
            session.info.last_title = title;
        })
        .await
    }

    /// Replace the observable dialog state.
    pub async fn set_dialog(
        &self,
        session_id: &str,
        tab: &str,
        dialog: DialogState,
    ) -> HermesResult<()> {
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
    pub async fn info(&self, session_id: &str, tab: &str) -> HermesResult<BrowserSessionInfo> {
        self.update(session_id, tab, |_| {}).await?;
        let sessions = self.sessions.read().await;
        sessions
            .get(&key(session_id, tab))
            .map(BrowserSession::info)
            .ok_or_else(|| {
                HermesError::NotFound(format!(
                    "browser tab '{tab}' does not exist in session '{session_id}'"
                ))
            })
    }

    /// List live metadata in deterministic order, optionally restricted to one namespace.
    pub async fn list_sessions(&self, session_id: Option<&str>) -> Vec<BrowserSessionInfo> {
        self.sweep_unavailable().await;
        self.sessions
            .read()
            .await
            .values()
            .filter(|session| session_id.is_none_or(|id| session.info.session_id == id))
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
    pub async fn close_session(&self, session_id: &str, tab: &str) -> HermesResult<bool> {
        let removed = self.sessions.write().await.remove(&key(session_id, tab));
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
            keys.iter()
                .filter_map(|key| sessions.remove(key))
                .collect::<Vec<_>>()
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
        let key = key(session_id, tab);
        let unavailable = {
            let mut sessions = self.sessions.write().await;
            let reason = sessions.get(&key).and_then(|session| {
                if self.is_expired(session) {
                    Some("expired")
                } else if session.transport.is_closed() {
                    Some("is closed")
                } else {
                    None
                }
            });
            reason.and_then(|reason| sessions.remove(&key).map(|session| (session, reason)))
        };
        if let Some((session, reason)) = unavailable {
            self.remove_dialog_transport(session_id, &session.transport);
            close_transport_best_effort(session.transport).await;
            return Err(HermesError::NotFound(format!(
                "browser tab '{tab}' {reason} in session '{session_id}'"
            )));
        }
        self.sessions
            .write()
            .await
            .get_mut(&key)
            .map(|session| {
                session.touch();
                update(session);
            })
            .ok_or_else(|| {
                HermesError::NotFound(format!(
                    "browser tab '{tab}' does not exist in session '{session_id}'"
                ))
            })
    }

    fn is_expired(&self, session: &BrowserSession) -> bool {
        session.last_used.elapsed() >= self.config.idle_ttl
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

fn sanitize_history_url(url: &str) -> String {
    let mut sanitized = String::with_capacity(url.len().min(MAX_HISTORY_URL_BYTES));
    for character in url.chars().filter(|character| !character.is_control()) {
        if sanitized.len() + character.len_utf8() > MAX_HISTORY_URL_BYTES {
            break;
        }
        sanitized.push(character);
    }
    sanitized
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
    async fn history_urls_strip_controls_and_truncate_at_utf8_boundaries() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        let url = format!(
            "https://example.test/\0{}",
            "é".repeat(MAX_HISTORY_URL_BYTES)
        );
        sessions
            .record_navigation("one", "main", &url, None)
            .await
            .unwrap();

        let info = sessions.info("one", "main").await.unwrap();
        let recorded = info.url_history.first().unwrap();
        assert!(url.len() > MAX_HISTORY_URL_BYTES);
        assert!(recorded.len() <= MAX_HISTORY_URL_BYTES);
        assert!(recorded.len() >= MAX_HISTORY_URL_BYTES - 1);
        assert!(recorded.ends_with('é'));
        assert!(
            !recorded
                .chars()
                .any(|character| character.is_ascii_control())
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
        assert_eq!(sessions.list_sessions(None).await.len(), 0);
        assert_eq!(sessions.list_sessions(Some("one")).await.len(), 0);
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
