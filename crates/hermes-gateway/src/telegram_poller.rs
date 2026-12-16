#![forbid(unsafe_code)]

//! Outbound-only Telegram Bot API long-polling with fail-closed authorization.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, ApprovalChoice, HermesError, HermesResult, SessionId};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio::task::JoinSet;

use crate::adapters::{
    TELEGRAM_PLATFORM, TelegramAdapter, TelegramIncomingMessage, TelegramUpdate,
};
use crate::server::{
    GatewayAgent, GatewayApprovalBroker, TurnControls, cancel_session,
    run_controlled_turn_with_broker,
};

const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const DEFAULT_BACKOFF_CAP: Duration = Duration::from_secs(30);
const MAX_UPDATE_TASKS: usize = 32;
const MAX_OOB_TASKS: usize = 32;
const MAX_PAIR_TASKS: usize = 4;
const MAX_PAIR_ATTEMPTS_PER_SENDER_PER_BATCH: usize = 5;
const MAX_PENDING_CHATS: usize = 128;
const MAX_CHAT_QUEUE_LEN: usize = 64;
const MAX_OFFSET_FILE_BYTES: u64 = 64;
const MAX_TEMP_CREATE_ATTEMPTS: usize = 64;
static NEXT_OFFSET_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Consecutive polling or offset-persistence failures before Telegram is degraded.
pub const DEFAULT_UNHEALTHY_FAILURE_THRESHOLD: u32 = 5;

const LIFECYCLE_STARTING: u8 = 0;
const LIFECYCLE_READY: u8 = 1;
const LIFECYCLE_STOPPED: u8 = 2;

/// Readiness lifecycle for the Telegram long-polling connector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramHealthStatus {
    /// The poller has not completed a successful poll yet.
    Starting,
    /// The poller is operating below its consecutive-failure threshold.
    Ready,
    /// Consecutive failures reached the configured unhealthy threshold.
    Degraded,
    /// The poller exited, was cancelled, or panicked.
    Stopped,
}

impl TelegramHealthStatus {
    /// Stable lowercase connector state used by the readiness response.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Degraded => "degraded",
            Self::Stopped => "stopped",
        }
    }

    /// Whether Kubernetes should continue routing work during this lifecycle state.
    ///
    /// `Starting` remains ready because readiness probes can run during the initial
    /// 30-second Telegram long-poll, while `/healthz` serves the startup probe.
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Starting | Self::Ready)
    }
}

const fn pack_health(lifecycle: u8, failures: u32) -> u64 {
    ((lifecycle as u64) << 32) | (failures as u64)
}

fn unpack_health(state: u64) -> (u8, u32) {
    let lifecycle = u8::try_from((state >> 32) & 0xff).unwrap_or(LIFECYCLE_STOPPED);
    let failures = u32::try_from(state & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    (lifecycle, failures)
}

/// Lock-free readiness state shared by the Telegram poller and HTTP gateway.
///
/// Lifecycle state (high 32 bits) and consecutive failure count (low 32 bits)
/// are packed into a single `AtomicU64` so all reads and transitions are
/// linearizable and free of torn observations.
#[derive(Debug)]
pub struct TelegramPollerHealth {
    state: AtomicU64,
    failure_threshold: u32,
}

impl TelegramPollerHealth {
    /// Create starting health state with a failure threshold of at least one.
    pub fn new(failure_threshold: u32) -> Self {
        Self {
            state: AtomicU64::new(pack_health(LIFECYCLE_STARTING, 0)),
            failure_threshold: failure_threshold.max(1),
        }
    }

    /// Mark a fully successful poll and clear its consecutive-failure history.
    ///
    /// Once stopped, this is a no-op so neither lifecycle nor failure count changes.
    pub fn mark_ready(&self) {
        let _ = self
            .state
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |current| {
                let (lifecycle, _) = unpack_health(current);
                (lifecycle != LIFECYCLE_STOPPED).then_some(pack_health(LIFECYCLE_READY, 0))
            });
    }

    /// Record one failed poll or required offset-persistence attempt.
    ///
    /// Saturates at `u32::MAX` and becomes a no-op once stopped.
    pub fn record_failure(&self) {
        let _ = self
            .state
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |current| {
                let (lifecycle, failures) = unpack_health(current);
                if lifecycle == LIFECYCLE_STOPPED || failures == u32::MAX {
                    None
                } else {
                    Some(pack_health(lifecycle, failures.saturating_add(1)))
                }
            });
    }

    /// Permanently mark the poller stopped while preserving its failure count.
    pub fn mark_stopped(&self) {
        let _ = self
            .state
            .try_update(AtomicOrdering::AcqRel, AtomicOrdering::Acquire, |current| {
                let (lifecycle, failures) = unpack_health(current);
                (lifecycle != LIFECYCLE_STOPPED).then_some(pack_health(LIFECYCLE_STOPPED, failures))
            });
    }

    /// Number of consecutive polling or offset-persistence failures.
    pub fn consecutive_failures(&self) -> u32 {
        unpack_health(self.state.load(AtomicOrdering::Acquire)).1
    }

    /// Evaluate the connector status without exposing internal error details.
    pub fn status(&self) -> TelegramHealthStatus {
        let (lifecycle, failures) = unpack_health(self.state.load(AtomicOrdering::Acquire));
        if lifecycle == LIFECYCLE_STOPPED {
            TelegramHealthStatus::Stopped
        } else if failures >= self.failure_threshold {
            TelegramHealthStatus::Degraded
        } else if lifecycle == LIFECYCLE_READY {
            TelegramHealthStatus::Ready
        } else {
            TelegramHealthStatus::Starting
        }
    }

    /// Whether the current connector status is ready for Kubernetes routing.
    pub fn is_ready(&self) -> bool {
        self.status().is_ready()
    }
}

impl Default for TelegramPollerHealth {
    fn default() -> Self {
        Self::new(DEFAULT_UNHEALTHY_FAILURE_THRESHOLD)
    }
}

struct StopGuard(Arc<TelegramPollerHealth>);

impl Drop for StopGuard {
    fn drop(&mut self) {
        self.0.mark_stopped();
    }
}

/// Validated Telegram polling and authorization configuration.
#[derive(Debug, Clone)]
pub struct TelegramPollerConfig {
    /// Pre-authorized numeric Telegram user IDs. An empty set requires pairing.
    pub allowed_users: BTreeSet<String>,
    /// Optional chat allowlist. An empty set accepts every chat.
    pub allowed_chats: BTreeSet<String>,
    /// Telegram long-poll timeout, capped at 50 seconds.
    pub poll_timeout_secs: u16,
    /// Maximum sleep between retries after transient polling errors.
    pub max_backoff: Duration,
    /// Whether messages carrying Telegram forwarding metadata are rejected.
    pub reject_forwarded: bool,
    /// Whether only explicitly identified private chats are accepted.
    pub private_only: bool,
    /// Whether `/pair` may redeem codes instead of relying only on the static allowlist.
    pub allow_pairing: bool,
    /// Optional durable path storing the next Telegram update offset.
    pub offset_path: Option<PathBuf>,
}

impl Default for TelegramPollerConfig {
    fn default() -> Self {
        Self {
            allowed_users: BTreeSet::new(),
            allowed_chats: BTreeSet::new(),
            poll_timeout_secs: 30,
            max_backoff: DEFAULT_BACKOFF_CAP,
            reject_forwarded: true,
            private_only: false,
            allow_pairing: true,
            offset_path: None,
        }
    }
}

impl TelegramPollerConfig {
    /// Parse comma-separated numeric user and chat allowlists fail-closed.
    pub fn from_lists(users: &str, chats: &str) -> HermesResult<Self> {
        let allowed_users = parse_id_list(users, "TELEGRAM_ALLOWED_USERS", true)?;
        let allow_pairing = allowed_users.is_empty();
        Ok(Self {
            allowed_users,
            allowed_chats: parse_id_list(chats, "TELEGRAM_ALLOWED_CHATS", false)?,
            allow_pairing,
            ..Self::default()
        })
    }

    /// Return this configuration with durable offset persistence at `path`.
    pub fn with_offset_path(mut self, path: PathBuf) -> Self {
        self.offset_path = Some(path);
        self
    }

    /// Return this configuration with forwarded-message rejection changed.
    pub fn with_reject_forwarded(mut self, v: bool) -> Self {
        self.reject_forwarded = v;
        self
    }

    /// Return this configuration with private-chat-only admission changed.
    pub fn with_private_only(mut self, v: bool) -> Self {
        self.private_only = v;
        self
    }

    /// Return this configuration with pairing-code redemption changed.
    pub fn with_allow_pairing(mut self, v: bool) -> Self {
        self.allow_pairing = v;
        self
    }
}

fn parse_id_list(raw: &str, setting: &str, positive: bool) -> HermesResult<BTreeSet<String>> {
    let mut ids = BTreeSet::new();
    for item in raw
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let id = item.parse::<i64>().map_err(|_| {
            HermesError::Validation(format!(
                "{setting} entries must be numeric Telegram IDs; invalid entry '{item}'"
            ))
        })?;
        if positive && id <= 0 {
            return Err(HermesError::Validation(format!(
                "{setting} user IDs must be positive; invalid entry '{item}'"
            )));
        }
        ids.insert(id.to_string());
    }
    if ids.is_empty() && !raw.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{setting} must contain at least one numeric Telegram ID"
        )));
    }
    Ok(ids)
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
            )
        ),
        all(
            target_os = "linux",
            any(
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
    )))]
    const FLAGS: i32 = 0;

    FLAGS
}

fn open_offset_file_readonly(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flags = unix_nofollow_nonblock_flags();
        if flags != 0 {
            options.custom_flags(flags);
        }
    }
    options.open(path)
}

fn validate_offset_path(path: &Path) -> HermesResult<()> {
    if path.file_name().is_none() {
        return Err(HermesError::Validation(
            "Telegram offset path must name a file".to_owned(),
        ));
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        match std::fs::symlink_metadata(parent) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(
                    "refusing symlinked parent directory for Telegram offset file".to_owned(),
                ));
            }
            Ok(meta) if !meta.file_type().is_dir() => {
                return Err(HermesError::Security(
                    "Telegram offset parent path must be a directory".to_owned(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn load_persisted_offset(path: &Path) -> HermesResult<Option<i64>> {
    validate_offset_path(path)?;
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing symlink for Telegram offset file".to_owned(),
        ));
    }
    if !meta.file_type().is_file() {
        return Err(HermesError::Security(
            "Telegram offset path must be a regular file".to_owned(),
        ));
    }
    if meta.len() > MAX_OFFSET_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "Telegram offset file exceeds maximum size of {MAX_OFFSET_FILE_BYTES} bytes"
        )));
    }

    let file = open_offset_file_readonly(path)?;
    let file_meta = file.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.dev() != file_meta.dev() || meta.ino() != file_meta.ino() {
            return Err(HermesError::Security(
                "Telegram offset file changed between metadata check and open".to_owned(),
            ));
        }
    }
    if !file_meta.is_file() {
        return Err(HermesError::Security(
            "Telegram offset path must be a regular file".to_owned(),
        ));
    }
    if file_meta.len() > MAX_OFFSET_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "Telegram offset file exceeds maximum size of {MAX_OFFSET_FILE_BYTES} bytes"
        )));
    }
    let capacity = usize::try_from(file_meta.len()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_OFFSET_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_OFFSET_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "Telegram offset file exceeds maximum size of {MAX_OFFSET_FILE_BYTES} bytes"
        )));
    }
    let raw = String::from_utf8(bytes).map_err(|error| {
        HermesError::Validation(format!("Telegram offset file is not valid UTF-8: {error}"))
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "Telegram offset file must contain an unsigned base-10 integer".to_owned(),
        ));
    }
    let offset = trimmed.parse::<i64>().map_err(|error| {
        HermesError::Validation(format!(
            "Telegram offset file contains an invalid integer: {error}"
        ))
    })?;
    Ok(Some(offset))
}

fn save_persisted_offset(path: &Path, next_offset: i64) -> HermesResult<()> {
    if next_offset < 0 {
        return Err(HermesError::Validation(
            "Telegram offset must be non-negative".to_owned(),
        ));
    }
    validate_offset_path(path)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        hermes_core::ensure_private_dir(parent)?;
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HermesError::Security(
                "refusing symlink for Telegram offset file".to_owned(),
            ));
        }
        Ok(meta) if !meta.file_type().is_file() => {
            return Err(HermesError::Security(
                "Telegram offset path must be a regular file".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let file_name = path.file_name().ok_or_else(|| {
        HermesError::Validation("Telegram offset path must name a file".to_owned())
    })?;
    let mut created = None;
    for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
        let temp_id = NEXT_OFFSET_TEMP_ID.fetch_add(1, AtomicOrdering::Relaxed);
        let candidate = path.with_file_name(format!(
            ".{}.tmp.{}.{temp_id}",
            file_name.to_string_lossy(),
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    let Some((tmp_path, mut file)) = created else {
        return Err(std::io::Error::new(
            ErrorKind::AlreadyExists,
            "exhausted temporary file names while saving Telegram offset",
        )
        .into());
    };

    // Only the single TelegramPoller::run loop drives this write, and only when
    // its next offset strictly increases, so atomic replacement stays monotonic.
    let mut guard = TempFileGuard::new(tmp_path.clone());
    file.write_all(format!("{next_offset}\n").as_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp_path, path)?;
    guard.disarm();

    if let Some(parent) = parent
        && let Err(error) = File::open(parent).and_then(|directory| directory.sync_all())
        && !matches!(
            error.kind(),
            ErrorKind::InvalidInput | ErrorKind::Unsupported
        )
    {
        tracing::warn!(
            %error,
            "Telegram offset committed, but parent directory sync failed"
        );
    }
    Ok(())
}

async fn load_persisted_offset_async(path: PathBuf) -> HermesResult<Option<i64>> {
    tokio::task::spawn_blocking(move || load_persisted_offset(&path))
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram offset load task failed: {error}"))
        })?
}

async fn save_persisted_offset_async(path: PathBuf, next_offset: i64) -> HermesResult<()> {
    tokio::task::spawn_blocking(move || save_persisted_offset(&path, next_offset))
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram offset save task failed: {error}"))
        })?
}

/// Supervised outbound-only Telegram worker.
pub struct TelegramPoller {
    adapter: Arc<TelegramAdapter>,
    agent: Arc<dyn GatewayAgent>,
    store: Arc<StateStore>,
    pairing: Arc<Mutex<PairingGate>>,
    approval_broker: Arc<GatewayApprovalBroker>,
    controls: Arc<TurnControls>,
    chat_locks: Arc<Mutex<HashMap<i64, Weak<AsyncMutex<()>>>>>,
    chat_queues: Mutex<HashMap<i64, mpsc::Sender<TelegramUpdate>>>,
    task_limit: Arc<Semaphore>,
    oob_task_limit: Arc<Semaphore>,
    pair_task_limit: Arc<Semaphore>,
    config: TelegramPollerConfig,
    health: Arc<TelegramPollerHealth>,
}

impl TelegramPoller {
    /// Construct a worker over the gateway's real agent, database, pairing gate,
    /// and approval broker.
    pub fn new(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self::from_backend(adapter, agent, store, pairing, approval_broker, config)
    }

    #[cfg(test)]
    fn new_for_test(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<dyn GatewayAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self::from_backend(adapter, agent, store, pairing, approval_broker, config)
    }

    fn from_backend(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<dyn GatewayAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self {
            adapter,
            agent,
            store,
            pairing,
            approval_broker,
            controls: Arc::new(TurnControls::default()),
            chat_locks: Arc::new(Mutex::new(HashMap::new())),
            chat_queues: Mutex::new(HashMap::new()),
            task_limit: Arc::new(Semaphore::new(MAX_UPDATE_TASKS)),
            oob_task_limit: Arc::new(Semaphore::new(MAX_OOB_TASKS)),
            pair_task_limit: Arc::new(Semaphore::new(MAX_PAIR_TASKS)),
            config,
            health: Arc::new(TelegramPollerHealth::default()),
        }
    }

    /// Shared lock-free health state for connector-aware readiness probes.
    pub fn health(&self) -> Arc<TelegramPollerHealth> {
        Arc::clone(&self.health)
    }

    /// Override the health tracker, primarily for a custom failure threshold.
    pub fn with_health(mut self, health: Arc<TelegramPollerHealth>) -> Self {
        self.health = health;
        self
    }

    /// Validate the configured durable offset store before starting background polling.
    pub async fn validate_offset_store(&self) -> HermesResult<()> {
        if let Some(path) = self.config.offset_path.clone() {
            load_persisted_offset_async(path).await?;
        }
        Ok(())
    }

    /// Run until `shutdown` becomes true or its sender is dropped.
    ///
    /// Every unique update advances the offset exactly once, including denied,
    /// malformed, and non-text updates. A configured durable offset is saved
    /// before any update is dispatched. Long polls and backoff sleeps are
    /// cancelled immediately by the shutdown watch.
    pub fn run(
        self: Arc<Self>,
        shutdown: watch::Receiver<bool>,
    ) -> impl std::future::Future<Output = HermesResult<()>> + Send + 'static {
        self.run_with_initial_backoff(shutdown, INITIAL_BACKOFF)
    }

    #[allow(clippy::too_many_lines)]
    fn run_with_initial_backoff(
        self: Arc<Self>,
        mut shutdown: watch::Receiver<bool>,
        initial_backoff: Duration,
    ) -> impl std::future::Future<Output = HermesResult<()>> + Send + 'static {
        let stop_guard = StopGuard(Arc::clone(&self.health));
        async move {
            let _stop_guard = stop_guard;
            let mut offset = if let Some(path) = self.config.offset_path.clone() {
                match load_persisted_offset_async(path).await {
                    Ok(offset) => offset,
                    Err(error) => {
                        tracing::error!(%error, "failed to load persisted Telegram offset");
                        return Err(error);
                    }
                }
            } else {
                None
            };
            let base_backoff = initial_backoff.min(self.config.max_backoff);
            let mut backoff = base_backoff;
            let mut tasks = JoinSet::new();
            let mut pending_chats = VecDeque::new();
            loop {
                if *shutdown.borrow_and_update() {
                    break;
                }
                let poll = self
                    .adapter
                    .get_updates(offset, self.config.poll_timeout_secs);
                tokio::pin!(poll);
                let Some(result) = (loop {
                    tokio::select! {
                        () = wait_for_shutdown(&mut shutdown) => break None,
                        completed = tasks.join_next(), if !tasks.is_empty() => {
                            if let Some(Err(error)) = completed {
                                tracing::warn!(%error, "Telegram update task failed");
                            }
                            self.drain_pending_chats(&mut pending_chats, &mut tasks);
                        }
                        result = &mut poll => break Some(result),
                    }
                }) else {
                    break;
                };
                match result {
                    Ok(updates) => {
                        let prev_offset = offset;
                        let mut batch_offset = offset;
                        let mut seen_ids = BTreeSet::new();
                        let mut pair_updates = Vec::new();
                        let mut oob_updates = Vec::new();
                        let mut chat_updates = Vec::new();
                        for update in updates {
                            let Some(next) = (update.update_id >= 0)
                                .then(|| update.update_id.checked_add(1))
                                .flatten()
                            else {
                                tracing::warn!(
                                    update_id = update.update_id,
                                    "skipping Telegram update with out-of-range update_id"
                                );
                                continue;
                            };
                            if prev_offset.is_some_and(|expected| update.update_id < expected) {
                                if let Some(expected) = prev_offset {
                                    tracing::debug!(
                                        update_id = update.update_id,
                                        next_offset = expected,
                                        "skipping already-processed Telegram update"
                                    );
                                }
                                continue;
                            }
                            if !seen_ids.insert(update.update_id) {
                                tracing::debug!(
                                    update_id = update.update_id,
                                    "skipping duplicate Telegram update in batch"
                                );
                                continue;
                            }
                            batch_offset =
                                Some(batch_offset.map_or(next, |current: i64| current.max(next)));
                            if !self.should_admit_update(&update) {
                                continue;
                            }
                            if is_pair_update(&update) {
                                pair_updates.push(update);
                            } else if is_out_of_band_update(&update) {
                                oob_updates.push(update);
                            } else {
                                chat_updates.push(update);
                            }
                        }
                        if batch_offset != prev_offset {
                            if let (Some(next), Some(path)) =
                                (batch_offset, self.config.offset_path.clone())
                                && let Err(error) = save_persisted_offset_async(path, next).await
                            {
                                self.health.record_failure();
                                tracing::error!(
                                    %error,
                                    next_offset = next,
                                    backoff_ms = backoff.as_millis(),
                                    "failed to persist Telegram offset; deferring batch"
                                );
                                let sleep = tokio::time::sleep(backoff);
                                tokio::pin!(sleep);
                                tokio::select! {
                                    () = &mut sleep => {}
                                    () = wait_for_shutdown(&mut shutdown) => break,
                                }
                                backoff = backoff
                                    .checked_mul(2)
                                    .unwrap_or(self.config.max_backoff)
                                    .min(self.config.max_backoff);
                                continue;
                            }
                            offset = batch_offset;
                        }
                        backoff = base_backoff;
                        self.health.mark_ready();
                        for update in oob_updates {
                            self.spawn_oob_update(update, &mut tasks);
                        }
                        self.dispatch_pair_updates(pair_updates, &mut tasks);
                        for update in chat_updates {
                            if let Some((chat, receiver)) = self.enqueue_chat_update(update) {
                                self.dispatch_chat_queue(
                                    chat,
                                    receiver,
                                    &mut pending_chats,
                                    &mut tasks,
                                );
                            }
                        }
                    }
                    Err(error) => {
                        self.health.record_failure();
                        tracing::warn!(%error, backoff_ms = backoff.as_millis(), "Telegram polling failed; retrying");
                        let sleep = tokio::time::sleep(backoff);
                        tokio::pin!(sleep);
                        tokio::select! {
                            () = &mut sleep => {}
                            () = wait_for_shutdown(&mut shutdown) => break,
                        }
                        backoff = backoff
                            .checked_mul(2)
                            .unwrap_or(self.config.max_backoff)
                            .min(self.config.max_backoff);
                    }
                }
            }
            self.health.mark_stopped();
            tasks.abort_all();
            while tasks.join_next().await.is_some() {}
            pending_chats.clear();
            self.clear_chat_queues();
            Ok(())
        }
    }

    fn spawn_oob_update(self: &Arc<Self>, update: TelegramUpdate, tasks: &mut JoinSet<()>) {
        let message = update.message.as_ref();
        let chat_id = message.map(|message| message.chat.id);
        let sender_id = message
            .and_then(|message| message.from.as_ref())
            .map(|sender| sender.id);
        let Ok(permit) = Arc::clone(&self.oob_task_limit).try_acquire_owned() else {
            tracing::warn!(
                chat_id = ?chat_id,
                sender_id = ?sender_id,
                update_id = update.update_id,
                task_limit = MAX_OOB_TASKS,
                "Telegram control update dropped because the out-of-band task limit is full"
            );
            return;
        };
        let worker = Arc::clone(self);
        tasks.spawn(async move {
            let _permit = permit;
            if let Err(error) = worker.process_update(&update).await {
                tracing::warn!(%error, "Telegram control update failed");
            }
        });
    }

    fn dispatch_pair_updates(
        self: &Arc<Self>,
        pair_updates: Vec<TelegramUpdate>,
        tasks: &mut JoinSet<()>,
    ) {
        if pair_updates.is_empty() {
            return;
        }
        let mut attempts_by_sender: HashMap<i64, usize> = HashMap::new();
        for update in pair_updates {
            let Some(message) = update.message.as_ref() else {
                continue;
            };
            let Some(sender) = message.from.as_ref() else {
                continue;
            };
            let Some(text) = message.text.as_deref().map(str::trim) else {
                continue;
            };
            let attempts = attempts_by_sender.entry(sender.id).or_insert(0);
            if *attempts >= MAX_PAIR_ATTEMPTS_PER_SENDER_PER_BATCH {
                tracing::warn!(
                    chat_id = message.chat.id,
                    sender_id = sender.id,
                    update_id = update.update_id,
                    batch_limit = MAX_PAIR_ATTEMPTS_PER_SENDER_PER_BATCH,
                    "Telegram pairing command dropped after per-sender batch limit"
                );
                continue;
            }
            *attempts += 1;
            if !self.evaluate_pair(message, text) {
                continue;
            }
            let chat_id = message.chat.id.to_string();
            let Ok(permit) = Arc::clone(&self.pair_task_limit).try_acquire_owned() else {
                tracing::warn!(
                    chat_id = message.chat.id,
                    sender_id = sender.id,
                    update_id = update.update_id,
                    task_limit = MAX_PAIR_TASKS,
                    "Telegram pairing confirmation dropped because the pair reply limit is full"
                );
                continue;
            };
            let adapter = Arc::clone(&self.adapter);
            tasks.spawn(async move {
                let _permit = permit;
                if let Err(error) = adapter
                    .send_chunked(&chat_id, "Pairing accepted. You may now use Hermes.")
                    .await
                {
                    tracing::warn!(%error, "Telegram pairing confirmation failed");
                }
            });
        }
    }

    fn dispatch_chat_queue(
        self: &Arc<Self>,
        chat: i64,
        receiver: mpsc::Receiver<TelegramUpdate>,
        pending_chats: &mut VecDeque<(i64, mpsc::Receiver<TelegramUpdate>)>,
        tasks: &mut JoinSet<()>,
    ) {
        self.drain_pending_chats(pending_chats, tasks);
        if pending_chats.is_empty()
            && let Ok(permit) = Arc::clone(&self.task_limit).try_acquire_owned()
        {
            self.spawn_chat_queue(chat, receiver, permit, tasks);
        } else if pending_chats.len() < MAX_PENDING_CHATS {
            pending_chats.push_back((chat, receiver));
        } else {
            self.drop_pending_chat(chat, receiver);
        }
    }

    fn drain_pending_chats(
        self: &Arc<Self>,
        pending_chats: &mut VecDeque<(i64, mpsc::Receiver<TelegramUpdate>)>,
        tasks: &mut JoinSet<()>,
    ) {
        while let Some((chat, receiver)) = pending_chats.pop_front() {
            if let Ok(permit) = Arc::clone(&self.task_limit).try_acquire_owned() {
                self.spawn_chat_queue(chat, receiver, permit, tasks);
            } else {
                pending_chats.push_front((chat, receiver));
                break;
            }
        }
    }

    fn spawn_chat_queue(
        self: &Arc<Self>,
        chat: i64,
        receiver: mpsc::Receiver<TelegramUpdate>,
        permit: OwnedSemaphorePermit,
        tasks: &mut JoinSet<()>,
    ) {
        let worker = Arc::clone(self);
        tasks.spawn(async move {
            let _permit = permit;
            worker.process_chat_queue(chat, receiver).await;
        });
    }

    fn drop_pending_chat(&self, chat: i64, receiver: mpsc::Receiver<TelegramUpdate>) {
        drop(receiver);
        let mut queues = match self.chat_queues.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if queues.get(&chat).is_some_and(mpsc::Sender::is_closed) {
            queues.remove(&chat);
        }
        drop(queues);
        tracing::warn!(
            chat_id = chat,
            max_pending_chats = MAX_PENDING_CHATS,
            "Telegram chat queue dropped because the pending-chat limit is full"
        );
    }

    fn clear_chat_queues(&self) {
        let mut queues = match self.chat_queues.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        queues.clear();
    }

    fn enqueue_chat_update(
        &self,
        mut update: TelegramUpdate,
    ) -> Option<(i64, mpsc::Receiver<TelegramUpdate>)> {
        let chat = update.message.as_ref()?.chat.id;
        let sender_id = update
            .message
            .as_ref()
            .and_then(|message| message.from.as_ref())
            .map(|sender| sender.id);
        let mut queues = match self.chat_queues.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(sender) = queues.get(&chat) {
            match sender.try_send(update) {
                Ok(()) => return None,
                Err(mpsc::error::TrySendError::Full(update)) => {
                    tracing::warn!(
                        chat_id = chat,
                        sender_id = ?sender_id,
                        update_id = update.update_id,
                        queue_len = MAX_CHAT_QUEUE_LEN,
                        "Telegram update dropped because the per-chat queue is full"
                    );
                    return None;
                }
                Err(mpsc::error::TrySendError::Closed(returned)) => {
                    update = returned;
                    queues.remove(&chat);
                }
            }
        }
        let (sender, receiver) = mpsc::channel(MAX_CHAT_QUEUE_LEN);
        if sender.try_send(update).is_err() {
            return None;
        }
        queues.insert(chat, sender);
        Some((chat, receiver))
    }

    async fn process_chat_queue(&self, chat: i64, mut receiver: mpsc::Receiver<TelegramUpdate>) {
        while let Some(update) = receiver.recv().await {
            if let Err(error) = self.process_update(&update).await {
                tracing::warn!(%error, chat_id = chat, "Telegram turn update failed");
            }
            let queue_empty = {
                let mut queues = match self.chat_queues.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if receiver.is_empty() {
                    queues.remove(&chat);
                    true
                } else {
                    false
                }
            };
            if queue_empty {
                break;
            }
        }
    }

    fn should_admit_update(&self, update: &TelegramUpdate) -> bool {
        let Some(message) = update.message.as_ref() else {
            tracing::debug!(
                update_id = update.update_id,
                "Telegram update without a message dropped"
            );
            return false;
        };
        if message.sender_chat.is_some() {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = ?message.from.as_ref().map(|sender| sender.id),
                message_id = message.message_id,
                "Telegram message sent on behalf of a chat dropped"
            );
            return false;
        }
        let Some(sender) = message.from.as_ref() else {
            tracing::debug!(
                chat_id = message.chat.id,
                message_id = message.message_id,
                "Telegram message without a sender dropped"
            );
            return false;
        };
        if sender.is_bot {
            tracing::debug!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                message_id = message.message_id,
                "Telegram bot message dropped"
            );
            return false;
        }
        if self.config.reject_forwarded && message.is_forwarded() {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                message_id = message.message_id,
                "Forwarded Telegram message dropped"
            );
            return false;
        }
        if self.config.private_only && !message.is_private_chat() {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                message_id = message.message_id,
                "Telegram message outside an explicit private chat dropped"
            );
            return false;
        }
        let Some(text) = message
            .text
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        else {
            return false;
        };
        let chat_id = message.chat.id.to_string();
        if !self.config.allowed_chats.is_empty() && !self.config.allowed_chats.contains(&chat_id) {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram message refused by chat allowlist"
            );
            return false;
        }

        if let Some((_, code)) = command(text).filter(|(name, _)| *name == "pair") {
            if !self.config.allow_pairing {
                tracing::warn!(
                    chat_id = message.chat.id,
                    sender_id = sender.id,
                    message_id = message.message_id,
                    "Telegram pairing command dropped because pairing is disabled"
                );
                return false;
            }
            let sender_id = sender.id.to_string();
            if code.is_empty()
                || self
                    .pairing_lock()
                    .is_sender_locked(TELEGRAM_PLATFORM, &sender_id)
            {
                tracing::warn!(
                    chat_id = message.chat.id,
                    sender_id = sender.id,
                    message_id = message.message_id,
                    "Telegram pairing command dropped because the code is empty or sender is locked out"
                );
                return false;
            }
            return true;
        }
        if !self.is_authorized(&sender.id.to_string()) {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram sender refused by user allowlist/pairing policy"
            );
            return false;
        }
        true
    }

    /// Authorize and process one already-received update.
    pub async fn process_update(&self, update: &TelegramUpdate) -> HermesResult<()> {
        if !self.should_admit_update(update) {
            return Ok(());
        }
        let Some(message) = update.message.as_ref() else {
            return Ok(());
        };
        let Some(text) = message
            .text
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        else {
            return Ok(());
        };
        let chat_id = message.chat.id.to_string();

        if command(text).is_some_and(|(name, _)| name == "pair") {
            return self.handle_pair(message, text).await;
        }
        self.process_authorized(message, text, &chat_id).await
    }

    fn pairing_lock(&self) -> MutexGuard<'_, PairingGate> {
        match self.pairing.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn is_authorized(&self, user_id: &str) -> bool {
        self.config.allowed_users.contains(user_id)
            || (self.config.allow_pairing
                && self
                    .pairing_lock()
                    .is_authorized(TELEGRAM_PLATFORM, user_id))
    }

    fn evaluate_pair(&self, message: &TelegramIncomingMessage, text: &str) -> bool {
        let Some(user) = message.from.as_ref() else {
            return false;
        };
        let Some((_, code)) =
            command(text).filter(|(name, code)| *name == "pair" && !code.is_empty())
        else {
            return false;
        };
        let user_id = user.id.to_string();
        let mut gate = self.pairing_lock();
        if gate.is_sender_locked(TELEGRAM_PLATFORM, &user_id) {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = user.id,
                message_id = message.message_id,
                "Telegram pairing command dropped because sender is locked out"
            );
            return false;
        }
        if gate.pair(TELEGRAM_PLATFORM, &user_id, code).is_ok() {
            true
        } else {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = user.id,
                message_id = message.message_id,
                "Telegram pairing attempt refused"
            );
            false
        }
    }

    async fn handle_pair(&self, message: &TelegramIncomingMessage, text: &str) -> HermesResult<()> {
        if !self.evaluate_pair(message, text) {
            return Ok(());
        }
        let chat_id = message.chat.id.to_string();
        self.adapter
            .send_chunked(&chat_id, "Pairing accepted. You may now use Hermes.")
            .await
    }

    async fn process_authorized(
        &self,
        message: &TelegramIncomingMessage,
        text: &str,
        chat_id: &str,
    ) -> HermesResult<()> {
        let session_id = telegram_session_id(message.chat.id);
        if let Some((operator, argument)) = command(text) {
            match operator {
                "start" | "help" if argument.is_empty() => {
                    return self.adapter.send_chunked(chat_id, HELP_TEXT).await;
                }
                "status" if argument.is_empty() => return self.send_status(&session_id).await,
                "stop" if argument.is_empty() => {
                    return self.stop_session_turn(&session_id, chat_id).await;
                }
                "new" if argument.is_empty() => return self.reset_session(&session_id).await,
                "approve" | "deny" if !argument.is_empty() => {
                    return self.resolve_approval(message, operator, argument).await;
                }
                _ if is_operator_name(operator) => {
                    return self
                        .adapter
                        .send_chunked(chat_id, "Invalid operator command. Use /help for usage.")
                        .await;
                }
                _ => {}
            }
        }
        self.run_agent_turn(&session_id, chat_id, text).await
    }

    async fn send_status(&self, session_id: &SessionId) -> HermesResult<()> {
        let chat_id = session_id
            .as_str()
            .strip_prefix("telegram-")
            .unwrap_or(session_id.as_str());
        let messages = self
            .store
            .get_session(session_id)?
            .map_or(0, |session| session.message_count);
        self.store.check_ready()?;
        self.adapter
            .send_chunked(
                chat_id,
                &format!(
                    "Hermes status: ok\nSQLite: ready\nSession: {session_id}\nMessages: {messages}\nPending approvals: {}\nMCP/tools: ready",
                    self.approval_broker.pending_count()
                ),
            )
            .await
    }

    async fn stop_session_turn(&self, session_id: &SessionId, chat_id: &str) -> HermesResult<()> {
        let stopped_result = cancel_session(&self.agent, &self.controls, session_id);
        let denied = self.approval_broker.deny_for_session(session_id.as_str());
        let stopped = stopped_result?;
        self.adapter
            .send_chunked(
                chat_id,
                if stopped || denied {
                    "Active turn stopped."
                } else {
                    "No active turn is running."
                },
            )
            .await
    }

    async fn reset_session(&self, session_id: &SessionId) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        cancel_session(&self.agent, &self.controls, session_id)?;
        let _ = self.approval_broker.deny_for_session(session_id.as_str());
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        let _ = self.store.delete_session(session_id)?;
        self.agent
            .create_session(session_id, TELEGRAM_PLATFORM)
            .await?;
        self.adapter
            .send_chunked(
                &chat.to_string(),
                "Conversation reset. Send a new message to begin.",
            )
            .await
    }

    async fn resolve_approval(
        &self,
        message: &TelegramIncomingMessage,
        operator: &str,
        approval_id: &str,
    ) -> HermesResult<()> {
        let chat_id = message.chat.id.to_string();
        let session_id = telegram_session_id(message.chat.id);
        let Some(sender) = message.from.as_ref() else {
            return Ok(());
        };
        let choice = if operator == "approve" {
            ApprovalChoice::ApproveOnce
        } else {
            ApprovalChoice::Deny
        };
        let safe_approval = crate::server::sanitize_audit_identifier(approval_id);
        if safe_approval == "[invalid]" {
            tracing::warn!(
                target: "hermes::audit::telegram_approval",
                session_key = session_id.as_str(),
                approval_id = "[invalid]",
                decision = ?choice,
                sender_id = sender.id,
                chat_id = message.chat.id,
                "Telegram approval decision rejected because its identifier is invalid"
            );
            return self
                .adapter
                .send_chunked(&chat_id, "Invalid approval ID.")
                .await;
        }
        let accepted =
            self.approval_broker
                .respond_for_session(session_id.as_str(), approval_id, choice);
        if accepted {
            tracing::info!(
                target: "hermes::audit::telegram_approval",
                session_key = session_id.as_str(),
                approval_id = safe_approval,
                decision = ?choice,
                sender_id = sender.id,
                chat_id = message.chat.id,
                "Telegram approval decision accepted"
            );
        } else {
            tracing::warn!(
                target: "hermes::audit::telegram_approval",
                session_key = session_id.as_str(),
                approval_id = safe_approval,
                decision = ?choice,
                sender_id = sender.id,
                chat_id = message.chat.id,
                "Telegram approval decision rejected because no matching session prompt is pending"
            );
        }
        self.adapter
            .send_chunked(
                &chat_id,
                if accepted {
                    "Approval decision recorded."
                } else {
                    "No matching approval prompt is pending."
                },
            )
            .await
    }

    fn chat_lock(&self, chat: i64) -> Arc<AsyncMutex<()>> {
        let mut locks = match self.chat_locks.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        locks.retain(|_, lock| lock.strong_count() > 0);
        if let Some(lock) = locks.get(&chat).and_then(Weak::upgrade) {
            return lock;
        }
        let lock = Arc::new(AsyncMutex::new(()));
        locks.insert(chat, Arc::downgrade(&lock));
        lock
    }

    async fn run_agent_turn(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        text: &str,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        self.agent
            .create_session(session_id, TELEGRAM_PLATFORM)
            .await?;
        let _ = self.adapter.send_chat_action(chat_id, "typing").await;
        let (events_tx, events_rx) = mpsc::channel(crate::server::TURN_EVENT_CHANNEL_CAPACITY);
        let event_task = tokio::spawn(forward_telegram_approvals(
            Arc::clone(&self.adapter),
            Arc::clone(&self.approval_broker),
            session_id.clone(),
            chat_id.to_owned(),
            events_rx,
        ));
        let result = run_controlled_turn_with_broker(
            Arc::clone(&self.agent),
            Arc::clone(&self.controls),
            Some(Arc::clone(&self.approval_broker)),
            session_id.clone(),
            text.to_owned(),
            Some(events_tx),
        )
        .await;
        let _ = event_task.await;
        match result {
            Ok(output) => self.adapter.send_chunked(chat_id, &output.content).await,
            Err(error) => {
                tracing::warn!(%error, "Telegram agent turn failed");
                self.adapter
                    .send_chunked(chat_id, "The Hermes turn failed safely; please retry.")
                    .await
            }
        }
    }
}

const HELP_TEXT: &str = "Hermes operator commands:\n/start, /help — this help\n/status — readiness and session status\n/stop — stop the active turn\n/new — reset this chat's conversation\n/pair <code> — redeem a single-use pairing code\n/approve <id> — approve one pending tool action\n/deny <id> — deny one pending tool action\n\nSend any other text to run a Hermes turn.";

fn command(text: &str) -> Option<(&str, &str)> {
    let trimmed = text.trim();
    let remainder = trimmed.strip_prefix('/')?;
    let (head, argument) = remainder
        .split_once(char::is_whitespace)
        .unwrap_or((remainder, ""));
    let operator = head
        .split_once('@')
        .map_or(head, |(operator, _)| operator)
        .trim();
    if operator.is_empty()
        || !operator
            .chars()
            .all(|character| character.is_ascii_alphabetic() || character == '_')
    {
        return None;
    }
    Some((operator, argument.trim()))
}

fn is_operator_name(operator: &str) -> bool {
    matches!(
        operator,
        "start" | "help" | "status" | "stop" | "new" | "pair" | "approve" | "deny"
    )
}

fn is_pair_update(update: &TelegramUpdate) -> bool {
    update
        .message
        .as_ref()
        .and_then(|message| message.text.as_deref())
        .and_then(command)
        .is_some_and(|(operator, _)| operator == "pair")
}

fn is_out_of_band_update(update: &TelegramUpdate) -> bool {
    update
        .message
        .as_ref()
        .and_then(|message| message.text.as_deref())
        .and_then(command)
        .is_some_and(|(operator, _)| operator != "pair" && is_operator_name(operator))
}

fn telegram_session_id(chat: i64) -> SessionId {
    SessionId(format!("telegram-{chat}"))
}

fn session_chat_id(session_id: &SessionId) -> HermesResult<i64> {
    session_id
        .as_str()
        .strip_prefix("telegram-")
        .ok_or_else(|| HermesError::Validation("not a Telegram session ID".to_owned()))?
        .parse::<i64>()
        .map_err(|_| HermesError::Validation("invalid Telegram chat ID in session".to_owned()))
}

async fn forward_telegram_approvals(
    adapter: Arc<TelegramAdapter>,
    broker: Arc<GatewayApprovalBroker>,
    session_id: SessionId,
    chat_id: String,
    mut events: mpsc::Receiver<AgentEvent>,
) {
    while let Some(event) = events.recv().await {
        if let AgentEvent::ApprovalRequested {
            call_id,
            tool,
            command_preview,
            reason,
            ..
        } = event
        {
            broker.associate_call_id(&call_id, session_id.as_str());
            let message = format!(
                "Approval required for {tool}.\n{reason}\n{command_preview}\n\n/approve {call_id}\n/deny {call_id}"
            );
            let _ = adapter.send_chunked(&chat_id, &message).await;
        }
    }
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow_and_update() {
        return;
    }
    let _ = shutdown.changed().await;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use axum::{Json, Router};
    use hermes_agent::{AgentConfig, ApprovalHandler};
    use hermes_core::{HermesConfig, HermesHome};
    use serde_json::{Value, json};
    use tempfile::{TempDir, tempdir};

    use super::*;
    use crate::adapters::{TelegramChat, TelegramUser};

    const TEST_TOKEN: &str = "synthetic-telegram-token-738291";
    type BeforeGetUpdates = Box<dyn FnOnce() + Send>;

    #[test]
    fn telegram_health_starts_ready_recovers_and_exposes_stable_states() {
        let health = TelegramPollerHealth::default();
        assert_eq!(health.status(), TelegramHealthStatus::Starting);
        assert!(health.is_ready());
        health.mark_ready();
        assert_eq!(health.status(), TelegramHealthStatus::Ready);
        assert!(health.is_ready());

        assert_eq!(TelegramHealthStatus::Starting.as_str(), "starting");
        assert_eq!(TelegramHealthStatus::Ready.as_str(), "ready");
        assert_eq!(TelegramHealthStatus::Degraded.as_str(), "degraded");
        assert_eq!(TelegramHealthStatus::Stopped.as_str(), "stopped");
        assert!(!TelegramHealthStatus::Degraded.is_ready());
        assert!(!TelegramHealthStatus::Stopped.is_ready());
    }

    #[test]
    fn telegram_health_degrades_at_threshold_and_success_resets_failures() {
        let health = TelegramPollerHealth::default();
        for expected in 1..DEFAULT_UNHEALTHY_FAILURE_THRESHOLD {
            health.record_failure();
            assert_eq!(health.consecutive_failures(), expected);
            assert_eq!(health.status(), TelegramHealthStatus::Starting);
        }
        health.record_failure();
        assert_eq!(
            health.consecutive_failures(),
            DEFAULT_UNHEALTHY_FAILURE_THRESHOLD
        );
        assert_eq!(health.status(), TelegramHealthStatus::Degraded);
        assert!(!health.is_ready());

        health.mark_ready();
        assert_eq!(health.status(), TelegramHealthStatus::Ready);
        assert_eq!(health.consecutive_failures(), 0);
    }

    #[test]
    fn telegram_health_stopped_is_sticky() {
        let health = TelegramPollerHealth::default();
        for _ in 0..DEFAULT_UNHEALTHY_FAILURE_THRESHOLD {
            health.record_failure();
        }
        health.mark_stopped();
        health.mark_ready();
        health.record_failure();
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);
        assert_eq!(
            health.consecutive_failures(),
            DEFAULT_UNHEALTHY_FAILURE_THRESHOLD
        );
    }

    #[test]
    fn telegram_health_clamps_zero_threshold_to_one() {
        let health = TelegramPollerHealth::new(0);
        assert_eq!(health.status(), TelegramHealthStatus::Starting);
        health.record_failure();
        assert_eq!(health.status(), TelegramHealthStatus::Degraded);
    }

    #[test]
    fn telegram_health_failure_counter_saturates() {
        let health = TelegramPollerHealth::new(1);
        health.state.store(
            pack_health(LIFECYCLE_STARTING, u32::MAX - 1),
            Ordering::Release,
        );
        health.record_failure();
        assert_eq!(health.consecutive_failures(), u32::MAX);
        health.record_failure();
        assert_eq!(health.consecutive_failures(), u32::MAX);
        assert_eq!(health.status(), TelegramHealthStatus::Degraded);
    }

    #[tokio::test]
    async fn telegram_health_marks_stopped_on_unpolled_drop_and_abort() {
        let fixture = Fixture::new("100", "").await;
        let poller = Arc::clone(&fixture.poller);
        let health = poller.health();
        let (_tx, rx) = watch::channel(false);
        assert_eq!(health.status(), TelegramHealthStatus::Starting);
        drop(poller.run(rx));
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);

        let fixture2 = Fixture::new("100", "").await;
        let poller2 = Arc::clone(&fixture2.poller);
        let health2 = poller2.health();
        let (_tx2, rx2) = watch::channel(false);
        let handle = tokio::spawn(poller2.run(rx2));
        tokio::task::yield_now().await;
        handle.abort();
        let _ = handle.await;
        assert_eq!(health2.status(), TelegramHealthStatus::Stopped);

        let health3 = Arc::new(TelegramPollerHealth::default());
        let guard_health = Arc::clone(&health3);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = StopGuard(guard_health);
            panic!("simulated unwind");
        }));
        assert!(panicked.is_err());
        assert_eq!(health3.status(), TelegramHealthStatus::Stopped);
    }

    #[derive(Clone, Default)]
    struct MockApi {
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        updates: Arc<Mutex<VecDeque<Value>>>,
        oversized: Arc<AtomicBool>,
        get_updates_failures: Arc<AtomicUsize>,
        before_get_updates: Arc<Mutex<Option<BeforeGetUpdates>>>,
    }

    impl MockApi {
        fn push_update(&self, update: &TelegramUpdate) {
            self.updates.lock().unwrap().push_back(json!([update]));
        }

        fn sent_texts(&self) -> Vec<String> {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "sendMessage")
                .filter_map(|(_, payload)| {
                    payload
                        .get("text")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .collect()
        }

        fn poll_offsets(&self) -> Vec<Option<i64>> {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "getUpdates")
                .map(|(_, payload)| payload.get("offset").and_then(Value::as_i64))
                .collect()
        }
    }

    async fn bot_request(
        State(api): State<MockApi>,
        Path((_token, method)): Path<(String, String)>,
        Json(payload): Json<Value>,
    ) -> Response {
        api.calls.lock().unwrap().push((method.clone(), payload));
        if method == "getUpdates" && api.oversized.swap(false, Ordering::SeqCst) {
            return Response::new(Body::from(format!(
                "{{\"result\": \"{}\"}}",
                "a".repeat(crate::adapters::TELEGRAM_MAX_RESPONSE_BYTES + 1)
            )));
        }
        if method == "getUpdates"
            && let Some(callback) = api.before_get_updates.lock().unwrap().take()
        {
            callback();
        }
        let should_fail = method == "getUpdates"
            && api
                .get_updates_failures
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok();
        if should_fail {
            return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        let result = if method == "getUpdates" {
            api.updates
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| json!([]))
        } else {
            json!({})
        };
        Json(json!({"ok": true, "result": result})).into_response()
    }

    async fn spawn_api() -> (MockApi, String, tokio::task::JoinHandle<()>) {
        let api = MockApi::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(bot_request))
            .with_state(api.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (api, format!("http://{address}"), task)
    }

    struct Fixture {
        poller: Arc<TelegramPoller>,
        adapter: Arc<TelegramAdapter>,
        api: MockApi,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        broker: Arc<GatewayApprovalBroker>,
        server: tokio::task::JoinHandle<()>,
        directory: TempDir,
    }

    impl Fixture {
        async fn new(users: &str, chats: &str) -> Self {
            let directory = tempdir().unwrap();
            let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
            home.ensure_layout().unwrap();
            let workspace = directory.path().join("workspace");
            std::fs::create_dir_all(&workspace).unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            let agent = Arc::new(
                AIAgent::new_scripted(
                    AgentConfig {
                        config: HermesConfig::default(),
                        context_window: 128_000,
                        workspace_root: workspace,
                        home,
                    },
                    Arc::clone(&store),
                    (0..16).map(|_| "mock agent reply".to_owned()).collect(),
                )
                .unwrap(),
            );
            Self::finish(
                users,
                chats,
                agent,
                store,
                Arc::new(GatewayApprovalBroker::new()),
                directory,
            )
            .await
        }

        async fn with_agent(users: &str, chats: &str, agent: Arc<dyn GatewayAgent>) -> Self {
            Self::with_agent_and_broker(users, chats, agent, Arc::new(GatewayApprovalBroker::new()))
                .await
        }

        async fn with_agent_and_broker(
            users: &str,
            chats: &str,
            agent: Arc<dyn GatewayAgent>,
            broker: Arc<GatewayApprovalBroker>,
        ) -> Self {
            let directory = tempdir().unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            Self::finish(users, chats, agent, store, broker, directory).await
        }

        async fn finish(
            users: &str,
            chats: &str,
            agent: Arc<dyn GatewayAgent>,
            store: Arc<StateStore>,
            broker: Arc<GatewayApprovalBroker>,
            directory: TempDir,
        ) -> Self {
            let (api, base, server) = spawn_api().await;
            let adapter = Arc::new(
                TelegramAdapter::with_loopback_api_base(TEST_TOKEN, base, "unused-adapter-gate")
                    .unwrap(),
            );
            let pairing = Arc::new(Mutex::new(PairingGate::new(b"poller-pairing-key").unwrap()));
            let mut config = TelegramPollerConfig::from_lists(users, chats).unwrap();
            config.poll_timeout_secs = 0;
            config.max_backoff = Duration::from_millis(10);
            let poller = Arc::new(TelegramPoller::new_for_test(
                Arc::clone(&adapter),
                agent,
                Arc::clone(&store),
                Arc::clone(&pairing),
                Arc::clone(&broker),
                config,
            ));
            Self {
                poller,
                adapter,
                api,
                store,
                pairing,
                broker,
                server,
                directory,
            }
        }

        fn poller_with_offset_path(&self, path: PathBuf) -> Arc<TelegramPoller> {
            let config = self.poller.config.clone().with_offset_path(path);
            Arc::new(TelegramPoller::new_for_test(
                Arc::clone(&self.adapter),
                Arc::clone(&self.poller.agent),
                Arc::clone(&self.store),
                Arc::clone(&self.pairing),
                Arc::clone(&self.poller.approval_broker),
                config,
            ))
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn update(update_id: i64, user_id: i64, chat_id: i64, text: &str) -> TelegramUpdate {
        TelegramUpdate {
            update_id,
            message: Some(TelegramIncomingMessage {
                message_id: update_id,
                from: Some(TelegramUser {
                    id: user_id,
                    is_bot: false,
                }),
                chat: TelegramChat {
                    id: chat_id,
                    chat_type: None,
                },
                text: Some(text.to_owned()),
                sender_chat: None,
                forward_origin: None,
                forward_date: None,
                is_automatic_forward: None,
                forward_from: None,
                forward_from_chat: None,
                forward_sender_name: None,
            }),
        }
    }

    struct RecordingAgent {
        prompts: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for RecordingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            Ok(crate::server::TurnOutput {
                content: prompt.to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    struct FifoAgent {
        prompts: Arc<Mutex<Vec<String>>>,
        release_first: watch::Sender<bool>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for FifoAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            if prompt == "first" {
                let mut released = self.release_first.subscribe();
                tokio::select! {
                    changed = released.changed() => {
                        if changed.is_err() {
                            return Err(HermesError::Cancelled("test release dropped".to_owned()));
                        }
                    }
                    _ = cancel.changed() => {
                        return Err(HermesError::Cancelled("test turn cancelled".to_owned()));
                    }
                }
            }
            Ok(crate::server::TurnOutput {
                content: prompt.to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    struct ParkingApprovalAgent {
        broker: Arc<GatewayApprovalBroker>,
        denied: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for ParkingApprovalAgent {
        async fn execute_turn(
            &self,
            session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            let approval = self
                .broker
                .request_approval(hermes_agent::ApprovalRequest::new(
                    session_id.clone(),
                    "terminal".to_owned(),
                    json!({"command": "sudo id"}),
                    "test approval".to_owned(),
                    hermes_security::RiskLevel::High,
                ));
            tokio::pin!(approval);
            tokio::select! {
                biased;
                choice = &mut approval => {
                    let choice = choice?;
                    self.denied.store(choice == ApprovalChoice::Deny, Ordering::SeqCst);
                    Ok(crate::server::TurnOutput {
                        content: "approval completed".to_owned(),
                        usage: hermes_core::TokenUsage::default(),
                    })
                }
                _ = cancel.changed() => {
                    Err(HermesError::Cancelled("parked turn cancelled".to_owned()))
                }
            }
        }
    }

    async fn recording_fixture() -> (Fixture, Arc<Mutex<Vec<String>>>) {
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let agent = Arc::new(RecordingAgent {
            prompts: Arc::clone(&prompts),
        });
        let fixture = Fixture::with_agent("42", "", agent).await;
        (fixture, prompts)
    }

    async fn wait_for_texts(api: &MockApi, count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while api.sent_texts().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_prompts(prompts: &Arc<Mutex<Vec<String>>>, count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while prompts.lock().unwrap().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_health(health: &TelegramPollerHealth, status: TelegramHealthStatus) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while health.status() != status {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_polls(api: &MockApi, count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while api.poll_offsets().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn forwarded_and_chat_sender_messages_are_deserialized_and_rejected() {
        let fixture = Fixture::new("42", "").await;
        let base = json!({
            "message_id": 1,
            "from": {"id": 42, "is_bot": false},
            "chat": {"id": 7, "type": "private"},
            "text": "untrusted input"
        });
        let cases = [
            ("forward_origin", json!({"type": "user"}), true),
            ("forward_date", json!(1_700_000_000), true),
            ("is_automatic_forward", json!(true), true),
            ("forward_from", json!({"id": 77, "is_bot": false}), true),
            (
                "forward_from_chat",
                json!({"id": -100, "type": "channel"}),
                true,
            ),
            ("forward_sender_name", json!("hidden sender"), true),
            ("sender_chat", json!({"id": -100, "type": "channel"}), false),
        ];

        for (index, (field, value, forwarded)) in cases.into_iter().enumerate() {
            let mut payload = base.clone();
            payload[field] = value;
            let message: TelegramIncomingMessage = serde_json::from_value(payload).unwrap();
            assert!(message.is_private_chat());
            assert_eq!(message.is_forwarded(), forwarded, "{field}");
            fixture
                .poller
                .process_update(&TelegramUpdate {
                    update_id: i64::try_from(index).unwrap() + 1,
                    message: Some(message),
                })
                .await
                .unwrap();
        }

        let mut not_forwarded = base;
        not_forwarded["is_automatic_forward"] = json!(false);
        let message: TelegramIncomingMessage = serde_json::from_value(not_forwarded).unwrap();
        assert!(!message.is_forwarded());

        assert_eq!(fixture.api.sent_texts().len(), 0);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);
    }

    #[tokio::test]
    async fn private_only_rejects_groups_and_missing_type_but_accepts_private() {
        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = true;

        for (update_id, chat_type) in [(1, Some("group")), (2, Some("supergroup")), (3, None)] {
            let mut update = update(update_id, 42, 7, "hello");
            update.message.as_mut().unwrap().chat.chat_type = chat_type.map(str::to_owned);
            fixture.poller.process_update(&update).await.unwrap();
        }
        assert_eq!(fixture.api.sent_texts().len(), 0);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);

        let mut private = update(4, 42, 7, "hello");
        private.message.as_mut().unwrap().chat.chat_type = Some("private".to_owned());
        assert!(private.message.as_ref().unwrap().is_private_chat());
        fixture.poller.process_update(&private).await.unwrap();
        assert_eq!(fixture.api.sent_texts(), vec!["mock agent reply"]);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn empty_and_locked_pair_are_dropped_before_admission_and_audit_ids_are_sanitized() {
        let fixture = Fixture::new("", "").await;
        assert!(fixture.poller.config.allow_pairing);
        assert!(
            !fixture
                .poller
                .should_admit_update(&update(1, 51, 7, "/pair"))
        );
        assert!(
            !fixture
                .poller
                .should_admit_update(&update(2, 51, 7, "/pair   "))
        );
        for i in 3..=7 {
            let _ = fixture
                .pairing
                .lock()
                .unwrap()
                .pair(TELEGRAM_PLATFORM, "51", "wrong");
            if i == 7 {
                assert!(
                    fixture
                        .pairing
                        .lock()
                        .unwrap()
                        .is_sender_locked(TELEGRAM_PLATFORM, "51")
                );
            }
        }
        // Locked sender 51 is dropped before admission, while sender 52 is unaffected
        // and admins can still issue a code for sender 52 to redeem.
        assert!(
            !fixture
                .poller
                .should_admit_update(&update(8, 51, 7, "/pair 12345678"))
        );
        assert!(
            fixture
                .poller
                .should_admit_update(&update(8, 52, 8, "/pair 12345678"))
        );
        assert!(
            !fixture
                .pairing
                .lock()
                .unwrap()
                .is_sender_locked(TELEGRAM_PLATFORM, "52")
        );
        let fresh_code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .poller
            .process_update(&update(10, 52, 8, &format!("/pair {fresh_code}")))
            .await
            .unwrap();
        assert!(
            fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized(TELEGRAM_PLATFORM, "52")
        );
        assert_eq!(fixture.api.sent_texts().len(), 1);

        assert_eq!(
            crate::server::sanitize_audit_identifier("telegram-42:call_1.a"),
            "telegram-42:call_1.a"
        );
        assert_eq!(crate::server::sanitize_audit_identifier(""), "[invalid]");
        assert_eq!(
            crate::server::sanitize_audit_identifier("ok\nforged=true"),
            "[invalid]"
        );
        assert_eq!(
            crate::server::sanitize_audit_identifier(&"a".repeat(129)),
            "[invalid]"
        );
        assert!(!fixture.poller.approval_broker.respond_for_session(
            "telegram-42",
            "",
            ApprovalChoice::ApproveOnce
        ));
        assert!(!fixture.poller.approval_broker.respond_for_session(
            "telegram-42\ninjected",
            "call-1",
            ApprovalChoice::ApproveOnce
        ));

        // Even if another adapter paired user 77 on the shared gate, allow_pairing == false rejects them.
        let strict = Fixture::new("42", "").await;
        let code = strict.pairing.lock().unwrap().issue_code().unwrap();
        strict
            .pairing
            .lock()
            .unwrap()
            .pair(TELEGRAM_PLATFORM, "77", &code)
            .unwrap();
        assert!(
            !strict
                .poller
                .should_admit_update(&update(9, 77, 9, "hello"))
        );
    }

    #[tokio::test]
    async fn disabled_pairing_does_not_consume_global_gate_attempts() {
        let fixture = Fixture::new("42", "").await;
        assert!(!fixture.poller.config.allow_pairing);
        assert!(
            TelegramPollerConfig::from_lists("", "")
                .unwrap()
                .allow_pairing
        );
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();

        for update_id in 1..=5 {
            fixture
                .poller
                .process_update(&update(update_id, 51, 7, "/pair definitely-wrong"))
                .await
                .unwrap();
        }

        assert_eq!(fixture.api.sent_texts().len(), 0);
        assert!(!fixture.pairing.lock().unwrap().is_locked());
        assert!(
            !fixture
                .pairing
                .lock()
                .unwrap()
                .is_sender_locked(TELEGRAM_PLATFORM, "51")
        );
        fixture
            .pairing
            .lock()
            .unwrap()
            .pair(TELEGRAM_PLATFORM, "51", &code)
            .unwrap();
    }

    #[tokio::test]
    async fn run_drops_unauthorized_updates_before_queue_or_task_allocation() {
        let fixture = Fixture::new("42", "").await;
        let _permits = (0..MAX_UPDATE_TASKS)
            .map(|_| {
                Arc::clone(&fixture.poller.task_limit)
                    .try_acquire_owned()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(1, 99, 7, "hello"),
            update(2, 99, 7, "/stop")
        ]));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let next_poll_started =
                    fixture
                        .api
                        .calls
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|(method, payload)| {
                            method == "getUpdates"
                                && payload.get("offset").and_then(Value::as_i64) == Some(3)
                        });
                if next_poll_started {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(fixture.poller.chat_queues.lock().unwrap().len(), 0);
        assert_eq!(fixture.poller.chat_locks.lock().unwrap().len(), 0);
        assert_eq!(fixture.poller.task_limit.available_permits(), 0);
        assert_eq!(fixture.api.sent_texts().len(), 0);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn per_chat_queue_capacity_is_bounded() {
        let fixture = Fixture::new("42", "").await;
        let (chat, mut receiver) = fixture
            .poller
            .enqueue_chat_update(update(0, 42, 7, "first"))
            .unwrap();
        assert_eq!(chat, 7);
        let limit = i64::try_from(MAX_CHAT_QUEUE_LEN).unwrap();
        for update_id in 1..limit {
            assert!(
                fixture
                    .poller
                    .enqueue_chat_update(update(update_id, 42, 7, "queued"))
                    .is_none()
            );
        }
        assert_eq!(receiver.len(), MAX_CHAT_QUEUE_LEN);
        assert!(
            fixture
                .poller
                .enqueue_chat_update(update(limit, 42, 7, "overflow"))
                .is_none()
        );
        assert_eq!(receiver.len(), MAX_CHAT_QUEUE_LEN);

        let mut queued_ids = Vec::new();
        while let Ok(queued) = receiver.try_recv() {
            queued_ids.push(queued.update_id);
        }
        assert_eq!(queued_ids, (0..limit).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn idle_chat_locks_are_pruned_and_live_locks_are_shared() {
        let fixture = Fixture::new("42", "").await;
        let first = fixture.poller.chat_lock(7);
        let same = fixture.poller.chat_lock(7);
        assert!(Arc::ptr_eq(&first, &same));
        drop(same);
        drop(first);

        let _live = fixture.poller.chat_lock(8);
        let locks = fixture.poller.chat_locks.lock().unwrap();
        assert_eq!(locks.len(), 1);
        assert!(locks.contains_key(&8));
    }

    #[tokio::test]
    async fn allowlist_and_chat_policy_are_fail_closed() {
        let fixture = Fixture::new("42", "-100").await;
        fixture
            .poller
            .process_update(&update(1, 42, -100, "hello"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts(), vec!["mock agent reply"]);

        fixture
            .poller
            .process_update(&update(2, 99, -100, "/status"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, -200, "/status"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 1);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn pair_redemption_admits_sender_without_an_allowlist() {
        let fixture = Fixture::new("", "-100").await;
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .poller
            .process_update(&update(1, 51, -100, &format!("/pair {code}")))
            .await
            .unwrap();
        assert!(
            fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized(TELEGRAM_PLATFORM, "51")
        );
        fixture
            .poller
            .process_update(&update(2, 51, -100, "hello"))
            .await
            .unwrap();
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "mock agent reply")
        );

        fixture
            .poller
            .process_update(&update(3, 52, -100, "/help"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 2);
    }

    #[tokio::test]
    async fn pair_flood_is_isolated_from_oob_controls_and_silent_on_refusal() {
        let fixture = Fixture::new("", "").await;
        assert!(fixture.poller.config.allow_pairing);

        // Authorize operator 42 via pairing.
        let op_code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .pairing
            .lock()
            .unwrap()
            .pair(TELEGRAM_PLATFORM, "42", &op_code)
            .unwrap();

        let approved_one = fixture.broker.register("telegram-42");
        fixture.broker.associate_call_id("live-call", "telegram-42");

        // 40 invalid /pair attempts from one sender ahead of an authorized /approve
        // in the same batch must lock out sender 99 synchronously without dropping
        // the /approve or sending outbound refusal replies.
        let mut batch: Vec<TelegramUpdate> = (1_i64..=40)
            .map(|id| update(id, 99, 99, &format!("/pair wrong-{id}")))
            .collect();
        batch.push(update(41, 42, 42, "/approve live-call"));
        fixture.api.updates.lock().unwrap().push_back(json!(batch));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), approved_one)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert!(
            fixture
                .pairing
                .lock()
                .unwrap()
                .is_sender_locked(TELEGRAM_PLATFORM, "99")
        );

        // Eight distinct unauthenticated senders sending 4 invalid /pair each
        // (32 total) ahead of another authorized /approve must also stay silent
        // and leave OOB permits unaffected.
        let approved_two = fixture.broker.register("telegram-42");
        fixture
            .broker
            .associate_call_id("live-call-2", "telegram-42");
        let mut spread_batch = Vec::new();
        let mut next_id = 50_i64;
        for sender in 100_i64..108 {
            for attempt in 0..4 {
                spread_batch.push(update(
                    next_id,
                    sender,
                    sender,
                    &format!("/pair nope-{sender}-{attempt}"),
                ));
                next_id += 1;
            }
        }
        spread_batch.push(update(next_id, 42, 42, "/approve live-call-2"));
        fixture
            .api
            .updates
            .lock()
            .unwrap()
            .push_back(json!(spread_batch));

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), approved_two)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let sent = fixture.api.sent_texts();
        assert!(
            !sent
                .iter()
                .any(|text| text.contains("Pairing refused") || text.contains("Usage: /pair")),
            "unexpected refusal reply: {sent:?}"
        );
        assert_eq!(
            fixture.poller.oob_task_limit.available_permits(),
            MAX_OOB_TASKS
        );

        // Direct process_update stays silent on refusal and confirms valid pairing.
        let before = fixture.api.sent_texts().len();
        fixture
            .poller
            .process_update(&update(200, 200, 200, "/pair invalid"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), before);

        let valid_code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .poller
            .process_update(&update(201, 201, 201, &format!("/pair {valid_code}")))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), before + 1);
        assert!(
            fixture
                .api
                .sent_texts()
                .last()
                .unwrap()
                .contains("Pairing accepted")
        );
    }

    #[tokio::test]
    async fn status_new_and_approval_commands_use_real_gateway_state() {
        let fixture = Fixture::new("42", "").await;
        fixture
            .poller
            .process_update(&update(1, 42, 7, "/status"))
            .await
            .unwrap();
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text.contains("SQLite: ready"))
        );

        fixture
            .poller
            .process_update(&update(2, 42, 7, "hello"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, 7, "/new"))
            .await
            .unwrap();
        let messages = fixture
            .store
            .load_messages(&SessionId("telegram-7".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, hermes_core::Role::System);

        let approved = fixture.broker.register("telegram-7");
        fixture
            .poller
            .process_update(&update(4, 42, 7, "/approve telegram-7"))
            .await
            .unwrap();
        assert_eq!(approved.await.unwrap(), ApprovalChoice::ApproveOnce);
        fixture
            .broker
            .associate_call_id("approval-deny", "telegram-7");
        let denied = fixture.broker.register("telegram-7");
        fixture
            .poller
            .process_update(&update(5, 42, 7, "/deny approval-deny"))
            .await
            .unwrap();
        assert_eq!(denied.await.unwrap(), ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn approvals_are_scoped_to_their_telegram_chat_and_aliases() {
        let fixture = Fixture::new("42", "").await;
        let chat_b = fixture.broker.register("telegram-8");
        fixture
            .broker
            .associate_call_id("chat-b-call", "telegram-8");
        let websocket = fixture.broker.register("ws-session-9");

        for (update_id, approval_id) in [
            (10, "current"),
            (11, "telegram-8"),
            (12, "chat-b-call"),
            (13, "ws-session-9"),
        ] {
            fixture
                .poller
                .process_update(&update(
                    update_id,
                    42,
                    7,
                    &format!("/approve {approval_id}"),
                ))
                .await
                .unwrap();
            assert_eq!(fixture.broker.pending_count(), 2, "{approval_id}");
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec!["No matching approval prompt is pending."; 4]
        );

        fixture
            .poller
            .process_update(&update(14, 42, 8, "/approve chat-b-call"))
            .await
            .unwrap();
        assert_eq!(chat_b.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 1);

        let own_session = fixture.broker.register("telegram-8");
        fixture
            .poller
            .process_update(&update(15, 42, 8, "/approve telegram-8"))
            .await
            .unwrap();
        assert_eq!(own_session.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert!(!fixture.broker.respond_for_session(
            "telegram-7",
            "ws-session-9",
            ApprovalChoice::Deny
        ));
        assert!(fixture.broker.deny_for_session("ws-session-9"));
        assert_eq!(websocket.await.unwrap(), ApprovalChoice::Deny);
        assert_eq!(fixture.broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn new_denies_and_cancels_a_parked_turn_before_resetting() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let denied = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(ParkingApprovalAgent {
            broker: Arc::clone(&broker),
            denied: Arc::clone(&denied),
        });
        let fixture = Fixture::with_agent_and_broker("42", "", agent, broker).await;
        let poller = Arc::clone(&fixture.poller);
        let turn = tokio::spawn(async move {
            poller
                .process_update(&update(20, 42, 7, "needs approval"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while fixture.broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        fixture.broker.associate_call_id("reset-call", "telegram-7");

        tokio::time::timeout(
            Duration::from_secs(1),
            fixture.poller.process_update(&update(21, 42, 7, "/new")),
        )
        .await
        .unwrap()
        .unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(denied.load(Ordering::SeqCst));
        assert_eq!(fixture.broker.pending_count(), 0);
        assert!(!fixture.broker.respond_for_session(
            "telegram-7",
            "reset-call",
            ApprovalChoice::ApproveOnce
        ));
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text.starts_with("Conversation reset."))
        );
    }

    #[tokio::test]
    async fn same_batch_turns_are_fifo_while_approval_runs_out_of_band() {
        let (release_first, _release_receiver) = watch::channel(false);
        let agent = Arc::new(FifoAgent {
            prompts: Arc::new(Mutex::new(Vec::new())),
            release_first,
        });
        let prompts = Arc::clone(&agent.prompts);
        let release_first = agent.release_first.clone();
        let fixture = Fixture::with_agent("42", "", agent).await;
        let approved = fixture.broker.register("telegram-7");
        fixture.broker.associate_call_id("live-call", "telegram-7");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(30, 42, 7, "first"),
            update(31, 42, 7, "second"),
            update(32, 42, 7, "/approve live-call")
        ]));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(1), async {
            while prompts.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(*prompts.lock().unwrap(), vec!["first"]);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), approved)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(*prompts.lock().unwrap(), vec!["first"]);
        release_first.send(true).unwrap();
        wait_for_texts(&fixture.api, 3).await;
        let turn_replies: Vec<String> = fixture
            .api
            .sent_texts()
            .into_iter()
            .filter(|text| matches!(text.as_str(), "first" | "second"))
            .collect();
        assert_eq!(turn_replies, vec!["first", "second"]);
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn oob_commands_run_with_saturated_chat_workers_and_a_pending_chat() {
        let (release_first, _release_receiver) = watch::channel(false);
        let agent = Arc::new(FifoAgent {
            prompts: Arc::new(Mutex::new(Vec::new())),
            release_first,
        });
        let prompts = Arc::clone(&agent.prompts);
        let fixture = Fixture::with_agent("42", "", agent).await;
        let initial_updates: Vec<TelegramUpdate> = (1..=MAX_UPDATE_TASKS)
            .map(|index| {
                let id = i64::try_from(index).unwrap();
                update(id, 42, id, "first")
            })
            .collect();
        fixture
            .api
            .updates
            .lock()
            .unwrap()
            .push_back(json!(initial_updates));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(2), async {
            while prompts.lock().unwrap().len() < MAX_UPDATE_TASKS {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(fixture.poller.task_limit.available_permits(), 0);

        // The approval is ahead of chat 33 and /stop is behind it. Both must run
        // even though chat 33 cannot acquire a chat worker permit.
        let approved = fixture.broker.register("telegram-98");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(100, 42, 98, "/approve telegram-98"),
            update(101, 42, 33, "first"),
            update(102, 42, 99, "/stop")
        ]));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), approved)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );
        wait_for_texts(&fixture.api, 2).await;
        assert_eq!(prompts.lock().unwrap().len(), MAX_UPDATE_TASKS);
        assert!(fixture.poller.chat_queues.lock().unwrap().contains_key(&33));
        let texts = fixture.api.sent_texts();
        assert!(
            texts
                .iter()
                .any(|text| text == "Approval decision recorded.")
        );
        assert!(
            texts
                .iter()
                .any(|text| text == "No active turn is running.")
        );

        // A later batch must retain the same guarantee while chat 33 remains parked.
        let later_approval = fixture.broker.register("telegram-97");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(103, 42, 99, "/stop"),
            update(104, 42, 97, "/approve telegram-97")
        ]));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), later_approval)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );
        wait_for_texts(&fixture.api, 4).await;
        assert_eq!(prompts.lock().unwrap().len(), MAX_UPDATE_TASKS);
        assert_eq!(fixture.poller.task_limit.available_permits(), 0);
        let texts = fixture.api.sent_texts();
        assert_eq!(
            texts
                .iter()
                .filter(|text| text.as_str() == "Approval decision recorded.")
                .count(),
            2
        );
        assert_eq!(
            texts
                .iter()
                .filter(|text| text.as_str() == "No active turn is running.")
                .count(),
            2
        );

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(fixture.poller.chat_queues.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn stop_runs_out_of_band_to_cancel_active_turn_in_poller_loop() {
        let (release_first, _release_receiver) = watch::channel(false);
        let agent = Arc::new(FifoAgent {
            prompts: Arc::new(Mutex::new(Vec::new())),
            release_first,
        });
        let prompts = Arc::clone(&agent.prompts);
        let fixture = Fixture::with_agent("42", "", agent).await;
        fixture.api.push_update(&update(40, 42, 7, "first"));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(1), async {
            while prompts.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        // Queue a follow-up turn and /stop together while "first" is still blocked.
        // /stop must bypass the per-chat queue and interrupt "first" out-of-band.
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(41, 42, 7, "second"),
            update(42, 42, 7, "/stop")
        ]));

        wait_for_texts(&fixture.api, 3).await;
        let texts = fixture.api.sent_texts();
        assert!(texts.iter().any(|text| text == "Active turn stopped."));
        assert!(texts.iter().any(|text| text == "second"));
        assert!(!texts.iter().any(|text| text == "first"));
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn stop_denies_parked_turn_preserves_session_and_enforces_authorization() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let denied = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(ParkingApprovalAgent {
            broker: Arc::clone(&broker),
            denied: Arc::clone(&denied),
        });
        let fixture = Fixture::with_agent_and_broker("42", "7", agent, broker).await;
        let session_id = SessionId("telegram-7".to_owned());
        let now = chrono::Utc::now();
        let session = hermes_core::SessionMetadata {
            id: session_id.clone(),
            title: "Telegram chat".to_owned(),
            platform: TELEGRAM_PLATFORM.to_owned(),
            provider: "mock".to_owned(),
            model: "mock-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        fixture.store.create_session(&session).unwrap();
        fixture
            .store
            .append_message(&session_id, &hermes_core::Message::user("keep transcript"))
            .unwrap();

        let poller = Arc::clone(&fixture.poller);
        let turn = tokio::spawn(async move {
            poller
                .process_update(&update(50, 42, 7, "needs approval"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while fixture.broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        // Unauthorized sender and disallowed chat cannot stop the active turn.
        fixture
            .poller
            .process_update(&update(51, 99, 7, "/stop"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(52, 42, 8, "/stop"))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(fixture.api.sent_texts().len(), 0);

        // Unexpected arguments fail closed as an invalid operator command.
        fixture
            .poller
            .process_update(&update(53, 42, 7, "/stop extra"))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(
            fixture.api.sent_texts(),
            vec!["Invalid operator command. Use /help for usage."]
        );

        // Authorized /stop cancels the parked turn and preserves the session.
        tokio::time::timeout(
            Duration::from_secs(1),
            fixture.poller.process_update(&update(54, 42, 7, "/stop")),
        )
        .await
        .unwrap()
        .unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(denied.load(Ordering::SeqCst));
        assert_eq!(fixture.broker.pending_count(), 0);
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "Active turn stopped.")
        );
        let messages = fixture.store.load_messages(&session_id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "keep transcript");

        // Stopping an idle chat reports that no active turn is running.
        fixture
            .poller
            .process_update(&update(55, 42, 7, "/stop"))
            .await
            .unwrap();
        assert_eq!(
            fixture.api.sent_texts().last().map(String::as_str),
            Some("No active turn is running.")
        );
    }

    #[tokio::test]
    async fn get_updates_parses_real_api_envelopes_and_enforces_body_cap() {
        let fixture = Fixture::new("42", "").await;
        fixture.api.push_update(&update(90, 42, 7, "/help"));
        let updates = fixture.adapter.get_updates(Some(89), 0).await.unwrap();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].update_id, 90);
        assert_eq!(updates[0].message.as_ref().unwrap().chat.id, 7);

        fixture.api.oversized.store(true, Ordering::SeqCst);
        let error = fixture.adapter.get_updates(None, 0).await.unwrap_err();
        assert!(error.to_string().contains("exceeds"));
        assert!(!error.to_string().contains(TEST_TOKEN));
    }

    #[tokio::test]
    async fn delivery_preserves_utf8_and_errors_never_expose_the_token() {
        let fixture = Fixture::new("42", "").await;
        let text = "🦀".repeat(5_000);
        fixture.adapter.send_chunked("7", &text).await.unwrap();
        let chunks = fixture.api.sent_texts();
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 4_096));
        assert_eq!(chunks.concat(), text);
        assert!(!format!("{:?}", fixture.adapter).contains(TEST_TOKEN));

        fixture.server.abort();
        let error = fixture.adapter.get_updates(None, 0).await.unwrap_err();
        assert!(!error.to_string().contains(TEST_TOKEN), "{error}");
    }

    #[tokio::test]
    async fn persisted_offset_survives_restart_and_replayed_updates_are_skipped() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture
            .directory
            .path()
            .join("state")
            .join("telegram_offset");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(10, 42, 7, "first"),
            update(11, 42, 7, "second")
        ]));
        let first_poller = fixture.poller_with_offset_path(offset_path.clone());
        first_poller.validate_offset_store().await.unwrap();
        let (first_shutdown, first_receiver) = watch::channel(false);
        let worker = Arc::clone(&first_poller);
        let first_task = tokio::spawn(async move { worker.run(first_receiver).await });

        wait_for_prompts(&prompts, 2).await;
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);
        assert_eq!(std::fs::read_to_string(&offset_path).unwrap(), "12\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&offset_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        first_shutdown.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), first_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let previous_poll_count = fixture.api.poll_offsets().len();
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(10, 42, 7, "replayed-ten"),
            update(11, 42, 7, "replayed-eleven"),
            update(12, 42, 7, "fresh-twelve")
        ]));
        let second_poller = fixture.poller_with_offset_path(offset_path.clone());
        second_poller.validate_offset_store().await.unwrap();
        let (second_shutdown, second_receiver) = watch::channel(false);
        let second_task = tokio::spawn(async move { second_poller.run(second_receiver).await });

        wait_for_prompts(&prompts, 3).await;
        wait_for_polls(&fixture.api, previous_poll_count + 1).await;
        let offsets = fixture.api.poll_offsets();
        assert_eq!(offsets[previous_poll_count], Some(12));
        assert_eq!(std::fs::read_to_string(&offset_path).unwrap(), "13\n");
        assert_eq!(
            *prompts.lock().unwrap(),
            vec!["first", "second", "fresh-twelve"]
        );
        second_shutdown.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), second_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn duplicate_ids_within_one_batch_execute_once_and_advance_once() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("duplicate-offset");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(20, 42, 7, "first-twenty"),
            update(20, 42, 7, "duplicate-twenty")
        ]));
        let poller = fixture.poller_with_offset_path(offset_path.clone());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_prompts(&prompts, 1).await;
        assert_eq!(std::fs::read_to_string(&offset_path).unwrap(), "21\n");
        assert_eq!(*prompts.lock().unwrap(), vec!["first-twenty"]);
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn out_of_order_ids_within_one_batch_both_execute_and_use_max_offset() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("out-of-order-offset");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(22, 42, 7, "twenty-two"),
            update(21, 42, 7, "twenty-one")
        ]));
        let poller = fixture.poller_with_offset_path(offset_path.clone());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_prompts(&prompts, 2).await;
        assert_eq!(*prompts.lock().unwrap(), vec!["twenty-two", "twenty-one"]);
        assert_eq!(std::fs::read_to_string(&offset_path).unwrap(), "23\n");
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn health_tracks_poll_success_failures_recovery_and_shutdown() {
        let fixture = Fixture::new("42", "").await;
        let health = fixture.poller.health();
        assert_eq!(health.status(), TelegramHealthStatus::Starting);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = Arc::clone(&fixture.poller);
        let task = tokio::spawn(async move { worker.run(shutdown_rx).await });

        wait_for_health(&health, TelegramHealthStatus::Ready).await;
        assert_eq!(health.consecutive_failures(), 0);

        fixture
            .api
            .get_updates_failures
            .store(usize::MAX, Ordering::SeqCst);
        wait_for_health(&health, TelegramHealthStatus::Degraded).await;
        assert!(health.consecutive_failures() >= DEFAULT_UNHEALTHY_FAILURE_THRESHOLD);

        fixture.api.get_updates_failures.store(0, Ordering::SeqCst);
        wait_for_health(&health, TelegramHealthStatus::Ready).await;
        assert_eq!(health.consecutive_failures(), 0);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);
        health.mark_ready();
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);
    }

    #[tokio::test]
    async fn health_counts_offset_persistence_failure_without_marking_ready() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("health-offset");
        save_persisted_offset(&offset_path, 12).unwrap();
        let health = Arc::new(TelegramPollerHealth::new(1));
        let config = fixture
            .poller
            .config
            .clone()
            .with_offset_path(offset_path.clone());
        let poller = Arc::new(
            TelegramPoller::new_for_test(
                Arc::clone(&fixture.adapter),
                Arc::clone(&fixture.poller.agent),
                Arc::clone(&fixture.store),
                Arc::clone(&fixture.pairing),
                Arc::clone(&fixture.poller.approval_broker),
                config,
            )
            .with_health(Arc::clone(&health)),
        );
        poller.validate_offset_store().await.unwrap();

        let sabotaged_path = offset_path.clone();
        *fixture.api.before_get_updates.lock().unwrap() = Some(Box::new(move || {
            std::fs::remove_file(&sabotaged_path).unwrap();
            std::fs::create_dir(&sabotaged_path).unwrap();
        }));
        for _ in 0..64 {
            fixture
                .api
                .push_update(&update(12, 42, 7, "must-not-execute"));
        }
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_health(&health, TelegramHealthStatus::Degraded).await;
        assert!(health.consecutive_failures() >= 1);
        assert_eq!(*prompts.lock().unwrap(), Vec::<String>::new());
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);
        assert_eq!(*prompts.lock().unwrap(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn polling_offsets_are_monotonic_and_shutdown_is_graceful() {
        let fixture = Fixture::new("42", "").await;
        fixture.api.push_update(&update(7, 42, 7, "/help"));
        fixture.api.push_update(&update(8, 99, 7, "denied"));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = Arc::clone(&fixture.poller);
        let task = tokio::spawn(async move { worker.run(shutdown_rx).await });
        wait_for_texts(&fixture.api, 1).await;
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let next_poll_started =
                    fixture
                        .api
                        .calls
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|(method, payload)| {
                            method == "getUpdates"
                                && payload.get("offset").and_then(Value::as_i64) == Some(9)
                        });
                if next_poll_started {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let offsets: Vec<Option<i64>> = fixture
            .api
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, _)| method == "getUpdates")
            .map(|(_, payload)| payload.get("offset").and_then(Value::as_i64))
            .collect();
        assert!(offsets.len() >= 2);
        assert_eq!(offsets[0], None);
        assert_eq!(*offsets.last().unwrap(), Some(9));
        assert!(offsets.windows(2).all(|pair| {
            pair[0].is_none_or(|previous| pair[1].is_some_and(|next| next >= previous))
        }));
        assert!(!fixture.api.sent_texts().iter().any(|text| text == "denied"));
    }

    #[test]
    fn offset_loader_rejects_corrupt_oversized_negative_and_nonregular_files() {
        let directory = tempdir().unwrap();
        let missing = directory.path().join("missing");
        assert_eq!(load_persisted_offset(&missing).unwrap(), None);

        let valid = directory.path().join("valid");
        save_persisted_offset(&valid, 12).unwrap();
        assert_eq!(load_persisted_offset(&valid).unwrap(), Some(12));
        assert!(save_persisted_offset(&valid, -1).is_err());
        assert_eq!(std::fs::read_to_string(&valid).unwrap(), "12\n");

        let cases: [(&str, &[u8]); 5] = [
            ("corrupt", b"not-a-number"),
            ("negative", b"-1\n"),
            ("plus-sign", b"+12\n"),
            ("empty", b" \n"),
            ("non-utf8", b"\xff"),
        ];
        for (name, raw) in cases {
            let path = directory.path().join(name);
            std::fs::write(&path, raw).unwrap();
            assert!(load_persisted_offset(&path).is_err(), "{name}");
        }
        let oversized = directory.path().join("oversized");
        let size = usize::try_from(MAX_OFFSET_FILE_BYTES).unwrap() + 1;
        std::fs::write(&oversized, "9".repeat(size)).unwrap();
        assert!(load_persisted_offset(&oversized).is_err());
        let nonregular = directory.path().join("directory");
        std::fs::create_dir(&nonregular).unwrap();
        assert!(matches!(
            load_persisted_offset(&nonregular),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            save_persisted_offset(&nonregular, 15),
            Err(HermesError::Security(_))
        ));
        assert_eq!(std::fs::read_dir(&nonregular).unwrap().count(), 0);
        assert!(load_persisted_offset(std::path::Path::new("")).is_err());
        assert!(matches!(
            load_persisted_offset(&valid.join("child")),
            Err(HermesError::Security(_))
        ));
        #[cfg(unix)]
        {
            let real_dir = directory.path().join("real-dir");
            std::fs::create_dir(&real_dir).unwrap();
            let link_dir = directory.path().join("link-dir");
            std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();
            assert!(matches!(
                load_persisted_offset(&link_dir.join("missing-offset")),
                Err(HermesError::Security(_))
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn offset_load_and_save_refuse_symlinks_without_touching_the_target() {
        let directory = tempdir().unwrap();
        let target = directory.path().join("target");
        let path = directory.path().join("offset");
        std::fs::write(&target, "12\n").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();

        assert!(matches!(
            load_persisted_offset(&path),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            save_persisted_offset(&path, 13),
            Err(HermesError::Security(_))
        ));
        assert_eq!(std::fs::read_to_string(target).unwrap(), "12\n");
    }

    #[tokio::test]
    async fn corrupt_offset_fails_validation_and_run_before_polling() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("corrupt-offset");
        std::fs::write(&offset_path, "corrupt").unwrap();
        let poller = fixture.poller_with_offset_path(offset_path);
        assert!(poller.validate_offset_store().await.is_err());

        let health = poller.health();
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        assert!(poller.run(shutdown_rx).await.is_err());
        assert_eq!(health.status(), TelegramHealthStatus::Stopped);
        assert_eq!(fixture.api.poll_offsets(), Vec::<Option<i64>>::new());
        assert_eq!(*prompts.lock().unwrap(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn persistence_failure_defers_dispatch_and_preserves_the_current_offset() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("deferred-offset");
        save_persisted_offset(&offset_path, 12).unwrap();
        let poller = fixture.poller_with_offset_path(offset_path.clone());
        poller.validate_offset_store().await.unwrap();

        let sabotaged_path = offset_path.clone();
        *fixture.api.before_get_updates.lock().unwrap() = Some(Box::new(move || {
            std::fs::remove_file(&sabotaged_path).unwrap();
            std::fs::create_dir(&sabotaged_path).unwrap();
        }));
        fixture
            .api
            .push_update(&update(12, 42, 7, "must-not-execute"));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_polls(&fixture.api, 2).await;
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let offsets = fixture.api.poll_offsets();
        assert!(offsets.len() >= 2);
        assert!(offsets.iter().all(|offset| *offset == Some(12)));
        assert_eq!(*prompts.lock().unwrap(), Vec::<String>::new());
        assert_eq!(fixture.api.sent_texts(), Vec::<String>::new());
        assert!(offset_path.is_dir());
        assert_eq!(
            std::fs::read_dir(fixture.directory.path()).unwrap().count(),
            1,
            "failed atomic write left a temporary file behind"
        );
    }

    #[tokio::test]
    async fn persistence_failures_double_backoff_without_resetting() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("backoff-offset");
        save_persisted_offset(&offset_path, 30).unwrap();
        let mut config = fixture
            .poller
            .config
            .clone()
            .with_offset_path(offset_path.clone());
        config.max_backoff = Duration::from_millis(240);
        let poller = Arc::new(TelegramPoller::new_for_test(
            Arc::clone(&fixture.adapter),
            Arc::clone(&fixture.poller.agent),
            Arc::clone(&fixture.store),
            Arc::clone(&fixture.pairing),
            Arc::clone(&fixture.poller.approval_broker),
            config,
        ));
        poller.validate_offset_store().await.unwrap();

        let sabotaged = offset_path.clone();
        *fixture.api.before_get_updates.lock().unwrap() = Some(Box::new(move || {
            let _ = std::fs::remove_file(&sabotaged);
            let _ = std::fs::create_dir(&sabotaged);
        }));
        for _ in 0..5 {
            fixture.api.updates.lock().unwrap().push_back(json!([update(
                30,
                42,
                7,
                "still-deferred"
            )]));
        }
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let started = tokio::time::Instant::now();
        let task = tokio::spawn(async move {
            poller
                .run_with_initial_backoff(shutdown_rx, Duration::from_millis(30))
                .await
        });

        wait_for_polls(&fixture.api, 4).await;
        let elapsed = started.elapsed();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        // 3 consecutive failures: 30ms + 60ms + 120ms = 210ms (vs 90ms if reset each poll).
        assert!(
            elapsed >= Duration::from_millis(180),
            "expected exponential backoff >= 180ms, got {elapsed:?}"
        );
        assert_eq!(*prompts.lock().unwrap(), Vec::<String>::new());
        assert!(
            fixture
                .api
                .poll_offsets()
                .iter()
                .all(|offset| *offset == Some(30))
        );
    }

    #[tokio::test]
    async fn out_of_range_update_ids_are_skipped_without_wedging_persistence() {
        let (fixture, prompts) = recording_fixture().await;
        let offset_path = fixture.directory.path().join("range-offset");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(-5, 42, 7, "neg-five"),
            update(-1, 42, 7, "neg-one"),
            update(i64::MAX, 42, 7, "max-id"),
            update(5, 42, 7, "valid-five")
        ]));
        let poller = fixture.poller_with_offset_path(offset_path.clone());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_prompts(&prompts, 1).await;
        assert_eq!(std::fs::read_to_string(&offset_path).unwrap(), "6\n");
        assert_eq!(*prompts.lock().unwrap(), vec!["valid-five"]);
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[test]
    fn allowlist_parsing_rejects_non_numeric_and_nonpositive_user_ids() {
        assert!(TelegramPollerConfig::from_lists("not-a-user", "").is_err());
        assert!(TelegramPollerConfig::from_lists("0", "").is_err());
        assert!(TelegramPollerConfig::from_lists("42", ", ,").is_err());
        let config = TelegramPollerConfig::from_lists(" 42, 42 ", " -100, 7 ").unwrap();
        assert_eq!(config.allowed_users.len(), 1);
        assert!(config.allowed_chats.contains("-100"));
        assert!(config.allowed_chats.contains("7"));
    }

    #[tokio::test]
    async fn telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed() {
        const CHILD: &str = "HERMES_TEST_TELEGRAM_CHATS_FILE_CHILD";
        if let Some(mode) = std::env::var_os(CHILD) {
            let home = std::env::var_os("HERMES_TEST_HOME").unwrap();
            let scope =
                hermes_core::SecretScope::load(&std::path::PathBuf::from(home).join(".env"), true);
            if mode != "valid" {
                assert!(scope.is_err(), "{mode:?} chat file unexpectedly loaded");
                return;
            }
            let allowed_chats = scope
                .unwrap()
                .get("TELEGRAM_ALLOWED_CHATS")
                .unwrap()
                .as_str()
                .to_owned();
            assert_eq!(allowed_chats, "7,-100");
            let fixture = Fixture::new("42", &allowed_chats).await;
            fixture
                .poller
                .process_update(&update(1, 42, 8, "hello"))
                .await
                .unwrap();
            assert_eq!(fixture.api.sent_texts().len(), 0);
            assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);

            fixture
                .poller
                .process_update(&update(2, 42, 7, "hello"))
                .await
                .unwrap();
            assert_eq!(fixture.api.sent_texts().len(), 1);
            assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
            return;
        }

        let directory = tempdir().unwrap();
        let valid = directory.path().join("valid-chats");
        let empty = directory.path().join("empty-chats");
        let comma = directory.path().join("comma-chats");
        let comma_spaces = directory.path().join("comma-spaces-chats");
        let missing = directory.path().join("missing-chats");
        std::fs::write(&valid, "7,-100\n").unwrap();
        std::fs::write(&empty, "  \r\n").unwrap();
        std::fs::write(&comma, ",").unwrap();
        std::fs::write(&comma_spaces, ", ,").unwrap();
        for (mode, path) in [
            ("valid", &valid),
            ("empty", &empty),
            ("comma", &comma),
            ("comma-spaces", &comma_spaces),
            ("missing", &missing),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("telegram_poller::tests::telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed")
                .arg("--exact")
                .arg("--nocapture")
                .env_clear()
                .env(CHILD, mode)
                .env("HERMES_TEST_HOME", directory.path())
                .env("TELEGRAM_ALLOWED_CHATS_FILE", path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode} child failed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        for (mode, value) in [
            ("env-empty", ""),
            ("env-blank", "   "),
            ("env-comma", ","),
            ("env-comma-spaces", ", ,"),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("telegram_poller::tests::telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed")
                .arg("--exact")
                .arg("--nocapture")
                .env_clear()
                .env(CHILD, mode)
                .env("HERMES_TEST_HOME", directory.path())
                .env("TELEGRAM_ALLOWED_CHATS", value)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode} child failed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
