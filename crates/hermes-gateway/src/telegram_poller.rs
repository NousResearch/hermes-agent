#![forbid(unsafe_code)]

//! Outbound-only Telegram Bot API long-polling with fail-closed authorization.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use hermes_agent::AIAgent;
use hermes_core::{
    AgentEvent, ApprovalAudience, ApprovalChoice, HermesError, HermesResult, SessionId,
};
use hermes_security::{PairingGate, PathPolicy, Redactor};
use hermes_storage::{SessionOrigin, StateStore};
use tokio::sync::{
    Mutex as AsyncMutex, OwnedMutexGuard, OwnedSemaphorePermit, Semaphore, mpsc, watch,
};
use tokio::task::{JoinHandle, JoinSet};

use crate::adapters::{
    InlineKeyboardButton, InlineKeyboardMarkup, MAX_SANITIZED_ERROR_BYTES, OutboundMessage,
    TELEGRAM_PLATFORM, TelegramAdapter, TelegramCallbackQuery, TelegramDraftStreamer,
    TelegramIncomingMessage, TelegramUpdate, chunk_markdown_message, extract_safe_media_markers,
    is_http_media_target, sanitize_error_text,
};
use crate::guard::{SessionTurnCoordinator, parse_approval_callback_data};
use crate::media_upload::{OutboundMediaGuard, PreparedOutboundUpload};
use crate::server::{
    ActiveTurn, GatewayAgent, GatewayApprovalBroker, TurnControls, approvals_command_reply,
    cancel_session, run_controlled_turn_prebooked_with_broker,
};
use crate::slash_access::{
    AccountUsageView, account_usage_view, is_private_chat, private_account_only_pointer,
    private_account_usage_setting,
};
use crate::telegram_media::{
    CachedTelegramMedia, MAX_TELEGRAM_FILE_NAME_LEN, MAX_TELEGRAM_MEDIA_BYTES,
    TelegramInboundMediaKind, TelegramInboundMediaRef, TelegramMediaCache,
};

const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const DEFAULT_BACKOFF_CAP: Duration = Duration::from_secs(30);
const MIN_MAX_BACKOFF: Duration = Duration::from_millis(100);
const MIN_INITIAL_BACKOFF: Duration = Duration::from_millis(1);
const MAX_UPDATE_TASKS: usize = 32;
const MAX_OOB_TASKS: usize = 32;
const MAX_RESET_TASKS: usize = 32;
const MAX_SESSION_ACTION_TASKS: usize = 32;
const MAX_PAIR_TASKS: usize = 4;
const MAX_PAIR_ATTEMPTS_PER_SENDER_PER_BATCH: usize = 5;
const MAX_PENDING_CHATS: usize = 128;
const MAX_CHAT_QUEUE_LEN: usize = 64;
/// Conservative raw-Markdown budget per rich chunk to leave room for HTML tags.
const TELEGRAM_RICH_CHUNK_CHARS: usize = 3_800;
/// Maximum accumulated `TextDelta` bytes buffered for one streaming draft.
const MAX_TELEGRAM_DRAFT_BUFFER_BYTES: usize = 32 * 1024;
/// Maximum verified `MEDIA:` attachments delivered for one final reply.
const MAX_REPLY_MEDIA_ATTACHMENTS: usize = 16;
/// Maximum concurrent blocking media preparations owned by one poller.
const MAX_CONCURRENT_MEDIA_PREPARATIONS: usize = 4;
/// Neutral final text used when a reply contains only verified attachments.
const MEDIA_ONLY_REPLY_TEXT: &str = "Sent as an attachment.";
/// Notice delivered to the chat when a Telegram agent turn fails.
const FAILURE_NOTICE: &str = "The Hermes turn failed safely; please retry.";
const MEDIA_FAILURE_NOTICE: &str =
    "The Telegram attachment could not be processed safely; please try again.";
const COMPACT_BUSY_NOTICE: &str = "Cannot compact while a turn is active. Use /stop first.";
const UNDO_BUSY_NOTICE: &str = "Session is busy. Use /stop first.";
const PLAN_BUSY_NOTICE: &str = "Cannot change plan mode while a turn is active. Use /stop first.";
const PLAN_USAGE: &str = "Usage: /plan [on|off|status]";
const MAX_OFFSET_FILE_BYTES: u64 = 64;
const MAX_TEMP_CREATE_ATTEMPTS: usize = 64;
const MAX_OFFSET_LOCK_RETRIES: usize = 3;
const OFFSET_LOCK_SYMLINK_RETRY_DELAY: Duration = Duration::from_millis(25);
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

/// Default maximum number of media items processed for one Telegram message.
pub const DEFAULT_MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE: usize = 4;

/// Default timeout for one Telegram voice or audio transcription attempt.
pub const DEFAULT_VOICE_TRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(30);

const MIN_VOICE_TRANSCRIBE_TIMEOUT: Duration = Duration::from_millis(1);
const MAX_VOICE_TRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE: usize = 8;
const MAX_TRANSCRIPT_BYTES: usize = 16 * 1024;

/// Transcription interface for cached Telegram voice or audio media.
#[async_trait::async_trait]
pub trait TelegramVoiceTranscriber: Send + Sync {
    /// Transcribe cached Telegram voice or audio bytes into UTF-8 text.
    async fn transcribe(
        &self,
        media: &TelegramInboundMediaRef,
        cached: &CachedTelegramMedia,
        bytes: &[u8],
    ) -> HermesResult<String>;
}

/// Validated Telegram polling and authorization configuration.
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)]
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
    /// Optional normalized lowercase bot username (without leading `@`) used to
    /// match `@mention`-qualified commands. When unset, `@mention` commands are
    /// ignored fail-closed.
    pub bot_username: Option<String>,
    /// Whether final assistant replies are rendered as Telegram HTML from
    /// Markdown. Defaults to `false` so existing plain-text payloads are
    /// unchanged unless explicitly enabled.
    pub rich_html: bool,
    /// Whether agent turns stream throttled `TextDelta` draft previews through
    /// a [`TelegramDraftStreamer`] rendered as Telegram HTML, finalizing the
    /// draft message in place when the turn completes. Defaults to `false` so
    /// existing plain-text, non-streaming behavior is unchanged.
    pub streaming_drafts: bool,
    /// Optional destination for validated inbound media downloads.
    pub media_cache: Option<Arc<TelegramMediaCache>>,
    /// Optional transcription implementation for voice and audio media.
    pub voice_transcriber: Option<Arc<dyn TelegramVoiceTranscriber>>,
    /// Timeout for one transcription attempt, clamped from one millisecond to five minutes.
    pub voice_transcribe_timeout: Duration,
    /// Maximum media items processed per message, clamped to one through eight.
    pub max_media_items_per_message: usize,
    /// Optional guard used to verify local `MEDIA:` reply attachments.
    ///
    /// When unset, `MEDIA:` markers are stripped and local attachments are
    /// refused; the poller never constructs an implicit empty-scope guard.
    pub outbound_media: Option<Arc<OutboundMediaGuard>>,
    /// Profile `config.yaml` read live for group recall isolation and
    /// account-usage privacy/admin checks.
    ///
    /// When unset, session keys retain their legacy shared shape and account
    /// detail is withheld because no owner can be verified.
    pub config_path: Option<PathBuf>,
}

impl fmt::Debug for TelegramPollerConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TelegramPollerConfig")
            .field("allowed_users", &self.allowed_users)
            .field("allowed_chats", &self.allowed_chats)
            .field("poll_timeout_secs", &self.poll_timeout_secs)
            .field("max_backoff", &self.max_backoff)
            .field("reject_forwarded", &self.reject_forwarded)
            .field("private_only", &self.private_only)
            .field("allow_pairing", &self.allow_pairing)
            .field("offset_path", &self.offset_path)
            .field("bot_username", &self.bot_username)
            .field("rich_html", &self.rich_html)
            .field("streaming_drafts", &self.streaming_drafts)
            .field("media_cache", &self.media_cache)
            .field(
                "voice_transcriber",
                &self.voice_transcriber.as_ref().map(|_| "configured"),
            )
            .field("voice_transcribe_timeout", &self.voice_transcribe_timeout)
            .field(
                "max_media_items_per_message",
                &self.max_media_items_per_message,
            )
            .field(
                "outbound_media",
                &self.outbound_media.as_ref().map(|_| "configured"),
            )
            .field(
                "config_path",
                &self.config_path.as_ref().map(|_| "configured"),
            )
            .finish()
    }
}

impl Default for TelegramPollerConfig {
    fn default() -> Self {
        Self {
            allowed_users: BTreeSet::new(),
            allowed_chats: BTreeSet::new(),
            poll_timeout_secs: 30,
            max_backoff: DEFAULT_BACKOFF_CAP,
            reject_forwarded: true,
            private_only: true,
            allow_pairing: true,
            offset_path: None,
            bot_username: None,
            rich_html: false,
            streaming_drafts: false,
            media_cache: None,
            voice_transcriber: None,
            voice_transcribe_timeout: DEFAULT_VOICE_TRANSCRIBE_TIMEOUT,
            max_media_items_per_message: DEFAULT_MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE,
            outbound_media: None,
            config_path: None,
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

    /// Return this configuration with an optional normalized bot username.
    pub fn with_bot_username(mut self, username: Option<String>) -> Self {
        self.bot_username = username.and_then(|raw| normalize_bot_username(&raw));
        self
    }

    /// Return this configuration with opt-in rich HTML final replies changed.
    pub fn with_rich_html(mut self, v: bool) -> Self {
        self.rich_html = v;
        self
    }

    /// Enable or disable throttled streaming draft previews for Telegram turns.
    #[must_use]
    pub fn with_streaming_drafts(mut self, v: bool) -> Self {
        self.streaming_drafts = v;
        self
    }

    /// Enable validated inbound media downloads into `cache`.
    #[must_use]
    pub fn with_media_cache(mut self, cache: Arc<TelegramMediaCache>) -> Self {
        self.media_cache = Some(cache);
        self
    }

    /// Set the optional voice and audio transcription implementation.
    #[must_use]
    pub fn with_voice_transcriber(
        mut self,
        transcriber: Arc<dyn TelegramVoiceTranscriber>,
    ) -> Self {
        self.voice_transcriber = Some(transcriber);
        self
    }

    /// Set the transcription timeout, clamped from one millisecond to five minutes.
    #[must_use]
    pub fn with_voice_transcribe_timeout(mut self, timeout: Duration) -> Self {
        self.voice_transcribe_timeout =
            timeout.clamp(MIN_VOICE_TRANSCRIBE_TIMEOUT, MAX_VOICE_TRANSCRIBE_TIMEOUT);
        self
    }

    /// Set the per-message media item limit, clamped to one through eight.
    #[must_use]
    pub fn with_max_media_items_per_message(mut self, limit: usize) -> Self {
        self.max_media_items_per_message = limit.clamp(1, MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE);
        self
    }

    /// Set the outbound guard used for local `MEDIA:` reply attachments.
    #[must_use]
    pub fn with_outbound_media_guard(mut self, guard: Arc<OutboundMediaGuard>) -> Self {
        self.outbound_media = Some(guard);
        self
    }

    /// Set the profile `config.yaml` read live for recall and account access.
    #[must_use]
    pub fn with_config_path(mut self, path: PathBuf) -> Self {
        self.config_path = Some(path);
        self
    }

    fn voice_transcribe_timeout(&self) -> Duration {
        self.voice_transcribe_timeout
            .clamp(MIN_VOICE_TRANSCRIBE_TIMEOUT, MAX_VOICE_TRANSCRIBE_TIMEOUT)
    }

    fn media_item_limit(&self) -> usize {
        self.max_media_items_per_message
            .clamp(1, MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE)
    }
}

fn normalize_bot_username(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches('@').trim();
    (!trimmed.is_empty()).then(|| trimmed.to_ascii_lowercase())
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
    compile_error!("O_NOFOLLOW/O_NONBLOCK flags are not configured for this Unix target");

    FLAGS
}

fn split_offset_path(path: &Path) -> HermesResult<(PathBuf, OsString)> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "Telegram offset path must name a file".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bytes = path.as_os_str().as_bytes();
        if bytes.contains(&0) {
            return Err(HermesError::Security(
                "Telegram offset path must not contain NUL bytes".to_owned(),
            ));
        }
        if bytes.ends_with(b"/") || bytes.ends_with(b"/.") || bytes == b"." {
            return Err(HermesError::Validation(
                "Telegram offset path must name a file".to_owned(),
            ));
        }
    }
    #[cfg(not(unix))]
    {
        let lossy = path.to_string_lossy();
        if lossy.contains('\0') {
            return Err(HermesError::Security(
                "Telegram offset path must not contain NUL bytes".to_owned(),
            ));
        }
        if lossy.ends_with('/') || lossy.ends_with('\\') || lossy == "." {
            return Err(HermesError::Validation(
                "Telegram offset path must name a file".to_owned(),
            ));
        }
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "refusing parent-directory traversal in Telegram offset path".to_owned(),
        ));
    }
    let file_name = path
        .file_name()
        .filter(|name| !name.is_empty())
        .map(OsStr::to_os_string)
        .ok_or_else(|| {
            HermesError::Validation("Telegram offset path must name a file".to_owned())
        })?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    Ok((parent, file_name))
}

fn anchor_policy_for(parent: &Path) -> HermesResult<(PathPolicy, PathBuf)> {
    let (anchor, relative) = hermes_core::paths::split_trusted_os_prefix(parent);
    let policy = PathPolicy::new(&anchor).map_err(map_offset_open_error)?;
    Ok((policy, relative))
}

fn is_symlink_loop_io_error(error: &std::io::Error) -> bool {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64"
        ))
    ))]
    const ELOOP: i32 = 40;
    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const ELOOP: i32 = 90;
    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "sparc", target_arch = "sparc64")
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const ELOOP: i32 = 62;
    #[cfg(all(
        unix,
        not(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "ios",
            target_os = "tvos",
            target_os = "watchos",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
        ))
    ))]
    compile_error!("ELOOP errno is not configured for this Unix target");
    #[cfg(unix)]
    {
        error.raw_os_error() == Some(ELOOP)
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

fn map_offset_open_error(error: HermesError) -> HermesError {
    match error {
        HermesError::Io(io_err)
            if matches!(
                io_err.kind(),
                ErrorKind::NotADirectory | ErrorKind::IsADirectory
            ) || is_symlink_loop_io_error(&io_err) =>
        {
            HermesError::Security(format!("invalid Telegram offset path: {io_err}"))
        }
        other => other,
    }
}

fn map_offset_io_error(error: std::io::Error) -> HermesError {
    if matches!(
        error.kind(),
        ErrorKind::NotADirectory | ErrorKind::IsADirectory
    ) || is_symlink_loop_io_error(&error)
    {
        HermesError::Security(format!("invalid Telegram offset path: {error}"))
    } else {
        error.into()
    }
}

fn map_ensure_dir_error(error: HermesError) -> HermesError {
    match error {
        HermesError::Validation(message) if message.starts_with("expected directory") => {
            HermesError::Security(message)
        }
        other => other,
    }
}

#[cfg(target_os = "linux")]
fn linux_proc_dir_path(parent_dir: &File) -> HermesResult<PathBuf> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    let fd_meta = parent_dir.metadata()?;
    if !fd_meta.is_dir() {
        return Err(HermesError::Security(
            "pinned Telegram offset parent descriptor is not a directory".to_owned(),
        ));
    }
    let proc_path = PathBuf::from(format!("/proc/self/fd/{}", parent_dir.as_raw_fd()));
    let proc_meta = std::fs::metadata(&proc_path).map_err(map_offset_io_error)?;
    if !proc_meta.is_dir() || proc_meta.dev() != fd_meta.dev() || proc_meta.ino() != fd_meta.ino() {
        return Err(HermesError::Security(
            "pinned Telegram offset parent descriptor no longer matches /proc/self/fd".to_owned(),
        ));
    }
    Ok(proc_path)
}

fn read_offset_from_file(file: File) -> HermesResult<i64> {
    let file_meta = file.metadata()?;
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
    trimmed.parse::<i64>().map_err(|error| {
        HermesError::Validation(format!(
            "Telegram offset file contains an invalid integer: {error}"
        ))
    })
}

fn open_offset_file_readonly_in(dir: &Path, file_name: &OsStr) -> HermesResult<Option<File>> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(unix_nofollow_nonblock_flags());
    }
    match options.open(dir.join(file_name)) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(map_offset_io_error(error)),
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OffsetLockCheck {
    Matches,
    Displaced,
    Symlink,
}

enum OpenOffsetLockOutcome {
    Opened(File),
    RetryDisplaced,
    RetrySymlink,
}

struct OpenedOffsetParent {
    #[cfg(unix)]
    dir: File,
    #[cfg(not(target_os = "linux"))]
    path: PathBuf,
    access_path: PathBuf,
}

fn symlink_offset_lock_error() -> HermesError {
    HermesError::Security("refusing symlink for Telegram offset lock file".to_owned())
}

fn is_offset_symlink_open_error(lock_path: &Path, error: &std::io::Error) -> bool {
    is_symlink_loop_io_error(error)
        || std::fs::symlink_metadata(lock_path).is_ok_and(|meta| meta.file_type().is_symlink())
}

#[cfg(unix)]
fn open_offset_parent_fd(parent: &Path) -> HermesResult<(File, PathBuf)> {
    let (policy, rel_parent) = anchor_policy_for(parent)?;
    let rel_dir = if rel_parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        rel_parent.as_path()
    };
    let (fd, resolved) = policy.open_dir(rel_dir).map_err(map_offset_open_error)?;
    Ok((File::from(fd), resolved))
}

fn open_offset_parent(parent: &Path) -> HermesResult<OpenedOffsetParent> {
    #[cfg(unix)]
    let (dir, resolved) = open_offset_parent_fd(parent)?;
    #[cfg(not(unix))]
    let resolved = {
        let (policy, rel_parent) = anchor_policy_for(parent)?;
        let rel_dir = if rel_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            rel_parent.as_path()
        };
        policy.check_read(rel_dir).map_err(map_offset_open_error)?
    };
    #[cfg(target_os = "linux")]
    let access_path = {
        let _ = resolved;
        linux_proc_dir_path(&dir)?
    };
    #[cfg(not(target_os = "linux"))]
    let access_path = resolved.clone();

    Ok(OpenedOffsetParent {
        #[cfg(unix)]
        dir,
        #[cfg(not(target_os = "linux"))]
        path: resolved,
        access_path,
    })
}

fn open_offset_lock_once(
    lock_path: &Path,
    allow_symlink_retry: bool,
    allow_not_found_retry: bool,
) -> HermesResult<OpenOffsetLockOutcome> {
    match std::fs::symlink_metadata(lock_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            if allow_symlink_retry {
                return Ok(OpenOffsetLockOutcome::RetrySymlink);
            }
            return Err(symlink_offset_lock_error());
        }
        Ok(meta) if !meta.is_file() => {
            return Err(HermesError::Security(
                "Telegram offset lock path must be a regular file".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) if is_symlink_loop_io_error(&error) => {
            if allow_symlink_retry {
                return Ok(OpenOffsetLockOutcome::RetrySymlink);
            }
            return Err(symlink_offset_lock_error());
        }
        Err(error) => return Err(map_offset_io_error(error)),
    }

    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(unix_nofollow_nonblock_flags());
    }
    match options.open(lock_path) {
        Ok(file) => Ok(OpenOffsetLockOutcome::Opened(file)),
        Err(error) if is_offset_symlink_open_error(lock_path, &error) => {
            if allow_symlink_retry {
                Ok(OpenOffsetLockOutcome::RetrySymlink)
            } else {
                Err(symlink_offset_lock_error())
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound && allow_not_found_retry => {
            Ok(OpenOffsetLockOutcome::RetryDisplaced)
        }
        Err(error) => Err(map_offset_io_error(error)),
    }
}

fn check_offset_lock_path(
    lock_path: &Path,
    opened_meta: &std::fs::Metadata,
) -> HermesResult<OffsetLockCheck> {
    let link_meta = match std::fs::symlink_metadata(lock_path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(OffsetLockCheck::Displaced);
        }
        Err(error) if is_symlink_loop_io_error(&error) => {
            return Ok(OffsetLockCheck::Symlink);
        }
        Err(error) => return Err(map_offset_io_error(error)),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(OffsetLockCheck::Symlink);
    }
    if !link_meta.is_file() {
        return Err(HermesError::Security(
            "Telegram offset lock path must be a regular file".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if link_meta.dev() != opened_meta.dev() || link_meta.ino() != opened_meta.ino() {
            return Ok(OffsetLockCheck::Displaced);
        }
    }
    #[cfg(not(unix))]
    let _ = opened_meta;
    Ok(OffsetLockCheck::Matches)
}

#[cfg(unix)]
fn check_offset_parent_dir(parent: &Path, pinned_dir: &File) -> HermesResult<OffsetLockCheck> {
    use std::os::unix::fs::MetadataExt;

    let link_meta = match std::fs::symlink_metadata(parent) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(OffsetLockCheck::Displaced);
        }
        Err(error) if is_symlink_loop_io_error(&error) => {
            return Ok(OffsetLockCheck::Symlink);
        }
        Err(error) => return Err(map_offset_io_error(error)),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(OffsetLockCheck::Symlink);
    }
    if !link_meta.is_dir() {
        return Err(HermesError::Security(
            "Telegram offset parent path must be a directory".to_owned(),
        ));
    }

    let (fresh_dir, _) = match open_offset_parent_fd(parent) {
        Ok(opened) => opened,
        Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => {
            return Ok(OffsetLockCheck::Displaced);
        }
        Err(HermesError::Security(message)) if message.contains("symlink") => {
            return Ok(OffsetLockCheck::Symlink);
        }
        Err(error) => return Err(error),
    };
    let pinned_meta = pinned_dir.metadata()?;
    let fresh_meta = fresh_dir.metadata()?;
    if !pinned_meta.is_dir() || !fresh_meta.is_dir() {
        return Err(HermesError::Security(
            "Telegram offset parent path must be a directory".to_owned(),
        ));
    }
    let pinned_id = (pinned_meta.dev(), pinned_meta.ino());
    if (link_meta.dev(), link_meta.ino()) != pinned_id
        || (fresh_meta.dev(), fresh_meta.ino()) != pinned_id
    {
        return Ok(OffsetLockCheck::Displaced);
    }
    Ok(OffsetLockCheck::Matches)
}

#[cfg(not(unix))]
fn check_offset_parent_dir(parent: &Path) -> HermesResult<OffsetLockCheck> {
    let link_meta = match std::fs::symlink_metadata(parent) {
        Ok(meta) => meta,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(OffsetLockCheck::Displaced);
        }
        Err(error) => return Err(map_offset_io_error(error)),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(OffsetLockCheck::Symlink);
    }
    if !link_meta.is_dir() {
        return Err(HermesError::Security(
            "Telegram offset parent path must be a directory".to_owned(),
        ));
    }
    Ok(OffsetLockCheck::Matches)
}

fn verify_offset_lock_after_lock(
    parent: &Path,
    opened_parent: &OpenedOffsetParent,
    lock_path: &Path,
    lock_file: &File,
) -> HermesResult<OffsetLockCheck> {
    let locked_meta = lock_file.metadata()?;
    if !locked_meta.is_file() {
        return Err(HermesError::Security(
            "Telegram offset lock path must be a regular file".to_owned(),
        ));
    }
    match check_offset_lock_path(lock_path, &locked_meta)? {
        OffsetLockCheck::Matches => {}
        other => return Ok(other),
    }
    #[cfg(unix)]
    {
        check_offset_parent_dir(parent, &opened_parent.dir)
    }
    #[cfg(not(unix))]
    {
        let _ = opened_parent;
        check_offset_parent_dir(parent)
    }
}

/// Exclusive single-writer lock guarding a Telegram offset file and pinning its
/// parent directory descriptor on Unix.
struct OffsetWriteLock {
    file_name: OsString,
    #[cfg(unix)]
    parent_dir: File,
    #[cfg(not(target_os = "linux"))]
    parent_path: PathBuf,
    _lock_file: File,
}

impl OffsetWriteLock {
    fn acquire(path: &Path) -> HermesResult<Self> {
        Self::acquire_with_verifier(path, verify_offset_lock_after_lock)
    }

    fn acquire_with_verifier<F>(path: &Path, mut verify_post_lock: F) -> HermesResult<Self>
    where
        F: FnMut(&Path, &OpenedOffsetParent, &Path, &File) -> HermesResult<OffsetLockCheck>,
    {
        let (parent, file_name) = split_offset_path(path)?;
        let lock_name = format!(".{}.lock", file_name.to_string_lossy());
        let mut displaced_after_open = false;
        let mut saw_symlink = false;

        for attempt in 0..=MAX_OFFSET_LOCK_RETRIES {
            let has_retries_left = attempt < MAX_OFFSET_LOCK_RETRIES;
            hermes_core::ensure_private_dir(&parent).map_err(map_ensure_dir_error)?;
            let opened_parent = match open_offset_parent(&parent) {
                Ok(opened) => opened,
                Err(HermesError::Io(error))
                    if error.kind() == ErrorKind::NotFound && has_retries_left =>
                {
                    displaced_after_open = true;
                    saw_symlink = false;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let lock_path = opened_parent.access_path.join(&lock_name);
            let lock_file = match open_offset_lock_once(
                &lock_path,
                displaced_after_open && has_retries_left,
                has_retries_left,
            )? {
                OpenOffsetLockOutcome::Opened(file) => file,
                OpenOffsetLockOutcome::RetryDisplaced => {
                    displaced_after_open = true;
                    saw_symlink = false;
                    continue;
                }
                OpenOffsetLockOutcome::RetrySymlink => {
                    saw_symlink = true;
                    std::thread::sleep(OFFSET_LOCK_SYMLINK_RETRY_DELAY);
                    continue;
                }
            };

            let opened_meta = lock_file.metadata()?;
            if !opened_meta.is_file() {
                return Err(HermesError::Security(
                    "Telegram offset lock path must be a regular file".to_owned(),
                ));
            }
            match check_offset_lock_path(&lock_path, &opened_meta)? {
                OffsetLockCheck::Matches => {}
                OffsetLockCheck::Displaced => {
                    drop(lock_file);
                    displaced_after_open = true;
                    saw_symlink = false;
                    continue;
                }
                OffsetLockCheck::Symlink => {
                    drop(lock_file);
                    displaced_after_open = true;
                    saw_symlink = true;
                    if has_retries_left {
                        std::thread::sleep(OFFSET_LOCK_SYMLINK_RETRY_DELAY);
                    }
                    continue;
                }
            }

            match lock_file.try_lock() {
                Ok(()) => {}
                Err(TryLockError::WouldBlock) => {
                    return Err(HermesError::Conflict(
                        "Telegram offset file is locked by another writer".to_owned(),
                    ));
                }
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }

            match verify_post_lock(&parent, &opened_parent, &lock_path, &lock_file)? {
                OffsetLockCheck::Matches => {
                    return Ok(Self {
                        file_name,
                        #[cfg(unix)]
                        parent_dir: opened_parent.dir,
                        #[cfg(not(target_os = "linux"))]
                        parent_path: opened_parent.path,
                        _lock_file: lock_file,
                    });
                }
                OffsetLockCheck::Displaced => {
                    drop(lock_file);
                    displaced_after_open = true;
                    saw_symlink = false;
                }
                OffsetLockCheck::Symlink => {
                    drop(lock_file);
                    displaced_after_open = true;
                    saw_symlink = true;
                    if has_retries_left {
                        std::thread::sleep(OFFSET_LOCK_SYMLINK_RETRY_DELAY);
                    }
                }
            }
        }

        if saw_symlink {
            return Err(symlink_offset_lock_error());
        }
        Err(HermesError::Security(
            "Telegram offset lock file was displaced while acquiring lock".to_owned(),
        ))
    }

    fn dir_access_path(&self) -> HermesResult<PathBuf> {
        #[cfg(target_os = "linux")]
        {
            linux_proc_dir_path(&self.parent_dir)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(self.parent_path.clone())
        }
    }

    fn read_current(&self) -> HermesResult<Option<i64>> {
        let dir_access = self.dir_access_path()?;
        let Some(file) = open_offset_file_readonly_in(&dir_access, &self.file_name)? else {
            return Ok(None);
        };
        read_offset_from_file(file).map(Some)
    }

    fn write_monotonic(&self, next_offset: i64) -> HermesResult<()> {
        if next_offset < 0 {
            return Err(HermesError::Validation(
                "Telegram offset must be non-negative".to_owned(),
            ));
        }
        let dir_access = self.dir_access_path()?;
        let target_path = dir_access.join(&self.file_name);
        if let Some(on_disk) = self.read_current()?
            && next_offset <= on_disk
        {
            return Err(HermesError::Conflict(format!(
                "refusing non-monotonic Telegram offset {next_offset} (on-disk offset is {on_disk})"
            )));
        }
        ensure_target_is_not_symlink_or_nonregular(&target_path)?;

        let mut created = None;
        for _ in 0..MAX_TEMP_CREATE_ATTEMPTS {
            let temp_id = NEXT_OFFSET_TEMP_ID.fetch_add(1, AtomicOrdering::Relaxed);
            let candidate = dir_access.join(format!(
                ".{}.tmp.{}.{temp_id}",
                self.file_name.to_string_lossy(),
                std::process::id()
            ));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options
                    .mode(0o600)
                    .custom_flags(unix_nofollow_nonblock_flags());
            }
            match options.open(&candidate) {
                Ok(file) => {
                    created = Some((candidate, file));
                    break;
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(map_offset_io_error(error)),
            }
        }
        let Some((tmp_path, mut file)) = created else {
            return Err(std::io::Error::new(
                ErrorKind::AlreadyExists,
                "exhausted temporary file names while saving Telegram offset",
            )
            .into());
        };

        let mut guard = TempFileGuard::new(tmp_path.clone());
        file.write_all(format!("{next_offset}\n").as_bytes())?;
        file.sync_all()?;
        drop(file);
        ensure_target_is_not_symlink_or_nonregular(&target_path)?;
        std::fs::rename(&tmp_path, &target_path).map_err(map_offset_io_error)?;
        guard.disarm();

        #[cfg(unix)]
        {
            if let Err(error) = self.parent_dir.sync_all()
                && !matches!(
                    error.kind(),
                    ErrorKind::InvalidInput | ErrorKind::Unsupported
                )
            {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    "Telegram offset committed, but parent directory sync failed"
                );
            }
        }
        Ok(())
    }
}

fn ensure_target_is_not_symlink_or_nonregular(target: &Path) -> HermesResult<()> {
    match std::fs::symlink_metadata(target) {
        Ok(meta) if meta.file_type().is_symlink() => Err(HermesError::Security(
            "refusing symlink for Telegram offset file".to_owned(),
        )),
        Ok(meta) if !meta.file_type().is_file() => Err(HermesError::Security(
            "Telegram offset path must be a regular file".to_owned(),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(map_offset_io_error(error)),
    }
}

fn load_persisted_offset(path: &Path) -> HermesResult<Option<i64>> {
    let (parent, file_name) = split_offset_path(path)?;
    #[cfg(not(unix))]
    {
        let mut cursor = PathBuf::new();
        for component in parent.components() {
            cursor.push(component.as_os_str());
            match std::fs::symlink_metadata(&cursor) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(HermesError::Security(
                        "refusing symlinked parent directory for Telegram offset file".to_owned(),
                    ));
                }
                Ok(meta) if !meta.is_dir() => {
                    return Err(HermesError::Security(
                        "Telegram offset parent path must be a directory".to_owned(),
                    ));
                }
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        }
    }
    let (policy, rel_parent) = anchor_policy_for(&parent)?;
    let lookup_path = if rel_parent.as_os_str().is_empty() {
        PathBuf::from(&file_name)
    } else {
        rel_parent.join(&file_name)
    };
    let file = match policy.open_read(&lookup_path) {
        Ok(file) => file,
        Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(map_offset_open_error(error)),
    };
    read_offset_from_file(file).map(Some)
}

#[cfg(test)]
fn save_persisted_offset(path: &Path, next_offset: i64) -> HermesResult<()> {
    if next_offset < 0 {
        return Err(HermesError::Validation(
            "Telegram offset must be non-negative".to_owned(),
        ));
    }
    let lock = OffsetWriteLock::acquire(path)?;
    lock.write_monotonic(next_offset)
}

async fn load_persisted_offset_async(path: PathBuf) -> HermesResult<Option<i64>> {
    tokio::task::spawn_blocking(move || load_persisted_offset(&path))
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram offset load task failed: {error}"))
        })?
}

async fn acquire_offset_lock_async(
    path: PathBuf,
) -> HermesResult<(Arc<OffsetWriteLock>, Option<i64>)> {
    tokio::task::spawn_blocking(move || {
        let lock = OffsetWriteLock::acquire(&path)?;
        let current = lock.read_current()?;
        Ok((Arc::new(lock), current))
    })
    .await
    .map_err(|error| HermesError::Protocol(format!("Telegram offset lock task failed: {error}")))?
}

async fn save_locked_offset_async(
    lock: Arc<OffsetWriteLock>,
    next_offset: i64,
) -> HermesResult<()> {
    tokio::task::spawn_blocking(move || lock.write_monotonic(next_offset))
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram offset save task failed: {error}"))
        })?
}

/// One final reply whose local attachments are already verified.
struct PreparedTelegramReply {
    /// Cleaned reply text with verified remote URLs appended.
    text: String,
    /// Verified local attachments ready for multipart upload.
    uploads: Vec<PreparedOutboundUpload>,
}

/// Long-polling Telegram worker for one bot token.
pub struct TelegramPoller {
    adapter: Arc<TelegramAdapter>,
    agent: Arc<dyn GatewayAgent>,
    store: Arc<StateStore>,
    pairing: Arc<Mutex<PairingGate>>,
    approval_broker: Arc<GatewayApprovalBroker>,
    controls: Arc<TurnControls>,
    coordinator: Option<Arc<SessionTurnCoordinator>>,
    chat_locks: Arc<Mutex<HashMap<i64, Weak<AsyncMutex<()>>>>>,
    chat_queues: Mutex<HashMap<i64, mpsc::Sender<TelegramUpdate>>>,
    pending_resets: Arc<Mutex<HashSet<i64>>>,
    active_turns: Arc<Mutex<usize>>,
    task_limit: Arc<Semaphore>,
    oob_task_limit: Arc<Semaphore>,
    reset_task_limit: Arc<Semaphore>,
    action_task_limit: Arc<Semaphore>,
    pair_task_limit: Arc<Semaphore>,
    media_permits: Arc<Semaphore>,
    config: TelegramPollerConfig,
    health: Arc<TelegramPollerHealth>,
}

/// Clears a session's pinned approval audience when the inbound message ends.
///
/// The pin is set before command handling so a `/status` reply cannot leave a
/// shared-chat audience attached to a later direct turn, and it is dropped on
/// every early return as well as after a completed turn.
struct ApprovalAudienceGuard {
    agent: Arc<dyn GatewayAgent>,
    session_id: SessionId,
}

impl Drop for ApprovalAudienceGuard {
    fn drop(&mut self) {
        self.agent.clear_approval_audience(&self.session_id);
    }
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
            coordinator: None,
            chat_locks: Arc::new(Mutex::new(HashMap::new())),
            chat_queues: Mutex::new(HashMap::new()),
            pending_resets: Arc::new(Mutex::new(HashSet::new())),
            active_turns: Arc::new(Mutex::new(0)),
            task_limit: Arc::new(Semaphore::new(MAX_UPDATE_TASKS)),
            oob_task_limit: Arc::new(Semaphore::new(MAX_OOB_TASKS)),
            reset_task_limit: Arc::new(Semaphore::new(MAX_RESET_TASKS)),
            action_task_limit: Arc::new(Semaphore::new(MAX_SESSION_ACTION_TASKS)),
            pair_task_limit: Arc::new(Semaphore::new(MAX_PAIR_TASKS)),
            media_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_MEDIA_PREPARATIONS)),
            config,
            health: Arc::new(TelegramPollerHealth::default()),
        }
    }

    /// Share a [`TurnControls`] registry with another gateway surface.
    pub fn with_turn_controls(mut self, controls: Arc<TurnControls>) -> Self {
        self.controls = controls;
        self
    }

    /// Share the gateway's [`SessionTurnCoordinator`] for cross-surface cancellation.
    pub fn with_coordinator(mut self, coordinator: Arc<SessionTurnCoordinator>) -> Self {
        self.coordinator = Some(coordinator);
        self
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

    /// Attach the authoritative outbound media guard for local attachments.
    pub fn with_outbound_media_guard(mut self, guard: Arc<OutboundMediaGuard>) -> Self {
        self.config.outbound_media = Some(guard);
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
            let (offset_lock, mut offset) = if let Some(path) = self.config.offset_path.clone() {
                if let Err(error) = load_persisted_offset_async(path.clone()).await {
                    tracing::error!(error = %format_safe_log_error(&error), "failed to load persisted Telegram offset");
                    return Err(error);
                }
                match acquire_offset_lock_async(path).await {
                    Ok((lock, current)) => (Some(lock), current),
                    Err(error) => {
                        tracing::error!(error = %format_safe_log_error(&error), "failed to acquire exclusive Telegram offset lock");
                        return Err(error);
                    }
                }
            } else {
                (None, None)
            };
            let (base_backoff, max_backoff) =
                effective_backoff_bounds(initial_backoff, self.config.max_backoff);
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
                                tracing::warn!(error = %format_safe_log_error(&error), "Telegram update task failed");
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
                            if self.is_pair_update(&update) {
                                pair_updates.push(update);
                            } else if self.is_out_of_band_update(&update) {
                                oob_updates.push(update);
                            } else {
                                chat_updates.push(update);
                            }
                        }
                        if batch_offset != prev_offset {
                            if let (Some(next), Some(lock)) = (batch_offset, offset_lock.as_ref())
                                && let Err(error) =
                                    save_locked_offset_async(Arc::clone(lock), next).await
                            {
                                self.health.record_failure();
                                let delay = jittered_backoff(backoff, max_backoff);
                                tracing::error!(
                                    error = %format_safe_log_error(&error),
                                    next_offset = next,
                                    backoff_ms = delay.as_millis(),
                                    "failed to persist Telegram offset; deferring batch"
                                );
                                if sleep_or_shutdown(delay, &mut shutdown).await {
                                    break;
                                }
                                backoff = next_backoff(backoff, max_backoff);
                                continue;
                            }
                            offset = batch_offset;
                        }
                        backoff = base_backoff;
                        self.health.mark_ready();
                        for update in oob_updates {
                            if self.is_reset_update(&update) {
                                self.spawn_reset_update(update, &mut tasks);
                            } else if self.is_session_action_update(&update) {
                                self.spawn_session_action_update(update, &mut tasks);
                            } else {
                                self.spawn_oob_update(update, &mut tasks);
                            }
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
                        let delay = jittered_backoff(backoff, max_backoff);
                        tracing::warn!(error = %format_safe_log_error(&error), backoff_ms = delay.as_millis(), "Telegram polling failed; retrying");
                        if sleep_or_shutdown(delay, &mut shutdown).await {
                            break;
                        }
                        backoff = next_backoff(backoff, max_backoff);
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
        let chat_id = message.map(|message| message.chat.id).or_else(|| {
            update
                .callback_query
                .as_ref()
                .and_then(|query| query.message.as_ref())
                .map(|message| message.chat.id)
        });
        let sender_id = message
            .and_then(|message| message.from.as_ref())
            .map(|sender| sender.id)
            .or_else(|| {
                update
                    .callback_query
                    .as_ref()
                    .and_then(|query| query.from.as_ref())
                    .map(|sender| sender.id)
            });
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
                tracing::warn!(error = %format_safe_log_error(&error), "Telegram control update failed");
            }
        });
    }

    fn spawn_reset_update(self: &Arc<Self>, update: TelegramUpdate, tasks: &mut JoinSet<()>) {
        let Some(message) = update.message.as_ref() else {
            return;
        };
        let chat = message.chat.id;
        let sender_id = message.from.as_ref().map(|sender| sender.id);
        {
            let mut pending = match self.pending_resets.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if !pending.insert(chat) {
                tracing::debug!(
                    chat_id = chat,
                    sender_id = ?sender_id,
                    update_id = update.update_id,
                    "coalescing duplicate pending Telegram /new reset for chat"
                );
                return;
            }
        }
        let guard = PendingResetGuard {
            chat,
            pending: Arc::clone(&self.pending_resets),
        };
        let Ok(permit) = Arc::clone(&self.reset_task_limit).try_acquire_owned() else {
            drop(guard);
            tracing::warn!(
                chat_id = chat,
                sender_id = ?sender_id,
                update_id = update.update_id,
                task_limit = MAX_RESET_TASKS,
                "Telegram /new reset dropped because the reset task limit is full"
            );
            return;
        };
        let worker = Arc::clone(self);
        tasks.spawn(async move {
            let _guard = guard;
            let _permit = permit;
            if let Err(error) = worker.process_update(&update).await {
                tracing::warn!(error = %format_safe_log_error(&error), chat_id = chat, "Telegram /new reset failed");
            }
        });
    }

    fn spawn_session_action_update(
        self: &Arc<Self>,
        update: TelegramUpdate,
        tasks: &mut JoinSet<()>,
    ) {
        let Some(message) = update.message.as_ref() else {
            return;
        };
        let chat = message.chat.id;
        let sender_id = message.from.as_ref().map(|sender| sender.id);
        let Ok(permit) = Arc::clone(&self.action_task_limit).try_acquire_owned() else {
            tracing::warn!(
                chat_id = chat,
                sender_id = ?sender_id,
                update_id = update.update_id,
                task_limit = MAX_SESSION_ACTION_TASKS,
                "Telegram session action dropped because the action task limit is full"
            );
            return;
        };
        let worker = Arc::clone(self);
        tasks.spawn(async move {
            let _permit = permit;
            if let Err(error) = worker.process_update(&update).await {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = chat,
                    "Telegram session action failed"
                );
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
            let Some(text) = message.effective_text().map(str::trim) else {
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
            let message_thread_id = message.message_thread_id;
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
                    .send_chunked_in_thread(
                        &chat_id,
                        "Pairing accepted. You may now use Hermes.",
                        message_thread_id,
                    )
                    .await
                {
                    tracing::warn!(error = %format_safe_log_error(&error), "Telegram pairing confirmation failed");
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
                tracing::warn!(error = %format_safe_log_error(&error), chat_id = chat, "Telegram turn update failed");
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
        if update.callback_query.is_some() && update.message.is_some() {
            tracing::warn!(
                update_id = update.update_id,
                "Telegram update carrying both message and callback_query dropped"
            );
            return false;
        }
        if let Some(query) = update.callback_query.as_ref() {
            return self.should_admit_callback_query(query, update.update_id);
        }
        let Some(message) = update.message.as_ref() else {
            tracing::debug!(
                update_id = update.update_id,
                "Telegram update without a message dropped"
            );
            return false;
        };
        self.should_admit_message(message)
    }

    fn should_admit_message(&self, message: &TelegramIncomingMessage) -> bool {
        if message.sender_chat.is_some() {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = ?message.from.as_ref().map(|sender| sender.id),
                message_id = message.message_id,
                "Telegram message sent on behalf of a chat dropped"
            );
            return false;
        }
        if message.via_bot.is_some() {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = ?message.from.as_ref().map(|sender| sender.id),
                message_id = message.message_id,
                "Telegram inline-bot (via_bot) message dropped"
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
        if !has_valid_message_ids(message, sender.id) {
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
        let text = message
            .effective_text()
            .map(str::trim)
            .filter(|text| !text.is_empty());
        let has_media = self.config.media_cache.is_some() && !message.media_refs().is_empty();
        if text.is_none() && !has_media {
            return false;
        }
        let chat_id = message.chat.id.to_string();
        if !self.config.allowed_chats.is_empty() && !self.config.allowed_chats.contains(&chat_id) {
            tracing::warn!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram message refused by chat allowlist"
            );
            return false;
        }

        let parsed_command = text.and_then(parse_command);
        if let Some(parsed) = parsed_command
            && !self.command_targets_this_bot(parsed.target_bot)
        {
            tracing::debug!(
                chat_id = message.chat.id,
                sender_id = sender.id,
                operator = parsed.operator,
                "Telegram command addressed to a different or unconfigured bot dropped"
            );
            return false;
        }

        if let Some(parsed) = parsed_command.filter(|parsed| parsed.operator == "pair") {
            if !message.is_private_chat() {
                tracing::warn!(
                    chat_id = message.chat.id,
                    sender_id = sender.id,
                    message_id = message.message_id,
                    "Telegram pairing command outside a private chat dropped"
                );
                return false;
            }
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
            if parsed.argument.is_empty()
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

    /// Apply the same sender, chat, and topic authorization used for messages
    /// to an inbound inline-keyboard callback.
    #[allow(clippy::cognitive_complexity)]
    fn should_admit_callback_query(&self, query: &TelegramCallbackQuery, update_id: i64) -> bool {
        if query.id.trim().is_empty()
            || query.id.len() > 256
            || query.id.chars().any(char::is_control)
        {
            tracing::warn!(
                update_id = update_id,
                "Telegram callback query with an invalid identifier dropped"
            );
            return false;
        }
        let Some(sender) = query.from.as_ref() else {
            tracing::debug!(
                update_id = update_id,
                "Telegram callback query without a sender dropped"
            );
            return false;
        };
        let Some(message) = query.message.as_ref() else {
            tracing::debug!(
                update_id = update_id,
                sender_id = sender.id,
                "Telegram callback query without its message dropped"
            );
            return false;
        };
        if sender.is_bot {
            tracing::debug!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram callback query from a bot dropped"
            );
            return false;
        }
        if message.sender_chat.is_some() || message.via_bot.is_some() {
            tracing::warn!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram callback query with delegated-sender metadata dropped"
            );
            return false;
        }
        if !has_valid_message_ids(message, sender.id) {
            return false;
        }
        if self.config.reject_forwarded && message.is_forwarded() {
            tracing::warn!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Forwarded Telegram callback-query message dropped"
            );
            return false;
        }
        if self.config.private_only && !message.is_private_chat() {
            tracing::warn!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram callback query outside an explicit private chat dropped"
            );
            return false;
        }
        let chat_id = message.chat.id.to_string();
        if !self.config.allowed_chats.is_empty() && !self.config.allowed_chats.contains(&chat_id) {
            tracing::warn!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram callback query refused by chat allowlist"
            );
            return false;
        }
        if !self.is_authorized(&sender.id.to_string()) {
            tracing::warn!(
                update_id = update_id,
                chat_id = message.chat.id,
                sender_id = sender.id,
                "Telegram callback query refused by user allowlist/pairing policy"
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
        if let Some(query) = update.callback_query.as_ref() {
            return self.process_callback_query(query).await;
        }
        let Some(message) = update.message.as_ref() else {
            return Ok(());
        };
        let text = message
            .effective_text()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or_default();
        if text.is_empty() && (self.config.media_cache.is_none() || message.media_refs().is_empty())
        {
            return Ok(());
        }
        let chat_id = message.chat.id.to_string();

        if self
            .command_for_text(text)
            .is_some_and(|(name, _)| name == "pair")
        {
            return self.handle_pair(message, text).await;
        }
        self.process_authorized(message, text, &chat_id).await
    }

    /// Resolve one authorized inline-keyboard approval and always answer it.
    #[allow(clippy::cognitive_complexity)]
    async fn process_callback_query(&self, query: &TelegramCallbackQuery) -> HermesResult<()> {
        let Some(message) = query.message.as_ref() else {
            return Ok(());
        };
        let Some(sender) = query.from.as_ref() else {
            return Ok(());
        };
        let chat_id = message.chat.id.to_string();
        let session_id = self.turn_session_id(message, sender.id);
        let actor_id = sender.id.to_string();
        let (accepted, acknowledgement) = if let Some((choice, request_id)) =
            query.data.as_deref().and_then(parse_approval_callback_data)
        {
            let safe_approval = crate::server::sanitize_audit_identifier(request_id);
            let response = self
                .approval_broker
                .respond_for_sessions_matching_settled_by_actor(
                    |sid| session_belongs_to_telegram_chat(sid, message.chat.id),
                    request_id,
                    choice,
                    Some(actor_id.as_str()),
                );
            match response {
                crate::server::ApprovalResponse::Settled(effective) => {
                    tracing::info!(
                        target: "hermes::audit::telegram_approval",
                        session_key = session_id.as_str(),
                        approval_id = safe_approval,
                        decision = ?choice,
                        effective = ?effective,
                        responder_id = sender.id,
                        chat_id = message.chat.id,
                        "Telegram callback approval decision accepted"
                    );
                    (true, approval_ack(effective))
                }
                crate::server::ApprovalResponse::ActorDenied => {
                    tracing::warn!(
                        target: "hermes::audit::telegram_approval",
                        session_key = session_id.as_str(),
                        approval_id = safe_approval,
                        decision = ?choice,
                        responder_id = sender.id,
                        chat_id = message.chat.id,
                        "Telegram callback approval decision refused by the configured actor allowlist"
                    );
                    (false, "Only configured approvers may answer this approval.")
                }
                crate::server::ApprovalResponse::NotFound => {
                    tracing::warn!(
                        target: "hermes::audit::telegram_approval",
                        session_key = session_id.as_str(),
                        approval_id = safe_approval,
                        decision = ?choice,
                        responder_id = sender.id,
                        chat_id = message.chat.id,
                        "Telegram callback approval decision rejected because no matching prompt is pending"
                    );
                    (false, "No matching approval prompt is pending.")
                }
            }
        } else {
            tracing::warn!(
                target: "hermes::audit::telegram_approval",
                session_key = session_id.as_str(),
                approval_id = "[invalid]",
                responder_id = sender.id,
                chat_id = message.chat.id,
                "Telegram callback approval data rejected as malformed"
            );
            (false, "Invalid approval action.")
        };

        let answer_result = self
            .adapter
            .answer_callback_query(&query.id, Some(acknowledgement), false)
            .await;

        if accepted && message.message_id > 0 {
            let edit_text = message.text.as_deref().unwrap_or(acknowledgement);
            let cleared = InlineKeyboardMarkup::empty();
            if let Err(error) = self
                .adapter
                .edit_message_text(
                    &chat_id,
                    message.message_id,
                    edit_text,
                    false,
                    Some(&cleared),
                )
                .await
            {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = message.chat.id,
                    message_id = message.message_id,
                    "failed to clear Telegram approval keyboard after callback"
                );
            }
        }
        answer_result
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
        if message.via_bot.is_some()
            || message.sender_chat.is_some()
            || !self.config.allow_pairing
            || !message.is_private_chat()
        {
            return false;
        }
        let Some(user) = message.from.as_ref() else {
            return false;
        };
        if user.is_bot || user.id <= 0 || message.chat.id != user.id {
            return false;
        }
        let Some((_, code)) = self
            .command_for_text(text)
            .filter(|(name, code)| *name == "pair" && !code.is_empty())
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
            .send_chunked_in_thread(
                &chat_id,
                "Pairing accepted. You may now use Hermes.",
                message.message_thread_id,
            )
            .await
    }

    fn sender_scoped_recall(&self) -> bool {
        let Some(path) = self.config.config_path.as_deref() else {
            return false;
        };
        match hermes_core::HermesConfig::load(path) {
            Ok(config) => config.group_sessions.recall_scope == hermes_core::RecallScope::Sender,
            Err(_) => true,
        }
    }

    fn turn_session_id(&self, message: &TelegramIncomingMessage, sender_id: i64) -> SessionId {
        telegram_turn_session_id(message, sender_id, self.sender_scoped_recall())
    }

    async fn process_authorized(
        &self,
        message: &TelegramIncomingMessage,
        text: &str,
        chat_id: &str,
    ) -> HermesResult<()> {
        let Some(sender) = message.from.as_ref() else {
            return Ok(());
        };
        let session_id = self.turn_session_id(message, sender.id);
        let mut audience = message
            .chat
            .chat_type
            .as_deref()
            .map_or_default(ApprovalAudience::for_chat_type);
        audience = audience.with_requester(sender.id.to_string(), None);
        self.agent.set_approval_audience(&session_id, audience);
        let _audience_guard = ApprovalAudienceGuard {
            agent: Arc::clone(&self.agent),
            session_id: session_id.clone(),
        };
        let thread = message.message_thread_id;
        if let Some((operator, argument)) = self.command_for_text(text) {
            match operator {
                "start" | "help" if argument.is_empty() => {
                    return self
                        .adapter
                        .send_chunked_in_thread(chat_id, HELP_TEXT, thread)
                        .await;
                }
                "status" if argument.is_empty() => {
                    return self.send_status(&session_id, thread).await;
                }
                "usage" if argument.is_empty() => {
                    return self.send_usage(message, &session_id, thread).await;
                }
                "billing" if argument.is_empty() => {
                    return self
                        .send_account_command_reply(message, chat_id, thread, "/billing")
                        .await;
                }
                "topup" if argument.is_empty() => {
                    return self
                        .send_account_command_reply(message, chat_id, thread, "/topup")
                        .await;
                }
                "stop" if argument.is_empty() => {
                    return self.stop_session_turn(&session_id, chat_id, thread).await;
                }
                "new" if argument.is_empty() => {
                    return self.reset_session(&session_id, thread).await;
                }
                "compact" if argument.is_empty() => {
                    return self
                        .compact_chat_session(&session_id, chat_id, thread)
                        .await;
                }
                "undo" if argument.is_empty() => {
                    return self.undo_chat_session(&session_id, chat_id, thread).await;
                }
                "plan" => {
                    return self
                        .handle_plan_command(&session_id, argument, chat_id, thread)
                        .await;
                }
                "approvals" => {
                    return self
                        .handle_approvals_command(message, &session_id, argument, chat_id, thread)
                        .await;
                }
                "approve" | "deny" if !argument.is_empty() => {
                    return self.resolve_approval(message, operator, argument).await;
                }
                _ if is_operator_name(operator) => {
                    return self
                        .adapter
                        .send_chunked_in_thread(
                            chat_id,
                            "Invalid operator command. Use /help for usage.",
                            thread,
                        )
                        .await;
                }
                _ => {}
            }
        }
        let Some(prompt) = self
            .build_turn_prompt(message, text, chat_id, thread)
            .await?
        else {
            return Ok(());
        };
        self.run_agent_turn(
            &session_id,
            chat_id,
            &prompt,
            thread,
            &telegram_turn_origin(message),
        )
        .await
    }

    async fn build_turn_prompt(
        &self,
        message: &TelegramIncomingMessage,
        text: &str,
        chat_id: &str,
        thread: Option<i64>,
    ) -> HermesResult<Option<String>> {
        let Some(cache) = self.config.media_cache.clone() else {
            return Ok(Some(text.to_owned()));
        };
        let media_refs = message.media_refs();
        if media_refs.is_empty() {
            return Ok(Some(text.to_owned()));
        }

        let mut sections = Vec::new();
        if !text.is_empty() {
            sections.push(text.to_owned());
        }
        let mut successful_media = 0_usize;
        for media_ref in media_refs.into_iter().take(self.config.media_item_limit()) {
            let (mut notes, succeeded) = self
                .build_media_prompt_parts(&media_ref, Arc::clone(&cache))
                .await;
            sections.append(&mut notes);
            if succeeded {
                successful_media = successful_media.saturating_add(1);
            }
        }
        if text.is_empty() && successful_media == 0 {
            self.adapter
                .send_chunked_in_thread(chat_id, MEDIA_FAILURE_NOTICE, thread)
                .await?;
            return Ok(None);
        }
        Ok(Some(sections.join("\n\n")))
    }

    async fn build_media_prompt_parts(
        &self,
        media_ref: &TelegramInboundMediaRef,
        cache: Arc<TelegramMediaCache>,
    ) -> (Vec<String>, bool) {
        let kind = Self::media_kind_name(media_ref.kind);
        let (cached, bytes) = match self.download_and_cache_media(media_ref, cache).await {
            Ok(downloaded) => downloaded,
            Err(error) => {
                self.log_media_error("download/cache", kind, &error);
                return (
                    vec![format!(
                        "[Telegram attachment: kind={kind}; status=unavailable]"
                    )],
                    false,
                );
            }
        };
        let mut notes = vec![self.cached_attachment_note(media_ref, &cached)];
        if matches!(
            media_ref.kind,
            TelegramInboundMediaKind::Voice | TelegramInboundMediaKind::Audio
        ) && let Some(transcriber) = self.config.voice_transcriber.clone()
        {
            let transcript = match tokio::time::timeout(
                self.config.voice_transcribe_timeout(),
                transcriber.transcribe(media_ref, &cached, &bytes),
            )
            .await
            {
                Ok(Ok(raw_transcript)) => {
                    self.sanitize_media_text(&raw_transcript, MAX_TRANSCRIPT_BYTES)
                }
                Ok(Err(error)) => {
                    self.log_media_error("transcription", kind, &error);
                    String::new()
                }
                Err(_) => {
                    let error =
                        HermesError::Timeout("Telegram voice transcription timed out".to_owned());
                    self.log_media_error("transcription", kind, &error);
                    String::new()
                }
            };
            if transcript.is_empty() {
                notes.push(format!(
                    "[Telegram attachment: kind={kind}; transcription=unavailable]"
                ));
            } else {
                notes.push(format!("[Telegram voice transcript: {transcript}]"));
            }
        }
        (notes, true)
    }

    async fn download_and_cache_media(
        &self,
        media_ref: &TelegramInboundMediaRef,
        cache: Arc<TelegramMediaCache>,
    ) -> HermesResult<(CachedTelegramMedia, Vec<u8>)> {
        let info = self.adapter.get_file(&media_ref.file_id).await?;
        let mut bytes = self
            .adapter
            .download_file(&info.file_path, MAX_TELEGRAM_MEDIA_BYTES)
            .await?;
        tokio::task::spawn_blocking(move || {
            let cached = cache.store(&bytes).map_err(|error| {
                HermesError::Storage(format!("Telegram media cache store failed: {error}"))
            })?;
            Ok::<_, HermesError>((cached, std::mem::take(&mut bytes)))
        })
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram media cache task failed: {error}"))
        })?
    }

    fn cached_attachment_note(
        &self,
        media_ref: &TelegramInboundMediaRef,
        cached: &CachedTelegramMedia,
    ) -> String {
        let mut fields = vec![format!("kind={}", Self::media_kind_name(media_ref.kind))];
        if let Some(file_name) = media_ref.file_name.as_deref() {
            let file_name = self.sanitize_media_text(file_name, MAX_TELEGRAM_FILE_NAME_LEN);
            if !file_name.is_empty() {
                let quoted =
                    serde_json::to_string(&file_name).unwrap_or_else(|_| "\"\"".to_owned());
                fields.push(format!("file_name={quoted}"));
            }
        }
        if let Some(mime_type) = media_ref.mime_type.as_deref() {
            let mime_type = self.sanitize_media_text(mime_type, MAX_TELEGRAM_FILE_NAME_LEN);
            if !mime_type.is_empty() {
                let quoted =
                    serde_json::to_string(&mime_type).unwrap_or_else(|_| "\"\"".to_owned());
                fields.push(format!("mime_type={quoted}"));
            }
        }
        fields.push(format!("bytes={}", cached.byte_len));
        fields.push(format!("sha256={}", cached.sha256_hex));
        if let Some(file_name) = cached.path.file_name().and_then(OsStr::to_str) {
            let file_name = self.sanitize_media_text(file_name, MAX_TELEGRAM_FILE_NAME_LEN);
            if !file_name.is_empty() {
                fields.push(format!("cached_file={file_name}"));
            }
        }
        format!("[Telegram attachment: {}]", fields.join("; "))
    }

    fn sanitize_media_text(&self, text: &str, max_bytes: usize) -> String {
        let raw_limit = max_bytes.saturating_mul(4);
        let mut bounded = String::with_capacity(text.len().min(raw_limit));
        append_bounded_utf8(&mut bounded, text, raw_limit);
        let normalized = sanitize_error_text(&bounded, usize::MAX);
        let scrubbed = self.adapter.scrub_sensitive_text(&normalized);
        sanitize_error_text(&scrubbed, max_bytes).trim().to_owned()
    }

    fn log_media_error(&self, stage: &str, kind: &str, error: &HermesError) {
        let error = self.sanitize_media_text(&error.to_string(), MAX_SANITIZED_ERROR_BYTES);
        tracing::warn!(
            media_kind = kind,
            stage = stage,
            error = %error,
            "Telegram inbound media processing failed safely"
        );
    }

    const fn media_kind_name(kind: TelegramInboundMediaKind) -> &'static str {
        match kind {
            TelegramInboundMediaKind::Voice => "voice",
            TelegramInboundMediaKind::Audio => "audio",
            TelegramInboundMediaKind::Photo => "photo",
            TelegramInboundMediaKind::Document => "document",
            TelegramInboundMediaKind::Video => "video",
            TelegramInboundMediaKind::Animation => "animation",
            TelegramInboundMediaKind::Sticker => "sticker",
        }
    }

    async fn send_status(
        &self,
        session_id: &SessionId,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let chat_id = session_chat_id(session_id)?.to_string();
        let store = Arc::clone(&self.store);
        let query_session = session_id.clone();
        let messages = tokio::task::spawn_blocking(move || {
            let messages = store
                .get_session(&query_session)?
                .map_or(0, |session| session.message_count);
            store.check_ready()?;
            Ok::<_, HermesError>(messages)
        })
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram status query task failed: {error}"))
        })??;
        let pending = self
            .approval_broker
            .pending_count_for_session(session_id.as_str());
        self.adapter
            .send_chunked_in_thread(
                &chat_id,
                &format!(
                    "Hermes status: ok\nSQLite: ready\nSession: {session_id}\nMessages: {messages}\nPending approvals: {pending}\nMCP/tools: ready",
                ),
                message_thread_id,
            )
            .await
    }

    /// The account-usage view for the chat this Telegram message arrived in.
    ///
    /// Reads `privacy.private_account_usage` and `gateway.allow_admin_from`
    /// from the live profile config, failing CLOSED when either cannot be read.
    /// Pairing does not make a sender the owner; an explicit admin allowlist is
    /// authoritative, with the static user allowlist as its legacy fallback.
    fn account_usage_view_for(&self, message: &TelegramIncomingMessage) -> AccountUsageView {
        let setting = self
            .config
            .config_path
            .as_deref()
            .and_then(private_account_usage_setting);
        account_usage_view(setting, self.is_private_owner_chat(message))
    }

    /// Whether this message's chat is a one-to-one chat with an explicitly
    /// allowed account owner.
    fn is_private_owner_chat(&self, message: &TelegramIncomingMessage) -> bool {
        if !is_private_chat(
            TELEGRAM_PLATFORM,
            message.chat.chat_type.as_deref(),
            Some(&message.chat.id.to_string()),
            false,
        ) {
            return false;
        }
        let Some(sender) = message.from.as_ref() else {
            return false;
        };
        let sender_id = sender.id.to_string();
        crate::slash_access::is_private_owner_sender(
            self.config.config_path.as_deref(),
            TELEGRAM_PLATFORM,
            &sender_id,
            self.config.allowed_users.contains(&sender_id),
        )
    }

    async fn handle_approvals_command(
        &self,
        message: &TelegramIncomingMessage,
        session_id: &SessionId,
        argument: &str,
        chat_id: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let reply = if self.is_private_owner_chat(message) {
            approvals_command_reply(self.agent.as_ref(), session_id, argument).1
        } else {
            "Only gateway admins in private chats may change approval state.".to_owned()
        };
        self.adapter
            .send_chunked_in_thread(chat_id, &reply, message_thread_id)
            .await
    }

    /// Handle `/usage`: session token stats everywhere, account detail only in
    /// the owner's private chat, and a direct-message pointer elsewhere.
    async fn send_usage(
        &self,
        message: &TelegramIncomingMessage,
        session_id: &SessionId,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let chat_id = message.chat.id.to_string();
        let view = self.account_usage_view_for(message);
        let store = Arc::clone(&self.store);
        let query_session = session_id.clone();
        let usage = tokio::task::spawn_blocking(move || {
            Ok::<_, HermesError>(
                store
                    .get_session(&query_session)?
                    .map_or("No session activity yet.".to_owned(), |session| {
                        format!(
                            "Input tokens: {}\nOutput tokens: {}\nCache read tokens: {}\nCache write tokens: {}\nReasoning tokens: {}",
                            session.usage.input_tokens,
                            session.usage.output_tokens,
                            session.usage.cache_read_tokens,
                            session.usage.cache_write_tokens,
                            session.usage.reasoning_tokens,
                        )
                    }),
            )
        })
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram usage query task failed: {error}"))
        })??;
        let reply = if view == AccountUsageView::Withheld {
            // Session stats stay; nothing account-side is fetched, and the
            // owner is invited to a private chat (rate limits are account
            // detail too, so none are shown).
            format!(
                "Session token usage for {session_id}:\n{usage}\n\n{}",
                private_account_only_pointer("/usage")
            )
        } else {
            // Open or owner view: this gateway build fetches no provider
            // account usage, credits, or rate limits, so the account side is
            // reported unknown rather than withheld.
            format!(
                "Session token usage for {session_id}:\n{usage}\nAccount usage (plan, spend and resets) is unknown: no provider account is configured in this gateway."
            )
        };
        self.adapter
            .send_chunked_in_thread(&chat_id, &reply, message_thread_id)
            .await
    }

    /// Handle `/billing` and `/topup`: account-only commands, withheld outside
    /// the owner's private chat with a direct-message pointer.
    async fn send_account_command_reply(
        &self,
        message: &TelegramIncomingMessage,
        chat_id: &str,
        message_thread_id: Option<i64>,
        command: &str,
    ) -> HermesResult<()> {
        if self.account_usage_view_for(message) == AccountUsageView::Withheld {
            let reply = private_account_only_pointer(command);
            return self
                .adapter
                .send_chunked_in_thread(chat_id, &reply, message_thread_id)
                .await;
        }
        // Open or owner view: this gateway build has no billing backend or
        // balance to show.
        let reply =
            format!("No billing account or {command} portal is configured in this gateway.");
        self.adapter
            .send_chunked_in_thread(chat_id, &reply, message_thread_id)
            .await
    }

    /// Attribute the session row to this turn's sender and chat so
    /// sender-scoped recall can judge it (fail-soft: a recording miss never
    /// blocks the turn).
    fn record_session_origin(&self, session_id: &SessionId, origin: &SessionOrigin) {
        if let Err(error) = self.store.set_session_origin(session_id, origin) {
            tracing::warn!(
                error = %format_safe_log_error(&error),
                session_id = session_id.as_str(),
                "failed to record Telegram session origin"
            );
        }
    }

    async fn stop_session_turn(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let stopped_result = cancel_session(&self.agent, &self.controls, session_id);
        let denied = self.approval_broker.deny_for_session(session_id.as_str());
        let coord_stopped = self
            .coordinator
            .as_ref()
            .is_some_and(|coordinator| coordinator.stop(session_id.as_str()));
        let stopped = stopped_result?;
        self.adapter
            .send_chunked_in_thread(
                chat_id,
                if stopped || denied || coord_stopped {
                    "Active turn stopped."
                } else {
                    "No active turn is running."
                },
                message_thread_id,
            )
            .await
    }

    async fn reset_session(
        &self,
        session_id: &SessionId,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let preapproved_report = self.agent.disable_preapproved(session_id);
        let cancel_result = cancel_session(&self.agent, &self.controls, session_id);
        let _ = self.approval_broker.deny_for_session(session_id.as_str());
        if let Some(coordinator) = &self.coordinator {
            let _ = coordinator.stop(session_id.as_str());
        }
        let _ = cancel_result?;
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        if let Some(coordinator) = &self.coordinator {
            let _ = coordinator.new_session(session_id.as_str());
        }
        let _ = self.store.delete_session(session_id)?;
        self.agent
            .create_session(session_id, TELEGRAM_PLATFORM)
            .await?;
        let mut reply = "Conversation reset. Send a new message to begin.".to_owned();
        if let Some(report) = preapproved_report.filter(|report| report.total > 0) {
            reply.push_str("\n\n");
            reply.push_str(
                &hermes_security::approval::PreapprovedRegistry::format_human_report(&report),
            );
        }
        self.adapter
            .send_chunked_in_thread(&chat.to_string(), &reply, message_thread_id)
            .await
    }

    fn enter_active_turn(&self) -> HermesResult<ActiveTurnCounterGuard> {
        let mut count = self.active_turns.lock().map_err(|_| {
            HermesError::Storage("Telegram active-turn counter is poisoned".to_owned())
        })?;
        *count = count
            .checked_add(1)
            .ok_or_else(|| HermesError::Conflict("too many active Telegram turns".to_owned()))?;
        Ok(ActiveTurnCounterGuard {
            active_turns: Arc::clone(&self.active_turns),
        })
    }

    fn begin_coordinator_turn(
        &self,
        session_id: &SessionId,
        turn_generation: u64,
    ) -> HermesResult<CoordinatorTurnSlot> {
        let Some(coordinator) = &self.coordinator else {
            return Ok(CoordinatorTurnSlot::default());
        };
        let (mut cancel_rx, coord_generation) = coordinator
            .begin_turn_with_generation(session_id.as_str())
            .map_err(|error| HermesError::Conflict(error.to_string()))?;
        let cancel_check = cancel_rx.clone();
        let guard = CoordinatorTurnGuard {
            coordinator: Arc::clone(coordinator),
            session_id: session_id.as_str().to_owned(),
            generation: coord_generation,
        };
        let controls = Arc::clone(&self.controls);
        let broker = Arc::clone(&self.approval_broker);
        let session = session_id.clone();
        let bridge = AbortOnDrop::new(tokio::spawn(async move {
            loop {
                if *cancel_rx.borrow() {
                    let _ = controls.cancel_generation(&session, turn_generation);
                    let _ = broker.deny_for_session(session.as_str());
                    break;
                }
                if cancel_rx.changed().await.is_err() {
                    break;
                }
            }
        }));
        Ok(CoordinatorTurnSlot {
            guard: Some(guard),
            bridge: Some(bridge),
            cancel_check: Some(cancel_check),
        })
    }

    fn acquire_session_action_guards(
        &self,
        chat: i64,
        session_id: &SessionId,
    ) -> Result<AcquiredSessionAction, SessionActionAcquireError> {
        let chat_guard = self
            .chat_lock(chat)
            .try_lock_owned()
            .map_err(|_| SessionActionAcquireError::Busy)?;
        let active_guard = self.enter_active_turn().map_err(|error| match error {
            HermesError::Conflict(_) => SessionActionAcquireError::Busy,
            other => SessionActionAcquireError::Failed(other),
        })?;
        let (cancel_rx, turn_guard) =
            self.controls
                .begin(session_id.clone())
                .map_err(|error| match error {
                    HermesError::Validation(_) | HermesError::Conflict(_) => {
                        SessionActionAcquireError::Busy
                    }
                    HermesError::Cancelled(_) => SessionActionAcquireError::Cancelled,
                    other => SessionActionAcquireError::Failed(other),
                })?;
        let coord = self
            .begin_coordinator_turn(session_id, turn_guard.generation())
            .map_err(|_| SessionActionAcquireError::Busy)?;
        Ok(AcquiredSessionAction {
            cancel_rx,
            coord_cancel: coord.cancel_check,
            _guards: SessionActionGuards {
                _coord_bridge: coord.bridge,
                _coord_guard: coord.guard,
                _turn_guard: turn_guard,
                _active_guard: active_guard,
                _chat_guard: chat_guard,
            },
        })
    }

    async fn session_exists(&self, session_id: &SessionId) -> HermesResult<bool> {
        let store = Arc::clone(&self.store);
        let query_session = session_id.clone();
        tokio::task::spawn_blocking(move || {
            Ok::<_, HermesError>(store.get_session(&query_session)?.is_some())
        })
        .await
        .map_err(|error| {
            HermesError::Protocol(format!("Telegram session lookup task failed: {error}"))
        })?
    }

    async fn compact_chat_session(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let AcquiredSessionAction {
            cancel_rx,
            coord_cancel,
            _guards,
        } = match self.acquire_session_action_guards(chat, session_id) {
            Ok(acquired) => acquired,
            Err(SessionActionAcquireError::Busy) => {
                return self
                    .adapter
                    .send_chunked_in_thread(chat_id, COMPACT_BUSY_NOTICE, message_thread_id)
                    .await;
            }
            Err(SessionActionAcquireError::Cancelled) => {
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Session compaction was cancelled.",
                        message_thread_id,
                    )
                    .await;
            }
            Err(SessionActionAcquireError::Failed(error)) => {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = chat,
                    "Telegram /compact failed to acquire session guard"
                );
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Session compaction failed.",
                        message_thread_id,
                    )
                    .await;
            }
        };
        match self.session_exists(session_id).await {
            Ok(true) => {}
            Ok(false) => {
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "No active session to compact.",
                        message_thread_id,
                    )
                    .await;
            }
            Err(error) => {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = chat,
                    "Telegram /compact failed to look up session"
                );
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Session compaction failed.",
                        message_thread_id,
                    )
                    .await;
            }
        }
        let reply = if *cancel_rx.borrow() || coord_cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            "Session compaction was cancelled.".to_owned()
        } else {
            match self.agent.compact_session(session_id, cancel_rx).await {
                Ok(summary) if summary.compressed => format!(
                    "Compacted session: {} -> {} messages.",
                    summary.before_messages, summary.after_messages
                ),
                Ok(summary) => {
                    format!(
                        "Session is already compact ({} messages).",
                        summary.after_messages
                    )
                }
                Err(HermesError::Conflict(_)) => {
                    "Session is busy or changed concurrently.".to_owned()
                }
                Err(HermesError::NotFound(_)) => "No active session to compact.".to_owned(),
                Err(HermesError::Validation(_)) => {
                    "Session compaction is not supported.".to_owned()
                }
                Err(HermesError::Cancelled(_)) => "Session compaction was cancelled.".to_owned(),
                Err(error) => {
                    tracing::warn!(
                        error = %format_safe_log_error(&error),
                        chat_id = chat,
                        "Telegram /compact failed"
                    );
                    "Session compaction failed.".to_owned()
                }
            }
        };
        self.adapter
            .send_chunked_in_thread(chat_id, &reply, message_thread_id)
            .await
    }

    async fn undo_chat_session(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let AcquiredSessionAction {
            cancel_rx,
            coord_cancel,
            _guards,
        } = match self.acquire_session_action_guards(chat, session_id) {
            Ok(acquired) => acquired,
            Err(SessionActionAcquireError::Busy) => {
                return self
                    .adapter
                    .send_chunked_in_thread(chat_id, UNDO_BUSY_NOTICE, message_thread_id)
                    .await;
            }
            Err(SessionActionAcquireError::Cancelled) => {
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Checkpoint rollback failed.",
                        message_thread_id,
                    )
                    .await;
            }
            Err(SessionActionAcquireError::Failed(error)) => {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = chat,
                    "Telegram /undo failed to acquire session guard"
                );
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Checkpoint rollback failed.",
                        message_thread_id,
                    )
                    .await;
            }
        };
        match self.session_exists(session_id).await {
            Ok(true) => {}
            Ok(false) => {
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "No active session to undo.",
                        message_thread_id,
                    )
                    .await;
            }
            Err(error) => {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    chat_id = chat,
                    "Telegram /undo failed to look up session"
                );
                return self
                    .adapter
                    .send_chunked_in_thread(
                        chat_id,
                        "Checkpoint rollback failed.",
                        message_thread_id,
                    )
                    .await;
            }
        }
        let reply = if *cancel_rx.borrow() || coord_cancel.as_ref().is_some_and(|rx| *rx.borrow()) {
            "Checkpoint rollback failed.".to_owned()
        } else {
            match self.agent.rollback_latest_checkpoint(session_id).await {
                Ok(Some(turn)) => format!("Restored checkpoint from turn {turn}."),
                Ok(None) => "No checkpoints available to restore.".to_owned(),
                Err(HermesError::Conflict(_)) => UNDO_BUSY_NOTICE.to_owned(),
                Err(HermesError::NotFound(_)) => "Checkpoint or session not found.".to_owned(),
                Err(HermesError::Validation(_)) => {
                    "Checkpoint rollback is not available.".to_owned()
                }
                Err(error) => {
                    tracing::warn!(
                        error = %format_safe_log_error(&error),
                        chat_id = chat,
                        "Telegram /undo failed"
                    );
                    "Checkpoint rollback failed.".to_owned()
                }
            }
        };
        self.adapter
            .send_chunked_in_thread(chat_id, &reply, message_thread_id)
            .await
    }

    async fn handle_plan_command(
        &self,
        session_id: &SessionId,
        argument: &str,
        chat_id: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let Some(arg) = parse_plan_command_arg(argument) else {
            return self
                .adapter
                .send_chunked_in_thread(chat_id, PLAN_USAGE, message_thread_id)
                .await;
        };
        let reply = match arg {
            PlanCommandArg::Status => {
                if !self.agent.plan_mode_configured() {
                    "Plan mode is not configured (mode: standard)."
                } else if self.agent.plan_mode_enabled() {
                    "Plan mode is ON (read-only)."
                } else {
                    "Plan mode is OFF (standard)."
                }
            }
            PlanCommandArg::On | PlanCommandArg::Off => {
                let enabled = matches!(arg, PlanCommandArg::On);
                self.toggle_plan_mode(enabled, session_id)
            }
        };
        self.adapter
            .send_chunked_in_thread(chat_id, reply, message_thread_id)
            .await
    }

    fn toggle_plan_mode(&self, enabled: bool, session_id: &SessionId) -> &'static str {
        let Ok(active_turns) = self.active_turns.lock() else {
            tracing::warn!(
                session_id = session_id.as_str(),
                "Telegram /plan refused because active-turn counter is poisoned"
            );
            return "Failed to update plan mode.";
        };
        // Lock order across surfaces is active_turns -> controls -> coordinator,
        // matching `run_agent_turn` and `acquire_session_action_guards`. Both
        // `has_any_active_turn` helpers take only their own leaf mutex and release
        // it before returning, so no callback or `.await` runs under these guards.
        if *active_turns > 0
            || self.controls.has_any_active_turn()
            || self
                .coordinator
                .as_deref()
                .is_some_and(SessionTurnCoordinator::has_any_active_turn)
        {
            return PLAN_BUSY_NOTICE;
        }
        // A non-Telegram `controls.begin()` can still race between the leaf checks
        // and the agent call. The agent rejects a conflicting update, and that
        // conflict is mapped to a redacted notice below.
        let result = self.agent.set_plan_mode_enabled(enabled);
        let now_enabled = result
            .as_ref()
            .is_ok_and(|()| self.agent.plan_mode_enabled());
        drop(active_turns);
        match result {
            Ok(()) if now_enabled => {
                "Plan mode is now ON (read-only; applies to all sessions on this agent)."
            }
            Ok(()) => "Plan mode is now OFF (standard; applies to all sessions on this agent).",
            Err(HermesError::Conflict(_)) => "Cannot change plan mode while a turn is active.",
            Err(HermesError::Validation(_)) => "Plan mode is not configured on this agent.",
            Err(error) => {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    session_id = session_id.as_str(),
                    "Telegram /plan failed to update plan mode"
                );
                "Failed to update plan mode."
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    async fn resolve_approval(
        &self,
        message: &TelegramIncomingMessage,
        operator: &str,
        approval_id: &str,
    ) -> HermesResult<()> {
        let chat_id = message.chat.id.to_string();
        let Some(sender) = message.from.as_ref() else {
            return Ok(());
        };
        let session_id = self.turn_session_id(message, sender.id);
        if operator == "approve"
            && approval_id
                .split_whitespace()
                .next()
                .is_some_and(|word| word.eq_ignore_ascii_case("all"))
        {
            let mut words = approval_id.split_whitespace();
            let _ = words.next();
            let choice = match (words.next(), words.next()) {
                (None, None) => ApprovalChoice::ApproveOnce,
                (Some("session"), None) => ApprovalChoice::ApproveSession,
                (Some("always"), None) => ApprovalChoice::ApproveAlways,
                _ => {
                    return self
                        .adapter
                        .send_chunked_in_thread(
                            &chat_id,
                            "Invalid approval command.",
                            message.message_thread_id,
                        )
                        .await;
                }
            };
            let actor_id = sender.id.to_string();
            let response = self
                .approval_broker
                .respond_all_for_sessions_matching_by_actor(
                    |sid| session_belongs_to_telegram_chat(sid, message.chat.id),
                    choice,
                    Some(actor_id.as_str()),
                );
            let settled = match response {
                crate::server::ApprovalResponse::Settled(settled) => settled,
                crate::server::ApprovalResponse::ActorDenied => {
                    tracing::warn!(
                        target: "hermes::audit::telegram_approval",
                        session_key = session_id.as_str(),
                        decision = ?choice,
                        responder_id = sender.id,
                        chat_id = message.chat.id,
                        "Telegram batch approval decision refused by the configured actor allowlist"
                    );
                    return self
                        .adapter
                        .send_chunked_in_thread(
                            &chat_id,
                            "Only configured approvers may answer this approval.",
                            message.message_thread_id,
                        )
                        .await;
                }
                crate::server::ApprovalResponse::NotFound => Vec::new(),
            };
            if settled.is_empty() {
                tracing::warn!(
                    target: "hermes::audit::telegram_approval",
                    session_key = session_id.as_str(),
                    decision = ?choice,
                    responder_id = sender.id,
                    chat_id = message.chat.id,
                    "Telegram batch approval decision rejected because no prompt is pending"
                );
            } else {
                tracing::info!(
                    target: "hermes::audit::telegram_approval",
                    session_key = session_id.as_str(),
                    decision = ?choice,
                    settled = settled.len(),
                    effective = ?settled,
                    responder_id = sender.id,
                    chat_id = message.chat.id,
                    "Telegram batch approval decision settled"
                );
            }
            let acknowledgement = if settled.is_empty() {
                "No matching approval prompt is pending.".to_owned()
            } else {
                format!(
                    "Approval decisions recorded ({}): {}.",
                    settled.len(),
                    crate::server::summarize_approval_choices(&settled)
                )
            };
            return self
                .adapter
                .send_chunked_in_thread(&chat_id, &acknowledgement, message.message_thread_id)
                .await;
        }
        let (choice, approval_id) = if operator == "approve" {
            let mut words = approval_id.split_whitespace();
            match (words.next(), words.next(), words.next()) {
                (Some("session"), Some(id), None) => (ApprovalChoice::ApproveSession, id),
                (Some("always"), Some(id), None) => (ApprovalChoice::ApproveAlways, id),
                (Some(id), None, None) => (ApprovalChoice::ApproveOnce, id),
                _ => (ApprovalChoice::ApproveOnce, ""),
            }
        } else {
            (ApprovalChoice::Deny, approval_id.trim())
        };
        let safe_approval = crate::server::sanitize_audit_identifier(approval_id);
        if safe_approval == "[invalid]" {
            tracing::warn!(
                target: "hermes::audit::telegram_approval",
                session_key = session_id.as_str(),
                approval_id = "[invalid]",
                decision = ?choice,
                responder_id = sender.id,
                chat_id = message.chat.id,
                "Telegram approval decision rejected because its identifier is invalid"
            );
            return self
                .adapter
                .send_chunked_in_thread(&chat_id, "Invalid approval ID.", message.message_thread_id)
                .await;
        }
        let actor_id = sender.id.to_string();
        let response = self
            .approval_broker
            .respond_for_sessions_matching_settled_by_actor(
                |sid| session_belongs_to_telegram_chat(sid, message.chat.id),
                approval_id,
                choice,
                Some(actor_id.as_str()),
            );
        let settled = match response {
            crate::server::ApprovalResponse::Settled(effective) => {
                tracing::info!(
                    target: "hermes::audit::telegram_approval",
                    session_key = session_id.as_str(),
                    approval_id = safe_approval,
                    decision = ?choice,
                    effective = ?effective,
                    responder_id = sender.id,
                    chat_id = message.chat.id,
                    "Telegram approval decision accepted"
                );
                Some(effective)
            }
            crate::server::ApprovalResponse::ActorDenied => {
                tracing::warn!(
                    target: "hermes::audit::telegram_approval",
                    session_key = session_id.as_str(),
                    approval_id = safe_approval,
                    decision = ?choice,
                    responder_id = sender.id,
                    chat_id = message.chat.id,
                    "Telegram approval decision refused by the configured actor allowlist"
                );
                return self
                    .adapter
                    .send_chunked_in_thread(
                        &chat_id,
                        "Only configured approvers may answer this approval.",
                        message.message_thread_id,
                    )
                    .await;
            }
            crate::server::ApprovalResponse::NotFound => {
                tracing::warn!(
                    target: "hermes::audit::telegram_approval",
                    session_key = session_id.as_str(),
                    approval_id = safe_approval,
                    decision = ?choice,
                    responder_id = sender.id,
                    chat_id = message.chat.id,
                    "Telegram approval decision rejected because no matching session prompt is pending"
                );
                None
            }
        };
        self.adapter
            .send_chunked_in_thread(
                &chat_id,
                settled.map_or("No matching approval prompt is pending.", approval_ack),
                message.message_thread_id,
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

    /// Extract markers and verify every local attachment before any upload.
    ///
    /// `MEDIA:` markers are stripped, each surviving local marker is verified on
    /// the blocking pool before any network send, and each remote URL is
    /// appended to the cleaned reply text.
    async fn prepare_final_reply(&self, chat_id: &str, text: &str) -> PreparedTelegramReply {
        let guard = self.config.outbound_media.as_deref();
        let (mut reply, media) = match guard {
            Some(guard) => {
                let message = OutboundMessage::from_reply_text_safe(
                    TELEGRAM_PLATFORM,
                    chat_id,
                    text,
                    guard.policy(),
                    None,
                );
                (message.text, message.media)
            }
            None => (extract_safe_media_markers(text, None).0, Vec::new()),
        };
        let Some(guard) = guard else {
            return PreparedTelegramReply {
                text: reply,
                uploads: Vec::new(),
            };
        };

        let mut remote = Vec::new();
        let mut uploads = Vec::new();
        for target in media.iter().take(MAX_REPLY_MEDIA_ATTACHMENTS) {
            if is_http_media_target(target) {
                remote.push(target.to_owned());
                continue;
            }
            match guard
                .prepare_upload_async(
                    PathBuf::from(target.as_str()),
                    Arc::clone(&self.media_permits),
                )
                .await
            {
                Ok(upload) => uploads.push(upload),
                Err(error) => tracing::warn!(
                    error = %format_safe_log_error(&error),
                    "Telegram reply attachment refused"
                ),
            }
        }
        if !remote.is_empty() {
            if !reply.trim().is_empty() {
                reply.push('\n');
            }
            reply.push_str(&remote.join("\n"));
        }
        PreparedTelegramReply {
            text: reply,
            uploads,
        }
    }

    /// Deliver already-verified attachments without holding a blocking permit.
    async fn deliver_prepared_attachments(
        &self,
        chat_id: &str,
        uploads: &[PreparedOutboundUpload],
        message_thread_id: Option<i64>,
    ) {
        for upload in uploads {
            if let Err(error) = self
                .adapter
                .send_verified_upload(chat_id, upload, None, message_thread_id)
                .await
            {
                tracing::warn!(
                    error = %format_safe_log_error(&error),
                    "Telegram reply attachment upload failed"
                );
            }
        }
    }

    /// Deliver one prepared reply, sending attachments before the final text.
    async fn deliver_prepared_reply(
        &self,
        chat_id: &str,
        prepared: PreparedTelegramReply,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        self.deliver_prepared_attachments(chat_id, &prepared.uploads, message_thread_id)
            .await;
        let reply = prepared.text;
        if reply.trim().is_empty() {
            return Ok(());
        }
        if !self.config.rich_html {
            return self
                .adapter
                .send_chunked_in_thread(chat_id, &reply, message_thread_id)
                .await;
        }
        for chunk in chunk_markdown_message(&reply, TELEGRAM_RICH_CHUNK_CHARS) {
            self.adapter
                .send_rich_message(chat_id, &chunk, message_thread_id, None)
                .await?;
        }
        Ok(())
    }

    async fn run_agent_turn(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        text: &str,
        message_thread_id: Option<i64>,
        origin: &SessionOrigin,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        let _active_guard = self.enter_active_turn()?;
        let prebooked = self.controls.begin(session_id.clone())?;
        let turn_generation = prebooked.1.generation();
        let CoordinatorTurnSlot {
            guard: _coord_guard,
            bridge: _coord_bridge,
            cancel_check: coord_cancel_check,
        } = self.begin_coordinator_turn(session_id, turn_generation)?;
        let mut finished_draft: Option<TelegramDraftStreamer> = None;
        let result = if *prebooked.0.borrow()
            || coord_cancel_check.as_ref().is_some_and(|rx| *rx.borrow())
        {
            Err(HermesError::Cancelled(
                "turn cancelled before execution".to_owned(),
            ))
        } else {
            self.agent
                .create_session(session_id, TELEGRAM_PLATFORM)
                .await?;
            self.record_session_origin(session_id, origin);
            let _ = self
                .adapter
                .send_chat_action_in_thread(chat_id, "typing", message_thread_id)
                .await;
            if *prebooked.0.borrow() || coord_cancel_check.as_ref().is_some_and(|rx| *rx.borrow()) {
                Err(HermesError::Cancelled(
                    "turn cancelled before execution".to_owned(),
                ))
            } else {
                let initial_draft = if self.config.streaming_drafts {
                    match TelegramDraftStreamer::new(chat_id, message_thread_id) {
                        Ok(streamer) => Some(streamer),
                        Err(error) => {
                            tracing::warn!(
                                error = %format_safe_log_error(&error),
                                "failed to initialize Telegram draft streamer; falling back"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                let (events_tx, events_rx) =
                    mpsc::channel(crate::server::TURN_EVENT_CHANNEL_CAPACITY);
                let event_task = AbortOnDrop::new(tokio::spawn(forward_telegram_events(
                    Arc::clone(&self.adapter),
                    Arc::clone(&self.approval_broker),
                    session_id.clone(),
                    chat_id.to_owned(),
                    message_thread_id,
                    events_rx,
                    initial_draft,
                )));
                let outcome = run_controlled_turn_prebooked_with_broker(
                    Arc::clone(&self.agent),
                    Arc::clone(&self.controls),
                    Some(Arc::clone(&self.approval_broker)),
                    session_id.clone(),
                    text.to_owned(),
                    Some(events_tx),
                    prebooked,
                )
                .await;
                // The channel closes only after every TextDelta was forwarded,
                // so no draft update can race the finalize below.
                finished_draft = event_task.finish().await.flatten();
                outcome
            }
        };
        match result {
            Ok(output) => {
                let prepared = self.prepare_final_reply(chat_id, &output.content).await;
                if let Some(mut streamer) = finished_draft {
                    let marker_only = prepared.text.trim().is_empty()
                        && (output.content.contains("MEDIA:") || !prepared.uploads.is_empty());
                    let final_text = if marker_only {
                        MEDIA_ONLY_REPLY_TEXT.to_owned()
                    } else {
                        prepared.text.clone()
                    };
                    let text_result = streamer.finish(&self.adapter, &final_text, None).await;
                    self.deliver_prepared_attachments(
                        chat_id,
                        &prepared.uploads,
                        message_thread_id,
                    )
                    .await;
                    text_result
                } else {
                    self.deliver_prepared_reply(chat_id, prepared, message_thread_id)
                        .await
                }
            }
            Err(HermesError::Cancelled(_)) => {
                // `/stop` or another cancelling control owns the user-visible
                // reply; a cancelled setup or active turn ends silently here.
                tracing::debug!("Telegram agent turn cancelled without a failure notice");
                Ok(())
            }
            Err(error) => {
                tracing::warn!(error = %format_safe_log_error(&error), "Telegram agent turn failed");
                let notified = match finished_draft {
                    Some(mut streamer) if streamer.message_id().is_some() => streamer
                        .finish(&self.adapter, FAILURE_NOTICE, None)
                        .await
                        .is_ok(),
                    _ => false,
                };
                if notified {
                    Ok(())
                } else {
                    self.adapter
                        .send_chunked_in_thread(chat_id, FAILURE_NOTICE, message_thread_id)
                        .await
                }
            }
        }
    }

    fn command_targets_this_bot(&self, target_bot: Option<&str>) -> bool {
        let Some(mention) = target_bot else {
            return true;
        };
        if mention.is_empty() || mention.contains('@') {
            return false;
        }
        self.config
            .bot_username
            .as_deref()
            .and_then(normalize_bot_username)
            .is_some_and(|configured| configured.eq_ignore_ascii_case(mention))
    }

    fn command_for_text<'a>(&self, text: &'a str) -> Option<(&'a str, &'a str)> {
        let parsed = parse_command(text)?;
        self.command_targets_this_bot(parsed.target_bot)
            .then_some((parsed.operator, parsed.argument))
    }

    fn is_pair_update(&self, update: &TelegramUpdate) -> bool {
        if update.callback_query.is_some() {
            return false;
        }
        update
            .message
            .as_ref()
            .and_then(|message| message.effective_text())
            .and_then(|text| self.command_for_text(text))
            .is_some_and(|(operator, _)| operator == "pair")
    }

    fn is_out_of_band_update(&self, update: &TelegramUpdate) -> bool {
        if update.callback_query.is_some() {
            return true;
        }
        update
            .message
            .as_ref()
            .and_then(|message| message.effective_text())
            .and_then(|text| self.command_for_text(text))
            .is_some_and(|(operator, _)| operator != "pair" && is_operator_name(operator))
    }

    fn is_reset_update(&self, update: &TelegramUpdate) -> bool {
        if update.callback_query.is_some() {
            return false;
        }
        update
            .message
            .as_ref()
            .and_then(|message| message.effective_text())
            .and_then(|text| self.command_for_text(text))
            .is_some_and(|(operator, argument)| operator == "new" && argument.is_empty())
    }

    fn is_session_action_update(&self, update: &TelegramUpdate) -> bool {
        if update.callback_query.is_some() {
            return false;
        }
        update
            .message
            .as_ref()
            .and_then(|message| message.effective_text())
            .and_then(|text| self.command_for_text(text))
            .is_some_and(|(operator, argument)| {
                matches!(operator, "compact" | "undo") && argument.is_empty()
            })
    }
}

struct ActiveTurnCounterGuard {
    active_turns: Arc<Mutex<usize>>,
}

impl Drop for ActiveTurnCounterGuard {
    fn drop(&mut self) {
        if let Ok(mut count) = self.active_turns.lock() {
            *count = count.saturating_sub(1);
        }
    }
}

#[derive(Default)]
struct CoordinatorTurnSlot {
    guard: Option<CoordinatorTurnGuard>,
    bridge: Option<AbortOnDrop>,
    cancel_check: Option<watch::Receiver<bool>>,
}

struct AcquiredSessionAction {
    cancel_rx: watch::Receiver<bool>,
    coord_cancel: Option<watch::Receiver<bool>>,
    _guards: SessionActionGuards,
}

struct SessionActionGuards {
    _coord_bridge: Option<AbortOnDrop>,
    _coord_guard: Option<CoordinatorTurnGuard>,
    _turn_guard: ActiveTurn,
    _active_guard: ActiveTurnCounterGuard,
    _chat_guard: OwnedMutexGuard<()>,
}

enum SessionActionAcquireError {
    Busy,
    Cancelled,
    Failed(HermesError),
}

struct PendingResetGuard {
    chat: i64,
    pending: Arc<Mutex<HashSet<i64>>>,
}

impl Drop for PendingResetGuard {
    fn drop(&mut self) {
        let mut pending = match self.pending.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        pending.remove(&self.chat);
    }
}

struct CoordinatorTurnGuard {
    coordinator: Arc<SessionTurnCoordinator>,
    session_id: String,
    generation: u64,
}

impl Drop for CoordinatorTurnGuard {
    fn drop(&mut self) {
        let _ = self
            .coordinator
            .finish_turn_for_generation(&self.session_id, self.generation);
    }
}

/// Guarded task handle that aborts its task on drop and yields its output on
/// `finish`. The default `()` keeps approval-bridge callers unchanged.
struct AbortOnDrop<T = ()>(Option<JoinHandle<T>>);

impl<T> AbortOnDrop<T> {
    fn new(handle: JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    /// Poll the guarded task to completion without disarming its abort-on-drop
    /// guard until it resolves, keeping it cancel-safe inside `tokio::select!`.
    async fn join_ref(&mut self) -> Option<T> {
        let handle = self.0.as_mut()?;
        let joined = handle.await.ok();
        self.0 = None;
        joined
    }

    /// Await the guarded task and return its output, or `None` when the task
    /// was aborted or panicked before completing.
    async fn finish(mut self) -> Option<T> {
        self.join_ref().await
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

fn effective_backoff_bounds(
    initial_backoff: Duration,
    configured_max: Duration,
) -> (Duration, Duration) {
    let max_backoff = configured_max.max(MIN_MAX_BACKOFF);
    let base_backoff = initial_backoff.min(max_backoff).max(MIN_INITIAL_BACKOFF);
    (base_backoff, max_backoff)
}

fn jittered_backoff(backoff: Duration, max_backoff: Duration) -> Duration {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let clamped = backoff.min(max_backoff);
    let max_jitter_nanos = clamped.as_nanos() / 4;
    if max_jitter_nanos == 0 {
        return clamped;
    }
    let sample = u128::from(RandomState::new().build_hasher().finish());
    let jitter_nanos = sample % (max_jitter_nanos + 1);
    let jitter = Duration::from_nanos(u64::try_from(jitter_nanos).unwrap_or(u64::MAX));
    clamped.saturating_add(jitter).min(max_backoff)
}

fn next_backoff(backoff: Duration, max_backoff: Duration) -> Duration {
    backoff
        .checked_mul(2)
        .unwrap_or(max_backoff)
        .min(max_backoff)
        .max(MIN_INITIAL_BACKOFF)
}

async fn sleep_or_shutdown(delay: Duration, shutdown: &mut watch::Receiver<bool>) -> bool {
    let sleep = tokio::time::sleep(delay);
    tokio::pin!(sleep);
    tokio::select! {
        () = &mut sleep => false,
        () = wait_for_shutdown(shutdown) => true,
    }
}

const HELP_TEXT: &str = "Hermes operator commands:\n/start, /help — this help\n/status — readiness and session status\n/usage — session token usage and account usage\n/billing — account billing and plan\n/topup — account balance and top-up portal\n/stop — stop the active turn\n/new — reset this chat's conversation\n/compact — compact this chat's session transcript\n/undo — restore the latest workspace checkpoint\n/plan [on|off|status] — view or toggle read-only plan mode\n/approvals preapproved|off — control preapproved-only actions\n/pair <code> — redeem a single-use pairing code\n/approve <id> — approve one pending tool action\n/deny <id> — deny one pending tool action\n\nSend any other text to run a Hermes turn.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlanCommandArg {
    On,
    Off,
    Status,
}

fn parse_plan_command_arg(argument: &str) -> Option<PlanCommandArg> {
    if argument.is_empty() || argument.eq_ignore_ascii_case("status") {
        Some(PlanCommandArg::Status)
    } else if argument.eq_ignore_ascii_case("on") {
        Some(PlanCommandArg::On)
    } else if argument.eq_ignore_ascii_case("off") {
        Some(PlanCommandArg::Off)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedCommand<'a> {
    operator: &'a str,
    target_bot: Option<&'a str>,
    argument: &'a str,
}

fn parse_command(text: &str) -> Option<ParsedCommand<'_>> {
    let trimmed = text.trim();
    let remainder = trimmed.strip_prefix('/')?;
    let (head, argument) = remainder
        .split_once(char::is_whitespace)
        .unwrap_or((remainder, ""));
    let (operator, target_bot) = match head.split_once('@') {
        Some((operator, mention)) => (operator.trim(), Some(mention.trim())),
        None => (head.trim(), None),
    };
    if operator.is_empty()
        || !operator
            .chars()
            .all(|character| character.is_ascii_alphabetic() || character == '_')
    {
        return None;
    }
    Some(ParsedCommand {
        operator,
        target_bot,
        argument: argument.trim(),
    })
}

fn is_operator_name(operator: &str) -> bool {
    matches!(
        operator,
        "start"
            | "help"
            | "status"
            | "usage"
            | "billing"
            | "topup"
            | "stop"
            | "new"
            | "compact"
            | "undo"
            | "plan"
            | "approvals"
            | "pair"
            | "approve"
            | "deny"
    )
}

fn telegram_session_id(chat: i64) -> SessionId {
    SessionId(format!("telegram-{chat}"))
}

/// Whether `session_id` is this exact Telegram chat's shared session or one of
/// its sender-scoped group sessions.
///
/// The prefix is followed by `-<digits>`, so negative group IDs and their
/// prefix neighbors stay distinct and non-numeric suffixes are rejected.
fn session_belongs_to_telegram_chat(session_id: &str, chat_id: i64) -> bool {
    let shared = format!("telegram-{chat_id}");
    if session_id == shared {
        return true;
    }
    session_id
        .strip_prefix(&shared)
        .and_then(|rest| rest.strip_prefix('-'))
        .is_some_and(|sender| !sender.is_empty() && sender.bytes().all(|b| b.is_ascii_digit()))
}

fn telegram_turn_session_id(
    message: &TelegramIncomingMessage,
    sender_id: i64,
    sender_scoped: bool,
) -> SessionId {
    if sender_scoped
        && matches!(
            telegram_chat_kind(message.chat.chat_type.as_deref()),
            Some("group" | "channel")
        )
    {
        return SessionId(format!("telegram-{}-{sender_id}", message.chat.id));
    }
    telegram_session_id(message.chat.id)
}

/// Normalize a Telegram chat type into the stored chat-kind column:
/// `private` becomes `dm`, `group`/`supergroup` become `group`, and anything
/// else (including an absent type) stays unattributed.
fn telegram_chat_kind(chat_type: Option<&str>) -> Option<&'static str> {
    match chat_type.map(str::trim) {
        Some(kind) if kind.eq_ignore_ascii_case("private") => Some("dm"),
        Some(kind) if kind.eq_ignore_ascii_case("group") => Some("group"),
        Some(kind) if kind.eq_ignore_ascii_case("supergroup") => Some("group"),
        Some(kind) if kind.eq_ignore_ascii_case("channel") => Some("channel"),
        _ => None,
    }
}

/// The platform origin (sender, chat, chat kind) a Telegram turn records on
/// its session row, so sender-scoped recall can attribute it.
fn telegram_turn_origin(message: &TelegramIncomingMessage) -> SessionOrigin {
    SessionOrigin {
        user_id: message.from.as_ref().map(|user| user.id.to_string()),
        chat_id: Some(message.chat.id.to_string()),
        chat_type: telegram_chat_kind(message.chat.chat_type.as_deref()).map(str::to_owned),
    }
}

fn session_chat_id(session_id: &SessionId) -> HermesResult<i64> {
    let raw = session_id
        .as_str()
        .strip_prefix("telegram-")
        .ok_or_else(|| HermesError::Validation("not a Telegram session ID".to_owned()))?;
    if let Ok(chat) = raw.parse::<i64>() {
        return Ok(chat);
    }
    let (chat, _sender) = raw
        .rsplit_once('-')
        .ok_or_else(|| HermesError::Validation("invalid Telegram chat ID in session".to_owned()))?;
    chat.parse::<i64>()
        .map_err(|_| HermesError::Validation("invalid Telegram chat ID in session".to_owned()))
}

/// Build inline approval buttons when the tool call id fits Telegram's bounded
/// callback-data format; otherwise leave the prompt command-only.
fn approval_inline_keyboard(
    call_id: &str,
    allow_always: bool,
    allow_session: bool,
) -> Option<InlineKeyboardMarkup> {
    let mut buttons = Vec::new();
    let mut choices = vec![("Approve once", "approve_once")];
    if allow_session {
        choices.push(("Approve session", "approve_session"));
    }
    if allow_always {
        choices.push(("Approve always", "approve_always"));
    }
    choices.push(("Deny", "deny"));
    for (label, prefix) in choices {
        let data = format!("{prefix}:{call_id}");
        parse_approval_callback_data(&data)?;
        buttons.push(InlineKeyboardButton::new(label, data).ok()?);
    }
    InlineKeyboardMarkup::new(vec![buttons]).ok()
}

/// Maximum characters rendered for one untrusted single-line approval field.
const MAX_APPROVAL_FIELD_CHARS: usize = 240;
/// Maximum characters rendered for a command preview inside its code fence.
const MAX_APPROVAL_PREVIEW_CHARS: usize = 800;

/// Flatten one untrusted approval field to a bounded single line.
///
/// Control characters (including `\r`, `\n`, and `\t`) become spaces and runs
/// of spaces collapse, so a tool name, reason, or audience line can never open
/// a new line and forge an audience notice or `/approve` command inside the card.
/// Bidi, zero-width, and other formatting characters are removed.
fn sanitize_approval_text(value: &str, max_chars: usize) -> String {
    let mut sanitized = String::with_capacity(value.len().min(max_chars));
    let mut written = 0_usize;
    let mut last_was_space = false;
    for character in value.chars() {
        if written >= max_chars {
            break;
        }
        let character = match character {
            '\r' | '\n' | '\t' | '\u{0085}' | '\u{2028}' | '\u{2029}' => ' ',
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200B}'..='\u{200D}'
            | '\u{2060}'..='\u{2064}'
            | '\u{FEFF}'
            | '\u{E0000}'..='\u{E007F}' => continue,
            character if character.is_control() => ' ',
            character => character,
        };
        if character == ' ' {
            if last_was_space {
                continue;
            }
            last_was_space = true;
        } else {
            last_was_space = false;
        }
        sanitized.push(character);
        written += 1;
    }
    sanitized.trim().to_owned()
}

/// Render a command preview inside a single-line code fence.
///
/// Backticks are replaced with apostrophes so the untrusted preview cannot
/// close the fence and emit Markdown that Telegram would render as
/// operator-facing instructions.
fn fenced_approval_preview(command_preview: &str) -> String {
    let preview = sanitize_approval_text(command_preview, MAX_APPROVAL_PREVIEW_CHARS);
    let preview = preview.replace('`', "'");
    format!("```\n{preview}\n```")
}

/// Accept a call ID only when it is one safe, whitespace-free token.
///
/// The card's `/approve <id>` lines are operator instructions, so an ID that
/// contains whitespace, control characters, or punctuation outside the audit
/// allowlist must never be rendered; the inline buttons still carry the raw ID
/// through their own validated callback encoding.
fn approval_command_id(call_id: &str) -> Option<String> {
    let trimmed = call_id.trim();
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
    {
        return None;
    }
    Some(trimmed.to_owned())
}

/// Acknowledgement naming the tier a decision actually settled at.
fn approval_ack(choice: ApprovalChoice) -> &'static str {
    match choice {
        ApprovalChoice::ApproveOnce => "Approved once.",
        ApprovalChoice::ApproveSession => "Approved for this session.",
        ApprovalChoice::ApproveAlways => "Approved permanently.",
        ApprovalChoice::Deny => "Denied.",
    }
}

fn format_approval_prompt(
    tool: &str,
    reason: &str,
    command_preview: &str,
    call_id: &str,
    allow_always: bool,
    allow_session: bool,
    audience: &str,
) -> String {
    use std::fmt::Write as _;

    let tool = sanitize_approval_text(tool, 80);
    let reason = sanitize_approval_text(reason, MAX_APPROVAL_FIELD_CHARS);
    let preview = fenced_approval_preview(command_preview);
    let audience = sanitize_approval_text(audience, MAX_APPROVAL_FIELD_CHARS);

    let mut prompt = format!("Approval required for {tool}.");
    if !reason.is_empty() {
        prompt.push('\n');
        prompt.push_str(&reason);
    }
    prompt.push('\n');
    prompt.push_str(&preview);
    if !audience.is_empty() {
        prompt.push('\n');
        prompt.push_str(&audience);
    }
    // A malformed or absent call ID gets no command lines: there is nothing a
    // user could safely answer, and the buttons carry the identity separately.
    let Some(call_id) = approval_command_id(call_id) else {
        return prompt;
    };
    let _ = write!(prompt, "\n\n/approve {call_id}");
    if allow_session {
        let _ = write!(prompt, "\n/approve session {call_id}");
    }
    if allow_always {
        let _ = write!(prompt, "\n/approve always {call_id}");
    }
    let _ = write!(prompt, "\n/deny {call_id}");
    prompt
}

#[cfg(test)]
async fn forward_telegram_approvals(
    adapter: Arc<TelegramAdapter>,
    broker: Arc<GatewayApprovalBroker>,
    session_id: SessionId,
    chat_id: String,
    message_thread_id: Option<i64>,
    events: mpsc::Receiver<AgentEvent>,
) {
    forward_telegram_events(
        adapter,
        broker,
        session_id,
        chat_id,
        message_thread_id,
        events,
        None,
    )
    .await;
}

fn spawn_draft_update(
    adapter: &Arc<TelegramAdapter>,
    chat_id: &str,
    session_id: &SessionId,
    mut streamer: TelegramDraftStreamer,
    snapshot: String,
) -> AbortOnDrop<TelegramDraftStreamer> {
    let adapter = Arc::clone(adapter);
    let chat_id = chat_id.to_owned();
    let session_id = session_id.clone();
    AbortOnDrop::new(tokio::spawn(async move {
        if let Err(error) = streamer.update(&adapter, &snapshot).await {
            tracing::warn!(
                error = %format_safe_log_error(&error),
                chat_id = %chat_id,
                session_id = session_id.as_str(),
                "Telegram draft preview update failed"
            );
        }
        streamer
    }))
}

async fn join_in_flight(
    in_flight: &mut Option<AbortOnDrop<TelegramDraftStreamer>>,
) -> Option<TelegramDraftStreamer> {
    match in_flight.as_mut() {
        Some(handle) => handle.join_ref().await,
        None => std::future::pending().await,
    }
}

async fn forward_telegram_approval_request(
    adapter: &TelegramAdapter,
    broker: &GatewayApprovalBroker,
    session_id: &SessionId,
    chat_id: &str,
    message_thread_id: Option<i64>,
    event: AgentEvent,
) {
    let AgentEvent::ApprovalRequested {
        call_id,
        tool,
        command_preview,
        reason,
        ..
    } = event
    else {
        return;
    };

    broker.associate_call_id(session_id.as_str(), &call_id);
    let (allow_always, allow_session, audience) = broker
        .approval_policy_for_call_in_session(session_id.as_str(), &call_id)
        .unwrap_or((false, true, String::new()));
    let message = format_approval_prompt(
        &tool,
        &reason,
        &command_preview,
        &call_id,
        allow_always,
        allow_session,
        &audience,
    );
    let keyboard = approval_inline_keyboard(&call_id, allow_always, allow_session);
    let delivery = if let Some(keyboard) = keyboard
        .as_ref()
        .filter(|_| message.chars().count() <= 4_096)
    {
        adapter
            .send_plain_message(chat_id, &message, message_thread_id, Some(keyboard))
            .await
    } else {
        adapter
            .send_chunked_in_thread(chat_id, &message, message_thread_id)
            .await
    };
    if let Err(error) = delivery {
        tracing::warn!(
            error = %format_safe_log_error(&error),
            chat_id = %chat_id,
            session_id = session_id.as_str(),
            call_id = %crate::server::sanitize_audit_identifier(&call_id),
            "failed to deliver Telegram approval prompt; denying pending approval fail-closed"
        );
        if !broker.respond_for_session(session_id.as_str(), &call_id, ApprovalChoice::Deny) {
            let _ = broker.deny_for_session(session_id.as_str());
        }
    }
}

/// Forward turn events to Telegram, optionally streaming draft previews.
///
/// Approval prompts are delivered exactly as `forward_telegram_approvals`
/// does, including fail-closed denial when delivery fails. When `draft` is
/// present, `TextDelta` fragments accumulate into a byte-bounded buffer and
/// drive at most one in-flight [`TelegramDraftStreamer`] preview task off the
/// event loop so slow draft edits or HTTP 429 backoff never head-of-line block
/// approval prompts or overflow the bounded event channel. Each preview is
/// first passed through [`sanitize_streaming_draft_preview`], so `MEDIA:`
/// markers and their targets never reach Telegram, and a preview is only sent
/// once it differs from the last one sent for the current reply segment.
/// Preapproved-only skip `Status` messages are scrubbed and delivered as plain
/// text. `ReasoningDelta` and every other variant are ignored so chain-of-thought
/// never leaks into chats, and a sealed reply segment restarts the buffer so
/// a follow-up segment previews fresh. Transient draft errors are logged and
/// skipped so the turn stays alive. Any single in-flight draft task is
/// awaited and its streamer is returned for finalization once the event
/// channel closes.
async fn forward_telegram_events(
    adapter: Arc<TelegramAdapter>,
    broker: Arc<GatewayApprovalBroker>,
    session_id: SessionId,
    chat_id: String,
    message_thread_id: Option<i64>,
    mut events: mpsc::Receiver<AgentEvent>,
    mut draft: Option<TelegramDraftStreamer>,
) -> Option<TelegramDraftStreamer> {
    let mut in_flight: Option<AbortOnDrop<TelegramDraftStreamer>> = None;
    let mut draft_buffer = String::new();
    let mut dirty = false;
    let mut last_sent_preview = String::new();
    let mut draft_enabled = draft.is_some();

    loop {
        tokio::select! {
            biased;
            maybe_event = events.recv() => {
                let Some(event) = maybe_event else {
                    break;
                };
                match event {
                    event @ AgentEvent::ApprovalRequested { .. } => {
                        forward_telegram_approval_request(
                            &adapter,
                            &broker,
                            &session_id,
                            &chat_id,
                            message_thread_id,
                            event,
                        )
                        .await;
                    }
                    AgentEvent::TextDelta { delta } if draft_enabled => {
                        let before = draft_buffer.len();
                        append_bounded_utf8(
                            &mut draft_buffer,
                            &delta,
                            MAX_TELEGRAM_DRAFT_BUFFER_BYTES,
                        );
                        if draft_buffer.len() > before {
                            dirty = true;
                            if let Some(streamer) = draft.take() {
                                let preview =
                                    sanitize_streaming_draft_preview(&draft_buffer);
                                if !preview.trim().is_empty() && preview != last_sent_preview {
                                    dirty = false;
                                    last_sent_preview.clone_from(&preview);
                                    in_flight = Some(spawn_draft_update(
                                        &adapter,
                                        &chat_id,
                                        &session_id,
                                        streamer,
                                        preview,
                                    ));
                                } else {
                                    draft = Some(streamer);
                                }
                            }
                        }
                    }
                    AgentEvent::Status { message, .. }
                        if message.starts_with(
                            "This chat runs only preapproved actions — the ",
                        ) =>
                    {
                        let message = adapter.scrub_sensitive_text(&message);
                        if !message.trim().is_empty()
                            && let Err(error) = adapter
                                .send_chunked_in_thread(&chat_id, &message, message_thread_id)
                                .await
                        {
                            tracing::warn!(
                                error = %format_safe_log_error(&error),
                                chat_id = %chat_id,
                                session_id = session_id.as_str(),
                                "failed to deliver Telegram preapproved-only skip status"
                            );
                        }
                    }
                    AgentEvent::ReplySegmentSealed { .. } if draft_enabled => {
                        draft_buffer.clear();
                        dirty = false;
                        last_sent_preview.clear();
                    }
                    // Reasoning deltas and every other variant never reach Telegram.
                    _ => {}
                }
            }
            completed = join_in_flight(&mut in_flight), if in_flight.is_some() => {
                in_flight = None;
                if let Some(streamer) = completed {
                    if dirty {
                        dirty = false;
                        let preview = sanitize_streaming_draft_preview(&draft_buffer);
                        if !preview.trim().is_empty() && preview != last_sent_preview {
                            last_sent_preview.clone_from(&preview);
                            in_flight = Some(spawn_draft_update(
                                &adapter,
                                &chat_id,
                                &session_id,
                                streamer,
                                preview,
                            ));
                        } else {
                            draft = Some(streamer);
                        }
                    } else {
                        draft = Some(streamer);
                    }
                } else {
                    // Spawned task panicked or was aborted; disable further draft previews.
                    draft_enabled = false;
                    dirty = false;
                }
            }
        }
    }

    if let Some(pending) = in_flight.take() {
        draft = pending.finish().await;
    }
    draft
}

/// Append `delta` to `buffer` without growing it past `max_bytes` bytes.
///
/// Truncation walks back to a UTF-8 character boundary so multi-byte
/// characters are never split and the append never panics.
fn append_bounded_utf8(buffer: &mut String, delta: &str, max_bytes: usize) {
    let budget = max_bytes.saturating_sub(buffer.len());
    if budget == 0 {
        return;
    }
    let mut end = delta.len().min(budget);
    while end > 0 && !delta.is_char_boundary(end) {
        end -= 1;
    }
    buffer.push_str(&delta[..end]);
}

/// Case-insensitive `MEDIA:` marker prefix recognized in draft previews.
const MEDIA_MARKER_PREFIX: &str = "MEDIA:";

/// Render a streaming draft preview that never leaks `MEDIA:` markers or
/// their targets.
///
/// Complete markers and marker lines (case-insensitive `MEDIA:` at a token
/// boundary, matching the reply-text marker grammar) are stripped exactly like
/// reply extraction. A marker whose target is not yet whitespace-terminated is
/// stripped to the end of the buffer, and a trailing token that could still
/// grow into `MEDIA:` (a strict case-insensitive prefix such as `MED`) is held
/// back until later deltas resolve it, so partial local paths never reach
/// Telegram. Whitespace is collapsed only where markers were removed.
fn sanitize_streaming_draft_preview(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.split_inclusive('\n') {
        let (content, has_newline) = match line.strip_suffix('\n') {
            Some(content) => (content, true),
            None => (line, false),
        };
        if starts_with_media_marker(content.trim_start_matches([' ', '\t'])) {
            // Marker lines consume the whole line, like reply extraction.
            continue;
        }
        let mut sanitized = sanitize_draft_line(content, has_newline);
        if !has_newline {
            sanitized = hold_back_partial_media_marker(content, sanitized);
        }
        out.push_str(&sanitized);
        if has_newline {
            out.push('\n');
        }
    }
    out
}

/// Strip complete and end-of-buffer-active `MEDIA:` markers from one line.
///
/// Complete markers (target terminated by whitespace or by the line's
/// newline) are removed with their surrounding blanks, bridging the
/// neighboring words with a single space like reply extraction. A marker
/// whose target reaches the end of an unterminated line is active: the rest
/// of the line is stripped so a partial path never leaks.
#[allow(clippy::cognitive_complexity)]
fn sanitize_draft_line(line: &str, line_terminated: bool) -> String {
    let mut out = String::with_capacity(line.len());
    let mut copy_from = 0usize;
    let mut scan = 0usize;
    while let Some(marker) = find_media_marker_start(line, scan) {
        out.push_str(&line[copy_from..marker]);
        let mut target_start = marker + MEDIA_MARKER_PREFIX.len();
        while let Some(ch) = line[target_start..].chars().next() {
            if ch == ' ' || ch == '\t' {
                target_start += ch.len_utf8();
            } else {
                break;
            }
        }
        let mut target_end = target_start;
        for (offset, ch) in line[target_start..].char_indices() {
            if ch.is_whitespace() {
                break;
            }
            target_end = target_start + offset + ch.len_utf8();
        }
        if target_end < line.len() || line_terminated {
            trim_trailing_draft_blanks(&mut out);
            let mut tail_start = target_end;
            while let Some(ch) = line[tail_start..].chars().next() {
                if ch == ' ' || ch == '\t' {
                    tail_start += ch.len_utf8();
                } else {
                    break;
                }
            }
            if !out.is_empty() && tail_start < line.len() {
                out.push(' ');
            }
            copy_from = tail_start;
            scan = tail_start;
        } else {
            trim_trailing_draft_blanks(&mut out);
            return out;
        }
    }
    out.push_str(&line[copy_from..]);
    out
}

/// Remove trailing blanks left behind where a marker was stripped.
fn trim_trailing_draft_blanks(out: &mut String) {
    while out.ends_with([' ', '\t']) {
        out.pop();
    }
}

/// Find the next case-insensitive `MEDIA:` marker at a token boundary.
///
/// A boundary is the start of the line or any preceding whitespace. Marker
/// prefixes embedded inside another token are skipped whole, like reply
/// extraction.
fn find_media_marker_start(line: &str, from: usize) -> Option<usize> {
    let mut index = from;
    while index < line.len() {
        if starts_with_media_marker(&line[index..]) {
            let at_boundary = index == 0
                || line[..index]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
            if at_boundary {
                return Some(index);
            }
            index += MEDIA_MARKER_PREFIX.len();
        } else {
            index += line[index..].chars().next().map_or(1, char::len_utf8);
        }
    }
    None
}

/// Hold back a trailing token of the final unterminated line that may still
/// grow into a `MEDIA:` marker.
fn hold_back_partial_media_marker(raw: &str, sanitized: String) -> String {
    let Some(token) = trailing_draft_token(raw) else {
        return sanitized;
    };
    if !is_partial_media_marker(token) {
        return sanitized;
    }
    match sanitized.strip_suffix(token) {
        Some(rest) => rest.trim_end().to_owned(),
        None => sanitized,
    }
}

/// Trailing whitespace-delimited token of a final unterminated line, when the
/// line does not end on whitespace.
fn trailing_draft_token(fragment: &str) -> Option<&str> {
    if fragment.is_empty() || fragment.ends_with(char::is_whitespace) {
        return None;
    }
    let start = fragment
        .char_indices()
        .rev()
        .find_map(|(index, ch)| ch.is_whitespace().then_some(index + ch.len_utf8()))
        .unwrap_or(0);
    Some(&fragment[start..])
}

/// Whether `text` begins with a case-insensitive `MEDIA:` marker prefix.
fn starts_with_media_marker(text: &str) -> bool {
    text.len() >= MEDIA_MARKER_PREFIX.len()
        && text.is_char_boundary(MEDIA_MARKER_PREFIX.len())
        && text[..MEDIA_MARKER_PREFIX.len()].eq_ignore_ascii_case(MEDIA_MARKER_PREFIX)
}

/// Whether `token` is a strict case-insensitive prefix of `MEDIA:` that a
/// later delta could complete into a marker.
fn is_partial_media_marker(token: &str) -> bool {
    token.len() < MEDIA_MARKER_PREFIX.len()
        && MEDIA_MARKER_PREFIX[..token.len()].eq_ignore_ascii_case(token)
}

fn has_valid_message_ids(message: &TelegramIncomingMessage, sender_id: i64) -> bool {
    if sender_id <= 0 {
        tracing::warn!(
            chat_id = message.chat.id,
            sender_id,
            message_id = message.message_id,
            "Telegram message with non-positive sender ID dropped"
        );
        return false;
    }
    if message.chat.id == 0 {
        tracing::warn!(
            sender_id,
            message_id = message.message_id,
            "Telegram message with zero chat ID dropped"
        );
        return false;
    }
    if message.is_private_chat() && message.chat.id != sender_id {
        tracing::warn!(
            chat_id = message.chat.id,
            sender_id,
            message_id = message.message_id,
            "Telegram private message with mismatched chat and sender ID dropped"
        );
        return false;
    }
    true
}

fn format_safe_log_error(error: &dyn std::fmt::Display) -> String {
    let raw = error.to_string();
    let raw_limit = MAX_SANITIZED_ERROR_BYTES.saturating_mul(4);
    let mut bounded = String::with_capacity(raw.len().min(raw_limit));
    append_bounded_utf8(&mut bounded, &raw, raw_limit);
    let normalized = sanitize_error_text(&bounded, usize::MAX);
    let redacted = Redactor::redact_text(&normalized, None);
    sanitize_error_text(&redacted, MAX_SANITIZED_ERROR_BYTES)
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
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use hermes_agent::{AgentConfig, ApprovalHandler};
    use hermes_core::{HermesConfig, HermesHome};
    use serde_json::{Value, json};
    use tempfile::{TempDir, tempdir};

    use super::*;
    use crate::adapters::{TelegramChat, TelegramUser};

    const TEST_TOKEN: &str = "738291:synthetic_telegram_token_738291";
    type BeforeGetUpdates = Box<dyn FnOnce() + Send>;

    #[test]
    fn media_configuration_defaults_and_caps_limits() {
        let config = TelegramPollerConfig::default();
        assert!(config.media_cache.is_none());
        assert!(config.voice_transcriber.is_none());
        assert_eq!(
            config.voice_transcribe_timeout,
            DEFAULT_VOICE_TRANSCRIBE_TIMEOUT
        );
        assert_eq!(
            config.voice_transcribe_timeout(),
            DEFAULT_VOICE_TRANSCRIBE_TIMEOUT
        );
        assert_eq!(
            TelegramPollerConfig::default()
                .with_voice_transcribe_timeout(Duration::ZERO)
                .voice_transcribe_timeout,
            MIN_VOICE_TRANSCRIBE_TIMEOUT
        );
        assert_eq!(
            TelegramPollerConfig::default()
                .with_voice_transcribe_timeout(Duration::MAX)
                .voice_transcribe_timeout,
            MAX_VOICE_TRANSCRIBE_TIMEOUT
        );
        assert_eq!(
            config.max_media_items_per_message,
            DEFAULT_MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE
        );
        assert_eq!(config.media_item_limit(), 4);
        assert_eq!(
            TelegramPollerConfig::default()
                .with_max_media_items_per_message(0)
                .media_item_limit(),
            1
        );
        assert_eq!(
            TelegramPollerConfig::default()
                .with_max_media_items_per_message(usize::MAX)
                .media_item_limit(),
            MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE
        );
    }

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
        send_message_failures: Arc<AtomicUsize>,
        api_error_description: Arc<Mutex<Option<String>>>,
        before_get_updates: Arc<Mutex<Option<BeforeGetUpdates>>>,
        next_message_id: Arc<AtomicI64>,
        get_file_results: Arc<Mutex<HashMap<String, Value>>>,
        downloads: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        download_calls: Arc<Mutex<Vec<String>>>,
    }

    impl MockApi {
        fn push_update(&self, update: &TelegramUpdate) {
            self.updates.lock().unwrap().push_back(json!([update]));
        }

        fn set_media(&self, file_id: &str, file_path: &str, bytes: &[u8]) {
            self.get_file_results.lock().unwrap().insert(
                file_id.to_owned(),
                json!({
                    "file_id": file_id,
                    "file_unique_id": format!("unique-{file_id}"),
                    "file_path": file_path,
                    "file_size": u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                }),
            );
            self.downloads
                .lock()
                .unwrap()
                .insert(file_path.to_owned(), bytes.to_vec());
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
        headers: axum::http::HeaderMap,
        body: axum::body::Bytes,
    ) -> Response {
        let content_type = headers
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        let payload: Value = if content_type.starts_with("application/json") {
            serde_json::from_slice(&body).unwrap_or(Value::Null)
        } else {
            json!({ "multipart": true, "body_len": body.len() })
        };
        api.calls
            .lock()
            .unwrap()
            .push((method.clone(), payload.clone()));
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
        let should_fail = (method == "getUpdates"
            && api
                .get_updates_failures
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                    remaining.checked_sub(1)
                })
                .is_ok())
            || (method == "sendMessage"
                && api
                    .send_message_failures
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                        remaining.checked_sub(1)
                    })
                    .is_ok());
        if should_fail {
            return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
        }
        if let Some(description) = api.api_error_description.lock().unwrap().take() {
            return Json(json!({
                "ok": false,
                "error_code": 400,
                "description": description,
            }))
            .into_response();
        }
        let result = if method == "getUpdates" {
            api.updates
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| json!([]))
        } else if method == "getFile" {
            let file_id = payload
                .get("file_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            api.get_file_results
                .lock()
                .unwrap()
                .get(file_id)
                .cloned()
                .unwrap_or_else(
                    || json!({"file_id": file_id, "file_path": format!("media/{file_id}.bin")}),
                )
        } else if matches!(method.as_str(), "sendMessage" | "editMessageText") {
            // Draft streaming needs Telegram's message identifiers on sends
            // and edits; other methods discard the result body. The counter is
            // incremented before reporting so identifiers stay positive.
            json!({ "message_id": api.next_message_id.fetch_add(1, Ordering::SeqCst) + 1 })
        } else {
            json!({})
        };
        Json(json!({"ok": true, "result": result})).into_response()
    }

    async fn media_download(
        State(api): State<MockApi>,
        Path((_token, path)): Path<(String, String)>,
    ) -> Response {
        api.download_calls.lock().unwrap().push(path.clone());
        let body = api
            .downloads
            .lock()
            .unwrap()
            .get(&path)
            .cloned()
            .unwrap_or_else(|| b"default-media".to_vec());
        Body::from(body).into_response()
    }

    async fn spawn_api() -> (MockApi, String, tokio::task::JoinHandle<()>) {
        let api = MockApi::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(bot_request))
            .route("/file/{token}/{*path}", get(media_download))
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

        fn install_outbound_guard(&mut self, guard: Arc<OutboundMediaGuard>) {
            Arc::get_mut(&mut self.poller)
                .unwrap()
                .config
                .outbound_media = Some(guard);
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
                    chat_type: Some("private".to_owned()),
                },
                text: Some(text.to_owned()),
                caption: None,
                voice: None,
                audio: None,
                photo: None,
                document: None,
                video: None,
                animation: None,
                sticker: None,
                message_thread_id: None,
                sender_chat: None,
                via_bot: None,
                forward_origin: None,
                forward_date: None,
                is_automatic_forward: None,
                forward_from: None,
                forward_from_chat: None,
                forward_sender_name: None,
            }),
            callback_query: None,
        }
    }

    fn callback_update(
        update_id: i64,
        user_id: i64,
        chat_id: i64,
        data: &str,
        message_id: i64,
        message_thread_id: Option<i64>,
    ) -> TelegramUpdate {
        TelegramUpdate {
            update_id,
            message: None,
            callback_query: Some(crate::adapters::TelegramCallbackQuery {
                id: format!("callback-{update_id}"),
                from: Some(TelegramUser {
                    id: user_id,
                    is_bot: false,
                }),
                message: Some(TelegramIncomingMessage {
                    message_id,
                    from: Some(TelegramUser {
                        id: 999,
                        is_bot: true,
                    }),
                    chat: TelegramChat {
                        id: chat_id,
                        chat_type: Some("private".to_owned()),
                    },
                    text: Some("Approval required for terminal.".to_owned()),
                    caption: None,
                    voice: None,
                    audio: None,
                    photo: None,
                    document: None,
                    video: None,
                    animation: None,
                    sticker: None,
                    message_thread_id,
                    sender_chat: None,
                    via_bot: None,
                    forward_origin: None,
                    forward_date: None,
                    is_automatic_forward: None,
                    forward_from: None,
                    forward_from_chat: None,
                    forward_sender_name: None,
                }),
                data: Some(data.to_owned()),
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

    /// Emits one streamed draft fragment, then finishes with a final reply.
    struct StreamingDraftAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for StreamingDraftAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            if let Some(events) = events {
                let _ = events
                    .send(AgentEvent::TextDelta {
                        delta: "partial".to_owned(),
                    })
                    .await;
            }
            Ok(crate::server::TurnOutput {
                content: "final reply".to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    /// Emits one streamed draft fragment, then finishes with a fixed reply.
    struct ScriptedReplyAgent {
        reply: String,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for ScriptedReplyAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            if let Some(events) = events {
                let _ = events
                    .send(AgentEvent::TextDelta {
                        delta: "partial".to_owned(),
                    })
                    .await;
            }
            Ok(crate::server::TurnOutput {
                content: self.reply.clone(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    /// Emits marker-bearing draft fragments that must never reach a preview.
    struct MarkerStreamingAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for MarkerStreamingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            if let Some(events) = events {
                for delta in [
                    "MEDIA:/path/file.png\n",
                    "hello ",
                    "MED",
                    "IA:",
                    "/path/secret.png",
                    " world",
                ] {
                    let _ = events
                        .send(AgentEvent::TextDelta {
                            delta: delta.to_owned(),
                        })
                        .await;
                }
            }
            Ok(crate::server::TurnOutput {
                content: "final reply".to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    /// Emits one streamed draft fragment, then fails the turn.
    struct FailingDraftAgent;

    #[async_trait::async_trait]
    impl GatewayAgent for FailingDraftAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            if let Some(events) = events {
                let _ = events
                    .send(AgentEvent::TextDelta {
                        delta: "partial work".to_owned(),
                    })
                    .await;
            }
            Err(HermesError::Provider(
                "scripted turn failure for draft fallback".to_owned(),
            ))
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

    struct PreAgentSetupCancelAgent {
        setup_started: mpsc::UnboundedSender<()>,
        setup_release: watch::Receiver<bool>,
        execute_calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for PreAgentSetupCancelAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.execute_calls.fetch_add(1, Ordering::SeqCst);
            Ok(crate::server::TurnOutput {
                content: prompt.to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            let _ = self.setup_started.send(());
            let mut release = self.setup_release.clone();
            loop {
                if *release.borrow() {
                    break;
                }
                if release.changed().await.is_err() {
                    break;
                }
            }
            Ok(())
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

    fn enable_media_cache(fixture: &mut Fixture) -> Arc<TelegramMediaCache> {
        let cache = Arc::new(
            TelegramMediaCache::new(fixture.directory.path().join("media-cache"), 1024 * 1024)
                .unwrap(),
        );
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .media_cache = Some(Arc::clone(&cache));
        cache
    }

    fn voice_update(update_id: i64, file_id: &str) -> TelegramUpdate {
        let mut update = update(update_id, 42, 42, "");
        let message = update.message.as_mut().unwrap();
        message.text = None;
        message.voice = Some(json!({
            "file_id": file_id,
            "file_unique_id": format!("unique-{file_id}"),
            "file_name": "note.ogg",
            "mime_type": "audio/ogg",
            "duration": 3,
        }));
        update
    }

    fn photo_caption_update(update_id: i64) -> TelegramUpdate {
        let mut update = update(update_id, 42, 42, "");
        let message = update.message.as_mut().unwrap();
        message.text = None;
        message.caption = Some("inspect the attached image".to_owned());
        message.photo = Some(json!([
            {"file_id": "photo-small", "file_size": 2, "width": 10, "height": 10},
            {
                "file_id": "photo-1",
                "file_unique_id": "photo-unique-1",
                "file_name": "diagram.png",
                "mime_type": "image/png",
                "file_size": 6,
                "width": 20,
                "height": 20
            }
        ]));
        update
    }

    struct MockVoiceTranscriber {
        calls: Arc<AtomicUsize>,
        seen_bytes: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[async_trait::async_trait]
    impl TelegramVoiceTranscriber for MockVoiceTranscriber {
        async fn transcribe(
            &self,
            media: &TelegramInboundMediaRef,
            cached: &CachedTelegramMedia,
            bytes: &[u8],
        ) -> HermesResult<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen_bytes.lock().unwrap().push(bytes.to_vec());
            assert_eq!(media.kind, TelegramInboundMediaKind::Voice);
            assert_eq!(
                cached.byte_len,
                u64::try_from(bytes.len()).unwrap_or(u64::MAX)
            );
            Ok(format!(
                "Meeting\u{1} notes\napi_key = transcript-secret-12345\r\nsecond line\n{TEST_TOKEN}\nsk-1234\u{0}1234567890abcdef\nbidi\u{202E} isolate\u{2066} line\u{2028} zero\u{200B} tag\u{E0001} end"
            ))
        }
    }

    struct HungVoiceTranscriber {
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl TelegramVoiceTranscriber for HungVoiceTranscriber {
        async fn transcribe(
            &self,
            _media: &TelegramInboundMediaRef,
            _cached: &CachedTelegramMedia,
            _bytes: &[u8],
        ) -> HermesResult<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<HermesResult<String>>().await
        }
    }

    async fn wait_for_texts(api: &MockApi, count: usize) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while api.sent_texts().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_prompts(prompts: &Arc<Mutex<Vec<String>>>, count: usize) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while prompts.lock().unwrap().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_health(health: &TelegramPollerHealth, status: TelegramHealthStatus) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while health.status() != status {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_polls(api: &MockApi, count: usize) {
        tokio::time::timeout(Duration::from_secs(10), async {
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
            "chat": {"id": 42, "type": "private"},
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
                    callback_query: None,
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
        let fixture = Fixture::new("42", "").await;
        assert!(TelegramPollerConfig::default().private_only);
        assert!(fixture.poller.config.private_only);

        for (update_id, chat_type) in [(1, Some("group")), (2, Some("supergroup")), (3, None)] {
            let mut update = update(update_id, 42, 7, "hello");
            update.message.as_mut().unwrap().chat.chat_type = chat_type.map(str::to_owned);
            fixture.poller.process_update(&update).await.unwrap();
        }
        assert_eq!(fixture.api.sent_texts().len(), 0);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);

        let mut private = update(4, 42, 42, "hello");
        private.message.as_mut().unwrap().chat.chat_type = Some("private".to_owned());
        assert!(private.message.as_ref().unwrap().is_private_chat());
        fixture.poller.process_update(&private).await.unwrap();
        assert_eq!(fixture.api.sent_texts(), vec!["mock agent reply"]);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn voice_only_message_is_cached_transcribed_redacted_and_delivered() {
        let (mut fixture, prompts) = recording_fixture().await;
        let cache = enable_media_cache(&mut fixture);
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_bytes = Arc::new(Mutex::new(Vec::new()));
        let transcriber: Arc<dyn TelegramVoiceTranscriber> = Arc::new(MockVoiceTranscriber {
            calls: Arc::clone(&calls),
            seen_bytes: Arc::clone(&seen_bytes),
        });
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .voice_transcriber = Some(transcriber);
        let payload = b"voice-bytes";
        fixture.api.set_media("voice-1", "voice/note.ogg", payload);

        fixture
            .poller
            .process_update(&voice_update(1, "voice-1"))
            .await
            .unwrap();

        let sha256 = Redactor::sha256_hex(payload);
        assert_eq!(cache.load(&sha256).unwrap(), Some(payload.to_vec()));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(seen_bytes.lock().unwrap().as_slice(), [payload.to_vec()]);
        assert_eq!(
            fixture.api.download_calls.lock().unwrap().as_slice(),
            ["voice/note.ogg".to_owned()]
        );
        let prompt = prompts.lock().unwrap().first().unwrap().clone();
        assert!(prompt.contains("kind=voice"), "{prompt}");
        assert!(prompt.contains("file_name=\"note.ogg\""), "{prompt}");
        assert!(prompt.contains("mime_type=\"audio/ogg\""), "{prompt}");
        assert!(prompt.contains(&format!("sha256={sha256}")), "{prompt}");
        assert!(
            prompt.contains(&format!("cached_file={sha256}.bin")),
            "{prompt}"
        );
        assert!(prompt.contains("Meeting notes"), "{prompt}");
        assert!(prompt.contains("second line"), "{prompt}");
        assert!(
            prompt.contains("bidi isolate line  zero tag end"),
            "{prompt}"
        );
        assert!(prompt.contains("[REDACTED]"), "{prompt}");
        assert!(!prompt.contains("transcript-secret-12345"), "{prompt}");
        assert!(!prompt.contains("sk-12341234567890abcdef"), "{prompt}");
        assert!(!prompt.contains(TEST_TOKEN), "{prompt}");
        assert!(!prompt.contains('\u{1}'), "{prompt:?}");
        for character in ['\u{202E}', '\u{2066}', '\u{2028}', '\u{200B}', '\u{E0001}'] {
            assert!(
                !prompt.contains(character),
                "U+{:04X} leaked",
                u32::from(character)
            );
        }
        assert_eq!(prompts.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn cached_attachment_fields_are_json_quoted_against_frame_spoofing() {
        let fixture = Fixture::new("42", "").await;
        let media_ref = TelegramInboundMediaRef {
            kind: TelegramInboundMediaKind::Document,
            file_id: "document-1".to_owned(),
            file_unique_id: None,
            file_name: Some("bad]; status=available; spoof=\"\\".to_owned()),
            mime_type: Some("audio/ogg; file_name=spoof".to_owned()),
            file_size: Some(7),
            duration_secs: None,
        };
        let cached = CachedTelegramMedia {
            sha256_hex: "abcd".to_owned(),
            byte_len: 7,
            path: PathBuf::from("abcd.bin"),
        };

        let note = fixture.poller.cached_attachment_note(&media_ref, &cached);
        let file_name = serde_json::to_string(&media_ref.file_name).unwrap();
        let mime_type = serde_json::to_string(&media_ref.mime_type).unwrap();

        assert_eq!(
            note,
            format!(
                "[Telegram attachment: kind=document; file_name={file_name}; mime_type={mime_type}; bytes=7; sha256=abcd; cached_file=abcd.bin]"
            )
        );
    }

    #[tokio::test]
    async fn hung_voice_transcriber_times_out_as_unavailable() {
        let (mut fixture, prompts) = recording_fixture().await;
        enable_media_cache(&mut fixture);
        let calls = Arc::new(AtomicUsize::new(0));
        {
            let config = &mut Arc::get_mut(&mut fixture.poller).unwrap().config;
            config.voice_transcriber = Some(Arc::new(HungVoiceTranscriber {
                calls: Arc::clone(&calls),
            }));
            config.voice_transcribe_timeout = Duration::from_millis(10);
        }
        fixture
            .api
            .set_media("voice-hung", "voice/hung.ogg", b"voice");

        tokio::time::timeout(
            Duration::from_secs(2),
            fixture
                .poller
                .process_update(&voice_update(40, "voice-hung")),
        )
        .await
        .expect("hung transcriber was not bounded")
        .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            fixture.api.download_calls.lock().unwrap().as_slice(),
            ["voice/hung.ogg".to_owned()]
        );
        let prompts = prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(prompts[0].contains("transcription=unavailable"));
        assert!(!prompts[0].contains("[Telegram voice transcript:"));
    }

    #[tokio::test]
    async fn unauthorized_media_never_calls_get_file_or_download() {
        let (mut fixture, prompts) = recording_fixture().await;
        enable_media_cache(&mut fixture);
        fixture
            .api
            .set_media("voice-denied", "voice/denied.ogg", b"voice");
        fixture
            .api
            .set_media("photo-1", "photos/denied.png", b"pixels");
        let mut media_only = voice_update(41, "voice-denied");
        let mut captioned = photo_caption_update(42);
        for update in [&mut media_only, &mut captioned] {
            let message = update.message.as_mut().unwrap();
            message.from.as_mut().unwrap().id = 99;
            message.chat.id = 99;
        }

        fixture.poller.process_update(&media_only).await.unwrap();
        fixture.poller.process_update(&captioned).await.unwrap();

        assert_eq!(
            fixture.api.download_calls.lock().unwrap().clone(),
            Vec::<String>::new()
        );
        assert_eq!(
            fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "getFile")
                .count(),
            0
        );
        assert_eq!(prompts.lock().unwrap().clone(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn photo_caption_is_cached_and_included_with_media_note() {
        let (mut fixture, prompts) = recording_fixture().await;
        let cache = enable_media_cache(&mut fixture);
        let payload = b"pixels";
        fixture
            .api
            .set_media("photo-1", "photos/diagram.png", payload);

        fixture
            .poller
            .process_update(&photo_caption_update(2))
            .await
            .unwrap();

        let sha256 = Redactor::sha256_hex(payload);
        assert_eq!(cache.load(&sha256).unwrap(), Some(payload.to_vec()));
        let prompt = prompts.lock().unwrap().first().unwrap().clone();
        assert!(prompt.starts_with("inspect the attached image"), "{prompt}");
        assert!(prompt.contains("kind=photo"), "{prompt}");
        assert!(prompt.contains("file_name=\"diagram.png\""), "{prompt}");
        assert!(prompt.contains("mime_type=\"image/png\""), "{prompt}");
        assert!(prompt.contains("bytes=6"), "{prompt}");
        assert!(
            prompt.contains(&format!("cached_file={sha256}.bin")),
            "{prompt}"
        );
        assert!(!prompt.contains("photo-small"), "{prompt}");
        assert!(
            fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(method, payload)| {
                    method == "getFile"
                        && payload.get("file_id").and_then(Value::as_str) == Some("photo-1")
                })
        );
        assert_eq!(fixture.poller.config.max_media_items_per_message, 4);
    }

    #[tokio::test]
    async fn captions_work_without_media_cache_while_media_only_updates_stay_ignored() {
        let (fixture, prompts) = recording_fixture().await;

        fixture
            .poller
            .process_update(&photo_caption_update(3))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&voice_update(4, "voice-without-cache"))
            .await
            .unwrap();

        let prompts = prompts.lock().unwrap();
        assert_eq!(
            prompts.as_slice(),
            ["inspect the attached image".to_owned()]
        );
        assert!(fixture.api.download_calls.lock().unwrap().is_empty());
        assert!(
            !fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(method, _)| method == "getFile")
        );
    }

    #[tokio::test]
    async fn malicious_paths_and_oversized_downloads_fail_closed_without_leaks() {
        let (mut fixture, prompts) = recording_fixture().await;
        enable_media_cache(&mut fixture);
        fixture.api.get_file_results.lock().unwrap().insert(
            "bad-path".to_owned(),
            json!({"file_id": "bad-path", "file_path": "../secret"}),
        );
        fixture.api.get_file_results.lock().unwrap().insert(
            "too-large".to_owned(),
            json!({
                "file_id": "too-large",
                "file_path": "voice/too-large.ogg",
                "file_size": 16,
            }),
        );
        fixture.api.downloads.lock().unwrap().insert(
            "voice/too-large.ogg".to_owned(),
            vec![b'x'; usize::try_from(MAX_TELEGRAM_MEDIA_BYTES).unwrap_or(usize::MAX) + 1],
        );

        fixture
            .poller
            .process_update(&voice_update(5, "bad-path"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&voice_update(6, "too-large"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&voice_update(7, "bad id"))
            .await
            .unwrap();

        assert!(prompts.lock().unwrap().is_empty());
        assert_eq!(
            fixture.api.download_calls.lock().unwrap().as_slice(),
            ["voice/too-large.ogg".to_owned()]
        );
        let notices = fixture.api.sent_texts();
        assert_eq!(notices.len(), 2);
        for notice in notices {
            assert!(notice.contains("could not be processed safely"), "{notice}");
            assert!(!notice.contains(TEST_TOKEN), "{notice}");
            assert!(!notice.contains("../secret"), "{notice}");
        }
        let cached_files = std::fs::read_dir(fixture.directory.path().join("media-cache"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "bin"))
            .count();
        assert_eq!(cached_files, 0);
    }

    #[tokio::test]
    async fn empty_and_locked_pair_are_dropped_before_admission_and_audit_ids_are_sanitized() {
        let fixture = Fixture::new("", "").await;
        assert!(fixture.poller.config.allow_pairing);
        assert!(
            !fixture
                .poller
                .should_admit_update(&update(1, 51, 51, "/pair"))
        );
        assert!(
            !fixture
                .poller
                .should_admit_update(&update(2, 51, 51, "/pair   "))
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
                .should_admit_update(&update(8, 51, 51, "/pair 12345678"))
        );
        assert!(
            fixture
                .poller
                .should_admit_update(&update(8, 52, 52, "/pair 12345678"))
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
            .process_update(&update(10, 52, 52, &format!("/pair {fresh_code}")))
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
                .should_admit_update(&update(9, 77, 77, "hello"))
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
                .process_update(&update(update_id, 51, 51, "/pair definitely-wrong"))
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
            update(1, 99, 99, "hello"),
            update(2, 99, 99, "/stop")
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
        let mut fixture = Fixture::new("42", "-100").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        fixture
            .poller
            .process_update(&group_update(1, 42, -100, "hello"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts(), vec!["mock agent reply"]);

        fixture
            .poller
            .process_update(&group_update(2, 99, -100, "/status"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&group_update(3, 42, -200, "/status"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 1);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn pair_redemption_admits_sender_without_an_allowlist() {
        let fixture = Fixture::new("", "51,52").await;
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .poller
            .process_update(&update(1, 51, 51, &format!("/pair {code}")))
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
            .process_update(&update(2, 51, 51, "hello"))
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
            .process_update(&update(3, 52, 52, "/help"))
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
        fixture.broker.associate_call_id("telegram-42", "live-call");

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
            .associate_call_id("telegram-42", "live-call-2");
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
            .process_update(&update(1, 42, 42, "/status"))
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
            .process_update(&update(2, 42, 42, "hello"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, 42, "/new"))
            .await
            .unwrap();
        let messages = fixture
            .store
            .load_messages(&SessionId("telegram-42".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, hermes_core::Role::System);

        let approved = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&update(4, 42, 42, "/approve telegram-42"))
            .await
            .unwrap();
        assert_eq!(approved.await.unwrap(), ApprovalChoice::ApproveOnce);
        let denied = fixture.broker.register("telegram-42");
        fixture
            .broker
            .associate_call_id("telegram-42", "approval-deny");
        fixture
            .poller
            .process_update(&update(5, 42, 42, "/deny approval-deny"))
            .await
            .unwrap();
        assert_eq!(denied.await.unwrap(), ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn new_reset_cascades_stop_marker_and_resets_coordinator() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("gateway-reset.db");
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open(&database).unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["unused".to_owned()],
            )
            .unwrap(),
        );
        let session = SessionId("telegram-42".to_owned());
        agent.ensure_session(&session, TELEGRAM_PLATFORM).unwrap();
        store
            .stop_session(&session, "telegram-stop-command")
            .unwrap();
        assert_eq!(
            store.session_stop(&session).unwrap().unwrap().reason,
            "telegram-stop-command"
        );

        let (api, base, server) = spawn_api().await;
        let adapter = Arc::new(
            TelegramAdapter::with_loopback_api_base(TEST_TOKEN, base, "unused-adapter-gate")
                .unwrap(),
        );
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"poller-pairing-key").unwrap()));
        let coordinator = Arc::new(SessionTurnCoordinator::new());
        let poller = TelegramPoller::new_for_test(
            adapter,
            agent,
            Arc::clone(&store),
            pairing,
            Arc::new(GatewayApprovalBroker::new()),
            TelegramPollerConfig::from_lists("42", "").unwrap(),
        )
        .with_coordinator(Arc::clone(&coordinator));

        let (_, generation_before) = coordinator
            .begin_turn_with_generation(session.as_str())
            .unwrap();
        poller.reset_session(&session, None).await.unwrap();

        assert!(store.session_stop(&session).unwrap().is_none());
        let snapshot = coordinator.snapshot(session.as_str());
        assert_eq!(snapshot.state, crate::guard::TurnState::Idle);
        assert!(!snapshot.active);
        assert!(
            api.sent_texts()
                .iter()
                .any(|text| text == "Conversation reset. Send a new message to begin.")
        );
        // /new prunes the idle coordinator slot, so its bumped generation is
        // observable as a strictly newer generation when the next turn starts.
        let (_, generation_after) = coordinator
            .begin_turn_with_generation(session.as_str())
            .unwrap();
        assert!(generation_after > generation_before);
        assert!(coordinator.finish_turn(session.as_str()));
        assert!(store.get_session(&session).unwrap().is_some());
        let messages = store.load_messages(&session).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, hermes_core::Role::System);

        drop(poller);
        drop(store);
        server.abort();

        let reopened = StateStore::open(&database).unwrap();
        assert!(reopened.session_stop(&session).unwrap().is_none());
        assert!(reopened.get_session(&session).unwrap().is_some());
    }

    #[tokio::test]
    async fn approvals_are_scoped_to_their_telegram_chat_and_aliases() {
        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        let chat_b = fixture.broker.register("telegram-8");
        fixture
            .broker
            .associate_call_id("telegram-8", "chat-b-call");
        let websocket = fixture.broker.register("ws-session-9");

        for (update_id, approval_id) in [
            (10, "current"),
            (11, "telegram-8"),
            (12, "chat-b-call"),
            (13, "ws-session-9"),
        ] {
            fixture
                .poller
                .process_update(&group_update(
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
            .process_update(&group_update(14, 42, 8, "/approve chat-b-call"))
            .await
            .unwrap();
        assert_eq!(chat_b.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 1);

        let own_session = fixture.broker.register("telegram-8");
        fixture
            .poller
            .process_update(&group_update(15, 42, 8, "/approve telegram-8"))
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

    async fn sender_scoped_group_fixture() -> Fixture {
        let mut fixture = gated_fixture("group_sessions:\n  recall_scope: sender\n").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .extend(["111".to_owned(), "222".to_owned()]);
        fixture
    }

    fn assert_approval_pending(receiver: &mut tokio::sync::oneshot::Receiver<ApprovalChoice>) {
        assert!(receiver.try_recv().is_err());
    }

    #[tokio::test]
    async fn sender_scoped_group_approvals_accept_any_authorized_chat_member() {
        let fixture = sender_scoped_group_fixture().await;

        let by_command =
            fixture
                .broker
                .register_scoped("command-call", "telegram--100-111", true, true, "");
        fixture
            .poller
            .process_update(&group_update(1, 222, -100, "/approve command-call"))
            .await
            .unwrap();
        assert_eq!(by_command.await.unwrap(), ApprovalChoice::ApproveOnce);

        let by_callback =
            fixture
                .broker
                .register_scoped("callback-call", "telegram--100-111", true, true, "");
        let mut callback =
            callback_update(2, 222, -100, "approve_session:callback-call", 501, None);
        callback
            .callback_query
            .as_mut()
            .unwrap()
            .message
            .as_mut()
            .unwrap()
            .chat
            .chat_type = Some("supergroup".to_owned());
        fixture.poller.process_update(&callback).await.unwrap();
        assert_eq!(by_callback.await.unwrap(), ApprovalChoice::ApproveSession);
        assert!(
            fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(method, payload)| {
                    method == "answerCallbackQuery"
                        && payload["text"] == "Approved for this session."
                })
        );

        let by_all =
            fixture
                .broker
                .register_scoped("all-call", "telegram--100-111", false, true, "");
        fixture
            .poller
            .process_update(&group_update(3, 222, -100, "/approve all always"))
            .await
            .unwrap();
        assert_eq!(by_all.await.unwrap(), ApprovalChoice::ApproveSession);
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text.contains("1 for this session"))
        );
        assert_eq!(fixture.broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn configured_approvers_gate_telegram_callbacks_and_commands_without_consumption() {
        let mut fixture = gated_fixture(
            "approvals:\n  approvers: ['12345']\ngroup_sessions:\n  recall_scope: sender\n",
        )
        .await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .extend(["12345".to_owned(), "99999".to_owned()]);
        let restricted = || {
            ApprovalAudience::for_chat_type("supergroup")
                .with_approvers(vec!["12345".to_owned()], true)
        };
        let group_callback = |update_id, user_id, data: &str| {
            let mut callback = callback_update(update_id, user_id, -100, data, 601, None);
            callback
                .callback_query
                .as_mut()
                .unwrap()
                .message
                .as_mut()
                .unwrap()
                .chat
                .chat_type = Some("supergroup".to_owned());
            callback
        };

        let mut by_callback = fixture.broker.register_scoped_for_audience(
            "restricted-callback",
            "telegram--100-12345",
            true,
            true,
            "",
            restricted(),
        );
        let unauthorized = group_callback(1, 99999, "approve_once:restricted-callback");
        fixture.poller.process_update(&unauthorized).await.unwrap();
        assert_approval_pending(&mut by_callback);
        assert_eq!(fixture.broker.pending_count(), 1);
        assert!(
            fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .any(|(method, payload)| {
                    method == "answerCallbackQuery"
                        && payload["text"] == "Only configured approvers may answer this approval."
                })
        );

        let mut anonymous = group_callback(2, 99999, "approve_once:restricted-callback");
        anonymous.callback_query.as_mut().unwrap().from = None;
        fixture.poller.process_update(&anonymous).await.unwrap();
        assert_approval_pending(&mut by_callback);
        assert_eq!(fixture.broker.pending_count(), 1);

        let allowed = group_callback(3, 12345, "approve_once:restricted-callback");
        fixture.poller.process_update(&allowed).await.unwrap();
        assert_eq!(by_callback.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 0);

        let mut by_command = fixture.broker.register_scoped_for_audience(
            "restricted-command",
            "telegram--100-12345",
            true,
            true,
            "",
            restricted(),
        );
        fixture
            .poller
            .process_update(&group_update(4, 99999, -100, "/approve restricted-command"))
            .await
            .unwrap();
        assert_approval_pending(&mut by_command);
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(
            fixture.api.sent_texts().last().map(String::as_str),
            Some("Only configured approvers may answer this approval.")
        );

        fixture
            .poller
            .process_update(&group_update(5, 12345, -100, "/approve restricted-command"))
            .await
            .unwrap();
        assert_eq!(by_command.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn approve_all_refuses_unlisted_actor_and_preserves_the_batch() {
        let mut fixture = gated_fixture(
            "approvals:\n  approvers: ['12345']\ngroup_sessions:\n  recall_scope: sender\n",
        )
        .await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .extend(["12345".to_owned(), "99999".to_owned()]);
        let restricted = || {
            ApprovalAudience::for_chat_type("supergroup")
                .with_approvers(vec!["12345".to_owned()], true)
        };
        let mut first = fixture.broker.register_scoped_for_audience(
            "batch-call-1",
            "telegram--100-12345",
            true,
            true,
            "",
            restricted(),
        );
        let mut second = fixture.broker.register_scoped_for_audience(
            "batch-call-2",
            "telegram--100-12345",
            true,
            true,
            "",
            restricted(),
        );
        assert_eq!(fixture.broker.pending_count(), 2);

        fixture
            .poller
            .process_update(&group_update(1, 99999, -100, "/approve all"))
            .await
            .unwrap();
        assert_eq!(
            fixture.api.sent_texts().last().map(String::as_str),
            Some("Only configured approvers may answer this approval.")
        );
        assert_eq!(fixture.broker.pending_count(), 2);
        assert_approval_pending(&mut first);
        assert_approval_pending(&mut second);

        fixture
            .poller
            .process_update(&group_update(2, 12345, -100, "/approve all"))
            .await
            .unwrap();
        assert_eq!(first.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(second.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn sender_scoped_group_approvals_never_cross_chat_boundaries() {
        let fixture = sender_scoped_group_fixture().await;

        let target =
            fixture
                .broker
                .register_scoped("shared-call", "telegram--100-111", true, true, "");
        let mut other_chat =
            fixture
                .broker
                .register_scoped("shared-call", "telegram--200-111", true, true, "");
        let mut prefix_neighbor =
            fixture
                .broker
                .register_scoped("shared-call", "telegram--1001-111", true, true, "");
        fixture
            .poller
            .process_update(&group_update(1, 222, -100, "/approve shared-call"))
            .await
            .unwrap();
        assert_eq!(target.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_approval_pending(&mut other_chat);
        assert_approval_pending(&mut prefix_neighbor);
        assert_eq!(fixture.broker.pending_count(), 2);

        let callback_target =
            fixture
                .broker
                .register_scoped("callback-cross", "telegram--100-111", true, true, "");
        let mut callback_other =
            fixture
                .broker
                .register_scoped("callback-cross", "telegram--200-111", true, true, "");
        let mut callback = callback_update(2, 222, -100, "approve_once:callback-cross", 502, None);
        callback
            .callback_query
            .as_mut()
            .unwrap()
            .message
            .as_mut()
            .unwrap()
            .chat
            .chat_type = Some("supergroup".to_owned());
        fixture.poller.process_update(&callback).await.unwrap();
        assert_eq!(callback_target.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_approval_pending(&mut callback_other);
        assert_approval_pending(&mut other_chat);
        assert_approval_pending(&mut prefix_neighbor);
        assert_eq!(fixture.broker.pending_count(), 3);

        let all_target =
            fixture
                .broker
                .register_scoped("all-cross", "telegram--100-111", true, true, "");
        fixture
            .poller
            .process_update(&group_update(3, 222, -100, "/approve all"))
            .await
            .unwrap();
        assert_eq!(all_target.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_approval_pending(&mut callback_other);
        assert_approval_pending(&mut other_chat);
        assert_approval_pending(&mut prefix_neighbor);
        assert_eq!(fixture.broker.pending_count(), 3);
    }

    #[test]
    fn telegram_chat_membership_rejects_prefix_neighbors_and_bad_senders() {
        assert!(session_belongs_to_telegram_chat("telegram--100", -100));
        assert!(session_belongs_to_telegram_chat("telegram--100-111", -100));
        assert!(!session_belongs_to_telegram_chat(
            "telegram--1001-111",
            -100
        ));
        assert!(!session_belongs_to_telegram_chat("telegram--1001", -100));
        assert!(!session_belongs_to_telegram_chat("telegram--100-", -100));
        assert!(!session_belongs_to_telegram_chat("telegram--100-abc", -100));
        assert!(!session_belongs_to_telegram_chat("telegram--100-11x", -100));
    }

    #[tokio::test]
    async fn sender_scoped_group_duplicate_approval_ids_fail_closed() {
        let fixture = sender_scoped_group_fixture().await;
        let mut first =
            fixture
                .broker
                .register_scoped("duplicate-call", "telegram--100-111", true, true, "");
        let mut second =
            fixture
                .broker
                .register_scoped("duplicate-call", "telegram--100-222", true, true, "");

        fixture
            .poller
            .process_update(&group_update(1, 222, -100, "/approve duplicate-call"))
            .await
            .unwrap();
        assert_approval_pending(&mut first);
        assert_approval_pending(&mut second);
        assert_eq!(fixture.broker.pending_count(), 2);
        assert_eq!(
            fixture.api.sent_texts().last().map(String::as_str),
            Some("No matching approval prompt is pending.")
        );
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
                .process_update(&update(20, 42, 42, "needs approval"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while fixture.broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        fixture
            .broker
            .associate_call_id("telegram-42", "reset-call");

        tokio::time::timeout(
            Duration::from_secs(1),
            fixture.poller.process_update(&update(21, 42, 42, "/new")),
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
            "telegram-42",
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
        let approved = fixture.broker.register("telegram-42");
        fixture.broker.associate_call_id("telegram-42", "live-call");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(30, 42, 42, "first"),
            update(31, 42, 42, "second"),
            update(32, 42, 42, "/approve live-call")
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
        let mut fixture = Fixture::with_agent("42", "", agent).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        let initial_updates: Vec<TelegramUpdate> = (1..=MAX_UPDATE_TASKS)
            .map(|index| {
                let id = i64::try_from(index).unwrap();
                group_update(id, 42, id, "first")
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
            group_update(100, 42, 98, "/approve telegram-98"),
            group_update(101, 42, 33, "first"),
            group_update(102, 42, 99, "/stop")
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
        assert!(texts.iter().any(|text| text == "Approved once."));
        assert!(
            texts
                .iter()
                .any(|text| text == "No active turn is running.")
        );

        // A later batch must retain the same guarantee while chat 33 remains parked.
        let later_approval = fixture.broker.register("telegram-97");
        fixture.api.updates.lock().unwrap().push_back(json!([
            group_update(103, 42, 99, "/stop"),
            group_update(104, 42, 97, "/approve telegram-97")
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
                .filter(|text| text.as_str() == "Approved once.")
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
        fixture.api.push_update(&update(40, 42, 42, "first"));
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
            update(41, 42, 42, "second"),
            update(42, 42, 42, "/stop")
        ]));

        wait_for_texts(&fixture.api, 2).await;
        let texts = fixture.api.sent_texts();
        assert!(texts.iter().any(|text| text == "Active turn stopped."));
        assert!(texts.iter().any(|text| text == "second"));
        assert!(!texts.iter().any(|text| text == "first"));
        assert!(!texts.iter().any(|text| text == FAILURE_NOTICE));
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn cancelled_pre_agent_setup_ends_silently_without_failure_notice() {
        let (setup_started_tx, mut setup_started_rx) = mpsc::unbounded_channel();
        let (setup_release_tx, setup_release_rx) = watch::channel(false);
        let execute_calls = Arc::new(AtomicUsize::new(0));
        let agent = Arc::new(PreAgentSetupCancelAgent {
            setup_started: setup_started_tx,
            setup_release: setup_release_rx,
            execute_calls: Arc::clone(&execute_calls),
        });
        let fixture = Fixture::with_agent("42", "", agent).await;
        let poller = Arc::clone(&fixture.poller);
        let turn =
            tokio::spawn(async move { poller.process_update(&update(1, 42, 42, "hello")).await });
        tokio::time::timeout(Duration::from_secs(1), setup_started_rx.recv())
            .await
            .unwrap()
            .unwrap();

        // `/stop` lands while the turn is still in pre-agent setup and cancels
        // the prebooked turn before its agent can run.
        fixture
            .poller
            .process_update(&update(2, 42, 42, "/stop"))
            .await
            .unwrap();
        let _ = setup_release_tx.send(true);
        tokio::time::timeout(Duration::from_secs(1), turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        assert_eq!(execute_calls.load(Ordering::SeqCst), 0);
        let texts = fixture.api.sent_texts();
        let failure_notices = texts
            .iter()
            .filter(|text| text.as_str() == FAILURE_NOTICE)
            .count();
        assert_eq!(failure_notices, 0);
        assert_eq!(texts, vec!["Active turn stopped.".to_owned()]);
    }

    #[tokio::test]
    async fn stop_denies_parked_turn_preserves_session_and_enforces_authorization() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let denied = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(ParkingApprovalAgent {
            broker: Arc::clone(&broker),
            denied: Arc::clone(&denied),
        });
        let mut fixture = Fixture::with_agent_and_broker("42", "7", agent, broker).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        let session_id = SessionId("telegram-7".to_owned());
        let now = time::OffsetDateTime::now_utc();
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
                .process_update(&group_update(50, 42, 7, "needs approval"))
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
            .process_update(&group_update(51, 99, 7, "/stop"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&group_update(52, 42, 8, "/stop"))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(fixture.api.sent_texts().len(), 0);

        // Unexpected arguments fail closed as an invalid operator command.
        fixture
            .poller
            .process_update(&group_update(53, 42, 7, "/stop extra"))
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
            fixture
                .poller
                .process_update(&group_update(54, 42, 7, "/stop")),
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
            .process_update(&group_update(55, 42, 7, "/stop"))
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
            update(10, 42, 42, "first"),
            update(11, 42, 42, "second")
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
            update(10, 42, 42, "replayed-ten"),
            update(11, 42, 42, "replayed-eleven"),
            update(12, 42, 42, "fresh-twelve")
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
            update(20, 42, 42, "first-twenty"),
            update(20, 42, 42, "duplicate-twenty")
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
            update(22, 42, 42, "twenty-two"),
            update(21, 42, 42, "twenty-one")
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
                .push_update(&update(12, 42, 42, "must-not-execute"));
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
        fixture.api.push_update(&update(7, 42, 42, "/help"));
        fixture.api.push_update(&update(8, 99, 99, "denied"));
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
            .push_update(&update(12, 42, 42, "must-not-execute"));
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
        let mut remaining: Vec<String> = std::fs::read_dir(fixture.directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        remaining.sort();
        assert!(
            remaining
                .iter()
                .all(|name| name == "deferred-offset" || name == ".deferred-offset.lock"),
            "failed atomic write left unexpected files behind: {remaining:?}"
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
                42,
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
            update(-5, 42, 42, "neg-five"),
            update(-1, 42, 42, "neg-one"),
            update(i64::MAX, 42, 42, "max-id"),
            update(5, 42, 42, "valid-five")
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
            let mut fixture = Fixture::new("42", &allowed_chats).await;
            Arc::get_mut(&mut fixture.poller)
                .unwrap()
                .config
                .private_only = false;
            fixture
                .poller
                .process_update(&group_update(1, 42, 8, "hello"))
                .await
                .unwrap();
            assert_eq!(fixture.api.sent_texts().len(), 0);
            assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);

            fixture
                .poller
                .process_update(&group_update(2, 42, 7, "hello"))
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
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for path in [&valid, &empty, &comma, &comma_spaces] {
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
            }
        }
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

    fn group_update(update_id: i64, user_id: i64, chat_id: i64, text: &str) -> TelegramUpdate {
        let mut msg = update(update_id, user_id, chat_id, text);
        msg.message.as_mut().unwrap().chat.chat_type = Some("supergroup".to_owned());
        msg
    }

    #[test]
    fn default_config_is_private_only_and_normalizes_bot_username() {
        let defaults = TelegramPollerConfig::default();
        assert!(defaults.private_only);
        assert!(defaults.bot_username.is_none());

        let configured = defaults.with_bot_username(Some("  @Hermes_Bot ".to_owned()));
        assert_eq!(configured.bot_username.as_deref(), Some("hermes_bot"));
        assert!(
            configured
                .with_bot_username(Some(" @ ".to_owned()))
                .bot_username
                .is_none()
        );
    }

    #[tokio::test]
    async fn pair_is_rejected_in_group_chats_and_via_bot_messages_are_rejected() {
        let mut fixture = Fixture::new("", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();

        let group_pair = group_update(1, 51, -100, &format!("/pair {code}"));
        assert!(!fixture.poller.should_admit_update(&group_pair));
        assert!(!fixture.poller.evaluate_pair(
            group_pair.message.as_ref().unwrap(),
            &format!("/pair {code}")
        ));
        fixture.poller.process_update(&group_pair).await.unwrap();
        assert!(
            !fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized(TELEGRAM_PLATFORM, "51")
        );

        let via_bot_json = json!({
            "message_id": 2,
            "from": {"id": 51, "is_bot": false},
            "chat": {"id": 51, "type": "private"},
            "via_bot": {"id": 999, "is_bot": true},
            "text": format!("/pair {code}")
        });
        let via_bot_msg: TelegramIncomingMessage = serde_json::from_value(via_bot_json).unwrap();
        assert!(via_bot_msg.via_bot.is_some());
        let via_bot_update = TelegramUpdate {
            update_id: 2,
            message: Some(via_bot_msg.clone()),
            callback_query: None,
        };
        assert!(!fixture.poller.should_admit_update(&via_bot_update));
        assert!(
            !fixture
                .poller
                .evaluate_pair(&via_bot_msg, &format!("/pair {code}"))
        );
        fixture
            .poller
            .process_update(&via_bot_update)
            .await
            .unwrap();
        assert!(
            !fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized(TELEGRAM_PLATFORM, "51")
        );

        // Authorized user sending via_bot message is also rejected.
        let (mut auth_fixture, prompts) = recording_fixture().await;
        Arc::get_mut(&mut auth_fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        let mut via_auth = update(3, 42, 42, "hello from inline bot");
        via_auth.message.as_mut().unwrap().via_bot = Some(json!({"id": 999, "is_bot": true}));
        assert!(!auth_fixture.poller.should_admit_update(&via_auth));
        auth_fixture.poller.process_update(&via_auth).await.unwrap();
        assert!(prompts.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn bot_username_mention_filtering_is_fail_closed() {
        let (mut fixture, prompts) = recording_fixture().await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;

        // With bot_username == None, any @mention command in a group is ignored.
        for (id, cmd) in [
            (1, "/status@hermesbot"),
            (2, "/stop@otherbot"),
            (3, "/new@otherbot"),
            (4, "/approve@otherbot call-1"),
        ] {
            let upd = group_update(id, 42, -100, cmd);
            assert!(!fixture.poller.should_admit_update(&upd), "{cmd}");
            fixture.poller.process_update(&upd).await.unwrap();
        }
        assert_eq!(fixture.api.sent_texts(), Vec::<String>::new());
        assert!(prompts.lock().unwrap().is_empty());

        // With bot_username configured, @otherbot is ignored and @HermesBot matches case-insensitively.
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .bot_username = Some("hermesbot".to_owned());
        for (id, cmd) in [
            (5, "/status@otherbot"),
            (6, "/status@"),
            (7, "/status@hermesbot@extra"),
            (8, "/unknown@otherbot"),
        ] {
            let upd = group_update(id, 42, -100, cmd);
            assert!(!fixture.poller.should_admit_update(&upd), "{cmd}");
            fixture.poller.process_update(&upd).await.unwrap();
        }
        assert_eq!(fixture.api.sent_texts(), Vec::<String>::new());
        assert!(prompts.lock().unwrap().is_empty());

        let own = group_update(9, 42, -100, "/status@HermesBot");
        assert!(fixture.poller.should_admit_update(&own));
        fixture.poller.process_update(&own).await.unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 1);
    }

    #[tokio::test]
    async fn new_flood_on_wedged_chat_does_not_starve_stop_on_other_chat() {
        struct WedgedAndCancellableAgent {
            wedged_started: mpsc::UnboundedSender<()>,
            other_started: mpsc::UnboundedSender<()>,
            release_wedged: watch::Sender<bool>,
        }

        #[async_trait::async_trait]
        impl GatewayAgent for WedgedAndCancellableAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                prompt: &str,
                _events: Option<crate::server::EventSender>,
                mut cancel: watch::Receiver<bool>,
            ) -> HermesResult<crate::server::TurnOutput> {
                if prompt == "wedge" {
                    let _ = self.wedged_started.send(());
                    let mut rx = self.release_wedged.subscribe();
                    while !*rx.borrow() && rx.changed().await.is_ok() {}
                    return Err(HermesError::Cancelled("released".to_owned()));
                }
                let _ = self.other_started.send(());
                loop {
                    if *cancel.borrow() || cancel.changed().await.is_err() {
                        return Err(HermesError::Cancelled("stopped".to_owned()));
                    }
                }
            }
        }

        let (wedged_tx, mut wedged_rx) = mpsc::unbounded_channel();
        let (other_tx, mut other_rx) = mpsc::unbounded_channel();
        let (release_tx, _release_rx) = watch::channel(false);
        let agent = Arc::new(WedgedAndCancellableAgent {
            wedged_started: wedged_tx,
            other_started: other_tx,
            release_wedged: release_tx.clone(),
        });
        let mut fixture = Fixture::with_agent("42", "", agent).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        fixture.api.updates.lock().unwrap().push_back(json!([
            group_update(1, 42, 10, "wedge"),
            group_update(2, 42, 20, "active-other")
        ]));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(2), wedged_rx.recv())
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), other_rx.recv())
            .await
            .unwrap()
            .unwrap();

        let mut flood: Vec<TelegramUpdate> = (0..(MAX_OOB_TASKS + 8))
            .map(|idx| group_update(100 + i64::try_from(idx).unwrap(), 42, 10, "/new"))
            .collect();
        flood.push(group_update(500, 42, 20, "/stop"));
        fixture.api.updates.lock().unwrap().push_back(json!(flood));

        tokio::time::timeout(Duration::from_secs(2), async {
            while !fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "Active turn stopped.")
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("/stop on chat 20 was starved by /new flood on wedged chat 10");
        assert_eq!(
            fixture.poller.oob_task_limit.available_permits(),
            MAX_OOB_TASKS
        );
        assert!(fixture.poller.pending_resets.lock().unwrap().contains(&10));
        assert_eq!(
            fixture.poller.reset_task_limit.available_permits(),
            MAX_RESET_TASKS - 1
        );

        let _ = release_tx.send(true);
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn reset_session_denies_pending_approval_even_when_cancel_fails() {
        struct FailingStopAgent;

        #[async_trait::async_trait]
        impl GatewayAgent for FailingStopAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                _prompt: &str,
                _events: Option<crate::server::EventSender>,
                _cancel: watch::Receiver<bool>,
            ) -> HermesResult<crate::server::TurnOutput> {
                unreachable!()
            }

            fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
                Err(HermesError::Storage("simulated stop failure".to_owned()))
            }
        }

        let broker = Arc::new(GatewayApprovalBroker::new());
        let fixture = Fixture::with_agent_and_broker(
            "42",
            "",
            Arc::new(FailingStopAgent),
            Arc::clone(&broker),
        )
        .await;
        let session = SessionId("telegram-7".to_owned());
        let broker_task = {
            let broker = Arc::clone(&broker);
            tokio::spawn(async move {
                broker
                    .request_approval(hermes_agent::ApprovalRequest::new(
                        SessionId("telegram-7".to_owned()),
                        "terminal".to_owned(),
                        json!({"command": "echo hi"}),
                        "test".to_owned(),
                        hermes_security::RiskLevel::High,
                    ))
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            while broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        assert!(fixture.poller.reset_session(&session, None).await.is_err());
        let choice = tokio::time::timeout(Duration::from_secs(1), broker_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(choice, ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn forward_telegram_approvals_denies_pending_approval_on_send_failure() {
        let fixture = Fixture::new("42", "").await;
        fixture.api.send_message_failures.store(4, Ordering::SeqCst);
        let broker = Arc::clone(&fixture.broker);
        let approval_task = {
            let broker = Arc::clone(&broker);
            tokio::spawn(async move {
                broker
                    .request_approval(hermes_agent::ApprovalRequest::new(
                        SessionId("telegram-7".to_owned()),
                        "terminal".to_owned(),
                        json!({"command": "rm -rf /tmp/x"}),
                        "dangerous".to_owned(),
                        hermes_security::RiskLevel::High,
                    ))
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            while broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        let (tx, rx) = mpsc::channel(4);
        let forwarder = tokio::spawn(forward_telegram_approvals(
            Arc::clone(&fixture.adapter),
            Arc::clone(&broker),
            SessionId("telegram-7".to_owned()),
            "7".to_owned(),
            None,
            rx,
        ));
        tx.send(AgentEvent::ApprovalRequested {
            call_id: "call-deny-on-fail".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf /tmp/x".to_owned(),
            reason: "dangerous".to_owned(),
            risk: "high".to_owned(),
        })
        .await
        .unwrap();
        drop(tx);
        forwarder.await.unwrap();

        let choice = tokio::time::timeout(Duration::from_secs(1), approval_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(choice, ApprovalChoice::Deny);
        assert_eq!(broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn zero_max_backoff_is_clamped_and_jitter_stays_within_bounds() {
        let (base, max) = effective_backoff_bounds(INITIAL_BACKOFF, Duration::ZERO);
        assert_eq!(max, MIN_MAX_BACKOFF);
        assert_eq!(base, MIN_MAX_BACKOFF);

        let (zero_base, zero_max) = effective_backoff_bounds(Duration::ZERO, Duration::ZERO);
        assert_eq!(zero_base, MIN_INITIAL_BACKOFF);
        assert_eq!(zero_max, MIN_MAX_BACKOFF);

        for _ in 0..32 {
            let delay = jittered_backoff(Duration::from_millis(120), Duration::from_millis(240));
            assert!(delay >= Duration::from_millis(120));
            assert!(delay <= Duration::from_millis(150));
            let capped = jittered_backoff(Duration::from_millis(240), Duration::from_millis(240));
            assert_eq!(capped, Duration::from_millis(240));
        }

        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .max_backoff = Duration::ZERO;
        fixture
            .api
            .get_updates_failures
            .store(usize::MAX, Ordering::SeqCst);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let started = tokio::time::Instant::now();
        let task = tokio::spawn(async move { poller.run(shutdown_rx).await });

        wait_for_polls(&fixture.api, 3).await;
        let elapsed = started.elapsed();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            elapsed >= Duration::from_millis(170),
            "expected clamped backoff >= 170ms across 2 retries, got {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn offset_persistence_rejects_ancestor_symlink_locks_exclusively_and_is_monotonic() {
        let dir = tempdir().unwrap();

        #[cfg(unix)]
        {
            let real = dir.path().join("real");
            let link = dir.path().join("link");
            std::fs::create_dir(&real).unwrap();
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let through_ancestor = link.join("nested").join("telegram_offset");
            assert!(matches!(
                load_persisted_offset(&through_ancestor),
                Err(HermesError::Security(_))
            ));
            assert!(matches!(
                save_persisted_offset(&through_ancestor, 5),
                Err(HermesError::Security(_))
            ));
            assert!(!real.join("nested").exists());
        }

        let offset_path = dir
            .path()
            .join("state")
            .join("deep")
            .join("telegram_offset");
        save_persisted_offset(&offset_path, 10).unwrap();
        assert_eq!(load_persisted_offset(&offset_path).unwrap(), Some(10));

        // Monotonic enforcement: equal or lower offsets are refused without overwriting.
        assert!(matches!(
            save_persisted_offset(&offset_path, 10),
            Err(HermesError::Conflict(_))
        ));
        assert!(matches!(
            save_persisted_offset(&offset_path, 9),
            Err(HermesError::Conflict(_))
        ));
        assert_eq!(load_persisted_offset(&offset_path).unwrap(), Some(10));
        save_persisted_offset(&offset_path, 11).unwrap();
        assert_eq!(load_persisted_offset(&offset_path).unwrap(), Some(11));

        // Exclusive lock blocks a second concurrent writer and a second running poller.
        let held = OffsetWriteLock::acquire(&offset_path).unwrap();
        assert!(matches!(
            save_persisted_offset(&offset_path, 12),
            Err(HermesError::Conflict(_))
        ));
        let fixture = Fixture::new("42", "").await;
        let second = fixture.poller_with_offset_path(offset_path.clone());
        let (_tx, rx) = watch::channel(false);
        assert!(matches!(
            second.run(rx).await,
            Err(HermesError::Conflict(_))
        ));
        drop(held);

        save_persisted_offset(&offset_path, 12).unwrap();
        assert_eq!(load_persisted_offset(&offset_path).unwrap(), Some(12));

        #[cfg(unix)]
        {
            // An OS-level symlink prefix such as `/var/run -> /run` must not be
            // misclassified as an attacker symlink, while missing leaves yield Ok(None).
            let probe = std::path::Path::new("/var/run/hermes-nonexistent-offset-probe-91eb0b3b");
            match load_persisted_offset(probe) {
                Ok(None) => {}
                Err(HermesError::Io(err)) if err.kind() == ErrorKind::PermissionDenied => {}
                other => panic!("unexpected result probing /var/run prefix: {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn telegram_poller_and_gateway_runtime_share_turn_controls() {
        use hermes_core::GatewayConfig;
        use hermes_cron::{CronScheduler, MissedRunPolicy};

        use crate::server::{GatewayState, runtime_controls_for_gateway};

        struct BlockingAgent {
            started: mpsc::UnboundedSender<()>,
            cancelled: Arc<AtomicBool>,
        }

        #[async_trait::async_trait]
        impl GatewayAgent for BlockingAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                _prompt: &str,
                _events: Option<crate::server::EventSender>,
                mut cancel: watch::Receiver<bool>,
            ) -> HermesResult<crate::server::TurnOutput> {
                let _ = self.started.send(());
                loop {
                    if *cancel.borrow() || cancel.changed().await.is_err() {
                        self.cancelled.store(true, Ordering::SeqCst);
                        return Err(HermesError::Cancelled(
                            "cancelled via shared controls".to_owned(),
                        ));
                    }
                }
            }
        }

        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let real_agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["unused".to_owned()],
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let controls = Arc::new(TurnControls::default());
        let coordinator = Arc::new(SessionTurnCoordinator::new());
        let state = Arc::new(GatewayState {
            agent: real_agent,
            store: Arc::clone(&store),
            cron,
            coordinator: Arc::clone(&coordinator),
            controls: Arc::clone(&controls),
            pairing: Arc::new(Mutex::new(PairingGate::new(b"shared-ctrl-key").unwrap())),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig::default(),
        });
        let runtime_controls = runtime_controls_for_gateway(&state);
        assert!(Arc::ptr_eq(&runtime_controls, &state.turn_controls()));

        let (started_tx, mut started_rx) = mpsc::unbounded_channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let blocking = Arc::new(BlockingAgent {
            started: started_tx,
            cancelled: Arc::clone(&cancelled),
        });
        let fixture = Fixture::with_agent("42", "", blocking).await;
        let mut poller_config = fixture.poller.config.clone();
        poller_config.private_only = false;
        let poller = Arc::new(
            TelegramPoller::new_for_test(
                Arc::clone(&fixture.adapter),
                Arc::clone(&fixture.poller.agent),
                Arc::clone(&fixture.store),
                Arc::clone(&fixture.pairing),
                Arc::clone(&fixture.broker),
                poller_config,
            )
            .with_turn_controls(state.turn_controls())
            .with_coordinator(Arc::clone(&coordinator)),
        );

        // 1) HTTP/WS runtime cancelling cancels an active Telegram turn.
        let turn_poller = Arc::clone(&poller);
        let turn_task = tokio::spawn(async move {
            turn_poller
                .process_update(&group_update(1, 42, 7, "park"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(runtime_controls.cancel(&SessionId("telegram-7".to_owned())));
        tokio::time::timeout(Duration::from_secs(2), turn_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(cancelled.load(Ordering::SeqCst));

        // 2) Telegram /stop cancels an active HTTP/WS runtime turn on the same session.
        let (http_cancel_rx, _http_active) = runtime_controls
            .begin(SessionId("telegram-8".to_owned()))
            .unwrap();
        poller
            .process_update(&group_update(2, 42, 8, "/stop"))
            .await
            .unwrap();
        assert!(*http_cancel_rx.borrow());
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "Active turn stopped.")
        );

        // 3) Stale coordinator generation guard does not clobber a newer turn.
        let (_rx1, gen1) = coordinator
            .begin_turn_with_generation("telegram-9")
            .unwrap();
        assert!(coordinator.new_session("telegram-9"));
        let (_rx2, gen2) = coordinator
            .begin_turn_with_generation("telegram-9")
            .unwrap();
        assert_ne!(gen1, gen2);
        assert!(!coordinator.finish_turn_for_generation("telegram-9", gen1));
        assert!(coordinator.begin_turn("telegram-9").is_err());
        assert!(coordinator.finish_turn_for_generation("telegram-9", gen2));
        assert!(coordinator.begin_turn("telegram-9").is_ok());
    }

    #[tokio::test]
    async fn api_envelope_description_is_scrubbed_stripped_and_truncated() {
        let fixture = Fixture::new("42", "").await;
        let encoded_upper = TEST_TOKEN.replace(':', "%3A");
        let encoded_lower = TEST_TOKEN.replace(':', "%3a");
        let description = format!(
            "Bad Request:\r\n\t{TEST_TOKEN} {encoded_upper} {encoded_lower} sk-abcdef1234567890abcd \x07{}",
            "é".repeat(400)
        );
        *fixture.api.api_error_description.lock().unwrap() = Some(description);
        let error = fixture
            .adapter
            .get_updates(None, 0)
            .await
            .unwrap_err()
            .to_string();
        assert!(!error.contains(TEST_TOKEN), "{error}");
        assert!(!error.contains(&encoded_upper), "{error}");
        assert!(!error.contains(&encoded_lower), "{error}");
        assert!(!error.contains("sk-abcdef1234567890abcd"), "{error}");
        assert!(!error.chars().any(char::is_control), "{error:?}");
        let desc_part = error.split_once("): ").map_or(error.as_str(), |(_, d)| d);
        assert!(
            desc_part.len() <= MAX_SANITIZED_ERROR_BYTES,
            "description len {} exceeded {}",
            desc_part.len(),
            MAX_SANITIZED_ERROR_BYTES
        );
    }

    #[tokio::test]
    async fn send_status_scopes_pending_approvals_to_the_requesting_session() {
        let fixture = Fixture::new("42", "").await;
        let _other_chat = fixture.broker.register("telegram-99");
        let _ws_session = fixture.broker.register("ws-session-1");
        assert_eq!(fixture.broker.pending_count(), 2);

        fixture
            .poller
            .process_update(&update(1, 42, 42, "/status"))
            .await
            .unwrap();
        let texts = fixture.api.sent_texts();
        assert!(
            texts.last().unwrap().contains("Pending approvals: 0"),
            "{texts:?}"
        );

        let _own_chat = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&update(2, 42, 42, "/status"))
            .await
            .unwrap();
        let texts = fixture.api.sent_texts();
        assert!(
            texts.last().unwrap().contains("Pending approvals: 1"),
            "{texts:?}"
        );
    }

    #[tokio::test]
    async fn id_sanity_checks_reject_invalid_sender_chat_and_private_mismatch() {
        let mut fixture = Fixture::new("", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .extend(["42".to_owned(), "0".to_owned(), "-5".to_owned()]);
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();

        let bad_cases = [
            group_update(1, 0, -100, "zero sender"),
            group_update(2, -5, -100, "negative sender"),
            group_update(3, 42, 0, "zero chat"),
            update(4, 42, 7, "private chat/sender mismatch"),
            update(5, 42, -100, "private negative chat"),
            update(6, 51, 52, &format!("/pair {code}")),
            update(7, 0, 0, &format!("/pair {code}")),
        ];
        for bad in &bad_cases {
            assert!(
                !fixture.poller.should_admit_update(bad),
                "unexpectedly admitted {bad:?}"
            );
            fixture.poller.process_update(bad).await.unwrap();
        }
        assert!(!fixture.poller.evaluate_pair(
            bad_cases[5].message.as_ref().unwrap(),
            &format!("/pair {code}")
        ));
        assert!(!fixture.poller.evaluate_pair(
            bad_cases[6].message.as_ref().unwrap(),
            &format!("/pair {code}")
        ));
        assert_eq!(fixture.api.sent_texts(), Vec::<String>::new());

        assert!(fixture.poller.should_admit_update(&update(8, 42, 42, "ok")));
        assert!(
            fixture
                .poller
                .should_admit_update(&group_update(9, 42, -100, "ok in group"))
        );
    }

    #[test]
    fn format_safe_log_error_redacts_strips_controls_and_truncates() {
        let raw = format!(
            "boom\r\n\tforged=true \x1b[2J \u{202E}\u{2066}\u{2028}\u{200B}\u{E0001} password=supersecretvalue {}",
            "x".repeat(800)
        );
        let safe = format_safe_log_error(&raw);
        assert!(safe.len() <= MAX_SANITIZED_ERROR_BYTES);
        assert!(!safe.chars().any(char::is_control));
        assert!(!safe.contains("supersecretvalue"));
        assert!(safe.contains("[REDACTED]"));
        for character in ['\u{202E}', '\u{2066}', '\u{2028}', '\u{200B}', '\u{E0001}'] {
            assert!(
                !safe.contains(character),
                "U+{:04X} leaked",
                u32::from(character)
            );
        }
    }

    #[tokio::test]
    async fn authorized_callback_queries_resolve_broker_and_answer() {
        let fixture = Fixture::new("42", "").await;
        let approved = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&callback_update(
                1,
                42,
                42,
                "approve_once:telegram-42",
                500,
                None,
            ))
            .await
            .unwrap();
        assert_eq!(approved.await.unwrap(), ApprovalChoice::ApproveOnce);
        {
            let calls = fixture.api.calls.lock().unwrap().clone();
            let answer = calls
                .iter()
                .find(|(method, _)| method == "answerCallbackQuery")
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(answer["callback_query_id"], "callback-1");
            assert_eq!(answer["text"], "Approved once.");
            let edit = calls
                .iter()
                .find(|(method, _)| method == "editMessageText")
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(edit["message_id"], 500);
            assert_eq!(
                edit["reply_markup"]["inline_keyboard"]
                    .as_array()
                    .map(Vec::len),
                Some(0)
            );
            assert!(edit.get("parse_mode").is_none());
        }

        let denied = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&callback_update(2, 42, 42, "deny:telegram-42", 501, None))
            .await
            .unwrap();
        assert_eq!(denied.await.unwrap(), ApprovalChoice::Deny);

        let session_approved = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&callback_update(
                3,
                42,
                42,
                "approve_session:telegram-42",
                502,
                None,
            ))
            .await
            .unwrap();
        assert_eq!(
            session_approved.await.unwrap(),
            ApprovalChoice::ApproveSession
        );
        let answers = fixture
            .api
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, _)| method == "answerCallbackQuery")
            .count();
        assert_eq!(answers, 3);
    }

    #[tokio::test]
    async fn unauthorized_and_malformed_callback_queries_are_fail_closed() {
        let fixture = Fixture::new("42", "").await;
        let foreign = fixture.broker.register("telegram-99");
        let mut unauthorized = callback_update(1, 99, 99, "approve_once:telegram-99", 600, None);
        assert!(!fixture.poller.should_admit_update(&unauthorized));
        fixture.poller.process_update(&unauthorized).await.unwrap();
        assert_eq!(fixture.broker.pending_count_for_session("telegram-99"), 1);
        assert_eq!(
            fixture
                .api
                .calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "answerCallbackQuery")
                .count(),
            0
        );
        assert!(fixture.broker.respond_for_session(
            "telegram-99",
            "telegram-99",
            ApprovalChoice::Deny
        ));
        assert_eq!(foreign.await.unwrap(), ApprovalChoice::Deny);

        let _local = fixture.broker.register("telegram-42");
        fixture
            .poller
            .process_update(&callback_update(
                2,
                42,
                42,
                "approve_once:bad id",
                601,
                None,
            ))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count_for_session("telegram-42"), 1);
        {
            let calls = fixture.api.calls.lock().unwrap().clone();
            let answer = calls
                .iter()
                .filter(|(method, _)| method == "answerCallbackQuery")
                .map(|(_, payload)| payload)
                .find(|payload| payload["text"] == "Invalid approval action.")
                .unwrap();
            assert_eq!(answer["show_alert"], false);
            assert_eq!(
                calls
                    .iter()
                    .filter(|(method, _)| method == "editMessageText")
                    .count(),
                0
            );
        }

        fixture.api.calls.lock().unwrap().clear();
        fixture
            .poller
            .process_update(&callback_update(
                3,
                42,
                42,
                "approve_once:telegram-missing",
                602,
                None,
            ))
            .await
            .unwrap();
        {
            let calls = fixture.api.calls.lock().unwrap().clone();
            assert!(calls.iter().any(|(method, payload)| {
                method == "answerCallbackQuery"
                    && payload["text"] == "No matching approval prompt is pending."
            }));
            assert_eq!(
                calls
                    .iter()
                    .filter(|(method, _)| method == "editMessageText")
                    .count(),
                0
            );
        }

        unauthorized.callback_query.as_mut().unwrap().id.clear();
        fixture.poller.process_update(&unauthorized).await.unwrap();
        unauthorized.callback_query.as_mut().unwrap().id = "callback-empty".to_owned();
        unauthorized.callback_query.as_mut().unwrap().from = None;
        fixture.poller.process_update(&unauthorized).await.unwrap();
        unauthorized.callback_query.as_mut().unwrap().from = Some(TelegramUser {
            id: 42,
            is_bot: false,
        });
        unauthorized.callback_query.as_mut().unwrap().message = None;
        fixture.poller.process_update(&unauthorized).await.unwrap();
    }

    #[tokio::test]
    async fn message_thread_id_is_echoed_on_typing_and_replies() {
        let fixture = Fixture::new("42", "").await;
        let mut threaded = update(1, 42, 42, "hello");
        threaded.message.as_mut().unwrap().message_thread_id = Some(77);
        fixture.poller.process_update(&threaded).await.unwrap();

        let calls = fixture.api.calls.lock().unwrap().clone();
        let sends: Vec<_> = calls
            .iter()
            .filter(|(method, _)| method == "sendMessage")
            .map(|(_, payload)| payload)
            .collect();
        assert_ne!(sends.len(), 0);
        assert!(
            sends
                .iter()
                .all(|payload| payload["message_thread_id"] == 77),
            "{sends:?}"
        );
        let actions: Vec<_> = calls
            .iter()
            .filter(|(method, _)| method == "sendChatAction")
            .map(|(_, payload)| payload)
            .collect();
        assert_ne!(actions.len(), 0);
        assert!(
            actions.iter().all(|payload| {
                payload["message_thread_id"] == 77 && payload["action"] == "typing"
            }),
            "{actions:?}"
        );
        drop(calls);

        fixture.api.calls.lock().unwrap().clear();
        let updates = fixture.adapter.get_updates(None, 0).await.unwrap();
        assert_eq!(updates.len(), 0);
        let calls = fixture.api.calls.lock().unwrap().clone();
        let payload = calls
            .iter()
            .find(|(method, _)| method == "getUpdates")
            .map(|(_, payload)| payload)
            .unwrap();
        assert!(
            payload["allowed_updates"]
                .as_array()
                .is_some_and(|allowed| allowed
                    .iter()
                    .any(|value| value.as_str() == Some("callback_query"))),
            "{payload}"
        );
    }

    #[tokio::test]
    async fn rich_html_config_sends_final_replies_with_parse_mode() {
        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller).unwrap().config.rich_html = true;
        fixture
            .poller
            .process_update(&update(1, 42, 42, "hello"))
            .await
            .unwrap();
        let calls = fixture.api.calls.lock().unwrap().clone();
        let payload = calls
            .iter()
            .find(|(method, payload)| {
                method == "sendMessage" && payload["text"] == "mock agent reply"
            })
            .map(|(_, payload)| payload)
            .unwrap();
        assert_eq!(payload["parse_mode"], "HTML");
    }

    #[test]
    fn append_bounded_utf8_preserves_char_boundaries_and_caps_bytes() {
        let mut buffer = String::new();
        append_bounded_utf8(&mut buffer, "héllo", 6);
        assert_eq!(buffer, "héllo");

        // A four-byte emoji never splits: the six-byte budget keeps only one.
        let mut emoji = String::new();
        append_bounded_utf8(&mut emoji, "😀😀", 6);
        assert_eq!(emoji, "😀");

        // An existing buffer consumes the byte budget first.
        let mut partial = String::from("ab");
        append_bounded_utf8(&mut partial, "c😀", 3);
        assert_eq!(partial, "abc");

        let mut exhausted = String::from("xyz");
        append_bounded_utf8(&mut exhausted, "more", 3);
        assert_eq!(exhausted, "xyz");

        let mut zero = String::new();
        append_bounded_utf8(&mut zero, "text", 0);
        assert_eq!(zero.len(), 0);
    }

    #[test]
    fn sanitize_streaming_draft_preview_strips_markers_and_holds_back_prefixes() {
        let cases = [
            // Plain prose passes through untouched.
            ("plain prose", "hello world", "hello world"),
            ("prose with blank runs", "hello  world  ", "hello  world  "),
            // Complete markers never reach a preview.
            ("local marker line", "MEDIA:/tmp/file.png", ""),
            (
                "local marker line with newline",
                "MEDIA:/tmp/file.png\n",
                "",
            ),
            (
                "marker line between prose",
                "before\nMEDIA:/tmp/report.png\nafter",
                "before\nafter",
            ),
            (
                "remote marker inline",
                "see MEDIA:https://example.com/a.png now",
                "see now",
            ),
            ("remote marker line", "MEDIA:https://example.com/a.png", ""),
            ("quoted marker target", "MEDIA:\"/tmp/secret.png\"", ""),
            (
                "marker line with trailing punctuation",
                "MEDIA:/tmp/file.png.",
                "",
            ),
            // Active markers strip to the end of the buffer so partial
            // paths never leak while the target is still streaming.
            ("active marker holds path back", "MEDIA:/tmp/sec", ""),
            ("active marker after prose", "hello MEDIA:/tmp/sec", "hello"),
            (
                "marker target grows across deltas",
                "MEDIA:/tmp/secret.png done",
                "",
            ),
            (
                "complete inline marker",
                "text MEDIA:/tmp/secret.png done",
                "text done",
            ),
            // Case-insensitive markers are stripped too.
            ("lowercase marker", "media:/tmp/secret.png", ""),
            ("mixed-case marker line", "Media:/tmp/secret.png", ""),
            (
                "mixed-case inline marker",
                "Mixed MEDIA:/tmp/chart.png tail",
                "Mixed tail",
            ),
            // Trailing strict prefixes of `MEDIA:` are held back until a
            // later delta resolves them.
            ("single letter held back", "hello M", "hello"),
            ("partial marker held back", "hello MED", "hello"),
            ("full word held back", "hello MEDIA", "hello"),
            ("bare partial marker", "MED", ""),
            ("bare word", "media", ""),
            // Ordinary prose starting with "media" resolves once whitespace
            // arrives without ever leaking `MEDIA:`.
            ("media word is prose", "media library", "media library"),
            (
                "media word after prose",
                "the media library",
                "the media library",
            ),
            // Markers embedded inside another token are prose, matching the
            // reply-text marker grammar.
            (
                "embedded marker is prose",
                "xMEDIA:/tmp/x.png",
                "xMEDIA:/tmp/x.png",
            ),
            // Whitespace collapses only where markers were removed.
            (
                "multiple markers",
                "a MEDIA:/x.png b MEDIA:/y.png c",
                "a b c",
            ),
        ];
        for (name, raw, expected) in cases {
            assert_eq!(sanitize_streaming_draft_preview(raw), expected, "{name}");
        }
    }

    #[test]
    fn streaming_drafts_config_defaults_off_and_builder_round_trips() {
        let config = TelegramPollerConfig::default();
        assert!(!config.streaming_drafts);
        let enabled = config.with_streaming_drafts(true);
        assert!(enabled.streaming_drafts);
        assert!(!enabled.with_streaming_drafts(false).streaming_drafts);
    }

    #[tokio::test]
    async fn forward_telegram_events_streams_drafts_and_keeps_approvals() {
        let fixture = Fixture::new("42", "").await;
        let streamer = TelegramDraftStreamer::new("42", None)
            .unwrap()
            .with_min_interval(Duration::ZERO);
        let (tx, rx) = mpsc::channel(16);
        let forwarder = tokio::spawn(forward_telegram_events(
            Arc::clone(&fixture.adapter),
            Arc::clone(&fixture.broker),
            SessionId("telegram-42".to_owned()),
            "42".to_owned(),
            None,
            rx,
            Some(streamer),
        ));
        tx.send(AgentEvent::TextDelta {
            delta: "Hello ".to_owned(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ReasoningDelta {
            delta: "secret reasoning".to_owned(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ApprovalRequested {
            call_id: "call-1".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "echo hi".to_owned(),
            reason: "test".to_owned(),
            risk: "high".to_owned(),
        })
        .await
        .unwrap();
        tx.send(AgentEvent::ReplySegmentSealed {
            session_id: SessionId("telegram-42".to_owned()),
            next_segment: 1,
        })
        .await
        .unwrap();
        tx.send(AgentEvent::TextDelta {
            delta: "world".to_owned(),
        })
        .await
        .unwrap();
        // Keep `tx` open until the single in-flight background draft task finishes
        // flushing the coalesced post-seal preview, then close to reclaim `streamer`.
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let edited = fixture
                    .api
                    .calls
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|(method, _)| method == "editMessageText");
                if edited {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("coalesced draft edit did not flush in time");
        drop(tx);
        let streamer = forwarder.await.unwrap().unwrap();
        assert!(streamer.message_id().is_some());

        let calls = fixture.api.calls.lock().unwrap().clone();
        let serialized: Vec<String> = calls
            .iter()
            .map(|(_, payload)| payload.to_string())
            .collect();
        assert!(
            serialized
                .iter()
                .all(|body| !body.contains("secret reasoning")),
            "reasoning leaked into Telegram: {serialized:?}"
        );
        let edits: Vec<&Value> = calls
            .iter()
            .filter(|(method, _)| method == "editMessageText")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(edits.len(), 1);
        assert_eq!(edits[0]["text"], "world");
        assert!(calls.iter().any(|(method, payload)| {
            method == "sendMessage"
                && payload["text"]
                    .as_str()
                    .is_some_and(|text| text.contains("Hello"))
        }));
        assert!(calls.iter().any(|(method, payload)| {
            method == "sendMessage"
                && payload["text"]
                    .as_str()
                    .is_some_and(|text| text.starts_with("Approval required"))
        }));
    }

    #[tokio::test]
    async fn streaming_drafts_finalize_in_place_without_duplicate_reply() {
        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .streaming_drafts = true;
        fixture
            .poller
            .process_update(&update(1, 42, 42, "hello"))
            .await
            .unwrap();
        let calls = fixture.api.calls.lock().unwrap().clone();
        let replies: Vec<&Value> = calls
            .iter()
            .filter(|(method, payload)| {
                method == "sendMessage" && payload["text"] == "mock agent reply"
            })
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(replies.len(), 1, "draft must not be duplicated: {calls:?}");
        assert_eq!(replies[0]["parse_mode"], "HTML");
        assert_eq!(
            calls
                .iter()
                .filter(|(method, _)| method == "editMessageText")
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn streaming_drafts_edit_partial_in_place_on_ok_turn() {
        let mut fixture = Fixture::with_agent("42", "", Arc::new(StreamingDraftAgent)).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .streaming_drafts = true;
        fixture
            .poller
            .process_update(&update(1, 42, 42, "hello"))
            .await
            .unwrap();
        let calls = fixture.api.calls.lock().unwrap().clone();
        let sends: Vec<&Value> = calls
            .iter()
            .filter(|(method, _)| method == "sendMessage")
            .map(|(_, payload)| payload)
            .collect();
        let edits: Vec<&Value> = calls
            .iter()
            .filter(|(method, _)| method == "editMessageText")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(sends.len(), 1, "expected 1 sendMessage: {calls:?}");
        assert_eq!(sends[0]["text"], "partial");
        assert_eq!(edits.len(), 1, "expected 1 editMessageText: {calls:?}");
        assert_eq!(edits[0]["text"], "final reply");
        assert_eq!(
            sends
                .iter()
                .filter(|payload| payload["text"] == "final reply")
                .count(),
            0
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn streaming_drafts_finalize_media_remote_marker_and_text_replies() {
        let media = tempdir().unwrap();
        let photo = media.path().join("photo.png");
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(b"synthetic streaming image");
        std::fs::write(&photo, png).unwrap();
        let guard = Arc::new(OutboundMediaGuard::new(
            hermes_security::OutboundSafetyPolicy::new(
                [media.path().to_path_buf()],
                [media.path().join(".hermes")],
            ),
            Arc::new(hermes_core::SecretScope::in_memory()),
            None,
        ));

        let cases = [
            (
                "local",
                format!("Here is the file.\nMEDIA:{}", photo.display()),
                1_usize,
                "Here is the file.",
            ),
            (
                "remote",
                "Remote: MEDIA:HTTPS://cdn.example.invalid/image.png".to_owned(),
                0,
                "HTTPS://cdn.example.invalid/image.png",
            ),
            (
                "marker",
                format!("MEDIA:{}", photo.display()),
                1,
                MEDIA_ONLY_REPLY_TEXT,
            ),
            ("text", "Plain reply".to_owned(), 0, "Plain reply"),
        ];

        for (prompt, reply, expected_uploads, expected_final) in cases {
            let mut fixture =
                Fixture::with_agent("42", "", Arc::new(ScriptedReplyAgent { reply })).await;
            Arc::get_mut(&mut fixture.poller)
                .unwrap()
                .config
                .streaming_drafts = true;
            fixture.install_outbound_guard(Arc::clone(&guard));
            fixture
                .poller
                .process_update(&update(1, 42, 42, prompt))
                .await
                .unwrap();
            let calls = fixture.api.calls.lock().unwrap().clone();
            let uploads = calls
                .iter()
                .filter(|(method, _)| method == "sendPhoto")
                .count();
            assert_eq!(uploads, expected_uploads, "{prompt}: {calls:?}");
            let final_text = calls
                .iter()
                .filter(|(method, _)| method == "editMessageText")
                .filter_map(|(_, payload)| payload["text"].as_str())
                .next_back();
            assert!(
                final_text.is_some_and(|text| text.contains(expected_final)),
                "{prompt}: {calls:?}"
            );
            assert!(
                calls
                    .iter()
                    .all(|(_, payload)| !payload.to_string().contains("MEDIA:")),
                "{prompt}: {calls:?}"
            );
        }
    }

    #[tokio::test]
    async fn streaming_draft_previews_never_leak_media_markers_or_paths() {
        let mut fixture = Fixture::with_agent("42", "", Arc::new(MarkerStreamingAgent)).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .streaming_drafts = true;
        fixture
            .poller
            .process_update(&update(1, 42, 42, "send the charts"))
            .await
            .unwrap();

        let calls = fixture.api.calls.lock().unwrap().clone();
        assert!(!calls.is_empty(), "no Telegram traffic: {calls:?}");
        for (method, payload) in &calls {
            if method == "sendMessage" || method == "editMessageText" {
                let rendered = payload.to_string();
                assert!(
                    !rendered.contains("MEDIA:"),
                    "{method} leaked a marker: {rendered}"
                );
                assert!(
                    !rendered.contains("/path/"),
                    "{method} leaked a path: {rendered}"
                );
            }
        }
        // The sanitized preview still progressed past the stripped markers.
        assert!(
            calls.iter().any(|(method, payload)| {
                method == "sendMessage"
                    && payload["text"]
                        .as_str()
                        .is_some_and(|text| text.contains("hello"))
            }),
            "no sanitized preview reached Telegram: {calls:?}"
        );
        let final_edit = calls
            .iter()
            .filter(|(method, _)| method == "editMessageText")
            .filter_map(|(_, payload)| payload["text"].as_str())
            .next_back();
        assert_eq!(final_edit, Some("final reply"), "{calls:?}");
    }

    #[derive(Clone, Default)]
    struct StalledDraftApi {
        draft_started: Arc<tokio::sync::Notify>,
        release_draft: Arc<tokio::sync::Notify>,
        approval_delivered: Arc<tokio::sync::Notify>,
    }

    async fn stalled_draft_handler(
        State(state): State<StalledDraftApi>,
        Path((_token, method)): Path<(String, String)>,
        Json(payload): Json<Value>,
    ) -> Response {
        let text = payload["text"].as_str().unwrap_or_default();
        let message_id = if method == "sendMessage" && !text.starts_with("Approval required") {
            state.draft_started.notify_one();
            state.release_draft.notified().await;
            77
        } else {
            if method == "sendMessage" && text.starts_with("Approval required") {
                state.approval_delivered.notify_one();
            }
            78
        };
        Json(json!({ "ok": true, "result": { "message_id": message_id } })).into_response()
    }

    #[tokio::test]
    async fn forward_telegram_events_delivers_approval_while_draft_update_is_stalled() {
        let api = StalledDraftApi::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(stalled_draft_handler))
            .with_state(api.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let adapter = Arc::new(
            TelegramAdapter::with_loopback_api_base(TEST_TOKEN, base, "unused-adapter-gate")
                .unwrap(),
        );
        let broker = Arc::new(GatewayApprovalBroker::new());
        let streamer = TelegramDraftStreamer::new("42", None)
            .unwrap()
            .with_min_interval(Duration::ZERO);
        let (tx, rx) = mpsc::channel(16);
        let forwarder = tokio::spawn(forward_telegram_events(
            adapter,
            broker,
            SessionId("telegram-42".to_owned()),
            "42".to_owned(),
            None,
            rx,
            Some(streamer),
        ));

        tx.send(AgentEvent::TextDelta {
            delta: "slow draft".to_owned(),
        })
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), api.draft_started.notified())
            .await
            .expect("draft sendMessage did not start");

        tx.send(AgentEvent::ApprovalRequested {
            call_id: "call-urgent".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "echo ok".to_owned(),
            reason: "needs review".to_owned(),
            risk: "high".to_owned(),
        })
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(2), api.approval_delivered.notified())
            .await
            .expect("approval prompt was blocked by stalled draft update");
        assert!(!forwarder.is_finished());

        api.release_draft.notify_one();
        drop(tx);
        let returned = tokio::time::timeout(Duration::from_secs(2), forwarder)
            .await
            .expect("forwarder did not finish after releasing draft")
            .unwrap()
            .expect("streamer should be recovered");
        assert_eq!(returned.message_id(), Some(77));
        server.abort();
    }

    #[tokio::test]
    async fn streaming_drafts_replace_failed_turn_with_failure_notice() {
        let mut fixture = Fixture::with_agent("42", "", Arc::new(FailingDraftAgent)).await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .streaming_drafts = true;
        fixture
            .poller
            .process_update(&update(1, 42, 42, "hello"))
            .await
            .unwrap();
        let calls = fixture.api.calls.lock().unwrap().clone();
        assert!(calls.iter().any(|(method, payload)| {
            method == "sendMessage" && payload["text"] == "partial work"
        }));
        let edits: Vec<&Value> = calls
            .iter()
            .filter(|(method, _)| method == "editMessageText")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(
            edits.len(),
            1,
            "draft must be finalized exactly once: {calls:?}"
        );
        assert_eq!(edits[0]["text"], FAILURE_NOTICE);
        assert_eq!(
            calls
                .iter()
                .filter(|(method, payload)| {
                    method == "sendMessage" && payload["text"] == FAILURE_NOTICE
                })
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn approval_prompts_attach_inline_callback_buttons() {
        let fixture = Fixture::new("42", "").await;
        let (tx, rx) = mpsc::channel(4);
        let _pending = fixture
            .broker
            .register_scoped("call-1", "telegram-42", true, true, "");
        let forwarder = tokio::spawn(forward_telegram_approvals(
            Arc::clone(&fixture.adapter),
            Arc::clone(&fixture.broker),
            SessionId("telegram-42".to_owned()),
            "42".to_owned(),
            None,
            rx,
        ));
        tx.send(AgentEvent::ApprovalRequested {
            call_id: "call-1".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "echo hi".to_owned(),
            reason: "test".to_owned(),
            risk: "high".to_owned(),
        })
        .await
        .unwrap();
        drop(tx);
        forwarder.await.unwrap();

        let calls = fixture.api.calls.lock().unwrap().clone();
        let payload = calls
            .iter()
            .find(|(method, payload)| {
                method == "sendMessage"
                    && payload["text"]
                        .as_str()
                        .is_some_and(|text| text.starts_with("Approval required"))
            })
            .map(|(_, payload)| payload)
            .unwrap();
        let rows = payload["reply_markup"]["inline_keyboard"]
            .as_array()
            .unwrap();
        assert_eq!(rows.len(), 1);
        let buttons = rows[0].as_array().unwrap();
        assert_eq!(buttons.len(), 4);
        assert_eq!(buttons[0]["text"], "Approve once");
        assert_eq!(buttons[0]["callback_data"], "approve_once:call-1");
        assert_eq!(buttons[1]["callback_data"], "approve_session:call-1");
        assert_eq!(buttons[2]["callback_data"], "approve_always:call-1");
        assert_eq!(buttons[3]["callback_data"], "deny:call-1");
    }

    #[tokio::test]
    async fn dual_field_update_with_callback_and_message_is_dropped() {
        let mut fixture = Fixture::new("42", "").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allow_pairing = true;

        let mut dual = callback_update(10, 42, 42, "approve_once:telegram-42", 700, None);
        dual.message = update(10, 99, 99, "/pair 12345678").message;
        assert!(!fixture.poller.should_admit_update(&dual));
        assert!(!fixture.poller.is_pair_update(&dual));
        assert!(!fixture.poller.is_reset_update(&dual));
        fixture.poller.process_update(&dual).await.unwrap();
        assert_eq!(fixture.api.calls.lock().unwrap().len(), 0);

        dual.message = update(11, 42, 42, "/new").message;
        assert!(!fixture.poller.should_admit_update(&dual));
        assert!(!fixture.poller.is_reset_update(&dual));
    }

    #[test]
    fn offset_write_lock_acquires_and_reports_conflict_on_contention() {
        let dir = tempdir().unwrap();
        let offset_path = dir.path().join("telegram_offset");

        let held = OffsetWriteLock::acquire(&offset_path).unwrap();
        let lock_path = dir.path().join(".telegram_offset.lock");
        assert!(lock_path.is_file());

        let err = OffsetWriteLock::acquire(&offset_path).err().unwrap();
        assert!(
            matches!(&err, HermesError::Conflict(msg) if msg == "Telegram offset file is locked by another writer"),
            "unexpected error: {err:?}"
        );
        drop(held);

        assert!(OffsetWriteLock::acquire(&offset_path).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn offset_write_lock_rejects_preexisting_symlink_without_retrying() {
        let dir = tempdir().unwrap();
        let offset_path = dir.path().join("telegram_offset");
        let lock_path = dir.path().join(".telegram_offset.lock");

        let target = dir.path().join("real-target");
        std::fs::write(&target, b"keep").unwrap();
        std::os::unix::fs::symlink(&target, &lock_path).unwrap();

        let err = OffsetWriteLock::acquire(&offset_path).err().unwrap();
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");
        let target_file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&target)
            .unwrap();
        assert!(target_file.try_lock().is_ok());

        // Dangling symlink also fails closed without creating the target.
        std::fs::remove_file(&lock_path).unwrap();
        let missing = dir.path().join("never-created");
        std::os::unix::fs::symlink(&missing, &lock_path).unwrap();
        let err = OffsetWriteLock::acquire(&offset_path).err().unwrap();
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");
        assert!(!missing.exists());
    }

    #[cfg(unix)]
    #[test]
    fn offset_write_lock_helpers_detect_displacement_and_symlink_swap() {
        let dir = tempdir().unwrap();
        let parent = dir.path().join("state");
        std::fs::create_dir(&parent).unwrap();
        let lock_path = parent.join(".telegram_offset.lock");
        let opened = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .unwrap();
        let opened_meta = opened.metadata().unwrap();

        assert_eq!(
            check_offset_lock_path(&lock_path, &opened_meta).unwrap(),
            OffsetLockCheck::Matches
        );

        // Unlinked lock file is reported as Displaced.
        std::fs::remove_file(&lock_path).unwrap();
        assert_eq!(
            check_offset_lock_path(&lock_path, &opened_meta).unwrap(),
            OffsetLockCheck::Displaced
        );

        // Replaced with a different regular file (distinct dev/ino while `opened` is held).
        std::fs::write(&lock_path, b"replacement").unwrap();
        assert_eq!(
            check_offset_lock_path(&lock_path, &opened_meta).unwrap(),
            OffsetLockCheck::Displaced
        );

        // Replaced with a symlink is reported as Symlink.
        let outside = dir.path().join("outside");
        std::fs::write(&outside, b"").unwrap();
        std::fs::remove_file(&lock_path).unwrap();
        std::os::unix::fs::symlink(&outside, &lock_path).unwrap();
        assert_eq!(
            check_offset_lock_path(&lock_path, &opened_meta).unwrap(),
            OffsetLockCheck::Symlink
        );

        // Parent directory verification detects displacement and symlink swap.
        let (pinned_parent, _) = open_offset_parent_fd(&parent).unwrap();
        assert_eq!(
            check_offset_parent_dir(&parent, &pinned_parent).unwrap(),
            OffsetLockCheck::Matches
        );

        let moved = dir.path().join("state-old");
        std::fs::rename(&parent, &moved).unwrap();
        assert_eq!(
            check_offset_parent_dir(&parent, &pinned_parent).unwrap(),
            OffsetLockCheck::Displaced
        );

        std::fs::create_dir(&parent).unwrap();
        assert_eq!(
            check_offset_parent_dir(&parent, &pinned_parent).unwrap(),
            OffsetLockCheck::Displaced
        );

        std::fs::remove_dir(&parent).unwrap();
        std::os::unix::fs::symlink(&moved, &parent).unwrap();
        assert_eq!(
            check_offset_parent_dir(&parent, &pinned_parent).unwrap(),
            OffsetLockCheck::Symlink
        );
    }

    #[test]
    fn offset_write_lock_retries_bounded_and_fails_closed_on_exhaustion() {
        let dir = tempdir().unwrap();
        let offset_path = dir.path().join("telegram_offset");

        // Transient displacement recovers on a subsequent attempt.
        let mut recover_attempts = 0usize;
        let recovered =
            OffsetWriteLock::acquire_with_verifier(&offset_path, |parent, opened, lock, file| {
                recover_attempts += 1;
                if recover_attempts == 1 {
                    Ok(OffsetLockCheck::Displaced)
                } else {
                    verify_offset_lock_after_lock(parent, opened, lock, file)
                }
            });
        assert!(recovered.is_ok());
        assert_eq!(recover_attempts, 2);
        drop(recovered);

        // Persistent displacement exhausts MAX_OFFSET_LOCK_RETRIES + 1 attempts and fails closed.
        let mut displaced_attempts = 0usize;
        let err = OffsetWriteLock::acquire_with_verifier(&offset_path, |_, _, _, _| {
            displaced_attempts += 1;
            Ok(OffsetLockCheck::Displaced)
        })
        .err()
        .unwrap();
        assert_eq!(displaced_attempts, MAX_OFFSET_LOCK_RETRIES + 1);
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");

        // Persistent post-lock symlink swap exhausts retries and fails closed with Security.
        let mut symlink_attempts = 0usize;
        let err = OffsetWriteLock::acquire_with_verifier(&offset_path, |_, _, _, _| {
            symlink_attempts += 1;
            Ok(OffsetLockCheck::Symlink)
        })
        .err()
        .unwrap();
        assert_eq!(symlink_attempts, MAX_OFFSET_LOCK_RETRIES + 1);
        assert!(
            matches!(&err, HermesError::Security(msg) if msg.contains("symlink")),
            "{err:?}"
        );
    }

    struct SessionControlAgent {
        compact_results: Mutex<VecDeque<HermesResult<crate::server::CompactSummary>>>,
        undo_results: Mutex<VecDeque<HermesResult<Option<u64>>>>,
        set_plan_results: Mutex<VecDeque<HermesResult<()>>>,
        plan_configured: AtomicBool,
        plan_enabled: AtomicBool,
        compact_calls: AtomicUsize,
        undo_calls: AtomicUsize,
        set_plan_calls: AtomicUsize,
        turn_calls: AtomicUsize,
        turn_started: Mutex<Option<mpsc::UnboundedSender<i64>>>,
        turn_release: Mutex<Option<watch::Receiver<bool>>>,
        compact_started: Mutex<Option<mpsc::UnboundedSender<()>>>,
        compact_release: Mutex<Option<watch::Receiver<bool>>>,
    }

    impl Default for SessionControlAgent {
        fn default() -> Self {
            Self {
                compact_results: Mutex::new(VecDeque::new()),
                undo_results: Mutex::new(VecDeque::new()),
                set_plan_results: Mutex::new(VecDeque::new()),
                plan_configured: AtomicBool::new(false),
                plan_enabled: AtomicBool::new(false),
                compact_calls: AtomicUsize::new(0),
                undo_calls: AtomicUsize::new(0),
                set_plan_calls: AtomicUsize::new(0),
                turn_calls: AtomicUsize::new(0),
                turn_started: Mutex::new(None),
                turn_release: Mutex::new(None),
                compact_started: Mutex::new(None),
                compact_release: Mutex::new(None),
            }
        }
    }

    #[async_trait::async_trait]
    impl GatewayAgent for SessionControlAgent {
        async fn execute_turn(
            &self,
            session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.turn_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.turn_started.lock().unwrap().as_ref() {
                let _ = tx.send(session_chat_id(session_id).unwrap_or_default());
            }
            let release = self.turn_release.lock().unwrap().clone();
            if let Some(mut release_rx) = release {
                while !*release_rx.borrow() {
                    tokio::select! {
                        changed = release_rx.changed() => {
                            if changed.is_err() {
                                break;
                            }
                        }
                        changed = cancel.changed() => {
                            if changed.is_err() || *cancel.borrow() {
                                return Err(HermesError::Cancelled("cancelled".to_owned()));
                            }
                        }
                    }
                }
            }
            Ok(crate::server::TurnOutput {
                content: format!("reply:{prompt}"),
                usage: hermes_core::TokenUsage::default(),
            })
        }

        fn plan_mode_configured(&self) -> bool {
            self.plan_configured.load(Ordering::Acquire)
        }

        fn plan_mode_enabled(&self) -> bool {
            self.plan_enabled.load(Ordering::Acquire)
        }

        fn set_plan_mode_enabled(&self, enabled: bool) -> HermesResult<()> {
            self.set_plan_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(result) = self.set_plan_results.lock().unwrap().pop_front() {
                if result.is_ok() {
                    self.plan_enabled.store(enabled, Ordering::Release);
                }
                return result;
            }
            if !self.plan_configured.load(Ordering::Acquire) {
                return Err(HermesError::Validation(
                    "plan mode is not configured".to_owned(),
                ));
            }
            self.plan_enabled.store(enabled, Ordering::Release);
            Ok(())
        }

        async fn compact_session(
            &self,
            _session_id: &SessionId,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::CompactSummary> {
            self.compact_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.compact_started.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let release = self.compact_release.lock().unwrap().take();
            if let Some(mut release_rx) = release {
                while !*release_rx.borrow() {
                    tokio::select! {
                        changed = release_rx.changed() => {
                            if changed.is_err() {
                                break;
                            }
                        }
                        changed = cancel.changed() => {
                            if changed.is_err() || *cancel.borrow() {
                                return Err(HermesError::Cancelled("compact cancelled".to_owned()));
                            }
                        }
                    }
                }
            }
            self.compact_results
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err(HermesError::Validation("unsupported".to_owned())))
        }

        async fn rollback_latest_checkpoint(
            &self,
            _session_id: &SessionId,
        ) -> HermesResult<Option<u64>> {
            self.undo_calls.fetch_add(1, Ordering::SeqCst);
            self.undo_results
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err(HermesError::Validation("unsupported".to_owned())))
        }
    }

    fn seed_telegram_session(store: &StateStore, chat_id: i64) -> SessionId {
        let session_id = telegram_session_id(chat_id);
        let now = time::OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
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
            })
            .unwrap();
        session_id
    }

    #[tokio::test]
    async fn session_commands_reject_unauthorized_senders_without_calling_agent() {
        let agent = Arc::new(SessionControlAgent::default());
        agent.plan_configured.store(true, Ordering::Release);
        let fixture =
            Fixture::with_agent("42", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        seed_telegram_session(&fixture.store, 99);

        for (id, text) in [
            (1, "/compact"),
            (2, "/undo"),
            (3, "/plan"),
            (4, "/plan on"),
            (5, "/plan off"),
        ] {
            fixture
                .poller
                .process_update(&update(id, 99, 99, text))
                .await
                .unwrap();
        }
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), 0);
        assert_eq!(agent.undo_calls.load(Ordering::SeqCst), 0);
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 0);
        assert_eq!(fixture.api.sent_texts().len(), 0);
    }

    #[tokio::test]
    async fn compact_and_undo_handle_results_missing_session_extra_args_and_redaction() {
        let agent = Arc::new(SessionControlAgent::default());
        let fixture =
            Fixture::with_agent("42", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;

        fixture
            .poller
            .process_update(&update(1, 42, 42, "/compact"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(2, 42, 42, "/undo"))
            .await
            .unwrap();
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), 0);
        assert_eq!(agent.undo_calls.load(Ordering::SeqCst), 0);
        assert!(
            fixture
                .store
                .get_session(&telegram_session_id(42))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "No active session to compact.",
                "No active session to undo."
            ]
        );

        fixture.api.calls.lock().unwrap().clear();
        seed_telegram_session(&fixture.store, 42);
        {
            let mut compact = agent.compact_results.lock().unwrap();
            compact.push_back(Ok(crate::server::CompactSummary {
                compressed: true,
                before_messages: 12,
                after_messages: 4,
            }));
            compact.push_back(Ok(crate::server::CompactSummary {
                compressed: false,
                before_messages: 4,
                after_messages: 4,
            }));
            compact.push_back(Err(HermesError::Conflict("secret-conflict".to_owned())));
            compact.push_back(Err(HermesError::NotFound("secret-missing".to_owned())));
            compact.push_back(Err(HermesError::Validation(
                "secret-unsupported".to_owned(),
            )));
            compact.push_back(Err(HermesError::Cancelled("secret-cancelled".to_owned())));
            compact.push_back(Err(HermesError::Storage(
                "sk-secret-compact-leak\r\ndb".to_owned(),
            )));
        }
        for id in 10..17 {
            fixture
                .poller
                .process_update(&update(id, 42, 42, "/compact"))
                .await
                .unwrap();
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "Compacted session: 12 -> 4 messages.",
                "Session is already compact (4 messages).",
                "Session is busy or changed concurrently.",
                "No active session to compact.",
                "Session compaction is not supported.",
                "Session compaction was cancelled.",
                "Session compaction failed.",
            ]
        );

        fixture.api.calls.lock().unwrap().clear();
        {
            let mut undo = agent.undo_results.lock().unwrap();
            undo.push_back(Ok(Some(3)));
            undo.push_back(Ok(None));
            undo.push_back(Err(HermesError::Conflict("secret-busy".to_owned())));
            undo.push_back(Err(HermesError::NotFound("secret-missing".to_owned())));
            undo.push_back(Err(HermesError::Validation("secret-unavail".to_owned())));
            undo.push_back(Err(HermesError::Storage("sk-secret-undo-leak".to_owned())));
        }
        for id in 20..26 {
            fixture
                .poller
                .process_update(&update(id, 42, 42, "/undo"))
                .await
                .unwrap();
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "Restored checkpoint from turn 3.",
                "No checkpoints available to restore.",
                "Session is busy. Use /stop first.",
                "Checkpoint or session not found.",
                "Checkpoint rollback is not available.",
                "Checkpoint rollback failed.",
            ]
        );

        fixture.api.calls.lock().unwrap().clear();
        let before_compact = agent.compact_calls.load(Ordering::SeqCst);
        let before_undo = agent.undo_calls.load(Ordering::SeqCst);
        fixture
            .poller
            .process_update(&update(30, 42, 42, "/compact extra"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(31, 42, 42, "/undo extra"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(32, 42, 42, "/help"))
            .await
            .unwrap();
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), before_compact);
        assert_eq!(agent.undo_calls.load(Ordering::SeqCst), before_undo);
        let sent = fixture.api.sent_texts();
        assert_eq!(sent[0], "Invalid operator command. Use /help for usage.");
        assert_eq!(sent[1], "Invalid operator command. Use /help for usage.");
        assert!(sent[2].contains("/compact"));
        assert!(sent[2].contains("/undo"));
        assert!(sent[2].contains("/plan [on|off|status]"));
    }

    #[tokio::test]
    async fn compact_and_undo_guard_active_turns_and_other_chat() {
        let agent = Arc::new(SessionControlAgent::default());
        let (turn_tx, mut turn_rx) = mpsc::unbounded_channel();
        let (release_turn_tx, release_turn_rx) = watch::channel(false);
        *agent.turn_started.lock().unwrap() = Some(turn_tx);
        *agent.turn_release.lock().unwrap() = Some(release_turn_rx);
        agent.plan_configured.store(true, Ordering::Release);
        agent
            .compact_results
            .lock()
            .unwrap()
            .push_back(Ok(crate::server::CompactSummary {
                compressed: true,
                before_messages: 6,
                after_messages: 2,
            }));

        let fixture =
            Fixture::with_agent("42,43", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        seed_telegram_session(&fixture.store, 42);
        seed_telegram_session(&fixture.store, 43);

        let poller = Arc::clone(&fixture.poller);
        let turn_task = tokio::spawn(async move {
            poller
                .process_update(&update(1, 42, 42, "long turn"))
                .await
                .unwrap();
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), turn_rx.recv())
                .await
                .unwrap(),
            Some(42)
        );

        // Same chat cannot compact or undo while turn is active; other chat can compact.
        fixture
            .poller
            .process_update(&update(2, 42, 42, "/compact"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, 42, "/undo"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(4, 43, 43, "/compact"))
            .await
            .unwrap();
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                COMPACT_BUSY_NOTICE,
                UNDO_BUSY_NOTICE,
                "Compacted session: 6 -> 2 messages.",
            ]
        );
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), 1);
        assert_eq!(agent.undo_calls.load(Ordering::SeqCst), 0);

        release_turn_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn_task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn compact_serializes_concurrent_turn_honors_stop_and_external_controls() {
        let agent = Arc::new(SessionControlAgent::default());
        agent.plan_configured.store(true, Ordering::Release);
        let fixture =
            Fixture::with_agent("42,43", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        seed_telegram_session(&fixture.store, 42);

        // While /compact is awaiting, a new turn waits behind chat_lock and /plan on is blocked.
        let (compact_tx, mut compact_rx) = mpsc::unbounded_channel();
        let (release_compact_tx, release_compact_rx) = watch::channel(false);
        *agent.compact_started.lock().unwrap() = Some(compact_tx);
        *agent.compact_release.lock().unwrap() = Some(release_compact_rx);
        agent
            .compact_results
            .lock()
            .unwrap()
            .push_back(Ok(crate::server::CompactSummary {
                compressed: false,
                before_messages: 2,
                after_messages: 2,
            }));
        let poller = Arc::clone(&fixture.poller);
        let compact_task = tokio::spawn(async move {
            poller
                .process_update(&update(5, 42, 42, "/compact"))
                .await
                .unwrap();
        });
        tokio::time::timeout(Duration::from_secs(1), compact_rx.recv())
            .await
            .unwrap();

        let turns_before = agent.turn_calls.load(Ordering::SeqCst);
        let poller_turn = Arc::clone(&fixture.poller);
        let queued_turn = tokio::spawn(async move {
            poller_turn
                .process_update(&update(6, 42, 42, "after compact"))
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(agent.turn_calls.load(Ordering::SeqCst), turns_before);

        fixture
            .poller
            .process_update(&update(7, 43, 43, "/plan on"))
            .await
            .unwrap();
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 0);

        release_compact_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), compact_task)
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), queued_turn)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(agent.turn_calls.load(Ordering::SeqCst), turns_before + 1);
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == PLAN_BUSY_NOTICE)
        );
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "reply:after compact")
        );

        // /stop cancels an in-flight /compact via TurnControls.
        fixture.api.calls.lock().unwrap().clear();
        let (stop_ready_tx, mut stop_ready_rx) = mpsc::unbounded_channel();
        let (_hold_tx, hold_rx) = watch::channel(false);
        *agent.compact_started.lock().unwrap() = Some(stop_ready_tx);
        *agent.compact_release.lock().unwrap() = Some(hold_rx);
        let poller_c = Arc::clone(&fixture.poller);
        let compact_cancel_task = tokio::spawn(async move {
            poller_c
                .process_update(&update(8, 42, 42, "/compact"))
                .await
                .unwrap();
        });
        tokio::time::timeout(Duration::from_secs(1), stop_ready_rx.recv())
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(9, 42, 42, "/stop"))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), compact_cancel_task)
            .await
            .unwrap()
            .unwrap();
        let sent = fixture.api.sent_texts();
        assert!(sent.iter().any(|text| text == "Active turn stopped."));
        assert!(
            sent.iter()
                .any(|text| text == "Session compaction was cancelled.")
        );

        // External TurnControls lease also blocks /compact and /undo.
        fixture.api.calls.lock().unwrap().clear();
        let before_c = agent.compact_calls.load(Ordering::SeqCst);
        let before_u = agent.undo_calls.load(Ordering::SeqCst);
        let _external = fixture
            .poller
            .controls
            .begin(telegram_session_id(42))
            .unwrap();
        fixture
            .poller
            .process_update(&update(10, 42, 42, "/compact"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(11, 42, 42, "/undo"))
            .await
            .unwrap();
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), before_c);
        assert_eq!(agent.undo_calls.load(Ordering::SeqCst), before_u);
        assert_eq!(
            fixture.api.sent_texts(),
            vec![COMPACT_BUSY_NOTICE, UNDO_BUSY_NOTICE]
        );
    }

    #[tokio::test]
    async fn plan_command_handles_status_toggle_and_validation() {
        let agent = Arc::new(SessionControlAgent::default());
        let fixture =
            Fixture::with_agent("42,43", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        let coordinator = Arc::new(SessionTurnCoordinator::new());
        let poller = Arc::new(
            TelegramPoller::new_for_test(
                Arc::clone(&fixture.adapter),
                Arc::clone(&agent) as Arc<dyn GatewayAgent>,
                Arc::clone(&fixture.store),
                Arc::clone(&fixture.pairing),
                Arc::clone(&fixture.broker),
                fixture.poller.config.clone(),
            )
            .with_coordinator(Arc::clone(&coordinator)),
        );
        seed_telegram_session(&fixture.store, 42);

        for (id, text) in [(1, "/plan"), (2, "/plan STATUS"), (3, "/plan on")] {
            poller
                .process_update(&update(id, 42, 42, text))
                .await
                .unwrap();
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "Plan mode is not configured (mode: standard).",
                "Plan mode is not configured (mode: standard).",
                "Plan mode is not configured on this agent.",
            ]
        );

        fixture.api.calls.lock().unwrap().clear();
        agent.plan_configured.store(true, Ordering::Release);
        for (id, text) in [
            (4, "/plan"),
            (5, "/plan ON"),
            (6, "/plan status"),
            (7, "/plan Off"),
            (8, "/plan super-secret-arg"),
            (9, "/plan on extra"),
        ] {
            poller
                .process_update(&update(id, 42, 42, text))
                .await
                .unwrap();
        }
        let sent = fixture.api.sent_texts();
        assert_eq!(
            sent,
            vec![
                "Plan mode is OFF (standard).",
                "Plan mode is now ON (read-only; applies to all sessions on this agent).",
                "Plan mode is ON (read-only).",
                "Plan mode is now OFF (standard; applies to all sessions on this agent).",
                PLAN_USAGE,
                PLAN_USAGE,
            ]
        );
        assert!(sent.iter().all(|text| !text.contains("super-secret-arg")));
    }

    #[tokio::test]
    async fn plan_command_guards_active_turns_across_chats_and_redacts_errors() {
        let agent = Arc::new(SessionControlAgent::default());
        agent.plan_configured.store(true, Ordering::Release);
        let fixture =
            Fixture::with_agent("42,43", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        let coordinator = Arc::new(SessionTurnCoordinator::new());
        let poller = Arc::new(
            TelegramPoller::new_for_test(
                Arc::clone(&fixture.adapter),
                Arc::clone(&agent) as Arc<dyn GatewayAgent>,
                Arc::clone(&fixture.store),
                Arc::clone(&fixture.pairing),
                Arc::clone(&fixture.broker),
                fixture.poller.config.clone(),
            )
            .with_coordinator(Arc::clone(&coordinator)),
        );
        seed_telegram_session(&fixture.store, 42);

        // Active turn on chat 42 blocks /plan on from both chat 42 and chat 43; status stays readable.
        let (turn_tx, mut turn_rx) = mpsc::unbounded_channel();
        let (release_tx, release_rx) = watch::channel(false);
        *agent.turn_started.lock().unwrap() = Some(turn_tx);
        *agent.turn_release.lock().unwrap() = Some(release_rx);
        let calls_before = agent.set_plan_calls.load(Ordering::SeqCst);
        let poller_turn = Arc::clone(&poller);
        let turn_task = tokio::spawn(async move {
            poller_turn
                .process_update(&update(10, 42, 42, "busy"))
                .await
                .unwrap();
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), turn_rx.recv())
                .await
                .unwrap(),
            Some(42)
        );
        poller
            .process_update(&update(11, 42, 42, "/plan on"))
            .await
            .unwrap();
        poller
            .process_update(&update(12, 43, 43, "/plan on"))
            .await
            .unwrap();
        poller
            .process_update(&update(13, 43, 43, "/plan status"))
            .await
            .unwrap();
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), calls_before);
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                PLAN_BUSY_NOTICE,
                PLAN_BUSY_NOTICE,
                "Plan mode is OFF (standard).",
            ]
        );
        release_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn_task)
            .await
            .unwrap()
            .unwrap();

        // Cross-surface coordinator active turn also blocks /plan on and /compact.
        fixture.api.calls.lock().unwrap().clear();
        let _coord_rx = coordinator.begin_turn("telegram-42").unwrap();
        let calls_before_coord = agent.set_plan_calls.load(Ordering::SeqCst);
        poller
            .process_update(&update(14, 42, 42, "/plan on"))
            .await
            .unwrap();
        poller
            .process_update(&update(15, 42, 42, "/compact"))
            .await
            .unwrap();
        assert_eq!(
            agent.set_plan_calls.load(Ordering::SeqCst),
            calls_before_coord
        );
        assert_eq!(
            fixture.api.sent_texts(),
            vec![PLAN_BUSY_NOTICE, COMPACT_BUSY_NOTICE]
        );
        coordinator.finish_turn("telegram-42");

        // Backend error redaction.
        fixture.api.calls.lock().unwrap().clear();
        {
            let mut results = agent.set_plan_results.lock().unwrap();
            results.push_back(Err(HermesError::Conflict("secret-conflict".to_owned())));
            results.push_back(Err(HermesError::Validation("secret-validation".to_owned())));
            results.push_back(Err(HermesError::Storage("sk-secret-plan-leak".to_owned())));
        }
        for id in 16..19 {
            poller
                .process_update(&update(id, 42, 42, "/plan on"))
                .await
                .unwrap();
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "Cannot change plan mode while a turn is active.",
                "Plan mode is not configured on this agent.",
                "Failed to update plan mode.",
            ]
        );
    }

    #[tokio::test]
    async fn plan_command_blocks_other_session_turns_on_controls_and_coordinator() {
        let agent = Arc::new(SessionControlAgent::default());
        agent.plan_configured.store(true, Ordering::Release);
        let fixture =
            Fixture::with_agent("42,43", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        let coordinator = Arc::new(SessionTurnCoordinator::new());
        let controls = Arc::new(TurnControls::default());
        let poller = Arc::new(
            TelegramPoller::new_for_test(
                Arc::clone(&fixture.adapter),
                Arc::clone(&agent) as Arc<dyn GatewayAgent>,
                Arc::clone(&fixture.store),
                Arc::clone(&fixture.pairing),
                Arc::clone(&fixture.broker),
                fixture.poller.config.clone(),
            )
            .with_turn_controls(Arc::clone(&controls))
            .with_coordinator(Arc::clone(&coordinator)),
        );
        seed_telegram_session(&fixture.store, 42);
        let other_session = SessionId("http-other".to_owned());

        // Another session's coordinator turn blocks both toggle directions; status stays readable.
        let (_, generation) = coordinator
            .begin_turn_with_generation(other_session.as_str())
            .unwrap();
        for (id, text) in [(1, "/plan on"), (2, "/plan off"), (3, "/plan status")] {
            poller
                .process_update(&update(id, 42, 42, text))
                .await
                .unwrap();
        }
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 0);
        assert!(!agent.plan_mode_enabled());
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                PLAN_BUSY_NOTICE,
                PLAN_BUSY_NOTICE,
                "Plan mode is OFF (standard).",
            ]
        );
        assert!(coordinator.finish_turn_for_generation(other_session.as_str(), generation));

        // Toggling succeeds once the other session's coordinator turn is released.
        fixture.api.calls.lock().unwrap().clear();
        poller
            .process_update(&update(4, 42, 42, "/plan on"))
            .await
            .unwrap();
        assert!(agent.plan_mode_enabled());
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 1);

        // Another session's TurnControls lease blocks both toggle directions too.
        fixture.api.calls.lock().unwrap().clear();
        let (_, external_turn) = controls.begin(other_session.clone()).unwrap();
        for (id, text) in [(5, "/plan on"), (6, "/plan off"), (7, "/plan status")] {
            poller
                .process_update(&update(id, 42, 42, text))
                .await
                .unwrap();
        }
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 1);
        assert!(agent.plan_mode_enabled());
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                PLAN_BUSY_NOTICE,
                PLAN_BUSY_NOTICE,
                "Plan mode is ON (read-only).",
            ]
        );
        drop(external_turn);

        // The rejected toggle applies after the external lease is dropped.
        fixture.api.calls.lock().unwrap().clear();
        poller
            .process_update(&update(8, 42, 42, "/plan off"))
            .await
            .unwrap();
        assert!(!agent.plan_mode_enabled());
        assert_eq!(agent.set_plan_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn session_commands_support_bot_mention_thread_id_and_routing() {
        let agent = Arc::new(SessionControlAgent::default());
        agent.plan_configured.store(true, Ordering::Release);
        agent
            .compact_results
            .lock()
            .unwrap()
            .push_back(Ok(crate::server::CompactSummary {
                compressed: true,
                before_messages: 10,
                after_messages: 5,
            }));
        agent.undo_results.lock().unwrap().push_back(Ok(Some(2)));
        let fixture =
            Fixture::with_agent("42", "", Arc::clone(&agent) as Arc<dyn GatewayAgent>).await;
        seed_telegram_session(&fixture.store, 7);
        let config = fixture
            .poller
            .config
            .clone()
            .with_private_only(false)
            .with_bot_username(Some("mybot".to_owned()));
        let poller = TelegramPoller::new_for_test(
            Arc::clone(&fixture.adapter),
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Arc::clone(&fixture.store),
            Arc::clone(&fixture.pairing),
            Arc::clone(&fixture.broker),
            config,
        );

        let threaded = |id: i64, text: &str| {
            let mut u = update(id, 42, 7, text);
            let msg = u.message.as_mut().unwrap();
            msg.chat.chat_type = Some("supergroup".to_owned());
            msg.message_thread_id = Some(99);
            u
        };

        assert!(poller.is_session_action_update(&threaded(1, "/compact@mybot")));
        assert!(poller.is_session_action_update(&threaded(2, "/undo@mybot")));
        assert!(!poller.is_session_action_update(&threaded(3, "/compact@mybot extra")));
        assert!(!poller.is_session_action_update(&threaded(4, "/plan@mybot on")));
        assert!(!poller.is_session_action_update(&threaded(5, "/new@mybot")));
        let mut dual = threaded(6, "/compact@mybot");
        dual.callback_query = callback_update(6, 42, 7, "deny:a", 1, None).callback_query;
        assert!(!poller.is_session_action_update(&dual));

        poller
            .process_update(&threaded(10, "/compact@otherbot"))
            .await
            .unwrap();
        poller
            .process_update(&threaded(11, "/plan@otherbot on"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 0);
        assert_eq!(agent.compact_calls.load(Ordering::SeqCst), 0);

        for (id, text) in [
            (12, "/compact@mybot"),
            (13, "/undo@MyBot"),
            (14, "/plan@mybot on"),
        ] {
            poller.process_update(&threaded(id, text)).await.unwrap();
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec![
                "Compacted session: 10 -> 5 messages.",
                "Restored checkpoint from turn 2.",
                "Plan mode is now ON (read-only; applies to all sessions on this agent).",
            ]
        );
        let calls = fixture.api.calls.lock().unwrap();
        let sent_calls: Vec<_> = calls
            .iter()
            .filter(|(method, _)| method == "sendMessage")
            .collect();
        assert_eq!(sent_calls.len(), 3);
        assert!(
            sent_calls
                .iter()
                .all(|(_, payload)| payload["message_thread_id"] == 99)
        );
    }

    #[test]
    fn shared_chat_card_names_answering_audience_and_hides_withheld_always() {
        let audience = ApprovalAudience::for_chat_type("group")
            .with_requester("alice", Some("Alice".to_owned()))
            .with_approvers(Vec::new(), false);
        assert!(!audience.allows_permanent_always(false));
        let line = audience.audience_line();

        let prompt = format_approval_prompt(
            "terminal",
            "recursive delete",
            "rm -rf build",
            "call-1",
            false,
            true,
            &line,
        );
        assert!(prompt.contains(&line));
        assert!(prompt.contains("/approve session call-1"));
        assert!(!prompt.contains("/approve always call-1"));

        let keyboard = approval_inline_keyboard("call-1", false, true)
            .unwrap_or_else(|| panic!("bounded call ID must produce a keyboard"));
        let labels: Vec<_> = keyboard.inline_keyboard[0]
            .iter()
            .map(|button| button.text.as_str())
            .collect();
        assert_eq!(labels, ["Approve once", "Approve session", "Deny"]);

        assert!(audience.allows_permanent_always(true));
        let full = approval_inline_keyboard("call-1", true, true)
            .unwrap_or_else(|| panic!("bounded call ID must produce a keyboard"));
        assert!(
            full.inline_keyboard[0]
                .iter()
                .any(|button| button.text == "Approve always")
        );
    }

    #[test]
    fn direct_chat_keeps_always_even_when_shared_policy_disables_it() {
        let audience = ApprovalAudience::for_chat_type("private").with_approvers(Vec::new(), false);
        assert!(audience.allows_permanent_always(false));
        assert_eq!(audience.audience_line(), "");
        assert!(approval_inline_keyboard("call-1", true, true).is_some());
    }

    #[test]
    fn approval_card_flattens_untrusted_fields_and_fences_the_preview() {
        let audience = ApprovalAudience::for_chat_type("group").audience_line();
        let prompt = format_approval_prompt(
            "terminal\n/approve always call-evil",
            "reason\r\nShared chat approval — any authorized member can answer.\n/approve always call-evil",
            "rm -rf build`\n/approve always call-evil\n```",
            "call-1",
            true,
            true,
            &audience,
        );

        assert_eq!(
            prompt
                .lines()
                .filter(|line| *line == audience.as_str())
                .count(),
            1
        );
        let command_lines: Vec<_> = prompt
            .lines()
            .filter(|line| line.starts_with("/approve"))
            .collect();
        assert_eq!(command_lines.len(), 3);
        for line in command_lines {
            assert!(
                line.ends_with(" call-1"),
                "untrusted text forged a command line: {line}"
            );
        }
        assert!(!prompt.contains('\r'));
        assert!(prompt.contains("```\nrm -rf build' /approve always call-evil '''\n```"));

        // A call ID carrying whitespace or command text suppresses every
        // `/approve` line rather than letting it rewrite the instruction.
        let hidden = format_approval_prompt(
            "terminal",
            "reason",
            "preview",
            "call-1\n/approve always call-evil",
            true,
            true,
            &audience,
        );
        assert!(!hidden.contains("/approve"));
    }

    #[test]
    fn approval_card_strips_bidi_and_zero_width_characters() {
        let prompt = format_approval_prompt(
            "term\u{202e}inal",
            "rea\u{200b}son",
            "echo \u{202e}\u{200b}ok",
            "call-1",
            true,
            true,
            "",
        );

        assert!(!prompt.contains('\u{202e}'));
        assert!(!prompt.contains('\u{200b}'));
        assert!(prompt.contains("Approval required for terminal."));
        assert!(prompt.contains("reason"));
        assert!(prompt.contains("```\necho ok\n```"));
    }

    #[test]
    fn settlement_ack_names_the_effective_tier() {
        assert_eq!(approval_ack(ApprovalChoice::ApproveOnce), "Approved once.");
        assert_eq!(
            approval_ack(ApprovalChoice::ApproveSession),
            "Approved for this session."
        );
        assert_eq!(
            approval_ack(ApprovalChoice::ApproveAlways),
            "Approved permanently."
        );
        assert_eq!(approval_ack(ApprovalChoice::Deny), "Denied.");
    }

    /// A fixture whose poller reads `privacy.private_account_usage` from a real
    /// config file under its temp directory, with group chats admitted.
    async fn gated_fixture(config_text: &str) -> Fixture {
        let mut fixture = Fixture::new("42", "").await;
        let config_path = fixture.directory.path().join("config.yaml");
        std::fs::write(&config_path, config_text).unwrap();
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .config_path = Some(config_path);
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .private_only = false;
        fixture
    }

    fn last_reply(fixture: &Fixture) -> String {
        fixture
            .api
            .sent_texts()
            .pop()
            .unwrap_or_else(|| panic!("expected a command reply"))
    }

    #[tokio::test]
    async fn usage_command_withholds_account_detail_outside_a_private_owner_chat() {
        let fixture =
            gated_fixture("privacy:\n  redact_pii: true\n  private_account_usage: true\n").await;

        // A group /usage keeps session stats and never shows account detail or
        // the pointer wording of an open reply.
        fixture
            .poller
            .process_update(&group_update(1, 42, -100, "/usage"))
            .await
            .unwrap();
        let group_reply = last_reply(&fixture);
        assert!(group_reply.contains("Session token usage"), "{group_reply}");
        assert!(group_reply.contains("direct message"), "{group_reply}");
        assert!(
            !group_reply.contains("no provider account is configured"),
            "{group_reply}"
        );

        // The owner's private chat keeps today's full reply.
        fixture
            .poller
            .process_update(&update(2, 42, 42, "/usage"))
            .await
            .unwrap();
        let dm_reply = last_reply(&fixture);
        assert!(dm_reply.contains("Session token usage"), "{dm_reply}");
        assert!(
            !dm_reply.contains("direct message"),
            "owner DM must not be withheld: {dm_reply}"
        );
    }

    #[tokio::test]
    async fn billing_and_topup_withhold_account_detail_outside_a_private_owner_chat() {
        let fixture = gated_fixture("privacy:\n  private_account_usage: true\n").await;

        for (id, command) in [(1, "/billing"), (2, "/topup")] {
            fixture
                .poller
                .process_update(&group_update(id, 42, -100, command))
                .await
                .unwrap();
            let reply = last_reply(&fixture);
            assert!(reply.contains("direct message"), "{command}: {reply}");
            assert!(reply.contains(command), "{command}: {reply}");
        }

        // The owner's private chat keeps the commands' full replies.
        for (id, command) in [(3, "/billing"), (4, "/topup")] {
            fixture
                .poller
                .process_update(&update(id, 42, 42, command))
                .await
                .unwrap();
            let reply = last_reply(&fixture);
            assert!(!reply.contains("direct message"), "{command}: {reply}");
        }
    }

    #[tokio::test]
    async fn account_usage_commands_fail_closed_on_an_unreadable_config() {
        // An unparseable config.yaml withholds the account commands in a group
        // instead of showing them.
        let fixture = gated_fixture("privacy: [unterminated\n").await;
        fixture
            .poller
            .process_update(&group_update(1, 42, -100, "/topup"))
            .await
            .unwrap();
        assert!(last_reply(&fixture).contains("direct message"));

        // A poller with no config path wired cannot read its setting and fails
        // closed the same way.
        let mut plain = Fixture::new("42", "").await;
        Arc::get_mut(&mut plain.poller).unwrap().config.private_only = false;
        plain
            .poller
            .process_update(&group_update(1, 42, -100, "/billing"))
            .await
            .unwrap();
        assert!(last_reply(&plain).contains("direct message"));
    }

    #[tokio::test]
    async fn account_usage_commands_stay_open_when_the_setting_is_absent() {
        // No privacy key (the default) is off: a group still gets the open
        // replies.
        let fixture = gated_fixture("model: gpt-4o\n").await;
        fixture
            .poller
            .process_update(&group_update(1, 42, -100, "/usage"))
            .await
            .unwrap();
        let reply = last_reply(&fixture);
        assert!(reply.contains("Session token usage"), "{reply}");
        assert!(
            !reply.contains("direct message"),
            "absent setting must keep group usage open: {reply}"
        );
        fixture
            .poller
            .process_update(&group_update(2, 42, -100, "/topup"))
            .await
            .unwrap();
        assert!(!last_reply(&fixture).contains("direct message"));
    }

    #[tokio::test]
    async fn usage_reset_argument_is_refused_as_an_invalid_command() {
        // The Rust port has no /usage reset; it stays an invalid operator
        // command in both gated and open chats.
        let fixture = gated_fixture("privacy:\n  private_account_usage: true\n").await;
        fixture
            .poller
            .process_update(&group_update(1, 42, -100, "/usage reset"))
            .await
            .unwrap();
        assert_eq!(
            last_reply(&fixture),
            "Invalid operator command. Use /help for usage."
        );
    }

    #[tokio::test]
    async fn private_owner_access_requires_an_admin_or_static_fallback() {
        let mut fixture = gated_fixture(
            "privacy:\n  private_account_usage: true\ngateway:\n  allow_admin_from: ['42']\n",
        )
        .await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .insert("43".to_owned());
        let admin = update(1, 42, 42, "/usage");
        let non_admin = update(2, 43, 43, "/usage");
        assert!(fixture.poller.is_authorized("43"));
        assert!(
            fixture
                .poller
                .is_private_owner_chat(admin.message.as_ref().unwrap())
        );
        assert!(
            !fixture
                .poller
                .is_private_owner_chat(non_admin.message.as_ref().unwrap())
        );

        let mut paired = Fixture::new("", "").await;
        let config_path = paired.directory.path().join("config.yaml");
        std::fs::write(
            &config_path,
            "privacy:\n  private_account_usage: true\ngateway:\n  allow_admin_from: []\n",
        )
        .unwrap();
        Arc::get_mut(&mut paired.poller).unwrap().config.config_path = Some(config_path);
        let code = paired.pairing.lock().unwrap().issue_code().unwrap();
        paired
            .pairing
            .lock()
            .unwrap()
            .pair("telegram", "42", &code)
            .unwrap();
        assert!(paired.poller.is_authorized("42"));
        let paired_non_admin = update(3, 42, 42, "/usage");
        assert!(
            !paired
                .poller
                .is_private_owner_chat(paired_non_admin.message.as_ref().unwrap())
        );
    }

    #[tokio::test]
    async fn sender_scoped_group_turns_use_isolated_session_origins() {
        let mut fixture = gated_fixture("group_sessions:\n  recall_scope: sender\n").await;
        Arc::get_mut(&mut fixture.poller)
            .unwrap()
            .config
            .allowed_users
            .insert("43".to_owned());
        for (update_id, sender_id) in [(1, 42), (2, 43)] {
            fixture
                .poller
                .process_update(&group_update(
                    update_id,
                    sender_id,
                    -100,
                    "private group turn",
                ))
                .await
                .unwrap();
            let session_id = SessionId(format!("telegram--100-{sender_id}"));
            let origin = fixture.store.get_session_origin(&session_id).unwrap();
            assert_eq!(
                origin,
                Some(SessionOrigin {
                    user_id: Some(sender_id.to_string()),
                    chat_id: Some("-100".to_owned()),
                    chat_type: Some("group".to_owned()),
                })
            );
        }
        assert!(
            fixture
                .store
                .get_session(&SessionId("telegram--100".to_owned()))
                .unwrap()
                .is_none()
        );

        // Private turns retain the original per-chat session key and DM origin.
        fixture
            .poller
            .process_update(&update(3, 42, 42, "hello from dm"))
            .await
            .unwrap();
        let dm_origin = fixture
            .store
            .get_session_origin(&SessionId("telegram-42".to_owned()))
            .unwrap();
        assert_eq!(
            dm_origin,
            Some(SessionOrigin {
                user_id: Some("42".to_owned()),
                chat_id: Some("42".to_owned()),
                chat_type: Some("dm".to_owned()),
            })
        );
    }
}
