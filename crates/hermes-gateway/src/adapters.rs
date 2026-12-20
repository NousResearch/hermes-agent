#![forbid(unsafe_code)]

//! Chat-platform adapters and webhook signature verification.
//!
//! Every outbound adapter validates its destination URL through
//! [`SsrfPolicy::validate_url`] before use.  The built-in HTTP clients also
//! disable redirects so an approved public URL cannot redirect a request into a
//! private address.  Inbound senders are authorized against a per-platform
//! [`PairingGate`] before their messages are admitted.
//!
//! Webhook HMAC helpers use the Hermes Security constant-time comparator
//! ([`Redactor::constant_time_eq`]) so signature comparisons do not leak timing
//! information.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{
    OutboundSafetyPolicy, PairingGate, Redactor, SsrfPolicy, is_sensitive_home_credential_path,
};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use time::OffsetDateTime;
use tokio::sync::Semaphore;
use zeroize::Zeroizing;

use crate::media_upload::{
    MultipartBody, MultipartField, OutboundMediaGuard, PreparedOutboundUpload,
    encode_telegram_multipart, prepare_telegram_outbound_upload, truncate_telegram_caption,
};
use crate::stream::PrefixStableStreamer;
use crate::telegram_media::{
    MAX_TELEGRAM_MEDIA_BYTES, MAX_TELEGRAM_MEDIA_ID_LEN, TelegramFileDownloadUrl,
    TelegramInboundMediaRef, extract_telegram_media_refs, is_valid_telegram_media_id,
    validate_telegram_file_path,
};

/// Maximum number of concurrent blocking DNS lookups permitted across adapters.
const MAX_CONCURRENT_DNS_LOOKUPS: usize = 16;

/// Hard upper bound (including slot wait) on a single blocking DNS lookup.
const DNS_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(10);

/// Bounded timeout for one Telegram multipart upload request.
const MULTIPART_UPLOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// Global semaphore bounding OS threads parked inside blocking `getaddrinfo` calls.
static DNS_LOOKUP_SEMAPHORE: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_CONCURRENT_DNS_LOOKUPS)));

/// HMAC-SHA256 hasher used for webhook signatures.
type HmacSha256 = Hmac<Sha256>;

/// Platform label for Telegram.
pub(crate) const TELEGRAM_PLATFORM: &str = "telegram";

/// Platform label for Discord.
const DISCORD_PLATFORM: &str = "discord";

/// Platform label for Slack.
const SLACK_PLATFORM: &str = "slack";

/// Platform label for generic webhooks.
const WEBHOOK_PLATFORM: &str = "webhook";

/// Default Telegram Bot API base URL.
const DEFAULT_TELEGRAM_API_BASE: &str = "https://api.telegram.org";

/// Maximum bytes streamed from a non-successful webhook response body.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Maximum response-body preview included in transport errors.
const MAX_ERROR_BODY_CHARS: usize = 512;

/// Minimum length for individual URL path segments or query values to be added
/// as standalone webhook redaction candidates (avoiding trivial tokens like `v1`).
const MIN_WEBHOOK_SECRET_SEGMENT_LEN: usize = 4;

/// Maximum UTF-8 byte length retained in sanitized Telegram error descriptions
/// and logged diagnostic messages.
pub(crate) const MAX_SANITIZED_ERROR_BYTES: usize = 512;

/// Maximum character count accepted in one Telegram message.
const TELEGRAM_MESSAGE_MAX_CHARS: usize = 4_096;

/// Maximum number of rich Markdown chunks sent for one response.
pub const TELEGRAM_MAX_RICH_CHUNKS: usize = 20;

/// Default minimum delay between Telegram streaming-draft updates.
pub const DEFAULT_DRAFT_EDIT_INTERVAL_MS: u64 = 500;

/// Maximum automatic retries after a Telegram HTTP 429 response.
const MAX_TELEGRAM_429_RETRIES: u8 = 2;

/// Fallback delay when Telegram omits a usable `retry_after` value.
const DEFAULT_TELEGRAM_429_DELAY: Duration = Duration::from_secs(1);

/// Upper bound applied to any Telegram `retry_after` hint.
const MAX_TELEGRAM_429_DELAY: Duration = Duration::from_secs(30);

/// A message received from a chat platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboundMessage {
    /// Source platform label (`telegram`, `discord`, `slack`, `webhook`, ...).
    pub platform: String,

    /// Platform-specific channel, chat, or conversation identifier.
    pub channel_id: String,

    /// Platform-specific sender identifier checked by the pairing gate.
    pub sender_id: String,

    /// Message text.
    pub text: String,

    /// Time at which the platform accepted or observed the message.
    #[serde(with = "time::serde::rfc3339")]
    pub timestamp: OffsetDateTime,
}

impl InboundMessage {
    /// Construct an inbound message stamped with the current UTC time.
    pub fn new(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        sender_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            channel_id: channel_id.into(),
            sender_id: sender_id.into(),
            text: text.into(),
            timestamp: OffsetDateTime::now_utc(),
        }
    }
}

/// A message to deliver to a chat platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboundMessage {
    /// Destination platform label.
    pub platform: String,

    /// Platform-specific channel, chat, or conversation identifier.
    pub channel_id: String,

    /// Message text.
    pub text: String,

    /// Validated outbound media attachment paths or URLs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<String>,
}

impl OutboundMessage {
    /// Construct an outbound message.
    pub fn new(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            platform: platform.into(),
            channel_id: channel_id.into(),
            text: text.into(),
            media: Vec::new(),
        }
    }

    /// Build an outbound message from reply text while stripping `MEDIA:`
    /// markers and retaining only policy-approved attachments.
    ///
    /// `http://` and `https://` targets survive marker validation only when
    /// [`SsrfPolicy::validate_url`] approves them with private-address
    /// targeting disabled; approved URLs are never passed to filesystem
    /// validation. Every other surviving target
    /// is expanded against `home` when it starts with `~/` and validated with
    /// [`OutboundSafetyPolicy::check_outbound_upload`]. Only existing regular
    /// files that canonicalize to UTF-8 paths are retained; denied, non-regular,
    /// duplicate, and over-limit targets are dropped fail-closed.
    #[must_use]
    pub fn from_reply_text_safe(
        platform: impl Into<String>,
        channel_id: impl Into<String>,
        text: &str,
        policy: &OutboundSafetyPolicy,
        home: Option<&Path>,
    ) -> Self {
        let (cleaned, markers) = extract_safe_media_markers(text, home);
        let mut media = Vec::new();
        let mut seen_local_paths = BTreeSet::new();
        for candidate in markers {
            if media.len() >= MAX_OUTBOUND_MEDIA_ATTACHMENTS {
                break;
            }
            if is_http_media_target(&candidate) {
                media.push(candidate);
                continue;
            }
            let Some(expanded) = expand_home_relative_media_path(&candidate, home) else {
                continue;
            };
            let Ok(canonical_path) = policy.check_outbound_upload(&expanded) else {
                continue;
            };
            let Some(canonical_str) = canonical_path.to_str() else {
                continue;
            };
            if seen_local_paths.insert(canonical_str.to_owned()) {
                media.push(canonical_str.to_owned());
            }
        }
        Self {
            platform: platform.into(),
            channel_id: channel_id.into(),
            text: cleaned,
            media,
        }
    }
}

/// Verified local uploads plus remote URLs from one outbound message.
struct PreparedOutboundMedia {
    uploads: Vec<PreparedOutboundUpload>,
    remote: Vec<String>,
}

/// Asynchronous transport implemented by every chat platform.
#[async_trait::async_trait]
pub trait PlatformAdapter: Send + Sync {
    /// Stable lowercase platform label.
    fn platform(&self) -> &str;

    /// Deliver one already-split outbound message.
    async fn send(&self, msg: OutboundMessage) -> HermesResult<()>;
}

/// Conversion into a validated [`PairingGate`].
///
/// Adapter constructors accept either an already configured gate or a raw
/// secret.  Raw secrets must be non-empty; validation is delegated to
/// [`PairingGate::new`].
pub trait IntoPairingGate {
    /// Consume the value and produce a pairing gate.
    fn into_pairing_gate(self) -> HermesResult<PairingGate>;
}

impl IntoPairingGate for PairingGate {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        Ok(self)
    }
}

impl IntoPairingGate for Vec<u8> {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self)
    }
}

impl IntoPairingGate for String {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.into_bytes())
    }
}

impl IntoPairingGate for &str {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.as_bytes().to_vec())
    }
}

impl IntoPairingGate for &String {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.as_bytes().to_vec())
    }
}

impl IntoPairingGate for &[u8] {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.to_vec())
    }
}

impl<const N: usize> IntoPairingGate for &[u8; N] {
    fn into_pairing_gate(self) -> HermesResult<PairingGate> {
        PairingGate::new(self.to_vec())
    }
}

/// Shared sender-authorization state used by every adapter.
#[derive(Debug, Clone)]
struct SenderAuth {
    /// Time-limited, attempt-limited pairing gate.
    gate: Arc<RwLock<PairingGate>>,
}

impl SenderAuth {
    /// Build shared auth state from a gate or raw pairing secret.
    fn new(pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            gate: Arc::new(RwLock::new(pairing.into_pairing_gate()?)),
        })
    }

    /// Authorize a sender on a platform or return a security refusal.
    fn authorize(&self, platform: &str, sender_id: &str) -> HermesResult<()> {
        if self.is_authorized(platform, sender_id) {
            Ok(())
        } else {
            Err(HermesError::Security(format!(
                "sender '{sender_id}' is not paired for platform '{platform}'"
            )))
        }
    }

    /// Check whether a sender has completed pairing on a platform.
    fn is_authorized(&self, platform: &str, sender_id: &str) -> bool {
        if sender_id.is_empty() {
            return false;
        }
        self.read_gate().is_authorized(platform, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    fn issue_code(&self) -> HermesResult<String> {
        self.write_gate().issue_code()
    }

    /// Redeem a pairing code for a sender.
    fn pair(&self, platform: &str, sender_id: &str, code: &str) -> HermesResult<()> {
        self.write_gate().pair(platform, sender_id, code)
    }

    /// Acquire the gate for reading, recovering from mutex poisoning.
    fn read_gate(&self) -> RwLockReadGuard<'_, PairingGate> {
        match self.gate.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Acquire the gate for mutation, recovering from mutex poisoning.
    fn write_gate(&self) -> RwLockWriteGuard<'_, PairingGate> {
        match self.gate.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// Maximum Telegram Bot API response-body size accepted by polling and sends.
pub const TELEGRAM_MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// One Telegram update returned by `getUpdates`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramUpdate {
    /// Monotonically increasing Bot API update identifier.
    pub update_id: i64,
    /// New incoming message, when this update is a message event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<TelegramIncomingMessage>,
    /// Inline-keyboard callback, when this update is a `callback_query` event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub callback_query: Option<TelegramCallbackQuery>,
}

/// Telegram inline-keyboard callback query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramCallbackQuery {
    /// Opaque callback identifier used to answer the query.
    #[serde(default)]
    pub id: String,
    /// User who pressed the inline button; absent for malformed updates.
    #[serde(default)]
    pub from: Option<TelegramUser>,
    /// Message carrying the inline keyboard, when Telegram supplied it.
    #[serde(default)]
    pub message: Option<TelegramIncomingMessage>,
    /// Bounded callback payload from the pressed button.
    #[serde(default)]
    pub data: Option<String>,
}

/// Telegram sender identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramUser {
    /// Numeric Telegram user identifier.
    pub id: i64,
    /// Whether this sender is another bot.
    #[serde(default)]
    pub is_bot: bool,
}

/// Telegram chat identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramChat {
    /// Numeric chat identifier (negative for most group chats).
    pub id: i64,
    /// Bot API chat type, such as `private`, `group`, or `supergroup`.
    #[serde(rename = "type", default)]
    pub chat_type: Option<String>,
}

/// Incoming Telegram message accepted by the long-polling worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelegramIncomingMessage {
    /// Bot API message identifier.
    pub message_id: i64,
    /// Sender, absent for anonymous/channel-style messages.
    pub from: Option<TelegramUser>,
    /// Chat to which replies are sent.
    pub chat: TelegramChat,
    /// UTF-8 message text; non-text updates carry `None`.
    pub text: Option<String>,
    /// Caption supplied for an attached media object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caption: Option<String>,
    /// Voice-note metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<serde_json::Value>,
    /// Audio-track metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<serde_json::Value>,
    /// Available photo-size metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photo: Option<serde_json::Value>,
    /// Generic document metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<serde_json::Value>,
    /// Video metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<serde_json::Value>,
    /// Animation metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub animation: Option<serde_json::Value>,
    /// Sticker metadata supplied by Telegram.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sticker: Option<serde_json::Value>,
    /// Forum topic identifier for messages sent inside a Telegram topic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message_thread_id: Option<i64>,
    /// Chat on whose behalf the message was sent, when not sent by a user directly.
    #[serde(default)]
    pub sender_chat: Option<serde_json::Value>,
    /// Bot through which an inline-query message was sent, when applicable.
    #[serde(default)]
    pub via_bot: Option<serde_json::Value>,
    /// Forward origin metadata used by current Bot API versions.
    #[serde(default)]
    pub forward_origin: Option<serde_json::Value>,
    /// Legacy forwarding timestamp, when supplied by Telegram.
    #[serde(default)]
    pub forward_date: Option<i64>,
    /// Whether Telegram marked the message as an automatic forward.
    #[serde(default)]
    pub is_automatic_forward: Option<bool>,
    /// Legacy forwarded-sender metadata.
    #[serde(default)]
    pub forward_from: Option<serde_json::Value>,
    /// Legacy forwarded-chat metadata.
    #[serde(default)]
    pub forward_from_chat: Option<serde_json::Value>,
    /// Legacy name for a forwarded sender whose account is hidden.
    #[serde(default)]
    pub forward_sender_name: Option<String>,
}

impl TelegramIncomingMessage {
    /// Extract every validated media reference carried by this message.
    #[must_use]
    pub fn media_refs(&self) -> Vec<TelegramInboundMediaRef> {
        let mut message = serde_json::Map::new();
        for (field, value) in [
            ("voice", self.voice.as_ref()),
            ("audio", self.audio.as_ref()),
            ("photo", self.photo.as_ref()),
            ("document", self.document.as_ref()),
            ("video", self.video.as_ref()),
            ("animation", self.animation.as_ref()),
            ("sticker", self.sticker.as_ref()),
        ] {
            if let Some(value) = value {
                message.insert(field.to_owned(), value.clone());
            }
        }
        extract_telegram_media_refs(&serde_json::Value::Object(message))
    }

    /// Return non-blank message text, falling back to a non-blank media caption.
    #[must_use]
    pub fn effective_text(&self) -> Option<&str> {
        self.text
            .as_deref()
            .filter(|text| !text.trim().is_empty())
            .or_else(|| {
                self.caption
                    .as_deref()
                    .filter(|text| !text.trim().is_empty())
            })
    }

    /// Whether Telegram marked this message as forwarded through current or legacy fields.
    pub fn is_forwarded(&self) -> bool {
        self.forward_origin.is_some()
            || self.forward_date.is_some()
            || self.is_automatic_forward == Some(true)
            || self.forward_from.is_some()
            || self.forward_from_chat.is_some()
            || self.forward_sender_name.is_some()
    }

    /// Whether Telegram explicitly identified this message's chat as private.
    pub fn is_private_chat(&self) -> bool {
        self.chat.chat_type.as_deref() == Some("private")
    }
}

/// Validated file metadata returned by Telegram's `getFile` method.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TelegramFileInfo {
    /// Opaque identifier of the downloadable file.
    pub file_id: String,
    /// Stable cross-client identifier, when Telegram supplied one.
    #[serde(default)]
    pub file_unique_id: Option<String>,
    /// Declared file size in bytes, when Telegram supplied one.
    #[serde(default)]
    pub file_size: Option<u64>,
    /// Relative path used to download the file from the Bot API endpoint.
    pub file_path: String,
}

/// Telegram's maximum byte length for one inline-keyboard `callback_data` value.
pub const TELEGRAM_MAX_CALLBACK_DATA_BYTES: usize = 64;

/// Maximum number of buttons accepted in one inline keyboard.
const MAX_INLINE_KEYBOARD_BUTTONS: usize = 100;

/// One Telegram inline-keyboard button.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineKeyboardButton {
    /// Visible button label.
    pub text: String,

    /// Opaque callback payload delivered back to the bot.
    pub callback_data: String,
}

impl InlineKeyboardButton {
    /// Build a validated inline-keyboard button.
    ///
    /// Fails closed when the label is empty or the callback payload is empty,
    /// contains control characters, or exceeds
    /// [`TELEGRAM_MAX_CALLBACK_DATA_BYTES`].
    pub fn new(text: impl Into<String>, callback_data: impl Into<String>) -> HermesResult<Self> {
        let button = Self {
            text: text.into(),
            callback_data: callback_data.into(),
        };
        button.validate()?;
        Ok(button)
    }

    /// Validate this button against Telegram's inline-keyboard limits.
    pub fn validate(&self) -> HermesResult<()> {
        if self.text.trim().is_empty() {
            return Err(HermesError::Validation(
                "Telegram inline-keyboard button text must not be empty".to_owned(),
            ));
        }
        if self.text.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "Telegram inline-keyboard button text must not contain control characters"
                    .to_owned(),
            ));
        }
        if self.callback_data.is_empty() {
            return Err(HermesError::Validation(
                "Telegram inline-keyboard callback_data must not be empty".to_owned(),
            ));
        }
        if self.callback_data.len() > TELEGRAM_MAX_CALLBACK_DATA_BYTES {
            return Err(HermesError::Validation(format!(
                "Telegram inline-keyboard callback_data is {} bytes; the limit is {TELEGRAM_MAX_CALLBACK_DATA_BYTES}",
                self.callback_data.len()
            )));
        }
        if self.callback_data.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "Telegram inline-keyboard callback_data must not contain control characters"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Telegram inline keyboard attached below a message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineKeyboardMarkup {
    /// Rows of buttons; an empty list removes any existing keyboard.
    pub inline_keyboard: Vec<Vec<InlineKeyboardButton>>,
}

impl InlineKeyboardMarkup {
    /// Build a validated inline keyboard from rows of buttons.
    pub fn new(inline_keyboard: Vec<Vec<InlineKeyboardButton>>) -> HermesResult<Self> {
        let markup = Self { inline_keyboard };
        markup.validate()?;
        Ok(markup)
    }

    /// An empty keyboard, used with `editMessageText` to clear `reply_markup`.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Validate every button and Telegram's per-message button budget.
    pub fn validate(&self) -> HermesResult<()> {
        let count = self
            .inline_keyboard
            .iter()
            .try_fold(0usize, |total, row| total.checked_add(row.len()))
            .ok_or_else(|| {
                HermesError::Validation("Telegram inline keyboard is too large".to_owned())
            })?;
        if count > MAX_INLINE_KEYBOARD_BUTTONS {
            return Err(HermesError::Validation(format!(
                "Telegram inline keyboard has {count} buttons; the limit is {MAX_INLINE_KEYBOARD_BUTTONS}"
            )));
        }
        for row in &self.inline_keyboard {
            if row.is_empty() {
                return Err(HermesError::Validation(
                    "Telegram inline-keyboard rows must contain at least one button".to_owned(),
                ));
            }
            for button in row {
                button.validate()?;
            }
        }
        Ok(())
    }
}

/// Telegram Bot API adapter.
#[derive(Clone)]
pub struct TelegramAdapter {
    /// Bot token; zeroized on drop and never included in Debug output.
    bot_token: Zeroizing<String>,

    /// Validated Bot API base URL without a trailing slash.
    api_base: String,

    /// Inbound sender authorization.
    auth: SenderAuth,

    /// Whether the explicitly configured base URL may target loopback/private IP.
    allow_private: bool,

    /// Optional outbound guard for local `OutboundMessage.media` attachments.
    media_guard: Option<Arc<OutboundMediaGuard>>,

    /// Bounded permits for blocking media verification before upload.
    media_permits: Arc<Semaphore>,
}

impl TelegramAdapter {
    /// Construct a Telegram adapter with the default HTTP client and Bot API
    /// endpoint.
    pub fn new(bot_token: impl Into<String>, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Self::with_client(default_http_client()?, bot_token, pairing)
    }

    /// Construct a Telegram adapter with a compatibility HTTP client argument.
    ///
    /// Outbound requests are rebuilt on a redirect-disabled client whose DNS
    /// resolution is pinned to SSRF-vetted addresses, so a redirect cannot
    /// escape the approved destination.
    pub fn with_client(
        _client: reqwest::Client,
        bot_token: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::with_client_and_api_base(
            default_http_client()?,
            bot_token,
            DEFAULT_TELEGRAM_API_BASE,
            pairing,
        )
    }

    /// Construct a Telegram adapter with a custom Bot API base URL.
    ///
    /// The base URL is validated by [`SsrfPolicy::validate_url`].
    pub fn with_api_base(
        bot_token: impl Into<String>,
        api_base: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::with_client_and_api_base(default_http_client()?, bot_token, api_base, pairing)
    }

    /// Construct a Telegram adapter with explicit client, token, endpoint, and
    /// pairing material.
    pub fn with_client_and_api_base(
        _client: reqwest::Client,
        bot_token: impl Into<String>,
        api_base: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::build(bot_token, api_base, pairing, false)
    }

    /// Construct an adapter for loopback-only mock Bot API tests.
    #[cfg(test)]
    pub(crate) fn with_loopback_api_base(
        bot_token: impl Into<String>,
        api_base: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::build(bot_token, api_base, pairing, true)
    }

    fn build(
        bot_token: impl Into<String>,
        api_base: impl Into<String>,
        pairing: impl IntoPairingGate,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let bot_token = Zeroizing::new(bot_token.into());
        if bot_token.trim().is_empty() {
            return Err(HermesError::Validation(
                "telegram bot token must not be empty".to_owned(),
            ));
        }
        if !is_valid_telegram_bot_token(bot_token.as_str()) {
            return Err(HermesError::Validation(
                "telegram bot token must match '<digits>:<secret>' using ASCII letters, digits, '_' or '-'"
                    .to_owned(),
            ));
        }

        let api_base = normalize_endpoint(api_base, allow_private)?;
        if !allow_private
            && !api_base
                .get(..8)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
        {
            return Err(HermesError::Validation(
                "telegram API base URL must use https:// when private endpoints are disallowed"
                    .to_owned(),
            ));
        }
        let api_base = api_base.trim_end_matches('/').to_owned();
        Ok(Self {
            bot_token,
            api_base,
            auth: SenderAuth::new(pairing)?,
            allow_private,
            media_guard: None,
            media_permits: Arc::new(Semaphore::new(
                crate::media_upload::DEFAULT_MEDIA_PREPARATION_PERMITS,
            )),
        })
    }

    /// Attach the outbound guard required for local media attachments.
    ///
    /// Without a guard, [`PlatformAdapter::send`] refuses any message whose
    /// `media` list contains a local path, so a missing policy can never
    /// degrade into an unchecked file upload.
    #[must_use]
    pub fn with_outbound_media_guard(
        mut self,
        policy: OutboundSafetyPolicy,
        secrets: Arc<SecretScope>,
    ) -> Self {
        self.media_guard = Some(Arc::new(OutboundMediaGuard::new(policy, secrets, None)));
        self
    }

    /// Attach an already-built guard shared with another gateway surface.
    #[must_use]
    pub fn with_outbound_media_guard_shared(mut self, guard: Arc<OutboundMediaGuard>) -> Self {
        self.media_guard = Some(guard);
        self
    }

    /// Validated Telegram Bot API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Authorize an inbound Telegram message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        ensure_inbound_platform(msg, TELEGRAM_PLATFORM)?;
        self.auth.authorize(TELEGRAM_PLATFORM, &msg.sender_id)
    }

    /// Authorize a Telegram sender identifier through the pairing gate.
    pub fn authorize_sender(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(TELEGRAM_PLATFORM, sender_id)
    }

    /// Whether a Telegram sender has completed pairing.
    pub fn is_sender_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(TELEGRAM_PLATFORM, sender_id)
    }

    /// Issue a fresh Telegram pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a Telegram pairing code for `sender_id`.
    pub fn pair_sender(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(TELEGRAM_PLATFORM, sender_id, code)
    }

    /// Fetch updates using outbound-only Telegram long-polling.
    ///
    /// `timeout_secs` is capped at Telegram's 50-second long-poll maximum. The
    /// decoded response body is strictly capped at [`TELEGRAM_MAX_RESPONSE_BYTES`].
    pub async fn get_updates(
        &self,
        offset: Option<i64>,
        timeout_secs: u16,
    ) -> HermesResult<Vec<TelegramUpdate>> {
        let payload = TelegramGetUpdates {
            offset,
            timeout: timeout_secs.min(50),
            limit: 100,
            allowed_updates: &["message", "callback_query"],
        };
        self.api_request("getUpdates", &payload, timeout_secs).await
    }

    /// Fetch and validate metadata for one downloadable Telegram file.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an unsafe identifier, a Bot API or transport
    /// error for a failed request, or a protocol error for unsafe response metadata.
    pub async fn get_file(&self, file_id: &str) -> HermesResult<TelegramFileInfo> {
        if !is_valid_telegram_media_id(file_id) {
            return Err(HermesError::Validation(format!(
                "Telegram file id must be non-empty printable ASCII without whitespace and at most {MAX_TELEGRAM_MEDIA_ID_LEN} bytes"
            )));
        }
        let info: TelegramFileInfo = self
            .api_request("getFile", &serde_json::json!({"file_id": file_id}), 0)
            .await?;
        if !is_valid_telegram_media_id(&info.file_id) {
            return Err(HermesError::Protocol(
                "Telegram getFile returned an invalid file id".to_owned(),
            ));
        }
        validate_telegram_file_path(&info.file_path).map_err(|error| {
            HermesError::Protocol(format!(
                "Telegram getFile returned an unsafe file path: {error}"
            ))
        })?;
        if info
            .file_size
            .is_some_and(|size| size > MAX_TELEGRAM_MEDIA_BYTES)
        {
            return Err(HermesError::Protocol(format!(
                "Telegram getFile declared a file larger than {MAX_TELEGRAM_MEDIA_BYTES} bytes"
            )));
        }
        Ok(info)
    }

    /// Download one Telegram file into memory with a hard streamed byte limit.
    ///
    /// Redirects are not followed, declared lengths above the cap are rejected
    /// before reading, and every error is scrubbed of the Bot API credential.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an unsafe path, a security error if URL parsing
    /// changes the exact download path, or a protocol, transport, or size error when
    /// the file cannot be downloaded within the enforced limit.
    pub async fn download_file(&self, file_path: &str, max_bytes: u64) -> HermesResult<Vec<u8>> {
        let result = async {
            validate_telegram_file_path(file_path)
                .map_err(|error| HermesError::Validation(error.to_owned()))?;
            #[cfg(test)]
            let download_url = if self.allow_private {
                TelegramFileDownloadUrl::new_for_loopback(
                    &self.api_base,
                    self.bot_token.as_str(),
                    file_path,
                )
            } else {
                TelegramFileDownloadUrl::new(&self.api_base, self.bot_token.as_str(), file_path)
            };
            #[cfg(not(test))]
            let download_url =
                TelegramFileDownloadUrl::new(&self.api_base, self.bot_token.as_str(), file_path);
            let download_url =
                download_url.map_err(|error| HermesError::Validation(error.to_owned()))?;
            let request_url = download_url.expose_request_url();
            let (url, addrs) = resolve_and_validate_url_bounded(
                request_url.as_str(),
                self.allow_private,
                "Telegram file download",
            )
            .await?;
            let path_changed = || {
                HermesError::Security(
                    "Telegram file download URL path changed during parsing".to_owned(),
                )
            };
            let mut expected_url =
                reqwest::Url::parse(&self.api_base).map_err(|_| path_changed())?;
            {
                let mut segments = expected_url
                    .path_segments_mut()
                    .map_err(|()| path_changed())?;
                let credential_path = format!("bot{}", self.bot_token.as_str());
                segments.pop_if_empty().push("file").push(&credential_path);
                for segment in file_path.split('/') {
                    segments.push(segment);
                }
            }
            if url.path() != expected_url.path()
                || url.query().is_some()
                || url.fragment().is_some()
            {
                return Err(path_changed());
            }
            let client = telegram_http_client(url.domain(), &addrs, Duration::from_secs(30))?;
            let mut response = client.get(url).send().await.map_err(|error| {
                HermesError::Provider(format!(
                    "Telegram file download transport failure: {}",
                    error.without_url()
                ))
            })?;
            let status = response.status();
            if !status.is_success() {
                return Err(HermesError::Provider(format!(
                    "Telegram file download returned HTTP {status}"
                )));
            }

            let cap = max_bytes.min(MAX_TELEGRAM_MEDIA_BYTES);
            if response
                .content_length()
                .is_some_and(|content_length| content_length > cap)
            {
                return Err(HermesError::Protocol(format!(
                    "Telegram file download exceeds the {cap}-byte limit"
                )));
            }
            let cap = usize::try_from(cap).unwrap_or(usize::MAX);
            let mut bytes = Vec::new();
            while let Some(chunk) = response.chunk().await.map_err(|error| {
                HermesError::Provider(format!(
                    "Telegram file download response read failed: {}",
                    error.without_url()
                ))
            })? {
                if bytes.len().saturating_add(chunk.len()) > cap {
                    return Err(HermesError::Protocol(format!(
                        "Telegram file download exceeds the {cap}-byte limit"
                    )));
                }
                bytes.extend_from_slice(&chunk);
            }
            Ok(bytes)
        }
        .await;
        result.map_err(|error| redact_telegram_error(error, self.bot_token.as_str()))
    }

    pub(crate) fn scrub_sensitive_text(&self, text: &str) -> String {
        scrub_telegram_text(text, self.bot_token.as_str())
    }

    /// Upload one already-verified attachment through the matching Bot API method.
    ///
    /// The media kind selects `sendPhoto`, `sendAudio`, `sendVoice`, or
    /// `sendDocument`; the multipart body is framed in-process with a fresh
    /// CSPRNG boundary. The caption is truncated to Telegram's 1024-character
    /// limit on a char boundary, and every error string has the bot token
    /// scrubbed before it is returned.
    pub async fn send_verified_upload(
        &self,
        chat_id: &str,
        upload: &PreparedOutboundUpload,
        caption: Option<&str>,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        let method = upload.kind().telegram_method();
        let thread_text = message_thread_id.map(|thread| thread.to_string());
        let caption_text = caption
            .map(truncate_telegram_caption)
            .filter(|caption| !caption.trim().is_empty());
        let mut fields = vec![MultipartField::new("chat_id", chat_id)];
        if let Some(thread) = thread_text.as_deref() {
            fields.push(MultipartField::new("message_thread_id", thread));
        }
        if let Some(caption) = caption_text.as_deref() {
            fields.push(MultipartField::new("caption", caption));
        }
        let body = encode_telegram_multipart(&fields, upload.kind().telegram_field(), upload)?;
        let target = format!("{}/bot{}/{method}", self.api_base, self.bot_token.as_str());
        let _: serde_json::Value = telegram_api_post_multipart(
            &target,
            self.allow_private,
            &body,
            method,
            self.bot_token.as_str(),
        )
        .await?;
        Ok(())
    }

    /// Verify one local file and upload it through the matching Bot API method.
    ///
    /// Verification, hashing, and scanning run on the blocking pool under the
    /// adapter's bounded media permits before any request is built, so a
    /// refused path, credential-shaped content, or oversized payload produces
    /// no network traffic.
    #[allow(clippy::too_many_arguments)]
    pub async fn send_media_file(
        &self,
        chat_id: &str,
        path: &Path,
        policy: &OutboundSafetyPolicy,
        secrets: &SecretScope,
        max_bytes: usize,
        caption: Option<&str>,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        let permit = Arc::clone(&self.media_permits)
            .acquire_owned()
            .await
            .map_err(|_| {
                HermesError::Security("outbound media preparation permits are closed".to_owned())
            })?;
        let path = path.to_path_buf();
        let policy = policy.clone();
        let secrets = secrets.clone();
        let upload = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            prepare_telegram_outbound_upload(&path, &policy, &secrets, max_bytes)
        })
        .await
        .map_err(|error| {
            HermesError::Security(format!("outbound media preparation task failed: {error}"))
        })??;
        self.send_verified_upload(chat_id, &upload, caption, message_thread_id)
            .await
    }

    /// Verify every local `media` entry before the first network send.
    async fn prepare_outbound_media(
        &self,
        msg: &OutboundMessage,
    ) -> HermesResult<PreparedOutboundMedia> {
        let mut remote = Vec::new();
        let mut uploads = Vec::new();
        for target in msg
            .media
            .iter()
            .take(MAX_OUTBOUND_MEDIA_ATTACHMENTS)
            .map(String::as_str)
        {
            if is_http_media_target(target) {
                remote.push(target.to_owned());
                continue;
            }
            let Some(guard) = self.media_guard.as_ref() else {
                return Err(HermesError::Security(
                    "local outbound media requires an outbound media guard".to_owned(),
                ));
            };
            uploads.push(
                guard
                    .prepare_upload_async(PathBuf::from(target), Arc::clone(&self.media_permits))
                    .await?,
            );
        }
        Ok(PreparedOutboundMedia { uploads, remote })
    }

    /// Deliver already-prepared attachments and remote URLs.
    ///
    /// No blocking media permit is held while any upload is in flight.
    async fn deliver_outbound_media(
        &self,
        channel_id: &str,
        prepared: PreparedOutboundMedia,
    ) -> HermesResult<()> {
        for upload in &prepared.uploads {
            self.send_verified_upload(channel_id, upload, None, None)
                .await?;
        }
        if !prepared.remote.is_empty() {
            self.send_message_plain(channel_id, &prepared.remote.join("\n"), None)
                .await?;
        }
        Ok(())
    }

    /// Validate every `media` entry before any part of the message is sent.
    ///
    /// Remote URLs must pass [`SsrfPolicy::validate_url`] with private-address
    /// targeting disabled. Local paths must pass [`OutboundSafetyPolicy`] read
    /// and upload checks, which require the builder-installed guard.
    fn validate_outbound_media(&self, msg: &OutboundMessage) -> HermesResult<()> {
        for target in msg
            .media
            .iter()
            .take(MAX_OUTBOUND_MEDIA_ATTACHMENTS)
            .map(String::as_str)
        {
            if is_http_media_target(target) {
                SsrfPolicy::validate_url(target, false).map_err(|denial| {
                    HermesError::Security(format!("outbound media URL refused: {denial}"))
                })?;
                continue;
            }
            let Some(guard) = self.media_guard.as_ref() else {
                return Err(HermesError::Security(
                    "local outbound media requires an outbound media guard".to_owned(),
                ));
            };
            let policy = guard.policy();
            let path = Path::new(target);
            policy.check_read_path(path).map_err(|denial| {
                HermesError::Security(format!("outbound media refused: {denial}"))
            })?;
            policy.check_outbound_upload(path).map_err(|denial| {
                HermesError::Security(format!("outbound media refused: {denial}"))
            })?;
        }
        Ok(())
    }

    /// Send a Telegram chat action such as the `typing` indicator.
    pub async fn send_chat_action(&self, chat_id: &str, action: &str) -> HermesResult<()> {
        self.send_chat_action_in_thread(chat_id, action, None).await
    }

    /// Send a Telegram chat action inside an optional forum topic.
    ///
    /// Existing callers use [`TelegramAdapter::send_chat_action`]; this variant
    /// echoes `message_thread_id` for topic-scoped typing indicators.
    pub async fn send_chat_action_in_thread(
        &self,
        chat_id: &str,
        action: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        if !matches!(
            action,
            "typing"
                | "upload_photo"
                | "record_video"
                | "upload_video"
                | "record_voice"
                | "upload_voice"
                | "upload_document"
                | "choose_sticker"
                | "find_location"
                | "record_video_note"
                | "upload_video_note"
        ) {
            return Err(HermesError::Validation(format!(
                "unsupported Telegram chat action '{action}'"
            )));
        }
        let payload = TelegramSendChatAction {
            chat_id,
            action,
            message_thread_id,
        };
        let _: serde_json::Value = self.api_request("sendChatAction", &payload, 0).await?;
        Ok(())
    }

    /// Deliver a complete response with Telegram-safe UTF-8 chunking.
    pub async fn send_chunked(&self, chat_id: &str, text: &str) -> HermesResult<()> {
        self.send_chunked_in_thread(chat_id, text, None).await
    }

    /// Deliver a complete response with chunking inside an optional forum topic.
    pub async fn send_chunked_in_thread(
        &self,
        chat_id: &str,
        text: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        if text.is_empty() {
            return Ok(());
        }
        let mut streamer = PrefixStableStreamer::for_telegram();
        let mut chunks = Vec::new();
        if let Some(chunk) = streamer.push_delta(text) {
            chunks.push(chunk);
        }
        chunks.extend(streamer.flush());
        for chunk in chunks {
            self.send_message_plain(chat_id, &chunk, message_thread_id)
                .await?;
        }
        Ok(())
    }

    /// Send already-rendered Telegram HTML with an optional topic and inline
    /// keyboard.
    ///
    /// If Telegram rejects the HTML entities with an HTTP 400 response, the
    /// message is retried once as plain text without `parse_mode`.
    pub async fn send_html_message(
        &self,
        chat_id: &str,
        html: &str,
        message_thread_id: Option<i64>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        self.send_html_with_fallback(chat_id, html, html, message_thread_id, reply_markup)
            .await
            .map(|_| ())
    }

    /// Convert Markdown to Telegram HTML and send it, falling back to the
    /// original Markdown as plain text when the rendered HTML exceeds
    /// Telegram's character limit (while the plain text fits) or when Telegram
    /// returns HTTP 400.
    pub async fn send_rich_message(
        &self,
        chat_id: &str,
        markdown: &str,
        message_thread_id: Option<i64>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        let html = markdown_to_telegram_html(markdown);
        self.send_html_with_fallback(chat_id, &html, markdown, message_thread_id, reply_markup)
            .await
            .map(|_| ())
    }

    /// Send rich Markdown and return Telegram's identifier for the new message.
    ///
    /// # Errors
    ///
    /// Returns validation, transport, or Bot API errors. Also returns a protocol
    /// error when a successful `sendMessage` response omits `result.message_id`.
    pub async fn send_rich_message_returning_id(
        &self,
        chat_id: &str,
        markdown: &str,
        message_thread_id: Option<i64>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<i64> {
        let html = markdown_to_telegram_html(markdown);
        let result = self
            .send_html_with_fallback(chat_id, &html, markdown, message_thread_id, reply_markup)
            .await?;
        result
            .get("message_id")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| {
                HermesError::Protocol("Telegram sendMessage response missing message_id".to_owned())
            })
    }

    /// Send rich Markdown in Telegram-sized chunks inside an optional topic.
    ///
    /// At most [`TELEGRAM_MAX_RICH_CHUNKS`] messages are sent. `reply_markup_on_last`
    /// is validated before the first request and attached only to the last chunk.
    ///
    /// # Errors
    ///
    /// Returns validation errors before sending, or the first transport or Bot API
    /// error encountered while sending a chunk.
    pub async fn send_rich_chunked_in_thread(
        &self,
        chat_id: &str,
        markdown: &str,
        message_thread_id: Option<i64>,
        reply_markup_on_last: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<usize> {
        ensure_chat_id(chat_id)?;
        if let Some(markup) = reply_markup_on_last {
            markup.validate()?;
        }
        let mut chunks = chunk_markdown_message(markdown, TELEGRAM_MESSAGE_MAX_CHARS);
        if chunks.is_empty() {
            return Ok(0);
        }
        cap_rich_chunks(&mut chunks);
        let sent = chunks.len();
        for (index, chunk) in chunks.iter().enumerate() {
            let reply_markup = if index + 1 == sent {
                reply_markup_on_last
            } else {
                None
            };
            self.send_rich_message(chat_id, chunk, message_thread_id, reply_markup)
                .await?;
        }
        Ok(sent)
    }

    /// Send one HTML message, falling back to plain text when HTML expansion
    /// exceeds Telegram's limit or on HTTP 400.
    async fn send_html_with_fallback(
        &self,
        chat_id: &str,
        html: &str,
        plain_text: &str,
        message_thread_id: Option<i64>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<serde_json::Value> {
        ensure_chat_id(chat_id)?;
        if let Some(markup) = reply_markup {
            markup.validate()?;
        }
        if html.chars().count() > TELEGRAM_MESSAGE_MAX_CHARS
            && plain_text.chars().count() <= TELEGRAM_MESSAGE_MAX_CHARS
        {
            ensure_telegram_message_text(plain_text)?;
            let plain = TelegramSendMessage {
                chat_id,
                text: plain_text,
                parse_mode: None,
                message_thread_id,
                reply_markup,
            };
            return self.api_request("sendMessage", &plain, 0).await;
        }
        ensure_telegram_message_text(html)?;
        let payload = TelegramSendMessage {
            chat_id,
            text: html,
            parse_mode: Some("HTML"),
            message_thread_id,
            reply_markup,
        };
        let result: HermesResult<serde_json::Value> =
            self.api_request("sendMessage", &payload, 0).await;
        match result {
            Ok(value) => Ok(value),
            Err(error) if is_telegram_http_400(&error) => {
                if ensure_telegram_message_text(plain_text).is_err() {
                    return Err(error);
                }
                let plain = TelegramSendMessage {
                    chat_id,
                    text: plain_text,
                    parse_mode: None,
                    message_thread_id,
                    reply_markup,
                };
                self.api_request("sendMessage", &plain, 0).await
            }
            Err(error) => Err(error),
        }
    }

    /// Edit an existing Telegram message, optionally using HTML parse mode.
    ///
    /// The same one-shot HTML-to-plain-text fallback used by
    /// [`TelegramAdapter::send_html_message`] applies when `parse_mode_html` is
    /// true and Telegram returns HTTP 400.
    pub async fn edit_message_text(
        &self,
        chat_id: &str,
        message_id: i64,
        text: &str,
        parse_mode_html: bool,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        let result = self
            .edit_message_text_once(chat_id, message_id, text, parse_mode_html, reply_markup)
            .await;
        match result {
            Err(error) if parse_mode_html && is_telegram_http_400(&error) => {
                self.edit_message_text_once(chat_id, message_id, text, false, reply_markup)
                    .await
            }
            other => other,
        }
    }

    async fn edit_rich_message_text(
        &self,
        chat_id: &str,
        message_id: i64,
        markdown: &str,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        let html = markdown_to_telegram_html(markdown);
        if html.chars().count() > TELEGRAM_MESSAGE_MAX_CHARS
            && markdown.chars().count() <= TELEGRAM_MESSAGE_MAX_CHARS
        {
            return self
                .edit_message_text_once(chat_id, message_id, markdown, false, reply_markup)
                .await;
        }
        let result = self
            .edit_message_text_once(chat_id, message_id, &html, true, reply_markup)
            .await;
        match result {
            Err(error)
                if is_telegram_http_400(&error) && !is_telegram_message_not_modified(&error) =>
            {
                self.edit_message_text_once(chat_id, message_id, markdown, false, reply_markup)
                    .await
            }
            other => other,
        }
    }

    async fn edit_message_text_once(
        &self,
        chat_id: &str,
        message_id: i64,
        text: &str,
        parse_mode_html: bool,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        ensure_message_id(message_id)?;
        ensure_telegram_message_text(text)?;
        if let Some(markup) = reply_markup {
            markup.validate()?;
        }
        let payload = TelegramEditMessageText {
            chat_id,
            message_id,
            text,
            parse_mode: parse_mode_html.then_some("HTML"),
            reply_markup,
        };
        let _: serde_json::Value = self.api_request("editMessageText", &payload, 0).await?;
        Ok(())
    }

    /// Answer a Telegram inline-keyboard callback query.
    ///
    /// `text` is sanitized and truncated to Telegram's 200-character limit;
    /// `show_alert` requests a modal alert instead of a toast.
    pub async fn answer_callback_query(
        &self,
        callback_query_id: &str,
        text: Option<&str>,
        show_alert: bool,
    ) -> HermesResult<()> {
        ensure_callback_query_id(callback_query_id)?;
        let sanitized = text.and_then(sanitize_callback_answer_text);
        let payload = TelegramAnswerCallbackQuery {
            callback_query_id,
            text: sanitized.as_deref(),
            show_alert,
        };
        let _: serde_json::Value = self.api_request("answerCallbackQuery", &payload, 0).await?;
        Ok(())
    }

    /// Set one emoji reaction on a Telegram message.
    ///
    /// The emoji is capped at 32 UTF-8 bytes and must not contain control
    /// characters.
    pub async fn set_message_reaction(
        &self,
        chat_id: &str,
        message_id: i64,
        emoji: &str,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        ensure_message_id(message_id)?;
        ensure_reaction_emoji(emoji)?;
        let payload = TelegramSetMessageReaction {
            chat_id,
            message_id,
            reaction: vec![TelegramReaction {
                reaction_type: "emoji",
                emoji,
            }],
        };
        let _: serde_json::Value = self.api_request("setMessageReaction", &payload, 0).await?;
        Ok(())
    }

    /// Send one plain-text message with an optional forum topic and inline
    /// keyboard.
    ///
    /// This method never sets `parse_mode`, so reply-markup-bearing prompts can
    /// include arbitrary literal text without HTML-entity failures.
    pub async fn send_plain_message(
        &self,
        chat_id: &str,
        text: &str,
        message_thread_id: Option<i64>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        ensure_chat_id(chat_id)?;
        ensure_telegram_message_text(text)?;
        if let Some(markup) = reply_markup {
            markup.validate()?;
        }
        let payload = TelegramSendMessage {
            chat_id,
            text,
            parse_mode: None,
            message_thread_id,
            reply_markup,
        };
        let _: serde_json::Value = self.api_request("sendMessage", &payload, 0).await?;
        Ok(())
    }

    /// Send one plain Telegram message with an optional forum topic.
    async fn send_message_plain(
        &self,
        chat_id: &str,
        text: &str,
        message_thread_id: Option<i64>,
    ) -> HermesResult<()> {
        self.send_plain_message(chat_id, text, message_thread_id, None)
            .await
    }

    async fn api_request<R, B>(
        &self,
        method: &str,
        payload: &B,
        long_poll_secs: u16,
    ) -> HermesResult<R>
    where
        R: serde::de::DeserializeOwned,
        B: Serialize + ?Sized,
    {
        let target = format!("{}/bot{}/{method}", self.api_base, self.bot_token.as_str());
        telegram_api_post(
            &target,
            self.allow_private,
            payload,
            method,
            long_poll_secs,
            self.bot_token.as_str(),
        )
        .await
    }
}

/// Throttled controller for a Telegram `editMessageText` streaming draft.
pub struct TelegramDraftStreamer {
    chat_id: String,
    message_thread_id: Option<i64>,
    message_id: Option<i64>,
    min_interval: Duration,
    last_sent_at: Option<Instant>,
    last_sent_text: String,
    cooldown_until: Option<Instant>,
    max_draft_chars: usize,
}

impl TelegramDraftStreamer {
    /// Create a streaming-draft controller for a chat and optional forum topic.
    ///
    /// # Errors
    ///
    /// Returns a validation error when `chat_id` is empty or contains control
    /// characters.
    pub fn new(chat_id: impl Into<String>, message_thread_id: Option<i64>) -> HermesResult<Self> {
        let chat_id = chat_id.into();
        ensure_chat_id(&chat_id)?;
        Ok(Self {
            chat_id,
            message_thread_id,
            message_id: None,
            min_interval: Duration::from_millis(DEFAULT_DRAFT_EDIT_INTERVAL_MS),
            last_sent_at: None,
            last_sent_text: String::new(),
            cooldown_until: None,
            max_draft_chars: TELEGRAM_MESSAGE_MAX_CHARS.clamp(1, TELEGRAM_MESSAGE_MAX_CHARS),
        })
    }

    /// Set the minimum interval between draft updates.
    #[must_use]
    pub fn with_min_interval(mut self, interval: Duration) -> Self {
        self.min_interval = interval;
        self
    }

    /// Return the Telegram message identifier after the first successful send.
    #[must_use]
    pub fn message_id(&self) -> Option<i64> {
        self.message_id
    }

    /// Whether `candidate` should be sent at `now`.
    #[must_use]
    pub fn should_flush(&self, candidate: &str, now: Instant) -> bool {
        let candidate = candidate.trim();
        if candidate.is_empty() || candidate == self.last_sent_text.trim() {
            return false;
        }
        if self.cooldown_until.is_some_and(|cooldown| now < cooldown) {
            return false;
        }
        self.last_sent_at
            .is_none_or(|last_sent| now.saturating_duration_since(last_sent) >= self.min_interval)
    }

    /// Send or edit a draft when its preview has changed and throttle windows allow.
    ///
    /// HTTP 400 `message is not modified` responses are acknowledged without an
    /// error. Exhausted HTTP 429 responses set a best-effort cooldown and return
    /// `Ok(false)` instead of interrupting the caller's turn.
    ///
    /// # Errors
    ///
    /// Returns validation, transport, protocol, or other Bot API errors from the
    /// underlying send or edit operation.
    pub async fn update(
        &mut self,
        adapter: &TelegramAdapter,
        markdown: &str,
    ) -> HermesResult<bool> {
        let preview = draft_preview(markdown, self.max_draft_chars);
        if !self.should_flush(&preview, Instant::now()) {
            return Ok(false);
        }
        let Some(message_id) = self.message_id else {
            let result = adapter
                .send_rich_message_returning_id(
                    &self.chat_id,
                    &preview,
                    self.message_thread_id,
                    None,
                )
                .await;
            return match result {
                Ok(message_id) => {
                    self.message_id = Some(message_id);
                    self.record_sent(&preview);
                    Ok(true)
                }
                Err(error) if is_telegram_rate_limited(&error) => {
                    self.apply_rate_limit_cooldown(&error);
                    Ok(false)
                }
                Err(error) => Err(error),
            };
        };
        let result = adapter
            .edit_rich_message_text(&self.chat_id, message_id, &preview, None)
            .await;
        match result {
            Ok(()) => {
                self.record_sent(&preview);
                Ok(true)
            }
            Err(error) if is_telegram_message_not_modified(&error) => {
                self.record_sent(&preview);
                Ok(false)
            }
            Err(error) if is_telegram_rate_limited(&error) => {
                self.apply_rate_limit_cooldown(&error);
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    /// Finish the draft with the final Markdown and optional inline keyboard.
    ///
    /// A single-chunk response edits the draft in place. A multi-chunk response
    /// edits the draft with the first chunk and sends the rest separately, while
    /// an unused streamer delegates to rich chunked sending. The same
    /// [`TELEGRAM_MAX_RICH_CHUNKS`] cap applies in every case.
    ///
    /// # Errors
    ///
    /// Returns validation, transport, protocol, or Bot API errors. An HTTP 400
    /// `message is not modified` response is treated as an applied final edit.
    pub async fn finish(
        &mut self,
        adapter: &TelegramAdapter,
        final_markdown: &str,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        if final_markdown.trim().is_empty() {
            return Ok(());
        }
        if let Some(markup) = reply_markup {
            markup.validate()?;
        }
        let Some(message_id) = self.message_id else {
            return adapter
                .send_rich_chunked_in_thread(
                    &self.chat_id,
                    final_markdown,
                    self.message_thread_id,
                    reply_markup,
                )
                .await
                .map(|_| ());
        };
        let chunks = chunk_markdown_message(final_markdown, TELEGRAM_MESSAGE_MAX_CHARS);
        let [final_chunk] = chunks.as_slice() else {
            return self
                .finish_multiple(adapter, message_id, chunks, reply_markup)
                .await;
        };
        if final_markdown == self.last_sent_text && reply_markup.is_none() {
            return Ok(());
        }
        self.finish_single(adapter, message_id, final_chunk, reply_markup)
            .await
    }

    async fn finish_single(
        &mut self,
        adapter: &TelegramAdapter,
        message_id: i64,
        final_chunk: &str,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        let result = adapter
            .edit_rich_message_text(&self.chat_id, message_id, final_chunk, reply_markup)
            .await;
        match result {
            Err(error) if !is_telegram_message_not_modified(&error) => return Err(error),
            Ok(()) | Err(_) => {}
        }
        self.record_sent(final_chunk);
        Ok(())
    }

    async fn finish_multiple(
        &mut self,
        adapter: &TelegramAdapter,
        message_id: i64,
        mut chunks: Vec<String>,
        reply_markup: Option<&InlineKeyboardMarkup>,
    ) -> HermesResult<()> {
        cap_rich_chunks(&mut chunks);
        let Some((first, remaining)) = chunks.split_first() else {
            return Ok(());
        };
        let result = adapter
            .edit_rich_message_text(&self.chat_id, message_id, first, None)
            .await;
        match result {
            Err(error) if !is_telegram_message_not_modified(&error) => return Err(error),
            Ok(()) | Err(_) => {}
        }
        self.record_sent(first);
        let last_index = chunks.len().saturating_sub(1);
        for (offset, chunk) in remaining.iter().enumerate() {
            let index = offset + 1;
            let markup = if index == last_index {
                reply_markup
            } else {
                None
            };
            adapter
                .send_rich_message(&self.chat_id, chunk, self.message_thread_id, markup)
                .await?;
        }
        Ok(())
    }

    fn apply_rate_limit_cooldown(&mut self, error: &HermesError) {
        let seconds = telegram_retry_after_seconds(error)
            .unwrap_or(2)
            .clamp(1, 60);
        self.cooldown_until = Some(Instant::now() + Duration::from_secs(seconds));
    }

    fn record_sent(&mut self, text: &str) {
        self.last_sent_text.clear();
        self.last_sent_text.push_str(text);
        self.last_sent_at = Some(Instant::now());
        self.cooldown_until = None;
    }
}

impl fmt::Debug for TelegramAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TelegramAdapter")
            .field("api_base", &self.api_base)
            .field("bot_token", &"[REDACTED]")
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for TelegramAdapter {
    fn platform(&self) -> &str {
        TELEGRAM_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        ensure_outbound(&msg, TELEGRAM_PLATFORM, TELEGRAM_MESSAGE_MAX_CHARS)?;
        if msg.media.is_empty() {
            return self
                .send_message_plain(&msg.channel_id, &msg.text, None)
                .await;
        }
        self.validate_outbound_media(&msg)?;
        let prepared = self.prepare_outbound_media(&msg).await?;
        if !msg.text.trim().is_empty() {
            self.send_message_plain(&msg.channel_id, &msg.text, None)
                .await?;
        }
        self.deliver_outbound_media(&msg.channel_id, prepared).await
    }
}

#[derive(Serialize)]
struct TelegramGetUpdates<'a> {
    offset: Option<i64>,
    timeout: u16,
    limit: u16,
    allowed_updates: &'a [&'a str],
}

#[derive(Serialize)]
struct TelegramSendChatAction<'a> {
    chat_id: &'a str,
    action: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    message_thread_id: Option<i64>,
}

/// Telegram `sendMessage` payload for plain, HTML, and rich messages.
#[derive(Serialize)]
struct TelegramSendMessage<'a> {
    /// Destination chat identifier.
    chat_id: &'a str,

    /// Message text.
    text: &'a str,

    /// Optional Bot API parse mode (`HTML` for rich messages).
    #[serde(skip_serializing_if = "Option::is_none")]
    parse_mode: Option<&'a str>,

    /// Optional forum-topic identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    message_thread_id: Option<i64>,

    /// Optional inline keyboard.
    #[serde(skip_serializing_if = "Option::is_none")]
    reply_markup: Option<&'a InlineKeyboardMarkup>,
}

/// Telegram `editMessageText` payload.
#[derive(Serialize)]
struct TelegramEditMessageText<'a> {
    chat_id: &'a str,
    message_id: i64,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    parse_mode: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reply_markup: Option<&'a InlineKeyboardMarkup>,
}

/// Telegram `answerCallbackQuery` payload.
#[derive(Serialize)]
struct TelegramAnswerCallbackQuery<'a> {
    callback_query_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<&'a str>,
    show_alert: bool,
}

/// One emoji reaction in a `setMessageReaction` payload.
#[derive(Serialize)]
struct TelegramReaction<'a> {
    #[serde(rename = "type")]
    reaction_type: &'static str,
    emoji: &'a str,
}

/// Telegram `setMessageReaction` payload.
#[derive(Serialize)]
struct TelegramSetMessageReaction<'a> {
    chat_id: &'a str,
    message_id: i64,
    reaction: Vec<TelegramReaction<'a>>,
}

fn ensure_chat_id(chat_id: &str) -> HermesResult<()> {
    if chat_id.trim().is_empty() || chat_id.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "Telegram chat id must be non-empty and contain no control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Validate outbound Telegram message text length.
fn ensure_telegram_message_text(text: &str) -> HermesResult<()> {
    if text.is_empty() {
        return Err(HermesError::Validation(
            "Telegram message text must not be empty".to_owned(),
        ));
    }
    let chars = text.chars().count();
    if chars > TELEGRAM_MESSAGE_MAX_CHARS {
        return Err(HermesError::Validation(format!(
            "Telegram message has {chars} characters; the limit is {TELEGRAM_MESSAGE_MAX_CHARS}"
        )));
    }
    Ok(())
}

/// Validate a Telegram message identifier.
fn ensure_message_id(message_id: i64) -> HermesResult<()> {
    if message_id <= 0 {
        return Err(HermesError::Validation(
            "Telegram message id must be positive".to_owned(),
        ));
    }
    Ok(())
}

/// Validate an opaque Telegram callback-query identifier.
fn ensure_callback_query_id(callback_query_id: &str) -> HermesResult<()> {
    if callback_query_id.trim().is_empty()
        || callback_query_id.len() > 256
        || callback_query_id.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "Telegram callback query id must be non-empty, at most 256 bytes, and contain no control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Validate one emoji reaction token.
fn ensure_reaction_emoji(emoji: &str) -> HermesResult<()> {
    if emoji.trim().is_empty() {
        return Err(HermesError::Validation(
            "Telegram reaction emoji must not be empty".to_owned(),
        ));
    }
    if emoji.len() > 32 {
        return Err(HermesError::Validation(format!(
            "Telegram reaction emoji is {} bytes; the limit is 32",
            emoji.len()
        )));
    }
    if emoji.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "Telegram reaction emoji must not contain control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Sanitize and bound a callback-answer toast to Telegram's 200-character cap.
fn sanitize_callback_answer_text(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len().min(512));
    let mut chars = 0usize;
    for ch in text.chars() {
        if chars >= 200 {
            break;
        }
        let mapped = match ch {
            '\r' | '\n' | '\t' => ' ',
            control if control.is_control() => continue,
            other => other,
        };
        out.push(mapped);
        chars += 1;
    }
    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Whether an error was produced by an HTTP 400 or Telegram `error_code` 400.
fn is_telegram_http_400(error: &HermesError) -> bool {
    let HermesError::Provider(text) = error else {
        return false;
    };
    text.contains("returned HTTP 400") || text.contains("failed (code 400):")
}

fn is_telegram_message_not_modified(error: &HermesError) -> bool {
    let HermesError::Provider(text) = error else {
        return false;
    };
    is_telegram_http_400(error) && text.contains("message is not modified")
}

fn is_telegram_rate_limited(error: &HermesError) -> bool {
    let HermesError::Provider(text) = error else {
        return false;
    };
    text.contains("returned HTTP 429") || text.contains("failed (code 429):")
}

fn telegram_retry_after_seconds(error: &HermesError) -> Option<u64> {
    if !is_telegram_rate_limited(error) {
        return None;
    }
    let HermesError::Provider(text) = error else {
        return None;
    };
    let json_start = text.find('{')?;
    let body = serde_json::from_str::<serde_json::Value>(&text[json_start..]).ok()?;
    body.get("parameters")?.get("retry_after")?.as_u64()
}

fn draft_preview(markdown: &str, max_chars: usize) -> String {
    if markdown_char_count(markdown) <= max_chars {
        return markdown.to_owned();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let (head, _) = split_at_markdown_chars(markdown, max_chars - 3);
    let mut preview = String::with_capacity(head.len() + 3);
    preview.push_str(head);
    preview.push_str("...");
    preview
}

fn cap_rich_chunks(chunks: &mut Vec<String>) {
    const NOTICE: &str = "\n\n[truncated]";
    if chunks.len() <= TELEGRAM_MAX_RICH_CHUNKS {
        return;
    }
    chunks.truncate(TELEGRAM_MAX_RICH_CHUNKS);
    if let Some(last) = chunks.last_mut() {
        let keep = TELEGRAM_MESSAGE_MAX_CHARS.saturating_sub(markdown_char_count(NOTICE));
        let (head, _) = split_at_markdown_chars(last, keep);
        let mut final_chunk = String::with_capacity(head.len() + NOTICE.len());
        final_chunk.push_str(head);
        final_chunk.push_str(NOTICE);
        *last = final_chunk;
    }
}

/// Maximum nested inline Markdown formatting depth.
const MAX_INLINE_MARKDOWN_DEPTH: u8 = 8;

/// Maximum delimiter look-ahead for one inline Markdown construct.
const MAX_INLINE_DELIMITER_SCAN_CHARS: usize = 4_096;

/// Maximum label length accepted for one Markdown link.
const MAX_MARKDOWN_LINK_LABEL_CHARS: usize = 4_096;

/// Maximum URL length accepted for one Markdown link.
const MAX_MARKDOWN_LINK_URL_CHARS: usize = 2_048;

/// Maximum nested parenthesis depth accepted inside a Markdown link URL.
const MAX_MARKDOWN_LINK_PAREN_DEPTH: usize = 8;

/// Remove up to three leading spaces or tabs, as permitted for Markdown block
/// constructs.
fn trim_markdown_indent(line: &str) -> &str {
    let mut bytes = 0usize;
    for ch in line.chars() {
        if bytes >= 3 || (ch != ' ' && ch != '\t') {
            break;
        }
        bytes += ch.len_utf8();
    }
    &line[bytes..]
}

/// Detect an opening fenced-code line and return its fence marker.
fn opening_fence_marker(line: &str) -> Option<char> {
    let trimmed = trim_markdown_indent(line);
    if trimmed.starts_with("```") {
        Some('`')
    } else if trimmed.starts_with("~~~") {
        Some('~')
    } else {
        None
    }
}

/// Whether a line closes the currently open fenced-code block.
fn is_closing_fence(line: &str, marker: char) -> bool {
    let trimmed = trim_markdown_indent(line);
    let run = trimmed.chars().take_while(|ch| *ch == marker).count();
    run >= 3 && trimmed[run..].trim().is_empty()
}

/// Extract ATX heading content from `#` through `######`.
fn heading_text(line: &str) -> Option<&str> {
    let trimmed = trim_markdown_indent(line);
    let hashes = trimmed.bytes().take_while(|byte| *byte == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if rest.is_empty() {
        return Some("");
    }
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    Some(rest.trim())
}

/// Extract blockquote content from a `>`-prefixed line.
fn blockquote_text(line: &str) -> Option<&str> {
    let trimmed = trim_markdown_indent(line);
    let rest = trimmed.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

/// Convert Markdown into Telegram's strict HTML subset.
///
/// Supports headings (`#`..`######` rendered as `<b>`), bold, italic,
/// strikethrough, inline code, fenced code blocks, `<blockquote>` sections, and
/// `http`/`https` links.  Every literal `&`, `<`, and `>` is HTML-escaped, and
/// double quotes are escaped inside `href` attributes.  Unsafe link schemes
/// (`javascript:`, `data:`, `file:`, `tg://`, ...) are degraded to their escaped
/// label text.  The scanner is single-pass over input sized windows, uses no
/// regular expressions or backtracking, and always emits balanced tags.
#[allow(clippy::cognitive_complexity)]
pub fn markdown_to_telegram_html(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len());
    let lines: Vec<&str> = markdown.split('\n').collect();
    let mut index = 0usize;
    while index < lines.len() {
        if let Some(marker) = opening_fence_marker(lines[index]) {
            let mut close = index + 1;
            while close < lines.len() && !is_closing_fence(lines[close], marker) {
                close += 1;
            }
            let content_end = close.min(lines.len());
            out.push_str("<pre><code>");
            for (offset, line) in lines[index + 1..content_end].iter().enumerate() {
                if offset > 0 {
                    out.push('\n');
                }
                push_html_escaped_str(&mut out, line);
            }
            out.push_str("</code></pre>");
            index = if close < lines.len() {
                close + 1
            } else {
                lines.len()
            };
        } else if let Some(heading) = heading_text(lines[index]) {
            out.push_str("<b>");
            out.push_str(&render_inline_markdown(heading));
            out.push_str("</b>");
            index += 1;
        } else if blockquote_text(lines[index]).is_some() {
            out.push_str("<blockquote>");
            let mut first = true;
            while index < lines.len() {
                let Some(content) = blockquote_text(lines[index]) else {
                    break;
                };
                if !first {
                    out.push('\n');
                }
                out.push_str(&render_inline_markdown(content));
                first = false;
                index += 1;
            }
            out.push_str("</blockquote>");
        } else {
            out.push_str(&render_inline_markdown(lines[index]));
            index += 1;
        }
        if index < lines.len() {
            out.push('\n');
        }
    }
    out
}

/// Render inline Markdown with a bounded recursion depth.
fn render_inline_markdown(text: &str) -> String {
    render_inline_depth(text, 0)
}

/// Render inline Markdown at `depth`, escaping plain text exactly once.
#[allow(clippy::cognitive_complexity)]
fn render_inline_depth(text: &str, depth: u8) -> String {
    if depth >= MAX_INLINE_MARKDOWN_DEPTH {
        let mut escaped = String::with_capacity(text.len());
        push_html_escaped_str(&mut escaped, text);
        return escaped;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0usize;
    while index < chars.len() {
        match chars[index] {
            '\\' => {
                if let Some(next) = chars.get(index + 1).copied() {
                    push_html_escaped_char(&mut out, next);
                    index += 2;
                } else {
                    out.push('\\');
                    index += 1;
                }
            }
            '`' => {
                if let Some(close) = find_unescaped_char(&chars, index + 1, '`') {
                    let code: String = chars[index + 1..close].iter().collect();
                    out.push_str("<code>");
                    push_html_escaped_str(&mut out, &code);
                    out.push_str("</code>");
                    index = close + 1;
                } else {
                    out.push('`');
                    index += 1;
                }
            }
            '[' => {
                if let Some((label, url, end)) = parse_markdown_link(&chars, index) {
                    if let Some(safe_url) = sanitize_markdown_link_url(&url) {
                        out.push_str("<a href=\"");
                        push_html_escaped_attr(&mut out, &safe_url);
                        out.push_str("\">");
                        push_html_escaped_str(&mut out, &label);
                        out.push_str("</a>");
                    } else {
                        push_html_escaped_str(&mut out, &label);
                    }
                    index = end;
                } else {
                    push_html_escaped_char(&mut out, '[');
                    index += 1;
                }
            }
            marker @ ('*' | '_') => {
                let doubled = chars.get(index + 1) == Some(&marker);
                let width = if doubled { 2 } else { 1 };
                let previous = index
                    .checked_sub(1)
                    .and_then(|position| chars.get(position))
                    .copied();
                let next = chars.get(index + width).copied();
                if emphasis_can_open(marker, previous, next) {
                    if let Some(close) = find_emphasis_close(&chars, index + width, marker, width) {
                        let inner: String = chars[index + width..close].iter().collect();
                        let tag = if doubled { "b" } else { "i" };
                        out.push('<');
                        out.push_str(tag);
                        out.push('>');
                        out.push_str(&render_inline_depth(&inner, depth.saturating_add(1)));
                        out.push_str("</");
                        out.push_str(tag);
                        out.push('>');
                        index = close + width;
                    } else {
                        for _ in 0..width {
                            push_html_escaped_char(&mut out, marker);
                        }
                        index += width;
                    }
                } else {
                    for _ in 0..width {
                        push_html_escaped_char(&mut out, marker);
                    }
                    index += width;
                }
            }
            '~' => {
                if chars.get(index + 1) != Some(&'~') {
                    push_html_escaped_char(&mut out, '~');
                    index += 1;
                    continue;
                }
                let previous = index
                    .checked_sub(1)
                    .and_then(|position| chars.get(position))
                    .copied();
                let next = chars.get(index + 2).copied();
                if emphasis_can_open('~', previous, next) {
                    if let Some(close) = find_emphasis_close(&chars, index + 2, '~', 2) {
                        let inner: String = chars[index + 2..close].iter().collect();
                        out.push_str("<s>");
                        out.push_str(&render_inline_depth(&inner, depth.saturating_add(1)));
                        out.push_str("</s>");
                        index = close + 2;
                    } else {
                        out.push_str("~~");
                        index += 2;
                    }
                } else {
                    out.push_str("~~");
                    index += 2;
                }
            }
            other => {
                push_html_escaped_char(&mut out, other);
                index += 1;
            }
        }
    }
    out
}

/// Parse `[label](url)` starting at `start`, bounding label and URL scans.
#[allow(clippy::cognitive_complexity)]
fn parse_markdown_link(chars: &[char], start: usize) -> Option<(String, String, usize)> {
    if chars.get(start) != Some(&'[') {
        return None;
    }
    let mut label = String::new();
    let mut escaped = false;
    let mut cursor = start + 1;
    let label_limit = (cursor + MAX_MARKDOWN_LINK_LABEL_CHARS).min(chars.len());
    let mut label_close = None;
    while cursor < label_limit {
        let ch = chars[cursor];
        if escaped {
            label.push(ch);
            escaped = false;
            cursor += 1;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                cursor += 1;
            }
            ']' => {
                label_close = Some(cursor);
                break;
            }
            other => {
                label.push(other);
                cursor += 1;
            }
        }
    }
    let close = label_close?;
    if chars.get(close + 1) != Some(&'(') {
        return None;
    }
    let url_start = close + 2;
    let url_limit = (url_start + MAX_MARKDOWN_LINK_URL_CHARS).min(chars.len());
    let mut url = String::new();
    let mut depth = 0usize;
    let mut escaped = false;
    let mut cursor = url_start;
    while cursor < url_limit {
        let ch = chars[cursor];
        if escaped {
            url.push(ch);
            escaped = false;
            cursor += 1;
            continue;
        }
        match ch {
            '\\' => {
                escaped = true;
                cursor += 1;
            }
            '(' => {
                depth = depth.saturating_add(1);
                if depth > MAX_MARKDOWN_LINK_PAREN_DEPTH {
                    return None;
                }
                url.push('(');
                cursor += 1;
            }
            ')' => {
                if depth == 0 {
                    return Some((label, url, cursor + 1));
                }
                depth -= 1;
                url.push(')');
                cursor += 1;
            }
            other => {
                url.push(other);
                cursor += 1;
            }
        }
    }
    None
}

/// Validate and normalize a Markdown link URL, allowing only `http://` and
/// `https://` and stripping embedded userinfo.
fn sanitize_markdown_link_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_MARKDOWN_LINK_URL_CHARS
        || trimmed
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return None;
    }
    let mut parsed = reqwest::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return None;
    }
    if (!parsed.username().is_empty() || parsed.password().is_some())
        && (parsed.set_username("").is_err() || parsed.set_password(None).is_err())
    {
        return None;
    }
    let normalized = parsed.as_str();
    if normalized.len() > MAX_MARKDOWN_LINK_URL_CHARS {
        return None;
    }
    Some(normalized.to_owned())
}

/// Whether a delimiter run may open emphasis.
fn emphasis_can_open(marker: char, previous: Option<char>, next: Option<char>) -> bool {
    let Some(next) = next else {
        return false;
    };
    if next.is_whitespace() {
        return false;
    }
    if marker == '_' && previous.is_some_and(char::is_alphanumeric) && next.is_alphanumeric() {
        return false;
    }
    true
}

/// Find a closing delimiter within a bounded window.
fn find_emphasis_close(chars: &[char], start: usize, marker: char, width: usize) -> Option<usize> {
    let end = (start + MAX_INLINE_DELIMITER_SCAN_CHARS).min(chars.len());
    let mut index = start;
    while index + width <= end {
        let matches_run =
            chars[index] == marker && (width == 1 || chars.get(index + 1) == Some(&marker));
        if matches_run && !is_markdown_escaped(chars, index) {
            let previous = index
                .checked_sub(1)
                .and_then(|position| chars.get(position))
                .copied();
            let after = chars.get(index + width).copied();
            let previous_ok = previous.is_some_and(|ch| !ch.is_whitespace());
            let after_ok = !(marker == '_' && after.is_some_and(char::is_alphanumeric));
            if previous_ok && after_ok {
                return Some(index);
            }
        }
        index += 1;
    }
    None
}

/// Find an unescaped delimiter within a bounded window.
fn find_unescaped_char(chars: &[char], start: usize, needle: char) -> Option<usize> {
    let end = (start + MAX_INLINE_DELIMITER_SCAN_CHARS).min(chars.len());
    let mut index = start;
    while index < end {
        if chars[index] == needle && !is_markdown_escaped(chars, index) {
            return Some(index);
        }
        index += 1;
    }
    None
}

/// Whether the character at `index` is preceded by an odd backslash run.
fn is_markdown_escaped(chars: &[char], index: usize) -> bool {
    let mut backslashes = 0usize;
    let mut cursor = index;
    while cursor > 0 {
        cursor -= 1;
        if chars[cursor] == '\\' {
            backslashes += 1;
        } else {
            break;
        }
    }
    backslashes % 2 == 1
}

/// Append one HTML-escaped character, dropping the `\0` sentinel.
fn push_html_escaped_char(out: &mut String, ch: char) {
    match ch {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        '\0' => {}
        other => out.push(other),
    }
}

/// Append HTML-escaped text to `out`.
fn push_html_escaped_str(out: &mut String, text: &str) {
    for ch in text.chars() {
        push_html_escaped_char(out, ch);
    }
}

/// Append an HTML attribute value with quotes and markup escaped.
fn push_html_escaped_attr(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\0' => {}
            other => out.push(other),
        }
    }
}

/// Count Unicode scalar values in Markdown text.
fn markdown_char_count(text: &str) -> usize {
    text.chars().count()
}

/// Split `text` after at most `max_chars` UTF-8 characters.
fn split_at_markdown_chars(text: &str, max_chars: usize) -> (&str, &str) {
    match text.char_indices().nth(max_chars) {
        Some((offset, _)) => text.split_at(offset),
        None => (text, ""),
    }
}

/// Fence state used while chunking Markdown.
#[derive(Debug, Clone)]
struct MarkdownFence {
    /// Opening/closing marker (` ``` ` or `~~~`).
    marker: &'static str,
    /// Language tag following the opening marker.
    language: String,
}

/// Detect an opening fence while chunking, preserving its language tag.
fn chunk_fence_open(line: &str) -> Option<MarkdownFence> {
    let trimmed = trim_markdown_indent(line);
    let (marker, rest) = if let Some(stripped) = trimmed.strip_prefix("```") {
        ("```", stripped)
    } else {
        ("~~~", trimmed.strip_prefix("~~~")?)
    };
    Some(MarkdownFence {
        marker,
        language: rest.trim().to_owned(),
    })
}

/// Whether a line closes `fence` while chunking.
fn is_chunk_fence_close(line: &str, fence: &MarkdownFence) -> bool {
    let trimmed = trim_markdown_indent(line);
    trimmed.starts_with(fence.marker) && trimmed[fence.marker.len()..].trim().is_empty()
}

/// Number of characters needed to close a fence on the current line.
fn fence_close_cost(current: &str, marker: &str) -> usize {
    markdown_char_count(marker) + usize::from(!current.ends_with('\n'))
}

/// Append a closing fence line to the current chunk.
fn push_fence_close(current: &mut String, marker: &str) {
    if !current.ends_with('\n') {
        current.push('\n');
    }
    current.push_str(marker);
}

/// Finish the current fenced chunk and append it to `chunks`.
fn flush_fenced_chunk(chunks: &mut Vec<String>, current: &mut String, marker: &str) {
    if current.is_empty() {
        return;
    }
    push_fence_close(current, marker);
    chunks.push(std::mem::take(current));
}

/// Start a new chunk with the same fenced-code language tag.
fn begin_fenced_chunk(current: &mut String, fence: &MarkdownFence, max_chars: usize) {
    current.clear();
    let marker_chars = markdown_char_count(fence.marker);
    let max_language = max_chars.saturating_sub(marker_chars + 1 + marker_chars + 2);
    let (language, _) = split_at_markdown_chars(&fence.language, max_language);
    current.push_str(fence.marker);
    current.push_str(language);
    current.push('\n');
}

/// Append plain text to chunks at UTF-8 boundaries.
fn append_plain_chunk_text(
    text: &str,
    chunks: &mut Vec<String>,
    current: &mut String,
    max_chars: usize,
) {
    let mut remaining = text;
    while !remaining.is_empty() {
        let used = markdown_char_count(current);
        if used >= max_chars {
            chunks.push(std::mem::take(current));
            continue;
        }
        let (piece, rest) = split_at_markdown_chars(remaining, max_chars - used);
        if piece.is_empty() {
            break;
        }
        current.push_str(piece);
        remaining = rest;
        if !remaining.is_empty() && markdown_char_count(current) >= max_chars {
            chunks.push(std::mem::take(current));
        }
    }
}

/// Append fenced-code text while reserving room for a closing fence.
fn append_fenced_chunk_text(
    text: &str,
    chunks: &mut Vec<String>,
    current: &mut String,
    fence: &MarkdownFence,
    max_chars: usize,
) {
    let mut remaining = text;
    while !remaining.is_empty() {
        let used = markdown_char_count(current);
        // Reserve the worst case: a newline plus the closing fence marker.
        let close_cost = markdown_char_count(fence.marker) + 1;
        if used.saturating_add(close_cost) >= max_chars {
            flush_fenced_chunk(chunks, current, fence.marker);
            begin_fenced_chunk(current, fence, max_chars);
            continue;
        }
        let available = max_chars - used - close_cost;
        if available == 0 {
            flush_fenced_chunk(chunks, current, fence.marker);
            begin_fenced_chunk(current, fence, max_chars);
            continue;
        }
        let (piece, rest) = split_at_markdown_chars(remaining, available);
        if piece.is_empty() {
            break;
        }
        current.push_str(piece);
        remaining = rest;
        if !remaining.is_empty() {
            flush_fenced_chunk(chunks, current, fence.marker);
            begin_fenced_chunk(current, fence, max_chars);
        }
    }
}

/// Hard-split text at UTF-8 boundaries for `max_chars < 16`.
fn chunk_markdown_hard(text: &str, max_chars: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        let (piece, rest) = split_at_markdown_chars(remaining, max_chars.max(1));
        if piece.is_empty() {
            break;
        }
        chunks.push(piece.to_owned());
        remaining = rest;
    }
    chunks
}

fn is_pipe_table_row(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('|') && trimmed[1..].contains('|')
}

fn is_pipe_table_separator(line: &str) -> bool {
    let trimmed = line.trim().trim_matches('|');
    !trimmed.is_empty()
        && trimmed.split('|').all(|cell| {
            let cell = cell.trim().trim_matches(':');
            !cell.is_empty() && cell.chars().all(|ch| ch == '-')
        })
}

fn pipe_table_header(header: &str, separator: &str) -> String {
    format!(
        "{}\n{}",
        header.trim_end_matches(['\r', '\n']),
        separator.trim_end_matches(['\r', '\n'])
    )
}

fn append_pipe_table_row(
    row: &str,
    header: &str,
    chunks: &mut Vec<String>,
    current: &mut String,
    max_chars: usize,
) {
    if markdown_char_count(current) + markdown_char_count(row) <= max_chars {
        current.push_str(row);
        return;
    }
    if !current.is_empty() {
        chunks.push(std::mem::take(current));
    }
    let repeated_len = markdown_char_count(header)
        .saturating_add(1)
        .saturating_add(markdown_char_count(row));
    if repeated_len <= max_chars {
        current.push_str(header);
        current.push('\n');
        current.push_str(row);
    } else {
        append_plain_chunk_text(row, chunks, current, max_chars);
    }
}

/// Split Markdown into UTF-8-safe chunks of at most `max_chars` characters.
///
/// Splitting is fence-aware: when a boundary falls inside a fenced code block,
/// the current chunk is closed with the same fence marker and the next chunk is
/// reopened with the same marker and language tag. For `max_chars >= 16` every
/// returned chunk respects the limit, including synthetic fence lines. Pipe table
/// continuations repeat the two-line header and separator when they fit with the
/// next row. Input that already fits is returned untouched, and empty input yields
/// no chunks. This helper is independent of [`PrefixStableStreamer`]; streaming
/// invariants are unchanged.
#[allow(clippy::cognitive_complexity)]
#[must_use]
pub fn chunk_markdown_message(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    if max_chars == 0 {
        return vec![text.to_owned()];
    }
    if markdown_char_count(text) <= max_chars {
        return vec![text.to_owned()];
    }
    if max_chars < 16 {
        return chunk_markdown_hard(text, max_chars);
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut open_fence: Option<MarkdownFence> = None;
    let mut table_header: Option<String> = None;
    let mut lines = text.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        if let Some(fence) = open_fence.clone() {
            if is_chunk_fence_close(line, &fence) {
                if markdown_char_count(&current) + markdown_char_count(line) > max_chars {
                    flush_fenced_chunk(&mut chunks, &mut current, fence.marker);
                    begin_fenced_chunk(&mut current, &fence, max_chars);
                }
                if markdown_char_count(&current) + markdown_char_count(line) <= max_chars {
                    current.push_str(line);
                } else {
                    current.push_str(fence.marker);
                    if line.ends_with('\n') {
                        current.push('\n');
                    }
                }
                open_fence = None;
            } else {
                append_fenced_chunk_text(line, &mut chunks, &mut current, &fence, max_chars);
            }
            continue;
        }
        if let Some(fence) = chunk_fence_open(line) {
            table_header = None;
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            if markdown_char_count(line) + fence_close_cost(line, fence.marker) > max_chars {
                begin_fenced_chunk(&mut current, &fence, max_chars);
            } else {
                current.push_str(line);
            }
            open_fence = Some(fence);
            continue;
        }
        if let Some(header) = table_header.as_ref() {
            if is_pipe_table_row(line) {
                append_pipe_table_row(line, header, &mut chunks, &mut current, max_chars);
                continue;
            }
            table_header = None;
        }
        let starts_table = lines
            .peek()
            .is_some_and(|next| is_pipe_table_row(line) && is_pipe_table_separator(next));
        if starts_table {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            let Some(separator) = lines.next() else {
                continue;
            };
            let initial = format!("{line}{separator}");
            append_plain_chunk_text(&initial, &mut chunks, &mut current, max_chars);
            let header = pipe_table_header(line, separator);
            if markdown_char_count(&header) <= max_chars {
                table_header = Some(header);
            }
            continue;
        }
        append_plain_chunk_text(line, &mut chunks, &mut current, max_chars);
    }
    if !current.is_empty() {
        if let Some(fence) = open_fence.as_ref() {
            push_fence_close(&mut current, fence.marker);
        }
        chunks.push(current);
    }
    chunks
}

const MAX_EXTRACTED_MEDIA_MARKERS: usize = 16;

/// Maximum validated media attachments retained on one outbound message.
const MAX_OUTBOUND_MEDIA_ATTACHMENTS: usize = 16;

/// Extract `MEDIA:<path>` markers and return cleaned text and unique paths.
///
/// Marker lines are removed, and inline whitespace-delimited markers are removed
/// without joining the surrounding words. Paths retain their exact spelling and
/// first-seen order, so underscore suffixes remain distinct. Empty paths, control
/// characters, and parent-directory components are rejected. At most 16 paths are
/// returned; file access remains subject to the caller's path policy.
#[must_use]
pub fn extract_media_markers(text: &str) -> (String, Vec<String>) {
    let mut media = Vec::new();
    let mut seen = BTreeSet::new();
    let mut cleaned = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (content, has_newline) = match line.strip_suffix('\n') {
            Some(content) => (content, true),
            None => (line, false),
        };
        let trimmed = content.trim_start_matches([' ', '\t']);
        if let Some(rest) = trimmed.strip_prefix("MEDIA:") {
            collect_media_path(rest, &mut media, &mut seen);
            continue;
        }
        cleaned.push_str(&extract_inline_media_markers(
            content, &mut media, &mut seen,
        ));
        if has_newline {
            cleaned.push('\n');
        }
    }
    (cleaned, media)
}

#[allow(clippy::cognitive_complexity)]
fn extract_inline_media_markers(
    line: &str,
    media: &mut Vec<String>,
    seen: &mut BTreeSet<String>,
) -> String {
    let mut out = String::with_capacity(line.len());
    let mut scan_from = 0usize;
    let mut copy_from = 0usize;
    while scan_from < line.len() {
        let Some(relative) = line[scan_from..].find("MEDIA:") else {
            break;
        };
        let marker = scan_from + relative;
        let token_start = marker == 0
            || line[..marker]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if !token_start {
            scan_from = marker + "MEDIA:".len();
            continue;
        }
        out.push_str(&line[copy_from..marker]);
        let mut path_start = marker + "MEDIA:".len();
        while let Some(ch) = line[path_start..].chars().next() {
            if ch == ' ' || ch == '\t' {
                path_start += ch.len_utf8();
            } else {
                break;
            }
        }
        let mut path_end = path_start;
        for (offset, ch) in line[path_start..].char_indices() {
            if ch.is_whitespace() {
                break;
            }
            path_end = path_start + offset + ch.len_utf8();
        }
        collect_media_path(&line[path_start..path_end], media, seen);
        while out.ends_with(' ') || out.ends_with('\t') {
            let _ = out.pop();
        }
        let mut tail_start = path_end;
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
        scan_from = tail_start;
    }
    out.push_str(&line[copy_from..]);
    out
}

fn collect_media_path(raw: &str, media: &mut Vec<String>, seen: &mut BTreeSet<String>) {
    let path = raw.trim();
    if path.is_empty()
        || path.chars().any(|ch| ch == '\0' || ch.is_control())
        || path.split(['/', '\\']).any(|part| part == "..")
        || media.len() >= MAX_EXTRACTED_MEDIA_MARKERS
    {
        return;
    }
    if seen.insert(path.to_owned()) {
        media.push(path.to_owned());
    }
}

/// Filter extracted `MEDIA:` markers, removing malformed markers and local
/// paths that resolve to sensitive home credential locations.
///
/// Markers containing NUL, ASCII control characters, or leading/trailing
/// whitespace are dropped. Only `http://` and `https://` URLs
/// (case-insensitive ASCII scheme) are treated as remote URLs, and each must
/// pass [`SsrfPolicy::validate_url`] with private-address targeting disabled;
/// malformed URLs, embedded credentials, loopback, private, link-local,
/// metadata, and other non-public hosts are refused. Every other URI
/// scheme (`file:`, `ftp://`, `data:`, `javascript:`, ...) is refused. Safe
/// local paths keep their original spelling and first-seen order. `home` is
/// forwarded to [`is_sensitive_home_credential_path`], so callers should pass
/// the resolved home directory when available; `~` prefixes and lexical
/// credential components are refused even when `home` is `None`.
#[must_use]
pub fn filter_safe_media_markers(markers: Vec<String>, home: Option<&Path>) -> Vec<String> {
    markers
        .into_iter()
        .filter(|marker| !is_blocked_media_marker(marker, home))
        .collect()
}

/// Extracts `MEDIA:` markers from `text` and drops unsafe or credential targets.
///
/// This is the fail-closed counterpart to [`extract_media_markers`] and
/// [`filter_safe_media_markers`], ensuring callers cannot accidentally forward
/// home-directory credentials, disallowed URI schemes, or control-character
/// markers when resolving outbound media replies.
#[must_use]
pub fn extract_safe_media_markers(text: &str, home: Option<&Path>) -> (String, Vec<String>) {
    let (cleaned, markers) = extract_media_markers(text);
    (cleaned, filter_safe_media_markers(markers, home))
}

fn is_blocked_media_marker(marker: &str, home: Option<&Path>) -> bool {
    if marker != marker.trim() || marker.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return true;
    }
    if is_http_media_target(marker) {
        return SsrfPolicy::validate_url(marker, false).is_err();
    }
    if has_disallowed_uri_scheme(marker) {
        return true;
    }
    is_sensitive_home_credential_path(Path::new(marker), home)
}

/// Whether one media target is an HTTP or HTTPS URL, ignoring scheme case.
#[must_use]
pub fn is_http_media_target(target: &str) -> bool {
    let bytes = target.as_bytes();
    (bytes.len() >= 7 && bytes[..7].eq_ignore_ascii_case(b"http://"))
        || (bytes.len() >= 8 && bytes[..8].eq_ignore_ascii_case(b"https://"))
}

/// Expand a leading `~/` media target against `home`, failing closed when no
/// home directory was provided.
fn expand_home_relative_media_path(candidate: &str, home: Option<&Path>) -> Option<PathBuf> {
    match (candidate.strip_prefix("~/"), home) {
        (Some(relative), Some(home)) => Some(home.join(relative)),
        (Some(_), None) => None,
        (None, _) => Some(PathBuf::from(candidate)),
    }
}

fn has_disallowed_uri_scheme(marker: &str) -> bool {
    let Some((scheme, rest)) = marker.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    if !chars.next().is_some_and(|ch| ch.is_ascii_alphabetic()) {
        return false;
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.')) {
        return false;
    }
    // Windows drive-letter paths such as `C:\chart.png` are local paths.
    if scheme.len() == 1 && rest.starts_with(['/', '\\']) {
        return false;
    }
    true
}

/// Discord webhook adapter.
#[derive(Clone)]
pub struct DiscordAdapter {
    /// Validated webhook URL; treated as a secret in Debug output.
    webhook_url: String,

    /// Inbound sender authorization.
    auth: SenderAuth,
}

impl DiscordAdapter {
    /// Construct a Discord adapter with the default HTTP client.
    pub fn new(
        webhook_url: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::with_client(default_http_client()?, webhook_url, pairing)
    }

    /// Construct a Discord adapter with a compatibility HTTP client argument.
    pub fn with_client(
        _client: reqwest::Client,
        webhook_url: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        let webhook_url = normalize_endpoint(webhook_url, false)?;
        ensure_https_scheme(&webhook_url, false, "discord webhook URL")?;
        Ok(Self {
            webhook_url,
            auth: SenderAuth::new(pairing)?,
        })
    }

    /// Validated Discord webhook URL.
    pub fn endpoint(&self) -> &str {
        &self.webhook_url
    }

    /// Authorize an inbound Discord message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        ensure_inbound_platform(msg, DISCORD_PLATFORM)?;
        self.auth.authorize(DISCORD_PLATFORM, &msg.sender_id)
    }

    /// Authorize a Discord sender identifier through the pairing gate.
    pub fn authorize_sender(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(DISCORD_PLATFORM, sender_id)
    }

    /// Whether a Discord sender has completed pairing.
    pub fn is_sender_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(DISCORD_PLATFORM, sender_id)
    }

    /// Issue a fresh Discord pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a Discord pairing code for `sender_id`.
    pub fn pair_sender(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(DISCORD_PLATFORM, sender_id, code)
    }
}

impl fmt::Debug for DiscordAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DiscordAdapter")
            .field("webhook_url", &"[REDACTED]")
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for DiscordAdapter {
    fn platform(&self) -> &str {
        DISCORD_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        ensure_outbound(&msg, DISCORD_PLATFORM, 2_000)?;
        ensure_no_media_for_media_unaware_adapter(&msg, DISCORD_PLATFORM)?;
        normalize_endpoint(&self.webhook_url, false)?;

        let payload = DiscordWebhookMessage { content: &msg.text };
        post_validated_json(&self.webhook_url, false, &payload, "discord webhook").await
    }
}

/// Discord webhook payload.
#[derive(Serialize)]
struct DiscordWebhookMessage<'a> {
    /// Message content.
    content: &'a str,
}

/// Slack incoming-webhook adapter.
#[derive(Clone)]
pub struct SlackAdapter {
    /// Validated webhook URL; treated as a secret in Debug output.
    webhook_url: String,

    /// Inbound sender authorization.
    auth: SenderAuth,
}

impl SlackAdapter {
    /// Construct a Slack adapter with the default HTTP client.
    pub fn new(
        webhook_url: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::with_client(default_http_client()?, webhook_url, pairing)
    }

    /// Construct a Slack adapter with a compatibility HTTP client argument.
    pub fn with_client(
        _client: reqwest::Client,
        webhook_url: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        let webhook_url = normalize_endpoint(webhook_url, false)?;
        ensure_https_scheme(&webhook_url, false, "slack webhook URL")?;
        Ok(Self {
            webhook_url,
            auth: SenderAuth::new(pairing)?,
        })
    }

    /// Validated Slack incoming-webhook URL.
    pub fn endpoint(&self) -> &str {
        &self.webhook_url
    }

    /// Authorize an inbound Slack message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        ensure_inbound_platform(msg, SLACK_PLATFORM)?;
        self.auth.authorize(SLACK_PLATFORM, &msg.sender_id)
    }

    /// Authorize a Slack sender identifier through the pairing gate.
    pub fn authorize_sender(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(SLACK_PLATFORM, sender_id)
    }

    /// Whether a Slack sender has completed pairing.
    pub fn is_sender_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(SLACK_PLATFORM, sender_id)
    }

    /// Issue a fresh Slack pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a Slack pairing code for `sender_id`.
    pub fn pair_sender(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(SLACK_PLATFORM, sender_id, code)
    }
}

impl fmt::Debug for SlackAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlackAdapter")
            .field("webhook_url", &"[REDACTED]")
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SlackAdapter {
    fn platform(&self) -> &str {
        SLACK_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        ensure_outbound(&msg, SLACK_PLATFORM, 3_000)?;
        ensure_no_media_for_media_unaware_adapter(&msg, SLACK_PLATFORM)?;
        normalize_endpoint(&self.webhook_url, false)?;

        let payload = SlackWebhookMessage { text: &msg.text };
        post_validated_json(&self.webhook_url, false, &payload, "slack webhook").await
    }
}

/// Slack incoming-webhook payload.
#[derive(Serialize)]
struct SlackWebhookMessage<'a> {
    /// Message text.
    text: &'a str,
}

/// Generic JSON webhook adapter.
#[derive(Clone)]
pub struct WebhookAdapter {
    /// Validated outbound webhook URL.
    endpoint: String,

    /// Whether private destination addresses were explicitly allowed.
    allow_private: bool,

    /// Inbound sender authorization.
    auth: SenderAuth,
}

impl WebhookAdapter {
    /// Construct a generic webhook adapter that rejects private destinations.
    pub fn new(endpoint: impl Into<String>, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Self::with_private_access(endpoint, pairing, false)
    }

    /// Construct a generic webhook adapter with explicit private-target policy.
    ///
    /// `allow_private` should only be set for trusted development or intranet
    /// integrations.  Scheme and embedded-credential checks still apply.
    pub fn with_private_access(
        endpoint: impl Into<String>,
        pairing: impl IntoPairingGate,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::with_client_and_private_access(
            default_http_client()?,
            endpoint,
            pairing,
            allow_private,
        )
    }

    /// Construct a generic webhook adapter with a compatibility HTTP client.
    pub fn with_client(
        client: reqwest::Client,
        endpoint: impl Into<String>,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        Self::with_client_and_private_access(client, endpoint, pairing, false)
    }

    /// Construct a generic webhook adapter with explicit client and SSRF policy.
    pub fn with_client_and_private_access(
        _client: reqwest::Client,
        endpoint: impl Into<String>,
        pairing: impl IntoPairingGate,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let endpoint = normalize_endpoint(endpoint, allow_private)?;
        ensure_https_scheme(&endpoint, allow_private, "webhook endpoint URL")?;
        Ok(Self {
            endpoint,
            allow_private,
            auth: SenderAuth::new(pairing)?,
        })
    }

    /// Validated outbound webhook URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Whether private destination addresses are allowed for this adapter.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Authorize an inbound webhook message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        ensure_inbound_platform(msg, WEBHOOK_PLATFORM)?;
        self.auth.authorize(WEBHOOK_PLATFORM, &msg.sender_id)
    }

    /// Authorize a webhook sender identifier through the pairing gate.
    pub fn authorize_sender(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(WEBHOOK_PLATFORM, sender_id)
    }

    /// Whether a webhook sender has completed pairing.
    pub fn is_sender_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(WEBHOOK_PLATFORM, sender_id)
    }

    /// Issue a fresh webhook pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a webhook pairing code for `sender_id`.
    pub fn pair_sender(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(WEBHOOK_PLATFORM, sender_id, code)
    }
}

impl fmt::Debug for WebhookAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WebhookAdapter")
            .field("endpoint", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for WebhookAdapter {
    fn platform(&self) -> &str {
        WEBHOOK_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        ensure_outbound(&msg, WEBHOOK_PLATFORM, usize::MAX)?;
        ensure_no_media_for_media_unaware_adapter(&msg, WEBHOOK_PLATFORM)?;
        normalize_endpoint(&self.endpoint, self.allow_private)?;
        post_validated_json(&self.endpoint, self.allow_private, &msg, "webhook delivery").await
    }
}

/// Verify an HMAC-SHA256 signature encoded as lowercase or uppercase hex.
///
/// Invalid hex, incorrect signatures, and HMAC initialization failures all
/// return `false`.  The supplied and expected digest bytes are compared with
/// [`Redactor::constant_time_eq`].
pub fn verify_hmac_sha256_hex(secret: &[u8], payload: &[u8], signature_hex: &str) -> bool {
    let Ok(signature) = hex::decode(signature_hex.trim()) else {
        return false;
    };
    verify_hmac_sha256(secret, payload, &signature)
}

/// Verify an HMAC-SHA256 signature encoded as padded or unpadded base64.
///
/// Invalid base64, incorrect signatures, and HMAC initialization failures all
/// return `false`.  The supplied and expected digest bytes are compared with
/// [`Redactor::constant_time_eq`].
pub fn verify_hmac_sha256_base64(secret: &[u8], payload: &[u8], signature_base64: &str) -> bool {
    let trimmed = signature_base64.trim();
    let Ok(signature) = STANDARD
        .decode(trimmed)
        .or_else(|_| STANDARD_NO_PAD.decode(trimmed))
    else {
        return false;
    };
    verify_hmac_sha256(secret, payload, &signature)
}

/// Compare a supplied digest against a freshly computed HMAC-SHA256 digest.
fn verify_hmac_sha256(secret: &[u8], payload: &[u8], supplied: &[u8]) -> bool {
    if secret.is_empty() {
        return false;
    }
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(payload);
    let expected = mac.finalize().into_bytes();
    Redactor::constant_time_eq(expected.as_slice(), supplied)
}

/// Build the default HTTP client with redirects disabled.
fn default_http_client() -> HermesResult<reqwest::Client> {
    hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|error| {
            HermesError::Provider(format!(
                "failed to build gateway HTTP client: {}",
                error.without_url()
            ))
        })
}

/// Build a redirect-disabled client whose DNS answer is pinned to SSRF-vetted
/// addresses, closing the rebinding window between validation and connection.
fn pinned_http_client(domain: Option<&str>, addrs: &[SocketAddr]) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(30));
    if let Some(domain) = domain {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build pinned gateway HTTP client: {}",
            error.without_url()
        ))
    })
}

/// Resolve and SSRF-validate `target` on the blocking pool under a bounded
/// concurrency semaphore and timeout.
///
/// The acquired [`tokio::sync::OwnedSemaphorePermit`] moves into the blocking
/// closure so that a caller-side timeout still caps concurrently parked OS
/// threads inside `getaddrinfo`.
async fn resolve_and_validate_url_bounded(
    target: &str,
    allow_private: bool,
    label: &str,
) -> HermesResult<(reqwest::Url, Vec<SocketAddr>)> {
    let owned_target = target.to_owned();
    run_bounded_dns_lookup(
        &DNS_LOOKUP_SEMAPHORE,
        DNS_RESOLUTION_TIMEOUT,
        label,
        move || SsrfPolicy::resolve_and_validate_url(&owned_target, allow_private),
    )
    .await
}

async fn run_bounded_dns_lookup<T, F>(
    semaphore: &Arc<Semaphore>,
    timeout: Duration,
    label: &str,
    lookup: F,
) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let deadline = tokio::time::Instant::now()
        .checked_add(timeout)
        .ok_or_else(|| {
            HermesError::Timeout(format!("{label} DNS resolution timeout overflowed clock"))
        })?;
    let permit = tokio::time::timeout_at(deadline, Arc::clone(semaphore).acquire_owned())
        .await
        .map_err(|_| {
            HermesError::Timeout(format!(
                "{label} DNS resolution timed out waiting for a lookup slot"
            ))
        })?
        .map_err(|_| HermesError::Protocol(format!("{label} DNS semaphore closed unexpectedly")))?;
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        lookup()
    });
    tokio::time::timeout_at(deadline, handle)
        .await
        .map_err(|_| {
            HermesError::Timeout(format!(
                "{label} DNS resolution timed out after {} ms",
                timeout.as_millis()
            ))
        })?
        .map_err(|error| HermesError::Protocol(format!("{label} DNS task failed: {error}")))?
}

/// Resolve, validate, pin, and POST a JSON payload to an outbound URL.
async fn post_validated_json<B: Serialize>(
    target: &str,
    allow_private: bool,
    payload: &B,
    operation: &str,
) -> HermesResult<()> {
    let (url, addrs) = resolve_and_validate_url_bounded(target, allow_private, "Gateway")
        .await
        .map_err(|error| redact_webhook_error(error, target))?;
    let client = pinned_http_client(url.domain(), &addrs)
        .map_err(|error| redact_webhook_error(error, url.as_str()))?;
    post_json(&client, url.as_str(), payload, operation).await
}

/// Normalize and SSRF-validate an outbound endpoint.
fn normalize_endpoint(endpoint: impl Into<String>, allow_private: bool) -> HermesResult<String> {
    let endpoint = endpoint.into();
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "outbound URL must not be empty".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(trimmed, allow_private)?;
    Ok(trimmed.to_owned())
}

/// Require transport encryption unless private targets were explicitly allowed.
fn ensure_https_scheme(endpoint: &str, allow_private: bool, label: &str) -> HermesResult<()> {
    if !allow_private
        && !endpoint
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        return Err(HermesError::Validation(format!(
            "{label} must use https:// when private endpoints are disallowed"
        )));
    }
    Ok(())
}

/// Validate platform identity and text length for an outbound message.
fn ensure_outbound(
    msg: &OutboundMessage,
    expected_platform: &str,
    max_chars: usize,
) -> HermesResult<()> {
    if !msg.platform.eq_ignore_ascii_case(expected_platform) {
        return Err(HermesError::Validation(format!(
            "expected platform '{expected_platform}', got '{}'",
            msg.platform
        )));
    }
    if msg.channel_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "outbound channel id must not be empty".to_owned(),
        ));
    }
    if msg.text.is_empty() && msg.media.is_empty() {
        return Err(HermesError::Validation(
            "outbound message text must not be empty".to_owned(),
        ));
    }
    let chars = msg.text.chars().count();
    if chars > max_chars {
        return Err(HermesError::Validation(format!(
            "outbound message has {chars} characters; platform '{expected_platform}' allows {max_chars}"
        )));
    }
    Ok(())
}

/// Reject outbound media for adapters that cannot deliver attachments.
///
/// Any nonempty `msg.media` fails closed with a validation error before the
/// adapter validates its endpoint or performs network I/O, so attachments are
/// never silently dropped from text-plus-media replies.
fn ensure_no_media_for_media_unaware_adapter(
    msg: &OutboundMessage,
    platform: &str,
) -> HermesResult<()> {
    if !msg.media.is_empty() {
        return Err(HermesError::Validation(format!(
            "{platform} does not support outbound media attachments"
        )));
    }
    Ok(())
}

/// Validate that an inbound message belongs to the expected platform.
fn ensure_inbound_platform(msg: &InboundMessage, expected_platform: &str) -> HermesResult<()> {
    if !msg.platform.eq_ignore_ascii_case(expected_platform) {
        return Err(HermesError::Validation(format!(
            "expected platform '{expected_platform}', got '{}'",
            msg.platform
        )));
    }
    if msg.sender_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "inbound sender id must not be empty".to_owned(),
        ));
    }
    if msg.channel_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "inbound channel id must not be empty".to_owned(),
        ));
    }
    Ok(())
}

/// POST a JSON payload and translate transport or HTTP failures into Hermes
/// provider errors without exposing credential-bearing URLs.
async fn post_json<B: Serialize>(
    client: &reqwest::Client,
    url: &str,
    payload: &B,
    operation: &str,
) -> HermesResult<()> {
    let response = client
        .post(url)
        .json(payload)
        .send()
        .await
        .map_err(|error| {
            let detail = scrub_webhook_text(&error.without_url().to_string(), url);
            let detail: String = detail.chars().take(MAX_ERROR_BODY_CHARS).collect();
            HermesError::Provider(format!("{operation} transport failure: {detail}"))
        })?;

    let status = response.status();
    if status.is_success() {
        return Ok(());
    }

    let body = read_bounded_body(response, MAX_ERROR_BODY_BYTES, operation)
        .await
        .unwrap_or_default();
    let body = String::from_utf8_lossy(&body);
    let preview: String = scrub_webhook_text(&body, url)
        .chars()
        .take(MAX_ERROR_BODY_CHARS)
        .collect();
    Err(HermesError::Provider(format!(
        "{operation} returned HTTP {status}: {preview}"
    )))
}

fn insert_webhook_candidate(candidates: &mut BTreeSet<String>, value: &str) {
    if value.is_empty() {
        return;
    }
    candidates.insert(value.to_owned());
    let upper = percent_encode_token(value, true);
    let lower = percent_encode_token(value, false);
    candidates.insert(upper);
    candidates.insert(lower);
}

fn percent_decode_lossy(input: &str) -> Option<String> {
    if !input.contains('%') {
        return None;
    }
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while idx < bytes.len() {
        if bytes[idx] == b'%'
            && idx + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[idx + 1]), hex_nibble(bytes[idx + 2]))
        {
            out.push((hi << 4) | lo);
            idx += 3;
            continue;
        }
        out.push(bytes[idx]);
        idx += 1;
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn collect_webhook_candidates(url: &str) -> Vec<String> {
    let mut candidates = BTreeSet::new();
    let trimmed = url.trim();
    insert_webhook_candidate(&mut candidates, trimmed);
    if let Ok(parsed) = reqwest::Url::parse(trimmed) {
        insert_webhook_candidate(&mut candidates, parsed.as_str());
        if !parsed.username().is_empty() {
            insert_webhook_candidate(&mut candidates, parsed.username());
            if let Some(decoded) = percent_decode_lossy(parsed.username()) {
                insert_webhook_candidate(&mut candidates, &decoded);
            }
        }
        if let Some(password) = parsed.password()
            && !password.is_empty()
        {
            insert_webhook_candidate(&mut candidates, password);
            if let Some(decoded) = percent_decode_lossy(password) {
                insert_webhook_candidate(&mut candidates, &decoded);
            }
        }
        let path = parsed.path();
        if path.len() > 1 {
            insert_webhook_candidate(&mut candidates, path);
            for segment in path.split('/').filter(|segment| !segment.is_empty()) {
                if segment.len() >= MIN_WEBHOOK_SECRET_SEGMENT_LEN {
                    insert_webhook_candidate(&mut candidates, segment);
                }
                if let Some(decoded) = percent_decode_lossy(segment)
                    && decoded.len() >= MIN_WEBHOOK_SECRET_SEGMENT_LEN
                {
                    insert_webhook_candidate(&mut candidates, &decoded);
                }
            }
        }
        if let Some(query) = parsed.query()
            && !query.is_empty()
        {
            insert_webhook_candidate(&mut candidates, query);
            for part in query.split('&').filter(|part| !part.is_empty()) {
                let value = part.split_once('=').map_or(part, |(_, value)| value);
                if value.len() >= MIN_WEBHOOK_SECRET_SEGMENT_LEN {
                    insert_webhook_candidate(&mut candidates, value);
                }
            }
            for (_, value) in parsed.query_pairs() {
                if value.len() >= MIN_WEBHOOK_SECRET_SEGMENT_LEN {
                    insert_webhook_candidate(&mut candidates, &value);
                }
            }
        }
    }
    let mut sorted: Vec<String> = candidates.into_iter().collect();
    sorted.sort_by_key(|candidate| Reverse(candidate.len()));
    sorted
}

/// Replace all occurrences of `candidates` in `text` with `"[REDACTED]"` using a
/// single non-overlapping pass over the original input so replacement markers are
/// never re-scanned.
fn replace_candidates_single_pass(text: &str, candidates: &[String]) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for candidate in candidates {
        if candidate.is_empty() {
            continue;
        }
        for (start, matched) in text.match_indices(candidate.as_str()) {
            spans.push((start, start + matched.len()));
        }
    }
    if spans.is_empty() {
        return text.to_owned();
    }
    spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    let mut idx = 0;
    while idx < spans.len() {
        let (start, mut end) = spans[idx];
        idx += 1;
        if start < cursor {
            continue;
        }
        while idx < spans.len() && spans[idx].0 < end {
            end = end.max(spans[idx].1);
            idx += 1;
        }
        out.push_str(&text[cursor..start]);
        out.push_str("[REDACTED]");
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    out
}

/// Redact the complete webhook URL and any credential-bearing URL components in a
/// single non-overlapping pass, then apply shape-based redaction and strip control
/// characters.
fn scrub_webhook_text(text: &str, url: &str) -> String {
    let candidates = collect_webhook_candidates(url);
    let replaced = replace_candidates_single_pass(text, &candidates);
    let redacted = Redactor::redact_text(&replaced, None);
    redacted
        .chars()
        .filter_map(|ch| match ch {
            '\r' | '\n' | '\t' => Some(' '),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

#[derive(Deserialize)]
struct TelegramApiEnvelope<T> {
    ok: bool,
    result: Option<T>,
    description: Option<String>,
    error_code: Option<i64>,
    #[serde(default)]
    parameters: Option<TelegramApiResponseParameters>,
}

/// Telegram Bot API response metadata used for rate-limit retries.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
struct TelegramApiResponseParameters {
    #[serde(default)]
    retry_after: Option<u64>,
}

async fn telegram_api_post<R, B>(
    target: &str,
    allow_private: bool,
    payload: &B,
    operation: &str,
    long_poll_secs: u16,
    bot_token: &str,
) -> HermesResult<R>
where
    R: serde::de::DeserializeOwned,
    B: Serialize + ?Sized,
{
    let result = telegram_api_post_inner(
        target,
        allow_private,
        payload,
        operation,
        long_poll_secs,
        bot_token,
    )
    .await;
    result.map_err(|error| redact_telegram_error(error, bot_token))
}

async fn telegram_api_post_inner<R, B>(
    target: &str,
    allow_private: bool,
    payload: &B,
    operation: &str,
    long_poll_secs: u16,
    bot_token: &str,
) -> HermesResult<R>
where
    R: serde::de::DeserializeOwned,
    B: Serialize + ?Sized,
{
    let mut attempt = 0u8;
    loop {
        let (url, addrs) =
            resolve_and_validate_url_bounded(target, allow_private, "Telegram").await?;
        let request_timeout = Duration::from_secs(u64::from(long_poll_secs.min(50)) + 15);
        let client = telegram_http_client(url.domain(), &addrs, request_timeout)?;
        let response = client
            .post(url)
            .json(payload)
            .send()
            .await
            .map_err(|error| {
                HermesError::Provider(format!(
                    "Telegram {operation} transport failure: {}",
                    error.without_url()
                ))
            })?;
        let retry_after_header = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok());
        let status = response.status();
        let body = read_telegram_body(response, operation).await?;
        if !status.is_success() {
            let error_envelope: Option<TelegramApiEnvelope<serde_json::Value>> =
                serde_json::from_slice(&body).ok();
            let retry_after = retry_after_header.or_else(|| {
                error_envelope
                    .as_ref()
                    .and_then(|envelope| envelope.parameters.as_ref())
                    .and_then(|parameters| parameters.retry_after)
            });
            let rate_limited = status == reqwest::StatusCode::TOO_MANY_REQUESTS
                || error_envelope
                    .as_ref()
                    .and_then(|envelope| envelope.error_code)
                    == Some(429);
            if rate_limited && attempt < MAX_TELEGRAM_429_RETRIES {
                attempt = attempt.saturating_add(1);
                let delay = retry_after
                    .map_or(DEFAULT_TELEGRAM_429_DELAY, Duration::from_secs)
                    .min(MAX_TELEGRAM_429_DELAY);
                tokio::time::sleep(delay).await;
                continue;
            }
            let preview = String::from_utf8_lossy(&body);
            let scrubbed = scrub_telegram_text(&preview, bot_token);
            let preview = sanitize_error_text(&scrubbed, MAX_SANITIZED_ERROR_BYTES);
            return Err(HermesError::Provider(format!(
                "Telegram {operation} returned HTTP {status}: {preview}"
            )));
        }
        let envelope: TelegramApiEnvelope<R> = serde_json::from_slice(&body).map_err(|error| {
            HermesError::Protocol(format!(
                "Telegram {operation} returned malformed JSON: {error}"
            ))
        })?;
        if !envelope.ok {
            let retry_after = envelope
                .parameters
                .as_ref()
                .and_then(|parameters| parameters.retry_after);
            if envelope.error_code == Some(429) && attempt < MAX_TELEGRAM_429_RETRIES {
                attempt = attempt.saturating_add(1);
                let delay = retry_after
                    .map_or(DEFAULT_TELEGRAM_429_DELAY, Duration::from_secs)
                    .min(MAX_TELEGRAM_429_DELAY);
                tokio::time::sleep(delay).await;
                continue;
            }
            let raw_description = envelope
                .description
                .unwrap_or_else(|| "Bot API rejected the request".to_owned());
            let scrubbed = scrub_telegram_text(&raw_description, bot_token);
            let description = sanitize_error_text(&scrubbed, MAX_SANITIZED_ERROR_BYTES);
            return Err(HermesError::Provider(format!(
                "Telegram {operation} failed (code {}): {description}",
                envelope
                    .error_code
                    .map_or_else(|| "unknown".to_owned(), |code| code.to_string()),
            )));
        }
        return envelope.result.ok_or_else(|| {
            HermesError::Protocol(format!(
                "Telegram {operation} succeeded without a result payload"
            ))
        });
    }
}

/// POST one pre-framed multipart body and scrub the bot token from every error.
async fn telegram_api_post_multipart(
    target: &str,
    allow_private: bool,
    body: &MultipartBody,
    operation: &str,
    bot_token: &str,
) -> HermesResult<serde_json::Value> {
    let result =
        telegram_api_post_multipart_inner(target, allow_private, body, operation, bot_token).await;
    result.map_err(|error| redact_telegram_error(error, bot_token))
}

async fn telegram_api_post_multipart_inner(
    target: &str,
    allow_private: bool,
    body: &MultipartBody,
    operation: &str,
    bot_token: &str,
) -> HermesResult<serde_json::Value> {
    let mut attempt = 0u8;
    loop {
        let (url, addrs) =
            resolve_and_validate_url_bounded(target, allow_private, "Telegram").await?;
        let client = telegram_http_client(url.domain(), &addrs, MULTIPART_UPLOAD_TIMEOUT)?;
        let response = client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, body.content_type.as_str())
            .body(body.body.clone())
            .send()
            .await
            .map_err(|error| {
                HermesError::Provider(format!(
                    "Telegram {operation} transport failure: {}",
                    error.without_url()
                ))
            })?;
        let retry_after_header = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.trim().parse::<u64>().ok());
        let status = response.status();
        let response_body = read_telegram_body(response, operation).await?;
        if !status.is_success() {
            let error_envelope: Option<TelegramApiEnvelope<serde_json::Value>> =
                serde_json::from_slice(&response_body).ok();
            let retry_after = retry_after_header.or_else(|| {
                error_envelope
                    .as_ref()
                    .and_then(|envelope| envelope.parameters.as_ref())
                    .and_then(|parameters| parameters.retry_after)
            });
            let rate_limited = status == reqwest::StatusCode::TOO_MANY_REQUESTS
                || error_envelope
                    .as_ref()
                    .and_then(|envelope| envelope.error_code)
                    == Some(429);
            if rate_limited && attempt < MAX_TELEGRAM_429_RETRIES {
                attempt = attempt.saturating_add(1);
                let delay = retry_after
                    .map_or(DEFAULT_TELEGRAM_429_DELAY, Duration::from_secs)
                    .min(MAX_TELEGRAM_429_DELAY);
                tokio::time::sleep(delay).await;
                continue;
            }
            let preview = String::from_utf8_lossy(&response_body);
            let scrubbed = scrub_telegram_text(&preview, bot_token);
            let preview = sanitize_error_text(&scrubbed, MAX_SANITIZED_ERROR_BYTES);
            return Err(HermesError::Provider(format!(
                "Telegram {operation} returned HTTP {status}: {preview}"
            )));
        }
        let envelope: TelegramApiEnvelope<serde_json::Value> =
            serde_json::from_slice(&response_body).map_err(|error| {
                HermesError::Protocol(format!(
                    "Telegram {operation} returned malformed JSON: {error}"
                ))
            })?;
        if !envelope.ok {
            let retry_after = envelope
                .parameters
                .as_ref()
                .and_then(|parameters| parameters.retry_after);
            if envelope.error_code == Some(429) && attempt < MAX_TELEGRAM_429_RETRIES {
                attempt = attempt.saturating_add(1);
                let delay = retry_after
                    .map_or(DEFAULT_TELEGRAM_429_DELAY, Duration::from_secs)
                    .min(MAX_TELEGRAM_429_DELAY);
                tokio::time::sleep(delay).await;
                continue;
            }
            let raw_description = envelope
                .description
                .unwrap_or_else(|| "Bot API rejected the request".to_owned());
            let scrubbed = scrub_telegram_text(&raw_description, bot_token);
            let description = sanitize_error_text(&scrubbed, MAX_SANITIZED_ERROR_BYTES);
            return Err(HermesError::Provider(format!(
                "Telegram {operation} failed (code {}): {description}",
                envelope
                    .error_code
                    .map_or_else(|| "unknown".to_owned(), |code| code.to_string()),
            )));
        }
        return envelope.result.ok_or_else(|| {
            HermesError::Protocol(format!(
                "Telegram {operation} succeeded without a result payload"
            ))
        });
    }
}

fn telegram_http_client(
    domain: Option<&str>,
    addrs: &[SocketAddr],
    timeout: Duration,
) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(timeout);
    if let Some(domain) = domain {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build Telegram HTTP client: {}",
            error.without_url()
        ))
    })
}

async fn read_telegram_body(response: reqwest::Response, operation: &str) -> HermesResult<Vec<u8>> {
    let operation = format!("Telegram {operation}");
    read_bounded_body(response, TELEGRAM_MAX_RESPONSE_BYTES, &operation).await
}

/// Stream a response body while enforcing a hard byte limit.
async fn read_bounded_body(
    mut response: reqwest::Response,
    max_bytes: usize,
    operation: &str,
) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes as u64)
    {
        return Err(HermesError::Protocol(format!(
            "{operation} response exceeds {max_bytes} bytes"
        )));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "{operation} response read failed: {}",
            error.without_url()
        ))
    })? {
        if bytes.len().saturating_add(chunk.len()) > max_bytes {
            return Err(HermesError::Protocol(format!(
                "{operation} response exceeds {max_bytes} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn is_valid_telegram_bot_token(token: &str) -> bool {
    let Some((bot_id, secret)) = token.split_once(':') else {
        return false;
    };
    !bot_id.is_empty()
        && bot_id.bytes().all(|byte| byte.is_ascii_digit())
        && !secret.is_empty()
        && secret
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn percent_encode_token(token: &str, uppercase: bool) -> String {
    let mut encoded = String::with_capacity(token.len());
    for byte in token.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else if uppercase {
            let _ = fmt::Write::write_fmt(&mut encoded, format_args!("%{byte:02X}"));
        } else {
            let _ = fmt::Write::write_fmt(&mut encoded, format_args!("%{byte:02x}"));
        }
    }
    encoded
}

fn scrub_telegram_text(text: &str, token: &str) -> String {
    let replaced = if token.is_empty() {
        text.to_owned()
    } else {
        let upper = percent_encode_token(token, true);
        let lower = percent_encode_token(token, false);
        let mut out = text.replace(token, "[REDACTED]");
        if upper != token {
            out = out.replace(&upper, "[REDACTED]");
        }
        if lower != token && lower != upper {
            out = out.replace(&lower, "[REDACTED]");
        }
        out
    };
    Redactor::redact_text(&replaced, None)
}

/// Normalize line separators to spaces, remove controls and invisible formatting,
/// and truncate UTF-8 safely to at most `max_bytes` bytes.
pub(crate) fn sanitize_error_text(text: &str, max_bytes: usize) -> String {
    crate::telegram_media::sanitize_telegram_inline_text(text, max_bytes)
}

fn map_error_message(error: HermesError, scrub: impl Fn(String) -> String) -> HermesError {
    match error {
        HermesError::Config(message) => HermesError::Config(scrub(message)),
        HermesError::Io(error) => {
            HermesError::Io(std::io::Error::new(error.kind(), scrub(error.to_string())))
        }
        HermesError::Serialization(message) => HermesError::Serialization(scrub(message)),
        HermesError::NotFound(message) => HermesError::NotFound(scrub(message)),
        HermesError::Security(message) => HermesError::Security(scrub(message)),
        HermesError::Provider(message) => HermesError::Provider(scrub(message)),
        HermesError::Tool(message) => HermesError::Tool(scrub(message)),
        HermesError::Storage(message) => HermesError::Storage(scrub(message)),
        HermesError::Conflict(message) => HermesError::Conflict(scrub(message)),
        HermesError::Protocol(message) => HermesError::Protocol(scrub(message)),
        HermesError::Validation(message) => HermesError::Validation(scrub(message)),
        HermesError::Cancelled(message) => HermesError::Cancelled(scrub(message)),
        HermesError::Timeout(message) => HermesError::Timeout(scrub(message)),
    }
}

fn redact_webhook_error(error: HermesError, url: &str) -> HermesError {
    map_error_message(error, |message| scrub_webhook_text(&message, url))
}

fn redact_telegram_error(error: HermesError, token: &str) -> HermesError {
    map_error_message(error, |message| scrub_telegram_text(&message, token))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use hermes_core::HermesError;
    use serde_json::{Value, json};
    use tokio::sync::Semaphore;

    use super::run_bounded_dns_lookup;

    #[tokio::test]
    async fn bounded_dns_lookup_times_out_and_keeps_permit_until_thread_exits() {
        let semaphore = Arc::new(Semaphore::new(1));
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();

        let timed_out = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(50),
            "Telegram",
            move || {
                let _ = started_tx.send(());
                let _ = release_rx.recv();
                Ok(42_u8)
            },
        )
        .await;
        assert!(matches!(timed_out, Err(HermesError::Timeout(_))));
        tokio::time::timeout(Duration::from_secs(1), started_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(semaphore.available_permits(), 0);

        let saturated =
            run_bounded_dns_lookup(&semaphore, Duration::from_millis(30), "Telegram", || {
                Ok(7_u8)
            })
            .await;
        assert!(matches!(saturated, Err(HermesError::Timeout(_))));

        release_tx.send(()).unwrap();
        let recovered =
            run_bounded_dns_lookup(&semaphore, Duration::from_secs(2), "Telegram", || Ok(99_u8))
                .await
                .unwrap();
        assert_eq!(recovered, 99);
        assert_eq!(semaphore.available_permits(), 1);
    }

    #[test]
    fn hmac_helpers_reject_empty_secrets_even_with_valid_signatures() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use hmac::Mac;

        use super::{HmacSha256, verify_hmac_sha256_base64, verify_hmac_sha256_hex};

        let payload = b"webhook payload";
        let mut mac = HmacSha256::new_from_slice(b"").unwrap();
        mac.update(payload);
        let signature = mac.finalize().into_bytes();
        let hex_signature = hex::encode(signature.as_slice());
        let base64_signature = STANDARD.encode(signature.as_slice());

        assert!(!verify_hmac_sha256_hex(b"", payload, &hex_signature));
        assert!(!verify_hmac_sha256_base64(b"", payload, &base64_signature));
    }

    #[test]
    fn outbound_adapters_reject_plaintext_http_for_public_endpoints() {
        use super::{DiscordAdapter, SlackAdapter, WebhookAdapter};

        assert!(
            DiscordAdapter::new(
                "http://discord.com/api/webhooks/1234567890/webhook-token",
                "pairing-key",
            )
            .is_err()
        );
        assert!(
            SlackAdapter::new(
                "http://hooks.slack.com/services/T000/B000/webhook-token",
                "pairing-key",
            )
            .is_err()
        );
        assert!(WebhookAdapter::new("http://example.com/hook", "pairing-key").is_err());
        assert!(
            WebhookAdapter::with_private_access("http://127.0.0.1:8080/hook", "pairing-key", true,)
                .is_ok()
        );
    }

    #[tokio::test]
    async fn media_unaware_adapters_reject_media_before_any_http_call() {
        use super::{
            DiscordAdapter, OutboundMessage, PlatformAdapter, SlackAdapter, WebhookAdapter,
        };

        // A loopback capture server proves the generic webhook adapter rejects
        // before any HTTP request leaves the process.
        let calls = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen = Arc::clone(&calls);
        let app = Router::new().route(
            "/hook",
            post(move |Json(payload): Json<Value>| {
                let seen = Arc::clone(&seen);
                async move {
                    let mut calls = seen.lock().unwrap();
                    calls.push(payload);
                    Json(json!({ "ok": true }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let webhook =
            WebhookAdapter::with_private_access(format!("http://{addr}/hook"), "pairing-key", true)
                .unwrap();
        let discord = DiscordAdapter::new(
            "https://discord.example.invalid/api/webhooks/1234567890/token",
            "pairing-key",
        )
        .unwrap();
        let slack = SlackAdapter::new(
            "https://hooks.slack.example.invalid/services/T000/B000/token",
            "pairing-key",
        )
        .unwrap();

        for (platform, adapter) in [
            ("discord", &discord as &dyn PlatformAdapter),
            ("slack", &slack as &dyn PlatformAdapter),
            ("webhook", &webhook as &dyn PlatformAdapter),
        ] {
            let mut text_and_media = OutboundMessage::new(platform, "chat-1", "summary text");
            text_and_media
                .media
                .push("https://example.com/chart.png".to_owned());
            let mut media_only = OutboundMessage::new(platform, "chat-1", "");
            media_only.media.push("/tmp/secret-chart.png".to_owned());
            for message in [text_and_media, media_only] {
                let error = adapter.send(message).await.unwrap_err();
                let rendered = error.to_string();
                assert!(
                    matches!(error, HermesError::Validation(_)),
                    "{platform}: {rendered}"
                );
                assert!(
                    rendered.contains("does not support outbound media attachments"),
                    "{platform}: {rendered}"
                );
            }
        }
        assert!(
            calls.lock().unwrap().is_empty(),
            "webhook adapter issued an HTTP request before rejecting media"
        );

        server.abort();
    }

    #[test]
    fn webhook_adapter_debug_redacts_endpoint_path_query_and_tokens() {
        use super::WebhookAdapter;

        let endpoint = "https://example.com/private/hook-token?access_token=query-secret";
        let adapter = WebhookAdapter::new(endpoint, "pairing-key").unwrap();
        let debug = format!("{adapter:?}");

        for secret in [
            endpoint,
            "/private/hook-token",
            "hook-token",
            "access_token=query-secret",
            "query-secret",
        ] {
            assert!(!debug.contains(secret), "debug output: {debug}");
        }
        assert!(debug.contains("[REDACTED]"));
    }

    #[test]
    fn telegram_adapter_rejects_plaintext_http_and_malformed_bot_tokens() {
        use super::TelegramAdapter;

        assert!(
            TelegramAdapter::with_api_base(
                "123456:valid_Token-9",
                "http://api.telegram.org",
                "pairing-key"
            )
            .is_err()
        );
        assert!(
            TelegramAdapter::with_api_base(
                "123456:valid_Token-9",
                "https://api.telegram.org",
                "pairing-key"
            )
            .is_ok()
        );
        assert!(
            TelegramAdapter::with_loopback_api_base(
                "123456:valid_Token-9",
                "http://127.0.0.1:8080",
                "pairing-key"
            )
            .is_ok()
        );

        for bad_token in [
            "",
            "   ",
            "no-colon",
            ":secret",
            "123:",
            "abc:secret",
            "123:a/b",
            "123:a?x=1",
            "123:a#frag",
            "123:a b",
            " 123:abc",
            "123:abc\n",
            "123:abc\x1b",
            "123:a:b",
        ] {
            let err = TelegramAdapter::with_api_base(
                bad_token,
                "https://api.telegram.org",
                "pairing-key",
            )
            .unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "token={bad_token:?} -> {err:?}"
            );
            if !bad_token.trim().is_empty() {
                assert!(!err.to_string().contains(bad_token));
            }
        }
    }

    #[test]
    fn redact_telegram_error_scrubs_literal_and_percent_encoded_tokens_and_secrets() {
        use super::{MAX_SANITIZED_ERROR_BYTES, redact_telegram_error, sanitize_error_text};

        let token = "123456:AbC_def-789";
        let raw = format!(
            "raw={token} upper=123456%3AAbC_def-789 lower=123456%3aAbC_def-789 key=sk-1234567890abcdef1234"
        );
        let scrubbed = redact_telegram_error(HermesError::Provider(raw), token).to_string();
        assert!(!scrubbed.contains(token), "{scrubbed}");
        assert!(!scrubbed.contains("123456%3AAbC_def-789"), "{scrubbed}");
        assert!(!scrubbed.contains("123456%3aAbC_def-789"), "{scrubbed}");
        assert!(!scrubbed.contains("sk-1234567890abcdef1234"), "{scrubbed}");
        assert!(scrubbed.contains("[REDACTED]"));

        let dirty = format!("line1\r\n\tline2\x00\x1b[31mred {}", "é".repeat(400));
        let clean = sanitize_error_text(&dirty, MAX_SANITIZED_ERROR_BYTES);
        assert!(clean.len() <= MAX_SANITIZED_ERROR_BYTES);
        assert!(!clean.chars().any(char::is_control));
        assert!(clean.starts_with("line1   line2[31mred "));

        let hostile = sanitize_error_text(
            "left\u{202E}\u{2066}\u{200B}\u{E0001}middle\u{2028}right\u{0085}next\u{2029}end",
            MAX_SANITIZED_ERROR_BYTES,
        );
        assert_eq!(hostile, "leftmiddle right next end");
    }

    #[test]
    fn scrub_webhook_text_avoids_self_redaction_and_exponential_blowup() {
        use super::scrub_webhook_text;

        let path = "/D".repeat(30);
        let url_seg = format!("https://example.com{path}?p=D&q=REDACTED");
        let out_seg = scrub_webhook_text(&format!("failed for {url_seg} D REDACTED"), &url_seg);
        assert!(!out_seg.contains("[RE["), "{out_seg}");
        assert!(!out_seg.contains("example.com"), "{out_seg}");
        assert!(out_seg.len() < 128, "{out_seg}");
        assert_eq!(out_seg, "failed for [REDACTED] D [REDACTED]");

        // Even when `D` is included explicitly via userinfo, `[REDACTED]` is never re-scanned.
        let url_userinfo = format!("https://D:D@example.com{path}?p=D&q=REDACTED");
        let out_userinfo = scrub_webhook_text("err D REDACTED D", &url_userinfo);
        assert_eq!(out_userinfo, "err [REDACTED] [REDACTED] [REDACTED]");
    }

    #[test]
    fn scrub_webhook_text_redacts_url_components_and_strips_controls() {
        use super::scrub_webhook_text;

        let url = "https://alice_u:pw_secret_77@example.com/api/v1/tok_path_12345/enc%2Dseg%2F99?x=1&key=raw%20query%2Btok&plain=plain_q_secret";
        let raw = format!(
            "api v1 {url} alice_u pw_secret_77 tok_path_12345 enc%2Dseg%2F99 enc-seg/99 raw%20query%2Btok raw query+tok plain_q_secret\r\n\t\x00\x1b"
        );
        let scrubbed = scrub_webhook_text(&raw, url);
        for leaked in [
            url,
            "alice_u",
            "pw_secret_77",
            "tok_path_12345",
            "enc%2Dseg%2F99",
            "enc-seg/99",
            "raw%20query%2Btok",
            "raw query+tok",
            "plain_q_secret",
        ] {
            assert!(!scrubbed.contains(leaked), "leaked {leaked}: {scrubbed}");
        }
        assert!(scrubbed.starts_with("api v1 "), "{scrubbed}");
        assert!(!scrubbed.chars().any(char::is_control), "{scrubbed:?}");
        assert!(scrubbed.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn post_json_redacts_truncates_and_bounds_error_bodies() {
        use std::convert::Infallible;

        use axum::Router;
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::routing::post;
        use futures_util::stream;
        use serde_json::json;

        use super::{MAX_ERROR_BODY_BYTES, MAX_ERROR_BODY_CHARS, post_json};

        let token = "tok_secret_98765";
        let app = Router::new()
            .route(
                "/hook/{tok}/err",
                post(|| async {
                    let body = format!(
                        "bad\r\n\t\x07 tok_secret_98765 {}tok_secret_98765{}",
                        "a".repeat(480),
                        "b".repeat(400)
                    );
                    (StatusCode::BAD_GATEWAY, body)
                }),
            )
            .route(
                "/hook/{tok}/huge-cl",
                post(|| async {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        vec![b'x'; MAX_ERROR_BODY_BYTES + 1024],
                    )
                }),
            )
            .route(
                "/hook/{tok}/huge-stream",
                post(|| async {
                    let chunks = vec![
                        Ok::<_, Infallible>(vec![b'y'; 16 * 1024]),
                        Ok(vec![b'y'; 16 * 1024]),
                        Ok(vec![b'y'; 16 * 1024]),
                        Ok(vec![b'y'; 16 * 1024]),
                        Ok(vec![b'y'; 4 * 1024]),
                    ];
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Body::from_stream(stream::iter(chunks)),
                    )
                        .into_response()
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let err_url = format!("http://{addr}/hook/{token}/err");
        let err = post_json(&client, &err_url, &json!({"ok": true}), "Webhook")
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("tok_secret"), "{err}");
        assert!(!err.chars().any(char::is_control), "{err:?}");
        let preview = err.split_once("502 Bad Gateway: ").unwrap().1;
        assert_eq!(preview.chars().count(), MAX_ERROR_BODY_CHARS);
        assert!(preview.contains("[REDACTED]"), "{preview}");

        for path in ["huge-cl", "huge-stream"] {
            let url = format!("http://{addr}/hook/{token}/{path}");
            let rendered = post_json(&client, &url, &json!({}), "Webhook")
                .await
                .unwrap_err()
                .to_string();
            assert!(
                rendered.ends_with("500 Internal Server Error: "),
                "{path}: {rendered}"
            );
        }
        server.abort();
    }

    #[test]
    fn markdown_to_telegram_html_renders_supported_subset_and_escapes_text() {
        use super::markdown_to_telegram_html;

        assert_eq!(
            markdown_to_telegram_html("# Heading\n\n**bold** and *italic* and ~~gone~~"),
            "<b>Heading</b>\n\n<b>bold</b> and <i>italic</i> and <s>gone</s>"
        );
        assert_eq!(
            markdown_to_telegram_html("## Two\nplain"),
            "<b>Two</b>\nplain"
        );
        assert_eq!(
            markdown_to_telegram_html("> quote\n> more"),
            "<blockquote>quote\nmore</blockquote>"
        );
        assert_eq!(
            markdown_to_telegram_html("`<b>&`"),
            "<code>&lt;b&gt;&amp;</code>"
        );
        assert_eq!(
            markdown_to_telegram_html("```rust\n<b>&\n```"),
            "<pre><code>&lt;b&gt;&amp;</code></pre>"
        );
        assert_eq!(
            markdown_to_telegram_html("```\n**not bold** <x>\n```"),
            "<pre><code>**not bold** &lt;x&gt;</code></pre>"
        );
        assert_eq!(markdown_to_telegram_html(""), "");
        assert_eq!(markdown_to_telegram_html("   "), "   ");
        assert_eq!(
            markdown_to_telegram_html("<script>&\"'"),
            "&lt;script&gt;&amp;\"'"
        );
    }

    #[test]
    fn markdown_links_allow_only_http_and_https_with_escaped_attributes() {
        use super::markdown_to_telegram_html;

        assert_eq!(
            markdown_to_telegram_html("[click](https://example.com/?a=1&b=\"x\")"),
            "<a href=\"https://example.com/?a=1&amp;b=%22x%22\">click</a>"
        );
        assert_eq!(
            markdown_to_telegram_html("[click](https://user:pass@evil.com/path)"),
            "<a href=\"https://evil.com/path\">click</a>"
        );
        for unsafe_url in [
            "javascript:alert(1)",
            "data:text/html,<b>x</b>",
            "file:///etc/passwd",
            "tg://resolve?domain=evil",
            "https://",
            "https://:443",
            "https://example.com/with space",
        ] {
            assert_eq!(
                markdown_to_telegram_html(&format!("[click]({unsafe_url})")),
                "click",
                "{unsafe_url}"
            );
        }
        assert_eq!(
            markdown_to_telegram_html("[click](java script:alert(1))"),
            "click"
        );
    }

    #[test]
    fn markdown_conversion_emits_balanced_tags() {
        use super::markdown_to_telegram_html;

        let rendered = markdown_to_telegram_html(
            "# H\n**b** *i* ~~s~~ `c` [l](https://e.test/?a=1&b=\"x\")\n> q\n```rust\nx<y\n```",
        );
        for tag in ["b", "i", "s", "code", "pre", "blockquote"] {
            assert_eq!(
                rendered.matches(&format!("<{tag}>")).count(),
                rendered.matches(&format!("</{tag}>")).count(),
                "{tag}: {rendered}"
            );
        }
        assert_eq!(rendered.matches("<a href=").count(), 1);
        assert_eq!(rendered.matches("</a>").count(), 1);
        assert!(!rendered.contains("<script>"), "{rendered}");
    }

    #[test]
    fn markdown_chunking_respects_utf8_and_reopens_fences() {
        use super::chunk_markdown_message;

        let emoji = "😀".repeat(40);
        let chunks = chunk_markdown_message(&emoji, 16);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 16));
        assert_eq!(chunks.concat(), emoji);

        let fenced = format!("```rust\n{}\n```", "abcdefghij\n".repeat(6));
        let chunks = chunk_markdown_message(&fenced, 32);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(
                chunk.chars().count() <= 32,
                "len {}: {chunk:?}",
                chunk.chars().count()
            );
        }
        assert!(
            chunks
                .iter()
                .filter(|chunk| chunk.starts_with("```rust"))
                .count()
                >= 2,
            "{chunks:?}"
        );

        let long_language = format!("```javascript\n{}\n```", "x".repeat(100));
        let chunks = chunk_markdown_message(&long_language, 16);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 16));

        assert_eq!(chunk_markdown_message("", 16).len(), 0);
        assert_eq!(
            chunk_markdown_message("```rust\nx\n```", 4_096),
            vec!["```rust\nx\n```"]
        );
    }

    #[test]
    fn chunk_markdown_message_repeats_table_header_across_chunks_without_overflow() {
        use super::chunk_markdown_message;

        let table =
            "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |\n| 7 | 8 |\n| 9 | 10 |";
        let chunks = chunk_markdown_message(table, 35);
        assert_eq!(chunks.len(), 5, "{chunks:?}");
        for chunk in &chunks {
            assert!(chunk.chars().count() <= 35, "{chunk:?}");
            assert!(chunk.starts_with("| a | b |\n| --- | --- |\n"), "{chunk:?}");
        }
        assert!(chunks[0].contains("| 1 | 2 |"));
        assert!(chunks[1].contains("| 3 | 4 |"));
        assert!(chunks[4].contains("| 9 | 10 |"));
    }

    #[test]
    fn extract_media_markers_preserves_distinct_underscore_suffixes() {
        use super::extract_media_markers;

        let (cleaned, media) = extract_media_markers(
            "MEDIA:/tmp/chart_v2_final.png\nMEDIA:/tmp/chart_v2.png\nMEDIA:/tmp/chart_v2_final.png\nbody MEDIA:/tmp/chart_v2.png done",
        );
        assert_eq!(cleaned, "body done");
        assert_eq!(
            media,
            vec![
                "/tmp/chart_v2_final.png".to_owned(),
                "/tmp/chart_v2.png".to_owned(),
            ]
        );
    }

    #[test]
    fn filter_safe_media_markers_refuses_home_credentials_and_keeps_safe_targets() {
        use super::{extract_media_markers, filter_safe_media_markers};

        let (_, media) = extract_media_markers(
            "MEDIA:~/.codex/auth.json\nMEDIA:~/.ssh/id_rsa\nMEDIA:/tmp/chart.png\nMEDIA:https://example.com/a.png\nMEDIA:http://example.com/b.png",
        );
        assert_eq!(
            filter_safe_media_markers(media, None),
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
                "http://example.com/b.png".to_owned(),
            ]
        );

        let (_, media) = extract_media_markers(
            "MEDIA:/home/alice/.aws/credentials\nMEDIA:/home/alice/.azure/accessTokens.json\nMEDIA:/home/alice/.config/gcloud/credentials.db\nMEDIA:/home/alice/.netrc\nMEDIA:/home/alice/_netrc\nMEDIA:/home/alice/chart.png",
        );
        assert_eq!(
            filter_safe_media_markers(media, Some(std::path::Path::new("/home/alice"))),
            vec!["/home/alice/chart.png".to_owned()]
        );
    }

    #[test]
    fn filter_safe_media_markers_rejects_non_http_schemes_and_control_markers() {
        use super::filter_safe_media_markers;

        let markers = vec![
            "file:///home/alice/.netrc".to_owned(),
            "FILE:///home/alice/.netrc".to_owned(),
            "file:/home/alice/.netrc".to_owned(),
            "ftp://example.com/a.png".to_owned(),
            "data:image/png;base64,AAAA".to_owned(),
            "javascript:alert(1)".to_owned(),
            " /tmp/leading-space.png".to_owned(),
            "/tmp/trailing-space.png ".to_owned(),
            "\t/tmp/leading-tab.png".to_owned(),
            "/tmp/nul\0.png".to_owned(),
            "/tmp/control\u{1}.png".to_owned(),
            "/tmp/delete\u{7f}.png".to_owned(),
            "/tmp/newline\n.png".to_owned(),
            "/tmp/chart.png".to_owned(),
            "https://example.com/a.png".to_owned(),
            "HTTP://example.com/b.png".to_owned(),
        ];
        assert_eq!(
            filter_safe_media_markers(markers, Some(std::path::Path::new("/home/alice"))),
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
                "HTTP://example.com/b.png".to_owned(),
            ]
        );
    }

    #[test]
    fn extract_safe_media_markers_strips_tokens_and_filters_unsafe_targets() {
        use super::extract_safe_media_markers;

        let (cleaned, markers) = extract_safe_media_markers(
            "before\nMEDIA:~/.aws/credentials\nMEDIA:/users/example/.ssh/id_rsa\nMEDIA:file:///etc/passwd\nMEDIA:data:text/plain;base64,QQ==\nMEDIA:/tmp/chart.png\nMEDIA:https://example.com/a.png\nafter",
            Some(std::path::Path::new("/users/example")),
        );
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(
            markers,
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
            ]
        );
    }

    #[test]
    fn media_markers_apply_ssrf_policy_to_http_urls() {
        use super::{OutboundMessage, extract_safe_media_markers, filter_safe_media_markers};

        let private_10 = format!("http://{}/a.png", std::net::Ipv4Addr::new(10, 0, 0, 1));
        let private_172 = format!("http://{}/a.png", std::net::Ipv4Addr::new(172, 16, 0, 1));
        let private_192 = format!("http://{}/a.png", std::net::Ipv4Addr::new(192, 168, 1, 1));
        let blocked_urls = [
            "HTTP://127.0.0.1/secret.png",
            "http://[::1]/secret.png",
            private_10.as_str(),
            private_172.as_str(),
            private_192.as_str(),
        ];
        let mut blocked_markers = blocked_urls.map(str::to_owned).to_vec();
        blocked_markers.extend([
            " http://example.com/a.png".to_owned(),
            "http://example.com/a.png ".to_owned(),
        ]);
        assert_eq!(
            filter_safe_media_markers(blocked_markers, None),
            Vec::<String>::new()
        );

        let cred_url = concat!("https://user:pass", "@", "example.com/a.png");
        let text = format!(
            "before\n\
            MEDIA:https://example.com/a.png\n\
            MEDIA:http://example.com/b.png\n\
            MEDIA:http://127.0.0.1:8080/secret.png\n\
            MEDIA:HTTP://127.0.0.1/secret.png\n\
            MEDIA:http://[::1]/secret.png\n\
            MEDIA:{private_10}\n\
            MEDIA:{private_172}\n\
            MEDIA:{private_192}\n\
            MEDIA:http://localhost/admin.png\n\
            MEDIA:http://169.254.169.254/latest/meta-data/\n\
            MEDIA:{cred_url}\n\
            MEDIA:http://\n\
            after"
        );
        let allowed = vec![
            "https://example.com/a.png".to_owned(),
            "http://example.com/b.png".to_owned(),
        ];
        let (cleaned, markers) = extract_safe_media_markers(&text, None);
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(markers, allowed);

        let policy = hermes_security::OutboundSafetyPolicy::new(
            std::iter::empty::<std::path::PathBuf>(),
            std::iter::empty::<std::path::PathBuf>(),
        );
        let message =
            OutboundMessage::from_reply_text_safe("telegram", "chat-1", &text, &policy, None);
        assert_eq!(message.text, "before\nafter");
        assert_eq!(message.media, allowed);
    }

    struct OutboundMediaFixture {
        _temporary_directory: tempfile::TempDir,
        workspace: std::path::PathBuf,
        home: std::path::PathBuf,
        sibling: std::path::PathBuf,
        policy: hermes_security::OutboundSafetyPolicy,
    }

    impl OutboundMediaFixture {
        fn new() -> Self {
            let temporary_directory = tempfile::tempdir().unwrap();
            let base = temporary_directory.path();
            let workspace = base.join("workspace");
            let home = base.join("operator-home");
            let active = base.join("profiles/active");
            let root_profile = base.join("profiles/root");
            let sibling = base.join("profiles/sibling");
            for directory in [&workspace, &home, &active, &root_profile, &sibling] {
                std::fs::create_dir_all(directory).unwrap();
            }
            let policy = hermes_security::OutboundSafetyPolicy::from_profile_homes(
                [home.clone()],
                active,
                root_profile,
                [sibling.clone()],
            );
            Self {
                _temporary_directory: temporary_directory,
                workspace,
                home,
                sibling,
                policy,
            }
        }
    }

    fn write_regular_file(path: &std::path::Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"outbound attachment fixture").unwrap();
    }

    fn canonical_path_string(path: &std::path::Path) -> String {
        std::fs::canonicalize(path)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
    }

    #[test]
    fn outbound_message_new_keeps_empty_media_and_round_trips_legacy_json() {
        use super::OutboundMessage;

        let message = OutboundMessage::new("telegram", "chat-1", "hello");
        assert_eq!(message.media, Vec::<String>::new());
        let encoded = serde_json::to_value(&message).unwrap();
        assert_eq!(
            encoded,
            json!({"platform": "telegram", "channel_id": "chat-1", "text": "hello"})
        );
        assert!(encoded.get("media").is_none());

        let legacy: OutboundMessage = serde_json::from_value(json!({
            "platform": "telegram",
            "channel_id": "chat-1",
            "text": "hello"
        }))
        .unwrap();
        assert_eq!(legacy.media, Vec::<String>::new());
        assert_eq!(legacy, message);

        let with_media: OutboundMessage = serde_json::from_value(json!({
            "platform": "telegram",
            "channel_id": "chat-1",
            "text": "hello",
            "media": ["https://example.com/a.png"]
        }))
        .unwrap();
        assert_eq!(
            with_media.media,
            vec!["https://example.com/a.png".to_owned()]
        );
        assert_eq!(
            serde_json::to_value(&with_media).unwrap()["media"],
            json!(["https://example.com/a.png"])
        );
    }

    #[test]
    fn outbound_message_from_reply_text_safe_filters_markers_and_expands_home_targets() {
        use super::OutboundMessage;

        let fixture = OutboundMediaFixture::new();
        let report = fixture.workspace.join("report.json");
        let project_auth = fixture.workspace.join("project/auth.json");
        let home_report = fixture.home.join("report-home.json");
        let secret_env = fixture.workspace.join(".env");
        let directory = fixture.workspace.join("folder");
        let sibling_auth = fixture.sibling.join("auth.json");
        for file in [
            &report,
            &project_auth,
            &home_report,
            &secret_env,
            &sibling_auth,
        ] {
            write_regular_file(file);
        }
        std::fs::create_dir_all(&directory).unwrap();

        let text = format!(
            "Before\nMEDIA:{}\nMEDIA:{}\nMEDIA:~/report-home.json\nMEDIA:{}\nMEDIA:{}\nMEDIA:{}\nMEDIA:https://example.com/a.png\nMEDIA:HTTP://example.com/b.png\nMEDIA:file:///etc/passwd\nAfter",
            report.display(),
            project_auth.display(),
            secret_env.display(),
            directory.display(),
            sibling_auth.display(),
        );
        let message = OutboundMessage::from_reply_text_safe(
            "telegram",
            "chat-1",
            &text,
            &fixture.policy,
            Some(&fixture.home),
        );
        assert_eq!(message.platform, "telegram");
        assert_eq!(message.channel_id, "chat-1");
        assert_eq!(message.text, "Before\nAfter");
        assert_eq!(
            message.media,
            vec![
                canonical_path_string(&report),
                canonical_path_string(&project_auth),
                canonical_path_string(&home_report),
                "https://example.com/a.png".to_owned(),
                "HTTP://example.com/b.png".to_owned(),
            ]
        );
    }

    #[test]
    fn outbound_message_from_reply_text_safe_caps_total_attachments() {
        use std::fmt::Write as _;

        use super::OutboundMessage;

        let fixture = OutboundMediaFixture::new();
        let mut text = String::new();
        for index in 0..20 {
            writeln!(text, "MEDIA:https://example.com/{index}.png").unwrap();
        }
        let message = OutboundMessage::from_reply_text_safe(
            "telegram",
            "chat-1",
            &text,
            &fixture.policy,
            Some(&fixture.home),
        );
        assert_eq!(message.media.len(), 16);
        assert_eq!(message.media[0], "https://example.com/0.png");
        assert_eq!(message.media[15], "https://example.com/15.png");
        assert_eq!(message.text, "");
    }

    #[cfg(unix)]
    #[test]
    fn outbound_message_from_reply_text_safe_drops_credential_and_directory_symlinks() {
        use std::os::unix::fs::symlink;

        use super::OutboundMessage;

        let fixture = OutboundMediaFixture::new();
        let ssh_key = fixture.home.join(".ssh/id_ed25519");
        let aws_credentials = fixture.home.join(".aws/credentials");
        let sibling_auth = fixture.sibling.join("auth.json");
        let report = fixture.workspace.join("report.json");
        for file in [&ssh_key, &aws_credentials, &sibling_auth, &report] {
            write_regular_file(file);
        }
        let directory = fixture.workspace.join("folder");
        std::fs::create_dir_all(&directory).unwrap();

        let ssh_link = fixture.workspace.join("ssh-link.png");
        let aws_link = fixture.workspace.join("aws-link.png");
        let profile_link = fixture.workspace.join("profile-link.png");
        let directory_link = fixture.workspace.join("directory-link.png");
        let report_link = fixture.workspace.join("report-link.json");
        symlink(&ssh_key, &ssh_link).unwrap();
        symlink(&aws_credentials, &aws_link).unwrap();
        symlink(&sibling_auth, &profile_link).unwrap();
        symlink(&directory, &directory_link).unwrap();
        symlink(&report, &report_link).unwrap();

        let text = format!(
            "Before\nMEDIA:{}\nMEDIA:{}\nMEDIA:{}\nMEDIA:{}\nMEDIA:{}\nMEDIA:{}\nAfter",
            ssh_link.display(),
            aws_link.display(),
            profile_link.display(),
            directory_link.display(),
            report.display(),
            report_link.display(),
        );
        let message = OutboundMessage::from_reply_text_safe(
            "telegram",
            "chat-1",
            &text,
            &fixture.policy,
            Some(&fixture.home),
        );
        assert_eq!(message.text, "Before\nAfter");
        assert_eq!(message.media, vec![canonical_path_string(&report)]);
    }

    #[test]
    fn inline_keyboard_rejects_oversized_callback_data() {
        use super::{InlineKeyboardButton, InlineKeyboardMarkup};

        assert!(InlineKeyboardButton::new("ok", "approve_once:call-1").is_ok());
        assert!(InlineKeyboardButton::new("bad", "a".repeat(65)).is_err());
        assert!(InlineKeyboardButton::new("", "x").is_err());
        let markup = InlineKeyboardMarkup {
            inline_keyboard: vec![vec![InlineKeyboardButton {
                text: "bad".to_owned(),
                callback_data: "a".repeat(65),
            }]],
        };
        assert!(markup.validate().is_err());
        assert!(InlineKeyboardMarkup::empty().validate().is_ok());
    }

    #[derive(Clone, Default)]
    struct RichApiState {
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        fail_html: Arc<AtomicBool>,
        retry_once: Arc<AtomicBool>,
        rate_limit_edits: Arc<AtomicBool>,
        message_not_modified: Arc<AtomicBool>,
    }

    fn telegram_rate_limit_response() -> Response {
        let body = json!({
            "ok": false,
            "error_code": 429,
            "description": "Too Many Requests",
            "parameters": {"retry_after": 0},
        })
        .to_string();
        Response::builder()
            .status(StatusCode::TOO_MANY_REQUESTS)
            .header("retry-after", "0")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap()
    }

    async fn rich_api_request(
        State(state): State<RichApiState>,
        Path((_token, method)): Path<(String, String)>,
        Json(payload): Json<Value>,
    ) -> Response {
        state
            .calls
            .lock()
            .unwrap()
            .push((method.clone(), payload.clone()));
        let html_mode = payload.get("parse_mode").and_then(Value::as_str) == Some("HTML");
        if state.fail_html.load(Ordering::SeqCst)
            && html_mode
            && matches!(method.as_str(), "sendMessage" | "editMessageText")
        {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error_code": 400,
                    "description": "Bad Request: can't parse entities",
                })),
            )
                .into_response();
        }
        if method == "editMessageText" && state.rate_limit_edits.load(Ordering::SeqCst) {
            return telegram_rate_limit_response();
        }
        if method == "editMessageText" && state.message_not_modified.load(Ordering::SeqCst) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error_code": 400,
                    "description": "Bad Request: message is not modified",
                })),
            )
                .into_response();
        }
        if state.retry_once.swap(false, Ordering::SeqCst) {
            return telegram_rate_limit_response();
        }
        let result = if method == "sendMessage" {
            json!({"message_id": 55})
        } else {
            json!({})
        };
        Json(json!({"ok": true, "result": result})).into_response()
    }

    #[tokio::test]
    async fn draft_streamer_throttles_dedups_and_respects_cooldown() {
        use std::time::Instant;

        use super::{TelegramAdapter, TelegramDraftStreamer};

        let state = RichApiState::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(rich_api_request))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:rich_Draft-9",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap();
        let mut streamer = TelegramDraftStreamer::new("42", Some(77))
            .unwrap()
            .with_min_interval(Duration::from_secs(60));
        assert!(TelegramDraftStreamer::new(" \n", None).is_err());
        assert!(!streamer.should_flush(" \n", Instant::now()));
        assert!(!streamer.update(&adapter, "").await.unwrap());
        assert!(streamer.update(&adapter, "**first**").await.unwrap());
        assert_eq!(streamer.message_id(), Some(55));
        assert!(!streamer.update(&adapter, "**first**").await.unwrap());
        assert!(!streamer.update(&adapter, "**second**").await.unwrap());
        assert_eq!(state.calls.lock().unwrap().len(), 1);

        streamer = streamer.with_min_interval(Duration::ZERO);
        assert!(streamer.update(&adapter, "**second**").await.unwrap());
        assert_eq!(state.calls.lock().unwrap().len(), 2);
        state.message_not_modified.store(true, Ordering::SeqCst);
        assert!(!streamer.update(&adapter, "**third**").await.unwrap());
        assert!(!streamer.update(&adapter, "**third**").await.unwrap());
        assert_eq!(state.calls.lock().unwrap().len(), 3);

        state.message_not_modified.store(false, Ordering::SeqCst);
        state.rate_limit_edits.store(true, Ordering::SeqCst);
        assert!(!streamer.update(&adapter, "**fourth**").await.unwrap());
        assert_eq!(state.calls.lock().unwrap().len(), 6);
        assert!(!streamer.update(&adapter, "**fifth**").await.unwrap());
        assert_eq!(state.calls.lock().unwrap().len(), 6);
        assert!(!streamer.should_flush("**fifth**", Instant::now()));
        assert!(streamer.should_flush("**fifth**", Instant::now() + Duration::from_secs(61)));

        state.rate_limit_edits.store(false, Ordering::SeqCst);
        streamer.finish(&adapter, "**done**", None).await.unwrap();
        assert_eq!(state.calls.lock().unwrap().len(), 7);
        server.abort();
    }

    #[tokio::test]
    async fn send_rich_chunked_in_thread_caps_chunks_and_attaches_markup_only_on_last() {
        use super::{
            InlineKeyboardButton, InlineKeyboardMarkup, TELEGRAM_MAX_RICH_CHUNKS,
            TELEGRAM_MESSAGE_MAX_CHARS, TelegramAdapter,
        };

        let state = RichApiState::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(rich_api_request))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:rich_Chunks-9",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap();
        let markdown = format!("{}\n", "x".repeat(TELEGRAM_MESSAGE_MAX_CHARS))
            .repeat(TELEGRAM_MAX_RICH_CHUNKS + 1);
        let markup = InlineKeyboardMarkup::empty();
        let sent = adapter
            .send_rich_chunked_in_thread("42", &markdown, Some(77), Some(&markup))
            .await
            .unwrap();
        assert_eq!(sent, TELEGRAM_MAX_RICH_CHUNKS);
        {
            let calls = state.calls.lock().unwrap();
            assert_eq!(calls.len(), TELEGRAM_MAX_RICH_CHUNKS);
            assert!(
                calls[..calls.len() - 1]
                    .iter()
                    .all(|(_, payload)| payload.get("reply_markup").is_none())
            );
            assert!(calls.last().unwrap().1.get("reply_markup").is_some());
            assert!(calls.iter().all(|(method, payload)| {
                method == "sendMessage"
                    && payload["message_thread_id"] == 77
                    && payload["text"].as_str().unwrap().chars().count()
                        <= TELEGRAM_MESSAGE_MAX_CHARS
            }));
            assert!(
                calls.last().unwrap().1["text"]
                    .as_str()
                    .unwrap()
                    .ends_with("[truncated]")
            );
        }

        state.calls.lock().unwrap().clear();
        let invalid = InlineKeyboardMarkup {
            inline_keyboard: vec![vec![InlineKeyboardButton {
                text: "bad".to_owned(),
                callback_data: "x".repeat(65),
            }]],
        };
        assert!(
            adapter
                .send_rich_chunked_in_thread("42", "text", None, Some(&invalid))
                .await
                .is_err()
        );
        assert!(state.calls.lock().unwrap().is_empty());
        server.abort();
    }

    #[tokio::test]
    async fn telegram_rich_methods_fallback_retry_and_never_leak_tokens() {
        use super::{InlineKeyboardMarkup, TelegramAdapter};

        let state = RichApiState::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(rich_api_request))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let token = "123456:rich_Test-9";
        let adapter =
            TelegramAdapter::with_loopback_api_base(token, format!("http://{addr}"), "pairing-key")
                .unwrap();

        state.fail_html.store(true, Ordering::SeqCst);
        adapter
            .send_rich_message("42", "**bold** & <tag>", Some(77), None)
            .await
            .unwrap();
        {
            let calls = state.calls.lock().unwrap();
            let html = calls
                .iter()
                .find(|(method, payload)| {
                    method == "sendMessage" && payload["parse_mode"] == "HTML"
                })
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(html["text"], "<b>bold</b> &amp; &lt;tag&gt;");
            assert_eq!(html["message_thread_id"], 77);
            let plain = calls
                .iter()
                .find(|(method, payload)| {
                    method == "sendMessage" && payload.get("parse_mode").is_none()
                })
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(plain["text"], "**bold** & <tag>");
            assert_eq!(plain["message_thread_id"], 77);
        }

        state.calls.lock().unwrap().clear();
        state.fail_html.store(false, Ordering::SeqCst);
        state.retry_once.store(true, Ordering::SeqCst);
        adapter
            .send_html_message("42", "<b>ok</b>", None, None)
            .await
            .unwrap();
        {
            let calls = state.calls.lock().unwrap();
            let sends = calls
                .iter()
                .filter(|(method, _)| method == "sendMessage")
                .count();
            assert_eq!(sends, 2);
            assert!(
                calls
                    .iter()
                    .all(|(_, payload)| payload["text"] == "<b>ok</b>")
            );
        }

        state.calls.lock().unwrap().clear();
        state.fail_html.store(true, Ordering::SeqCst);
        adapter
            .edit_message_text(
                "42",
                55,
                "<b>edited</b>",
                true,
                Some(&InlineKeyboardMarkup::empty()),
            )
            .await
            .unwrap();
        {
            let calls = state.calls.lock().unwrap();
            assert_eq!(calls.len(), 2);
            assert!(calls.iter().all(|(method, _)| method == "editMessageText"));
            assert_eq!(calls[0].1["parse_mode"], "HTML");
            assert!(calls[1].1.get("parse_mode").is_none());
            for (_, payload) in calls.iter() {
                assert_eq!(
                    payload["reply_markup"]["inline_keyboard"]
                        .as_array()
                        .map(Vec::len),
                    Some(0)
                );
            }
        }

        state.calls.lock().unwrap().clear();
        state.fail_html.store(false, Ordering::SeqCst);
        adapter
            .answer_callback_query("cb-1", Some("Approved.\n"), false)
            .await
            .unwrap();
        adapter.set_message_reaction("42", 55, "👍").await.unwrap();
        {
            let calls = state.calls.lock().unwrap();
            let answer = calls
                .iter()
                .find(|(method, _)| method == "answerCallbackQuery")
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(answer["callback_query_id"], "cb-1");
            assert_eq!(answer["text"], "Approved.");
            assert_eq!(answer["show_alert"], false);
            let reaction = calls
                .iter()
                .find(|(method, _)| method == "setMessageReaction")
                .map(|(_, payload)| payload)
                .unwrap();
            assert_eq!(reaction["reaction"][0]["type"], "emoji");
            assert_eq!(reaction["reaction"][0]["emoji"], "👍");
        }

        let oversized = InlineKeyboardMarkup {
            inline_keyboard: vec![vec![super::InlineKeyboardButton {
                text: "bad".to_owned(),
                callback_data: "a".repeat(65),
            }]],
        };
        state.calls.lock().unwrap().clear();
        assert!(
            adapter
                .send_html_message("42", "<b>x</b>", None, Some(&oversized))
                .await
                .is_err()
        );
        assert!(state.calls.lock().unwrap().is_empty());

        server.abort();
        let error = adapter
            .send_html_message("42", "<b>x</b>", None, None)
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains(token), "{rendered}");
    }

    #[tokio::test]
    async fn telegram_rich_message_falls_back_to_plain_text_on_html_expansion() {
        use super::{TELEGRAM_MESSAGE_MAX_CHARS, TelegramAdapter, is_telegram_http_400};

        let state = RichApiState::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(rich_api_request))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:rich_Expand-9",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap();

        for expanded in ["&".repeat(3_800), "<T>".repeat(1_200)] {
            state.calls.lock().unwrap().clear();
            adapter
                .send_rich_message("42", &expanded, Some(77), None)
                .await
                .unwrap();
            let calls = state.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "sendMessage");
            assert!(calls[0].1.get("parse_mode").is_none());
            assert_eq!(calls[0].1["text"], expanded);
            assert_eq!(calls[0].1["message_thread_id"], 77);
        }

        // Plain text itself over the limit still fails closed with zero HTTP calls.
        state.calls.lock().unwrap().clear();
        let oversized = "a".repeat(TELEGRAM_MESSAGE_MAX_CHARS + 1);
        assert!(matches!(
            adapter
                .send_rich_message("42", &oversized, None, None)
                .await,
            Err(HermesError::Validation(_))
        ));
        assert!(state.calls.lock().unwrap().is_empty());

        // If raw Markdown exceeds the limit but rendered HTML shrinks under it,
        // an HTTP 400 returns the original provider error instead of sending an
        // oversized plain-text fallback.
        state.fail_html.store(true, Ordering::SeqCst);
        let shrinking = "[a](javascript:x)".repeat(300);
        assert!(matches!(
            adapter
                .send_rich_message("42", &shrinking, None, None)
                .await,
            Err(HermesError::Provider(_))
        ));
        assert_eq!(state.calls.lock().unwrap().len(), 1);

        assert!(is_telegram_http_400(&HermesError::Provider(
            "Telegram sendMessage returned HTTP 400 Bad Request: bad".to_owned(),
        )));
        assert!(is_telegram_http_400(&HermesError::Provider(
            "Telegram sendMessage failed (code 400): bad".to_owned(),
        )));
        assert!(!is_telegram_http_400(&HermesError::Validation(
            "returned HTTP 400".to_owned(),
        )));
        assert!(!is_telegram_http_400(&HermesError::Provider(
            "echoed HTTP 400 in description".to_owned(),
        )));

        server.abort();
    }

    const MEDIA_TEST_TOKEN: &str = "123456:media_Test_Token-98765";

    async fn telegram_media_bot_request(
        Path((token, method)): Path<(String, String)>,
        Json(payload): Json<Value>,
    ) -> Response {
        let file_id = payload
            .get("file_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if method != "getFile" {
            return Json(json!({"ok": false, "description": "unexpected method"})).into_response();
        }
        if file_id == "api-error" {
            return Json(json!({
                "ok": false,
                "error_code": 400,
                "description": format!("failed with credential {token}"),
            }))
            .into_response();
        }
        let result = match file_id {
            "traversal" => json!({
                "file_id": file_id,
                "file_path": "../secret",
            }),
            _ if file_id.starts_with("encoded-") => json!({
                "file_id": file_id,
                "file_path": file_id.trim_start_matches("encoded-"),
            }),
            "oversized" => json!({
                "file_id": file_id,
                "file_path": "voice/oversized.ogg",
                "file_size": super::MAX_TELEGRAM_MEDIA_BYTES + 1,
            }),
            _ => json!({
                "file_id": file_id,
                "file_unique_id": "voice-unique-1",
                "file_path": "voice/note.ogg",
                "file_size": 5,
            }),
        };
        Json(json!({"ok": true, "result": result})).into_response()
    }

    async fn telegram_media_download(
        State(requests): State<Arc<Mutex<Vec<String>>>>,
        Path((token, path)): Path<(String, String)>,
    ) -> Response {
        requests.lock().unwrap().push(path.clone());
        match path.as_str() {
            "voice/note.ogg" => Body::from(b"voice".to_vec()).into_response(),
            "voice/chunked.ogg" => {
                let chunks = vec![
                    Ok::<Vec<u8>, std::convert::Infallible>(b"chunk-".to_vec()),
                    Ok(b"oversized".to_vec()),
                ];
                Body::from_stream(futures_util::stream::iter(chunks)).into_response()
            }
            "voice/redirect.ogg" => Response::builder()
                .status(StatusCode::FOUND)
                .header("location", format!("/file/{token}/voice/note.ogg"))
                .body(Body::empty())
                .unwrap(),
            "voice/error.ogg" => (
                StatusCode::BAD_GATEWAY,
                format!("download failed with credential {token}"),
            )
                .into_response(),
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }

    async fn spawn_telegram_media_api()
    -> (Arc<Mutex<Vec<String>>>, String, tokio::task::JoinHandle<()>) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/bot{token}/{method}", post(telegram_media_bot_request))
            .route("/file/{token}/{*path}", get(telegram_media_download))
            .with_state(Arc::clone(&requests));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (requests, format!("http://{address}"), server)
    }

    fn telegram_media_adapter(api_base: &str) -> super::TelegramAdapter {
        super::TelegramAdapter::with_loopback_api_base(
            MEDIA_TEST_TOKEN,
            api_base,
            "media-test-pairing",
        )
        .unwrap()
    }

    #[test]
    fn incoming_message_extracts_media_and_uses_caption_compatibly() {
        let mut message: super::TelegramIncomingMessage = serde_json::from_value(json!({
            "message_id": 7,
            "from": {"id": 42, "is_bot": false},
            "chat": {"id": 42, "type": "private"},
            "text": null,
            "caption": "describe this",
            "voice": {
                "file_id": "voice-1",
                "file_unique_id": "voice-unique-1",
                "mime_type": "audio/ogg",
                "file_size": 5
            },
            "photo": [
                {"file_id": "photo-small", "file_size": 10, "width": 20, "height": 20},
                {"file_id": "photo-large", "file_size": 20, "width": 40, "height": 40}
            ]
        }))
        .unwrap();

        assert_eq!(message.effective_text(), Some("describe this"));
        let refs = message.media_refs();
        assert_eq!(refs.len(), 2);
        assert_eq!(
            refs[0].kind,
            crate::telegram_media::TelegramInboundMediaKind::Voice
        );
        assert_eq!(refs[0].file_id, "voice-1");
        assert_eq!(
            refs[1].kind,
            crate::telegram_media::TelegramInboundMediaKind::Photo
        );
        assert_eq!(refs[1].file_id, "photo-large");

        message.text = Some("body text".to_owned());
        assert_eq!(message.effective_text(), Some("body text"));
        message.text = Some(String::new());
        assert_eq!(message.effective_text(), Some("describe this"));
        message.text = Some(" \t\r\n".to_owned());
        assert_eq!(message.effective_text(), Some("describe this"));
        message.caption = Some(" \n\t".to_owned());
        assert_eq!(message.effective_text(), None);
        message.caption = None;
        assert_eq!(message.effective_text(), None);

        let serialized = serde_json::to_value(&message).unwrap();
        for field in ["audio", "document", "video", "animation", "sticker"] {
            assert!(serialized.get(field).is_none(), "unexpected {field}");
        }
        let legacy: super::TelegramIncomingMessage = serde_json::from_value(json!({
            "message_id": 8,
            "from": {"id": 42, "is_bot": false},
            "chat": {"id": 42, "type": "private"},
            "text": "legacy"
        }))
        .unwrap();
        assert_eq!(legacy.media_refs(), Vec::new());
        assert_eq!(legacy.effective_text(), Some("legacy"));
    }

    #[tokio::test]
    async fn telegram_get_file_and_download_file_happy_path() {
        let (_requests, api_base, server) = spawn_telegram_media_api().await;
        let adapter = telegram_media_adapter(&api_base);

        let info = adapter.get_file("voice-1").await.unwrap();
        assert_eq!(info.file_id, "voice-1");
        assert_eq!(info.file_unique_id.as_deref(), Some("voice-unique-1"));
        assert_eq!(info.file_size, Some(5));
        assert_eq!(info.file_path, "voice/note.ogg");
        let bytes = adapter
            .download_file(&info.file_path, super::MAX_TELEGRAM_MEDIA_BYTES)
            .await
            .unwrap();
        assert_eq!(bytes, b"voice");

        server.abort();
    }

    #[tokio::test]
    async fn telegram_get_file_rejects_invalid_ids_unsafe_paths_and_large_metadata() {
        let (requests, api_base, server) = spawn_telegram_media_api().await;
        let adapter = telegram_media_adapter(&api_base);
        let oversized_id = "x".repeat(super::MAX_TELEGRAM_MEDIA_ID_LEN + 1);
        for file_id in [
            "",
            "has space",
            "line\nbreak",
            "non-ascii-é",
            oversized_id.as_str(),
        ] {
            let error = adapter.get_file(file_id).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{file_id:?}");
        }
        assert!(requests.lock().unwrap().is_empty());

        let traversal = adapter.get_file("traversal").await.unwrap_err();
        assert!(matches!(traversal, HermesError::Protocol(_)));
        assert!(!traversal.to_string().contains(MEDIA_TEST_TOKEN));
        for path in [
            "voice/%2e%2e/secret",
            "voice/.%2e/secret",
            "voice/%2e./secret",
            "voice/%2e%2e%2fsecret",
            "voice/%5csecret",
            "voice/%00secret",
            "voice/%0asecret",
            "voice/%3fsecret",
            "voice/%23secret",
            "voice/%252e%252e/secret",
        ] {
            let error = adapter
                .get_file(&format!("encoded-{path}"))
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Protocol(_)), "{path:?}");
            assert!(!error.to_string().contains(MEDIA_TEST_TOKEN), "{path:?}");
        }
        let oversized = adapter.get_file("oversized").await.unwrap_err();
        assert!(matches!(oversized, HermesError::Protocol(_)));
        let api_error = adapter.get_file("api-error").await.unwrap_err().to_string();
        assert!(!api_error.contains(MEDIA_TEST_TOKEN), "{api_error}");
        assert!(api_error.contains("[REDACTED]"), "{api_error}");
        assert!(requests.lock().unwrap().is_empty());

        server.abort();
    }

    #[tokio::test]
    async fn telegram_download_file_enforces_declared_and_streamed_caps() {
        let (_requests, api_base, server) = spawn_telegram_media_api().await;
        let adapter = telegram_media_adapter(&api_base);

        let declared = adapter
            .download_file("voice/note.ogg", 4)
            .await
            .unwrap_err();
        assert!(matches!(declared, HermesError::Protocol(_)));
        let streamed = adapter
            .download_file("voice/chunked.ogg", 8)
            .await
            .unwrap_err();
        assert!(matches!(streamed, HermesError::Protocol(_)));
        assert!(streamed.to_string().contains("8-byte limit"));
        let traversal = adapter.download_file("../secret", 8).await.unwrap_err();
        assert!(matches!(traversal, HermesError::Validation(_)));

        server.abort();
    }

    #[tokio::test]
    async fn telegram_download_file_rejects_percent_encoded_paths_before_io() {
        let (requests, api_base, server) = spawn_telegram_media_api().await;
        let adapter = telegram_media_adapter(&api_base);

        for path in [
            "voice/%2e%2e/secret",
            "voice/.%2e/secret",
            "voice/%2e./secret",
            "voice/%2e%2e%2fsecret",
            "voice/%5csecret",
            "voice/%00secret",
            "voice/%0asecret",
            "voice/%3fsecret",
            "voice/%23secret",
            "voice/%252e%252e/secret",
        ] {
            let error = adapter.download_file(path, 32).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{path:?}");
            assert!(!error.to_string().contains(MEDIA_TEST_TOKEN), "{path:?}");
        }
        assert_eq!(requests.lock().unwrap().clone(), Vec::<String>::new());

        server.abort();
    }

    #[tokio::test]
    async fn telegram_download_file_refuses_redirects_and_scrubs_errors() {
        let (requests, api_base, server) = spawn_telegram_media_api().await;
        let adapter = telegram_media_adapter(&api_base);

        let redirect = adapter
            .download_file("voice/redirect.ogg", 32)
            .await
            .unwrap_err()
            .to_string();
        assert!(redirect.contains("302"), "{redirect}");
        assert!(!redirect.contains(MEDIA_TEST_TOKEN), "{redirect}");
        assert_eq!(
            requests.lock().unwrap().as_slice(),
            ["voice/redirect.ogg".to_owned()],
            "the redirect target must never be requested"
        );

        let failed = adapter
            .download_file("voice/error.ogg", 32)
            .await
            .unwrap_err()
            .to_string();
        assert!(!failed.contains(MEDIA_TEST_TOKEN), "{failed}");
        assert!(failed.contains("502"), "{failed}");

        server.abort();
    }

    /// One captured multipart request: `(path, content type, body)`.
    type CapturedMultipartCall = (String, String, Vec<u8>);

    #[derive(Clone, Default)]
    struct MultipartCapture {
        calls: Arc<Mutex<Vec<CapturedMultipartCall>>>,
    }

    async fn multipart_failure(Path((token, _method)): Path<(String, String)>) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error_code": 400,
                "description": format!("Bad Request: rejected upload for {token}"),
            })),
        )
            .into_response()
    }

    #[tokio::test]
    async fn telegram_multipart_upload_errors_scrub_the_bot_token() {
        use hermes_core::SecretScope;
        use hermes_security::OutboundSafetyPolicy;

        use super::{TelegramAdapter, prepare_telegram_outbound_upload};

        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::write(root.join("photo.png"), synthetic_upload_png()).unwrap();
        let policy = OutboundSafetyPolicy::new([root.to_path_buf()], [root.join(".hermes")]);
        let secrets = SecretScope::in_memory();

        let app = Router::new().route("/bot{token}/{method}", post(multipart_failure));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:media_Test-9",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap();
        let upload =
            prepare_telegram_outbound_upload(&root.join("photo.png"), &policy, &secrets, 4096)
                .unwrap();
        let error = adapter
            .send_verified_upload("42", &upload, None, None)
            .await
            .unwrap_err();
        let text = format!("{error}");
        assert!(!text.contains("123456:media_Test-9"), "{text}");
        assert!(text.contains("sendPhoto"), "{text}");
        server.abort();
    }

    async fn multipart_capture(
        State(state): State<MultipartCapture>,
        Path((token, method)): Path<(String, String)>,
        headers: axum::http::HeaderMap,
        body: axum::body::Bytes,
    ) -> Response {
        let content_type = headers
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        state.calls.lock().unwrap().push((
            format!("{token}/{method}"),
            content_type,
            body.to_vec(),
        ));
        Json(json!({ "ok": true, "result": {} })).into_response()
    }

    fn synthetic_upload_png() -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(b"synthetic-attachment-body");
        bytes
    }

    fn synthetic_opus_ogg() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]);
        let mut page = b"OggS".to_vec();
        page.push(0);
        page.push(0x02);
        page.extend_from_slice(&[0_u8; 8]);
        page.extend_from_slice(&1_u32.to_le_bytes());
        page.extend_from_slice(&0_u32.to_le_bytes());
        page.extend_from_slice(&[0_u8; 4]);
        page.push(1);
        page.push(u8::try_from(packet.len()).unwrap());
        page.extend_from_slice(&packet);
        page
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn telegram_multipart_upload_transport_selects_methods_and_refuses_unsafe_media() {
        use hermes_core::SecretScope;
        use hermes_security::OutboundSafetyPolicy;

        use super::{
            OutboundMessage, PlatformAdapter, TelegramAdapter, prepare_telegram_outbound_upload,
        };

        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::write(root.join("photo.png"), synthetic_upload_png()).unwrap();
        let mut track = b"ID3".to_vec();
        track.extend_from_slice(b"synthetic-audio-frame");
        std::fs::write(root.join("track.mp3"), track).unwrap();
        std::fs::write(root.join("voice.ogg"), synthetic_opus_ogg()).unwrap();
        std::fs::write(root.join("report.pdf"), b"%PDF-1.7\nsynthetic\n").unwrap();
        let mut carrier = synthetic_upload_png();
        carrier.extend_from_slice(b"synth-media-value-42");
        std::fs::write(root.join("carrier.png"), carrier).unwrap();

        let policy = OutboundSafetyPolicy::new([root.to_path_buf()], [root.join(".hermes")]);
        let mut scope = SecretScope::in_memory();
        scope
            .set("SYNTHETIC_UPLOAD_VALUE", "synth-media-value-42")
            .unwrap();
        let secrets = Arc::new(scope);

        let capture = MultipartCapture::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(multipart_capture))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:media_Test-1",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap()
        .with_outbound_media_guard(policy.clone(), Arc::clone(&secrets));

        for (file, method, field) in [
            ("photo.png", "sendPhoto", "photo"),
            ("track.mp3", "sendAudio", "audio"),
            ("voice.ogg", "sendVoice", "voice"),
            ("report.pdf", "sendDocument", "document"),
        ] {
            let upload = prepare_telegram_outbound_upload(
                &root.join(file),
                &policy,
                secrets.as_ref(),
                16_384,
            )
            .unwrap();
            adapter
                .send_verified_upload("42", &upload, Some("synthetic caption"), Some(77))
                .await
                .unwrap();
            let calls = capture.calls.lock().unwrap();
            let (path, content_type, body) = calls.last().unwrap();
            assert_eq!(path, &format!("123456:media_Test-1/{method}"));
            assert!(
                content_type.starts_with("multipart/form-data; boundary=----hermesFormBoundary"),
                "{content_type}"
            );
            let text = String::from_utf8_lossy(body);
            assert!(text.contains(&format!("name=\"{field}\"")));
            assert!(text.contains(&format!("filename=\"{file}\"")));
            assert!(text.contains("name=\"chat_id\""));
            assert!(text.contains("name=\"message_thread_id\""));
            assert!(text.contains("name=\"caption\""));
            assert!(!text.contains("123456:media_Test-1"));
        }
        assert_eq!(capture.calls.lock().unwrap().len(), 4);

        // Secret-bearing and oversized media are refused before any request.
        assert!(
            prepare_telegram_outbound_upload(
                &root.join("carrier.png"),
                &policy,
                secrets.as_ref(),
                16_384
            )
            .is_err()
        );
        assert!(
            prepare_telegram_outbound_upload(&root.join("photo.png"), &policy, secrets.as_ref(), 8)
                .is_err()
        );
        assert_eq!(capture.calls.lock().unwrap().len(), 4);

        // `PlatformAdapter::send` uploads each guarded local media entry.
        let mut message = OutboundMessage::new("telegram", "42", "synthetic reply");
        message
            .media
            .push(root.join("photo.png").to_str().unwrap().to_owned());
        adapter.send(message).await.unwrap();
        let calls = capture.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 6);
        assert!(calls[4].0.ends_with("/sendMessage"));
        assert!(calls[5].0.ends_with("/sendPhoto"));

        // Without a guard, local media fails closed before any upload.
        let unguarded = TelegramAdapter::with_loopback_api_base(
            "123456:media_Test-1",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap();
        let mut refused = OutboundMessage::new("telegram", "42", "synthetic reply");
        refused
            .media
            .push(root.join("photo.png").to_str().unwrap().to_owned());
        assert!(unguarded.send(refused).await.is_err());
        assert_eq!(capture.calls.lock().unwrap().len(), 6);

        // A refused remote URL fails closed without an upload.
        let mut remote = OutboundMessage::new("telegram", "42", "synthetic reply");
        remote.media.push("http://127.0.0.1/private".to_owned());
        assert!(adapter.send(remote).await.is_err());
        assert_eq!(capture.calls.lock().unwrap().len(), 6);

        server.abort();
    }

    #[tokio::test]
    async fn telegram_media_only_messages_reach_the_upload_path() {
        use hermes_core::SecretScope;
        use hermes_security::OutboundSafetyPolicy;

        use super::{OutboundMessage, PlatformAdapter, TelegramAdapter};

        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path();
        std::fs::write(root.join("photo.png"), synthetic_upload_png()).unwrap();
        let policy = OutboundSafetyPolicy::new([root.to_path_buf()], [root.join(".hermes")]);
        let secrets = Arc::new(SecretScope::in_memory());

        let capture = MultipartCapture::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(multipart_capture))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let adapter = TelegramAdapter::with_loopback_api_base(
            "123456:media_Test-2",
            format!("http://{addr}"),
            "pairing-key",
        )
        .unwrap()
        .with_outbound_media_guard(policy.clone(), Arc::clone(&secrets));

        let local_reply = format!("MEDIA:{}", root.join("photo.png").display());
        let local =
            OutboundMessage::from_reply_text_safe("telegram", "42", &local_reply, &policy, None);
        assert_eq!(local.text, "");
        assert_eq!(local.media.len(), 1);
        adapter.send(local).await.unwrap();
        let calls = capture.calls.lock().unwrap().clone();
        assert_eq!(
            calls.len(),
            1,
            "media-only local reply sent text: {calls:?}"
        );
        assert!(calls[0].0.ends_with("/sendPhoto"));

        let remote = OutboundMessage::from_reply_text_safe(
            "telegram",
            "42",
            "MEDIA:https://example.invalid/photo.png",
            &policy,
            None,
        );
        assert_eq!(remote.text, "");
        adapter.send(remote).await.unwrap();
        let calls = capture.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 2, "remote media-only reply: {calls:?}");
        assert!(calls[1].0.ends_with("/sendMessage"));
        assert!(String::from_utf8_lossy(&calls[1].2).contains("https://example.invalid/photo.png"));

        server.abort();
    }
}
