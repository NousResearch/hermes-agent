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
use std::sync::{Arc, LazyLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult};
use hermes_security::{PairingGate, Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tokio::sync::Semaphore;
use zeroize::Zeroizing;

use crate::stream::PrefixStableStreamer;

/// Maximum number of concurrent blocking DNS lookups permitted across adapters.
const MAX_CONCURRENT_DNS_LOOKUPS: usize = 16;

/// Hard upper bound (including slot wait) on a single blocking DNS lookup.
const DNS_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(10);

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
    pub timestamp: DateTime<Utc>,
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
            timestamp: Utc::now(),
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
        }
    }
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
    pub message: Option<TelegramIncomingMessage>,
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
        })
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
            allowed_updates: &["message"],
        };
        self.api_request("getUpdates", &payload, timeout_secs).await
    }

    /// Send a Telegram chat action such as the `typing` indicator.
    pub async fn send_chat_action(&self, chat_id: &str, action: &str) -> HermesResult<()> {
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
        let payload = TelegramSendChatAction { chat_id, action };
        let _: serde_json::Value = self.api_request("sendChatAction", &payload, 0).await?;
        Ok(())
    }

    /// Deliver a complete response with Telegram-safe UTF-8 chunking.
    pub async fn send_chunked(&self, chat_id: &str, text: &str) -> HermesResult<()> {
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
            self.send(OutboundMessage::new(TELEGRAM_PLATFORM, chat_id, chunk))
                .await?;
        }
        Ok(())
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
        ensure_outbound(&msg, TELEGRAM_PLATFORM, 4_096)?;
        let payload = TelegramSendMessage {
            chat_id: &msg.channel_id,
            text: &msg.text,
        };
        let _: serde_json::Value = self.api_request("sendMessage", &payload, 0).await?;
        Ok(())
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
}

/// Telegram `sendMessage` payload.
#[derive(Serialize)]
struct TelegramSendMessage<'a> {
    /// Destination chat identifier.
    chat_id: &'a str,

    /// Message text.
    text: &'a str,
}

fn ensure_chat_id(chat_id: &str) -> HermesResult<()> {
    if chat_id.trim().is_empty() || chat_id.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "Telegram chat id must be non-empty and contain no control characters".to_owned(),
        ));
    }
    Ok(())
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
    if msg.text.is_empty() {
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
    let (url, addrs) = resolve_and_validate_url_bounded(target, allow_private, "Telegram").await?;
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
    let status = response.status();
    let body = read_telegram_body(response, operation).await?;
    if !status.is_success() {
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
    envelope.result.ok_or_else(|| {
        HermesError::Protocol(format!(
            "Telegram {operation} succeeded without a result payload"
        ))
    })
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

/// Strip control characters (`\r`, `\n`, `\t` -> `' '`; drop other controls)
/// and truncate UTF-8 safely to at most `max_bytes` bytes.
pub(crate) fn sanitize_error_text(text: &str, max_bytes: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_bytes));
    for ch in text.chars() {
        let mapped = match ch {
            '\r' | '\n' | '\t' => ' ',
            c if c.is_control() => continue,
            c => c,
        };
        if out.len().saturating_add(mapped.len_utf8()) > max_bytes {
            break;
        }
        out.push(mapped);
    }
    out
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
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use hermes_core::HermesError;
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
}
