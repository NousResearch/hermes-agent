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

/// Maximum response-body preview included in transport errors.
const MAX_ERROR_BODY_CHARS: usize = 512;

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
            .field("endpoint", &self.endpoint)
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
    let (url, addrs) = resolve_and_validate_url_bounded(target, allow_private, "Gateway").await?;
    let client = pinned_http_client(url.domain(), &addrs)?;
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
            HermesError::Provider(format!(
                "{operation} transport failure: {}",
                error.without_url()
            ))
        })?;

    let status = response.status();
    if status.is_success() {
        return Ok(());
    }

    let body = response.text().await.unwrap_or_default();
    let preview: String = body.chars().take(MAX_ERROR_BODY_CHARS).collect();
    Err(HermesError::Provider(format!(
        "{operation} returned HTTP {status}: {preview}"
    )))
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

async fn read_telegram_body(
    mut response: reqwest::Response,
    operation: &str,
) -> HermesResult<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|length| length > TELEGRAM_MAX_RESPONSE_BYTES as u64)
    {
        return Err(HermesError::Protocol(format!(
            "Telegram {operation} response exceeds {TELEGRAM_MAX_RESPONSE_BYTES} bytes"
        )));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        HermesError::Provider(format!(
            "Telegram {operation} response read failed: {}",
            error.without_url()
        ))
    })? {
        if bytes.len().saturating_add(chunk.len()) > TELEGRAM_MAX_RESPONSE_BYTES {
            return Err(HermesError::Protocol(format!(
                "Telegram {operation} response exceeds {TELEGRAM_MAX_RESPONSE_BYTES} bytes"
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

fn redact_telegram_error(error: HermesError, token: &str) -> HermesError {
    let scrub = |message: String| scrub_telegram_text(&message, token);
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
}
