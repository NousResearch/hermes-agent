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
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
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

/// HMAC-SHA256 hasher used for webhook signatures.
type HmacSha256 = Hmac<Sha256>;

/// Platform label for Telegram.
const TELEGRAM_PLATFORM: &str = "telegram";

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

/// Telegram Bot API adapter.
#[derive(Clone)]
pub struct TelegramAdapter {
    /// Bot token; never included in Debug output.
    bot_token: String,

    /// Validated Bot API base URL without a trailing slash.
    api_base: String,

    /// Inbound sender authorization.
    auth: SenderAuth,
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
        let bot_token = bot_token.into();
        if bot_token.trim().is_empty() {
            return Err(HermesError::Validation(
                "telegram bot token must not be empty".to_owned(),
            ));
        }
        if bot_token.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "telegram bot token must not contain control characters".to_owned(),
            ));
        }

        let api_base = normalize_endpoint(api_base, false)?;
        let api_base = api_base.trim_end_matches('/').to_owned();
        Ok(Self {
            bot_token,
            api_base,
            auth: SenderAuth::new(pairing)?,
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
        normalize_endpoint(&self.api_base, false)?;

        let url = format!("{}/bot{}/sendMessage", self.api_base, self.bot_token);
        let payload = TelegramSendMessage {
            chat_id: &msg.channel_id,
            text: &msg.text,
        };
        post_validated_json(&url, false, &payload, "telegram sendMessage").await
    }
}

/// Telegram `sendMessage` payload.
#[derive(Serialize)]
struct TelegramSendMessage<'a> {
    /// Destination chat identifier.
    chat_id: &'a str,

    /// Message text.
    text: &'a str,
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
    reqwest::Client::builder()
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
    let mut builder = reqwest::Client::builder()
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

/// Resolve, validate, pin, and POST a JSON payload to an outbound URL.
async fn post_validated_json<B: Serialize>(
    target: &str,
    allow_private: bool,
    payload: &B,
    operation: &str,
) -> HermesResult<()> {
    let owned_target = target.to_owned();
    let (url, addrs) = tokio::task::spawn_blocking(move || {
        SsrfPolicy::resolve_and_validate_url(&owned_target, allow_private)
    })
    .await
    .map_err(|error| HermesError::Protocol(format!("DNS resolution task failed: {error}")))??;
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
