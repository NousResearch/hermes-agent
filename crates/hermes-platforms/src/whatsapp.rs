//! WhatsApp Cloud API adapter.
//!
//! [`WhatsAppAdapter`] talks to the WhatsApp Cloud API (Graph API `v21.0`):
//!
//! - webhook verification: [`WhatsAppAdapter::verify_webhook_challenge`] for
//!   the `GET hub.mode`/`hub.verify_token`/`hub.challenge` handshake and
//!   [`WhatsAppAdapter::verify_signature`] for `X-Hub-Signature-256`
//!   HMAC-SHA256 payload authentication (both constant-time);
//! - inbound parsing: [`WhatsAppAdapter::parse_webhook_messages`] extracts
//!   `entry[].changes[].value.messages[]` text messages, skipping webhooks that
//!   belong to a different phone number id;
//! - sender authorization through a [`PairingGate`];
//! - outbound delivery: [`PlatformAdapter::send`] chunks long text at 4096
//!   characters and POSTs each chunk to `{api_base}/{phone_number_id}/messages`
//!   with a bearer token, redirects disabled, and an SSRF-validated,
//!   address-pinned connection. Outbound text is bounded to 256 KiB across at
//!   most 32 chunks, and the pinned client is reused for every chunk of one
//!   send batch.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::Sha256;
use time::OffsetDateTime;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    PairingAuth, pinned_http_client, post_bearer_json, resolve_and_validate,
    validate_identity_field, validate_outbound,
};

/// HMAC-SHA256 hasher used for webhook signatures.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
const WHATSAPP_PLATFORM: &str = "whatsapp";

/// Default WhatsApp Cloud API (Graph API) base URL.
const DEFAULT_WHATSAPP_API_BASE: &str = "https://graph.facebook.com/v21.0";

/// WhatsApp Cloud API text message length limit, in characters.
const WHATSAPP_MAX_TEXT_CHARS: usize = 4_096;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum accepted `hub.challenge` length, in characters.
const MAX_WEBHOOK_CHALLENGE_CHARS: usize = 512;

/// Maximum `hub.mode` length echoed in a validation error, in characters.
const MAX_WEBHOOK_MODE_CHARS: usize = 64;

/// Maximum phone number id length, in characters.
const MAX_PHONE_NUMBER_ID_CHARS: usize = 128;

/// Maximum WhatsApp recipient (`to`) length, in characters.
const MAX_RECIPIENT_CHARS: usize = 32;

/// Maximum secret/token length, in characters.
const MAX_SECRET_CHARS: usize = 1024;

/// Expected `X-Hub-Signature-256` scheme prefix.
const SIGNATURE_PREFIX: &str = "sha256=";

/// Configuration for the WhatsApp Cloud API adapter.
///
/// Secrets are held in [`Zeroizing`] buffers and the [`Debug`] implementation
/// redacts every credential. The base URL is validated with
/// [`SsrfPolicy::validate_url`]; loopback targets require the test-only
/// `allow_private` flag.
#[derive(Clone)]
pub struct WhatsAppConfig {
    /// Validated Graph API base URL without a trailing slash.
    api_base: String,
    /// WhatsApp Business phone number id used in API paths.
    phone_number_id: String,
    /// Cloud API bearer token.
    access_token: Zeroizing<String>,
    /// App secret used to verify `X-Hub-Signature-256` headers.
    app_secret: Zeroizing<String>,
    /// Webhook subscription verify token.
    verify_token: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl WhatsAppConfig {
    /// Construct a configuration with the default Graph API base URL.
    pub fn new(
        phone_number_id: impl Into<String>,
        access_token: impl Into<String>,
        app_secret: impl Into<String>,
        verify_token: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(
            DEFAULT_WHATSAPP_API_BASE,
            phone_number_id,
            access_token,
            app_secret,
            verify_token,
            false,
        )
    }

    /// Construct a configuration with a custom Graph API base URL.
    ///
    /// The base URL is validated by [`SsrfPolicy::validate_url`]; private and
    /// loopback hosts are refused.
    pub fn with_api_base(
        api_base: impl Into<String>,
        phone_number_id: impl Into<String>,
        access_token: impl Into<String>,
        app_secret: impl Into<String>,
        verify_token: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(
            api_base,
            phone_number_id,
            access_token,
            app_secret,
            verify_token,
            false,
        )
    }

    /// Construct a configuration with explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; scheme
    /// and embedded-credential checks still apply.
    pub fn with_private_access(
        api_base: impl Into<String>,
        phone_number_id: impl Into<String>,
        access_token: impl Into<String>,
        app_secret: impl Into<String>,
        verify_token: impl Into<String>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(api_base, allow_private)?;
        let phone_number_id = validate_phone_number_id(&phone_number_id.into())?;
        let access_token = Zeroizing::new(validate_secret(
            "WhatsApp access token",
            &access_token.into(),
        )?);
        let app_secret =
            Zeroizing::new(validate_secret("WhatsApp app secret", &app_secret.into())?);
        let verify_token = Zeroizing::new(validate_secret(
            "WhatsApp verify token",
            &verify_token.into(),
        )?);
        Ok(Self {
            api_base,
            phone_number_id,
            access_token,
            app_secret,
            verify_token,
            allow_private,
        })
    }

    /// Validated Graph API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// WhatsApp Business phone number id used in API paths.
    pub fn phone_number_id(&self) -> &str {
        &self.phone_number_id
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl fmt::Debug for WhatsAppConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WhatsAppConfig")
            .field("api_base", &self.api_base)
            .field("phone_number_id", &self.phone_number_id)
            .field("access_token", &"[REDACTED]")
            .field("app_secret", &"[REDACTED]")
            .field("verify_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Graph API base URL.
fn normalize_api_base(raw: impl Into<String>, allow_private: bool) -> HermesResult<String> {
    let raw = raw.into();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "WhatsApp API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| crate::sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "WhatsApp API base URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    let valid_scheme =
        url.scheme() == "https" || (allow_private && loopback && url.scheme() == "http");
    if !valid_scheme {
        return Err(HermesError::Validation(
            "WhatsApp API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate the phone number id used in Graph API paths.
fn validate_phone_number_id(raw: &str) -> HermesResult<String> {
    validate_identity_field("WhatsApp phone number id", raw, MAX_PHONE_NUMBER_ID_CHARS)?;
    let trimmed = raw.trim();
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        return Err(HermesError::Validation(
            "WhatsApp phone number id must contain only ASCII letters, digits, '-', '_'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a non-empty, bounded, control-character-free secret.
fn validate_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    Ok(raw.to_owned())
}

/// WhatsApp Cloud API adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct WhatsAppAdapter {
    /// Validated configuration.
    config: WhatsAppConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl WhatsAppAdapter {
    /// Construct an adapter from a validated configuration and pairing
    /// material (a [`PairingGate`] or a raw secret).
    pub fn new(config: WhatsAppConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &WhatsAppConfig {
        &self.config
    }

    /// Verify a WhatsApp webhook verification handshake.
    ///
    /// Accepts the request only when `mode` is `subscribe` (case-insensitive)
    /// and `token` matches the configured verify token in constant time; on
    /// success returns the validated `challenge` to echo back as plain text.
    pub fn verify_webhook_challenge(
        &self,
        mode: &str,
        token: &str,
        challenge: &str,
    ) -> HermesResult<String> {
        if !mode.trim().eq_ignore_ascii_case("subscribe") {
            let sanitized_mode: String = mode
                .chars()
                .filter(|ch| !ch.is_control())
                .take(MAX_WEBHOOK_MODE_CHARS)
                .collect();
            return Err(HermesError::Security(format!(
                "webhook verification rejected hub.mode '{sanitized_mode}'"
            )));
        }
        if !Redactor::constant_time_eq(token.as_bytes(), self.config.verify_token.as_bytes()) {
            return Err(HermesError::Security(
                "webhook verification rejected hub.verify_token".to_owned(),
            ));
        }
        let challenge = challenge.trim();
        if challenge.is_empty()
            || challenge.chars().count() > MAX_WEBHOOK_CHALLENGE_CHARS
            || challenge.chars().any(char::is_control)
            || challenge
                .chars()
                .any(|ch| matches!(ch, '<' | '>' | '&' | '"' | '\'' | '`'))
        {
            return Err(HermesError::Security(
                "webhook hub.challenge is missing or malformed".to_owned(),
            ));
        }
        Ok(challenge.to_owned())
    }

    /// Verify an `X-Hub-Signature-256` header against the raw request body.
    ///
    /// The header must carry the `sha256=` scheme and a hex-encoded
    /// HMAC-SHA256 digest of `body` keyed by the app secret. Invalid prefixes,
    /// invalid hex, and mismatched digests all return `false`; the digest
    /// comparison is constant time.
    pub fn verify_signature(&self, body: &[u8], header_x_hub_signature_256: &str) -> bool {
        let header = header_x_hub_signature_256.trim();
        let Some(prefix) = header.get(..SIGNATURE_PREFIX.len()) else {
            return false;
        };
        if !prefix.eq_ignore_ascii_case(SIGNATURE_PREFIX) {
            return false;
        }
        let Some(signature) = header.get(SIGNATURE_PREFIX.len()..) else {
            return false;
        };
        let Ok(provided) = hex::decode(signature) else {
            return false;
        };
        let Ok(mut mac) = HmacSha256::new_from_slice(self.config.app_secret.as_bytes()) else {
            return false;
        };
        mac.update(body);
        let expected = mac.finalize().into_bytes();
        Redactor::constant_time_eq(expected.as_slice(), provided.as_slice())
    }

    /// Extract text messages from a WhatsApp Cloud API webhook payload.
    ///
    /// Walks `entry[].changes[].value.messages[]` and yields one
    /// [`InboundMessage`] per text message; the sender's WhatsApp id (`from`)
    /// is used both as sender id and as channel id because it is the reply
    /// destination for outbound sends. Non-text messages (images, audio,
    /// locations, ...) and changes with a missing, empty, or different
    /// `metadata.phone_number_id` are skipped.
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let Some(entries) = payload.get("entry").and_then(Value::as_array) else {
            return Ok(messages);
        };
        for entry in entries {
            let Some(changes) = entry.get("changes").and_then(Value::as_array) else {
                continue;
            };
            for change in changes {
                let Some(value) = change.get("value") else {
                    continue;
                };
                let reporting_phone = value
                    .get("metadata")
                    .and_then(|metadata| metadata.get("phone_number_id"))
                    .and_then(Value::as_str);
                let Some(reporting_phone) =
                    reporting_phone.filter(|phone_number_id| !phone_number_id.is_empty())
                else {
                    tracing::warn!("skipping WhatsApp webhook change with missing phone number id");
                    continue;
                };
                if reporting_phone != self.config.phone_number_id {
                    // Never log the untrusted `phone_number_id` from the
                    // webhook payload: it is attacker-controlled and could
                    // smuggle control characters or huge strings into logs.
                    tracing::warn!(
                        expected = self.config.phone_number_id,
                        "skipping WhatsApp webhook change for another phone number id"
                    );
                    continue;
                }
                let Some(items) = value.get("messages").and_then(Value::as_array) else {
                    continue;
                };
                for item in items {
                    let Some(from) = item.get("from").and_then(Value::as_str) else {
                        continue;
                    };
                    let Some(body) = item
                        .get("text")
                        .and_then(|text| text.get("body"))
                        .and_then(Value::as_str)
                    else {
                        continue;
                    };
                    let timestamp = webhook_timestamp(item.get("timestamp"));
                    messages.push(InboundMessage {
                        platform: WHATSAPP_PLATFORM.to_owned(),
                        channel_id: from.to_owned(),
                        sender_id: from.to_owned(),
                        text: body.to_owned(),
                        timestamp,
                    });
                }
            }
        }
        Ok(messages)
    }

    /// Authorize an inbound WhatsApp message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(WHATSAPP_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{WHATSAPP_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(WHATSAPP_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(WHATSAPP_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(WHATSAPP_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(WHATSAPP_PLATFORM, sender_id, code)
    }

    /// `{api_base}/{phone_number_id}/messages` endpoint for outbound texts.
    fn messages_url(&self) -> String {
        format!(
            "{}/{}/messages",
            self.config.api_base, self.config.phone_number_id
        )
    }

    /// POST one text message chunk to a pre-resolved, address-pinned Graph API
    /// endpoint.
    async fn post_message_text(
        &self,
        client: &reqwest::Client,
        url: &str,
        to: &str,
        body: &str,
    ) -> HermesResult<()> {
        let payload = serde_json::json!({
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": { "body": body, "preview_url": false },
        });
        post_bearer_json(
            client,
            url,
            self.config.access_token.as_str(),
            &payload,
            "whatsapp messages POST",
        )
        .await
    }
}

impl fmt::Debug for WhatsAppAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WhatsAppAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for WhatsAppAdapter {
    fn platform(&self) -> &str {
        WHATSAPP_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, WHATSAPP_PLATFORM)?;
        validate_recipient(&msg.channel_id)?;
        if msg.text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "WhatsApp outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        let chunks = chunk_platform_text(&msg.text, WHATSAPP_MAX_TEXT_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "WhatsApp outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        // Every chunk posts to the same Cloud API endpoint, so resolve and pin
        // once for the whole batch instead of per chunk.
        let target = self.messages_url();
        let (url, addrs) = resolve_and_validate(&target, self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let recipient = msg.channel_id.trim();
        for chunk in &chunks {
            self.post_message_text(&client, url.as_str(), recipient, chunk)
                .await?;
        }
        Ok(())
    }
}

/// Validate a WhatsApp recipient id (a phone number, optionally `+`-prefixed).
fn validate_recipient(raw: &str) -> HermesResult<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "WhatsApp recipient must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_RECIPIENT_CHARS {
        return Err(HermesError::Validation(format!(
            "WhatsApp recipient must be at most {MAX_RECIPIENT_CHARS} characters"
        )));
    }
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "WhatsApp recipient must be a phone number of digits with an optional '+' prefix"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Parse a WhatsApp webhook unix timestamp (string or number seconds).
fn webhook_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let secs = raw.and_then(|value| {
        value
            .as_str()
            .and_then(|text| text.parse::<i64>().ok())
            .or_else(|| value.as_i64())
    });
    secs.and_then(|secs| OffsetDateTime::from_unix_timestamp(secs).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use crate::testutil::MockServer;
    use axum::http::StatusCode;
    use serde_json::json;

    /// Adapter wired to the default (public) Graph API base URL.
    fn default_adapter() -> WhatsAppAdapter {
        let config = WhatsAppConfig::new(
            "1234567890",
            "test-access-token",
            "test-app-secret",
            "test-verify-token",
        )
        .unwrap();
        WhatsAppAdapter::new(config, "pairing-secret-value").unwrap()
    }

    /// Adapter wired to a loopback mock server (private targets allowed).
    fn loopback_adapter(server: &MockServer) -> WhatsAppAdapter {
        let config = WhatsAppConfig::with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "1234567890",
            "test-access-token",
            "test-app-secret",
            "test-verify-token",
            true,
        )
        .unwrap();
        WhatsAppAdapter::new(config, "pairing-secret-value").unwrap()
    }

    #[test]
    fn config_rejects_invalid_inputs() {
        assert!(WhatsAppConfig::new("", "t", "s", "v").is_err());
        assert!(WhatsAppConfig::new("123", "", "s", "v").is_err());
        assert!(WhatsAppConfig::new("123", "t", "", "v").is_err());
        assert!(WhatsAppConfig::new("123", "t", "s", "").is_err());
        assert!(WhatsAppConfig::new("123", "bad\n token", "s", "v").is_err());
        assert!(WhatsAppConfig::new("phone id!", "t", "s", "v").is_err());
        assert!(WhatsAppConfig::new("123", "t", "s", "v").is_ok());
    }

    #[test]
    fn config_ssrf_policy_refuses_private_targets_unless_loopback_allowed() {
        assert!(
            WhatsAppConfig::with_api_base("http://127.0.0.1:8080", "123", "t", "s", "v").is_err()
        );
        assert!(
            WhatsAppConfig::with_api_base("http://169.254.169.254", "123", "t", "s", "v").is_err()
        );
        assert!(
            WhatsAppConfig::with_api_base("ftp://graph.facebook.com", "123", "t", "s", "v")
                .is_err()
        );
        assert!(
            WhatsAppConfig::with_private_access(
                "http://127.0.0.1:8080",
                "123",
                "t",
                "s",
                "v",
                true
            )
            .is_ok()
        );

        let config = WhatsAppConfig::new("123", "t", "s", "v").unwrap();
        assert_eq!(config.api_base(), "https://graph.facebook.com/v21.0");
        assert_eq!(config.phone_number_id(), "123");
        assert!(!config.allows_private_targets());
    }

    #[test]
    fn api_base_rejects_non_loopback_http_query_and_fragment() {
        for raw in [
            "http://graph.facebook.com/v21.0",
            "http://192.168.1.5/v21.0",
        ] {
            for allow_private in [false, true] {
                assert!(
                    normalize_api_base(raw, allow_private).is_err(),
                    "{raw} passed with allow_private={allow_private}"
                );
            }
        }
        for raw in [
            "https://graph.facebook.com/v21.0?api_key=example",
            "https://graph.facebook.com/v21.0#fragment",
        ] {
            assert!(normalize_api_base(raw, false).is_err(), "{raw} passed");
        }
    }

    #[test]
    fn debug_output_redacts_secrets() {
        let config = WhatsAppConfig::new(
            "1234567890",
            "EAAG-access-token",
            "app-secret-1",
            "verify-token-1",
        )
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("EAAG-access-token"), "{rendered}");
        assert!(!rendered.contains("app-secret-1"), "{rendered}");
        assert!(!rendered.contains("verify-token-1"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let adapter = WhatsAppAdapter::new(config, "pairing-secret-value").unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains("EAAG-access-token"), "{rendered}");
        assert!(!rendered.contains("pairing-secret-value"), "{rendered}");
    }

    #[test]
    fn verify_webhook_challenge_accepts_and_rejects() {
        let adapter = default_adapter();
        assert_eq!(
            adapter
                .verify_webhook_challenge("subscribe", "test-verify-token", "115nostaw")
                .unwrap(),
            "115nostaw"
        );
        assert_eq!(
            adapter
                .verify_webhook_challenge("  SUBSCRIBE  ", "test-verify-token", " 115 ")
                .unwrap(),
            "115"
        );
        assert!(
            adapter
                .verify_webhook_challenge("subscribe", "wrong-token", "115")
                .is_err()
        );
        assert!(
            adapter
                .verify_webhook_challenge("deny", "test-verify-token", "115")
                .is_err()
        );
        assert!(
            adapter
                .verify_webhook_challenge("subscribe", "test-verify-token", "")
                .is_err()
        );
        assert!(
            adapter
                .verify_webhook_challenge(
                    "subscribe",
                    "test-verify-token",
                    "a".repeat(600).as_str()
                )
                .is_err()
        );
        assert!(
            adapter
                .verify_webhook_challenge("subscribe", "test-verify-token", "bad\nchallenge")
                .is_err()
        );
        for challenge in ["<script>", "a&b", "a>b", "a\"b", "a'b", "a`b"] {
            assert!(
                adapter
                    .verify_webhook_challenge("subscribe", "test-verify-token", challenge)
                    .is_err(),
                "challenge was accepted: {challenge:?}"
            );
        }

        let oversized_mode = format!("deny\n{}", "m".repeat(MAX_WEBHOOK_MODE_CHARS + 32));
        let error = adapter
            .verify_webhook_challenge(&oversized_mode, "test-verify-token", "115")
            .unwrap_err()
            .to_string();
        let sanitized_mode: String = oversized_mode
            .chars()
            .filter(|ch| !ch.is_control())
            .take(MAX_WEBHOOK_MODE_CHARS)
            .collect();
        assert!(
            error.contains(&format!("hub.mode '{sanitized_mode}'")),
            "{error}"
        );
        assert!(!error.contains('\n'), "{error}");
        assert_eq!(sanitized_mode.chars().count(), MAX_WEBHOOK_MODE_CHARS);
    }

    #[test]
    fn verify_signature_accepts_valid_and_rejects_tampered() {
        let adapter = default_adapter();
        let body = br#"{"object":"whatsapp_business_account"}"#;
        let mut mac = HmacSha256::new_from_slice(b"test-app-secret").unwrap();
        mac.update(body);
        let tag = hex::encode(mac.finalize().into_bytes());

        assert!(adapter.verify_signature(body, &format!("sha256={tag}")));
        assert!(adapter.verify_signature(body, &format!("sha256={}", tag.to_uppercase())));
        assert!(adapter.verify_signature(body, &format!("  sha256={tag}  ")));
        assert!(!adapter.verify_signature(body, &format!("sha256={}", "0".repeat(64))));
        assert!(!adapter.verify_signature(body, "sha256=not-hex"));
        assert!(!adapter.verify_signature(body, "md5=abcdef"));
        assert!(!adapter.verify_signature(body, ""));
        assert!(!adapter.verify_signature(body, "sha256"));
        assert!(!adapter.verify_signature(body, "sha256é"));
        assert!(!adapter.verify_signature(br#"{"object":"tampered"}"#, &format!("sha256={tag}")));
    }

    #[test]
    fn parse_webhook_messages_extracts_text_and_skips_other_types() {
        let adapter = default_adapter();
        let payload = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "id": "BUSINESS_ID",
                "changes": [{
                    "field": "messages",
                    "value": {
                        "messaging_product": "whatsapp",
                        "metadata": {
                            "display_phone_number": "15550001111",
                            "phone_number_id": "1234567890"
                        },
                        "contacts": [{ "profile": { "name": "Ada" }, "wa_id": "15551234567" }],
                        "messages": [
                            {
                                "from": "15551234567",
                                "id": "wamid.A",
                                "timestamp": "1700000000",
                                "text": { "body": "hello 😀" },
                                "type": "text"
                            },
                            {
                                "from": "15551234567",
                                "id": "wamid.B",
                                "type": "image",
                                "image": { "id": "1" }
                            }
                        ]
                    }
                }]
            }]
        });

        let messages = adapter.parse_webhook_messages(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, "whatsapp");
        assert_eq!(messages[0].sender_id, "15551234567");
        assert_eq!(messages[0].channel_id, "15551234567");
        assert_eq!(messages[0].text, "hello 😀");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        assert!(
            adapter
                .parse_webhook_messages(&json!({}))
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_webhook_messages(&json!({"entry": [{"changes": []}]}))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn parse_webhook_messages_skips_foreign_phone_number_ids() {
        let adapter = default_adapter();
        let payload = json!({
            "entry": [{
                "changes": [{
                    "value": {
                        "metadata": { "phone_number_id": "9999999999" },
                        "messages": [
                            { "from": "15551234567", "text": { "body": "not ours" }, "type": "text" }
                        ]
                    }
                }]
            }]
        });
        assert!(adapter.parse_webhook_messages(&payload).unwrap().is_empty());
    }

    #[test]
    fn parse_webhook_messages_skips_missing_or_empty_phone_number_ids() {
        let adapter = default_adapter();
        let payload = json!({
            "entry": [{
                "changes": [
                    {
                        "value": {
                            "metadata": { "display_phone_number": "15550001111" },
                            "messages": [
                                { "from": "15551234567", "text": { "body": "missing" } }
                            ]
                        }
                    },
                    {
                        "value": {
                            "messages": [
                                { "from": "15551234567", "text": { "body": "no metadata" } }
                            ]
                        }
                    },
                    {
                        "value": {
                            "metadata": { "phone_number_id": "" },
                            "messages": [
                                { "from": "15551234567", "text": { "body": "empty" } }
                            ]
                        }
                    }
                ]
            }]
        });

        assert!(adapter.parse_webhook_messages(&payload).unwrap().is_empty());
    }

    #[test]
    fn pairing_gate_authorizes_senders() {
        let adapter = default_adapter();
        assert!(!adapter.is_authorized("15551234567"));
        assert!(adapter.authorize("15551234567").is_err());

        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("15551234567", &code).unwrap();
        assert!(adapter.is_authorized("15551234567"));
        adapter.authorize("15551234567").unwrap();
        // Pairing codes are single-use.
        assert!(adapter.pair("15551234568", &code).is_err());

        let msg = InboundMessage::new("whatsapp", "15551234567", "15551234567", "hi");
        adapter.authorize_inbound(&msg).unwrap();
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[test]
    fn send_rejects_mismatched_platform_and_bad_recipients() {
        assert!(
            validate_outbound(
                &OutboundMessage::new("telegram", "15551234567", "hi"),
                "whatsapp"
            )
            .is_err()
        );
        assert!(
            validate_outbound(&OutboundMessage::new("whatsapp", "", "hi"), "whatsapp").is_err()
        );
        assert!(
            validate_outbound(
                &OutboundMessage::new("whatsapp", "15551234567", ""),
                "whatsapp"
            )
            .is_err()
        );

        assert!(validate_recipient("").is_err());
        assert!(validate_recipient(" ").is_err());
        assert!(validate_recipient("abc").is_err());
        assert!(validate_recipient("15551 234567").is_err());
        assert!(validate_recipient(&"1".repeat(33)).is_err());
        assert!(validate_recipient("15551234567").is_ok());
        assert!(validate_recipient("+15551234567").is_ok());
    }

    #[tokio::test]
    async fn send_rejects_media_before_any_http_request() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        let mut text_and_media = OutboundMessage::new("whatsapp", "15551234567", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new("whatsapp", "15551234567", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());

        for message in [text_and_media, media_only] {
            let error = adapter.send(message).await.unwrap_err();
            let rendered = error.to_string();
            assert!(matches!(error, HermesError::Validation(_)), "{rendered}");
            assert!(
                rendered.contains("does not support outbound media attachments"),
                "{rendered}"
            );
        }
        assert!(server.captured().is_empty());
    }

    #[tokio::test]
    async fn send_posts_chunked_text_to_cloud_api() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new("whatsapp", "15551234567", &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/1234567890/messages");
            assert_eq!(
                call.authorization.as_deref(),
                Some("Bearer test-access-token")
            );
            assert_eq!(call.body["messaging_product"], "whatsapp");
            assert_eq!(call.body["recipient_type"], "individual");
            assert_eq!(call.body["to"], "15551234567");
            assert_eq!(call.body["type"], "text");
        }
        assert_eq!(
            calls[0].body["text"]["body"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_096
        );
        assert_eq!(
            calls[1].body["text"]["body"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_096
        );
        assert_eq!(
            calls[2].body["text"]["body"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            808
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"]["body"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_rejects_oversized_outbound_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        // Four-byte characters keep the chunk count under the cap, so only the
        // byte bound can reject this message.
        let oversized_bytes = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        assert!(oversized_bytes.len() > MAX_OUTBOUND_BYTES);
        assert!(
            chunk_platform_text(&oversized_bytes, WHATSAPP_MAX_TEXT_CHARS).len()
                <= MAX_OUTBOUND_CHUNKS
        );
        let error = adapter
            .send(OutboundMessage::new(
                "whatsapp",
                "15551234567",
                &oversized_bytes,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // One chunk past the cap while still inside the byte bound.
        let too_many_chunks = "a".repeat(WHATSAPP_MAX_TEXT_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(too_many_chunks.len() <= MAX_OUTBOUND_BYTES);
        let error = adapter
            .send(OutboundMessage::new(
                "whatsapp",
                "15551234567",
                &too_many_chunks,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        assert!(
            server.captured().is_empty(),
            "rejected messages must never reach the network"
        );
    }

    #[tokio::test]
    async fn send_surfaces_http_errors() {
        let server = MockServer::spawn(StatusCode::FORBIDDEN).await;
        let adapter = loopback_adapter(&server);

        let error = adapter
            .send(OutboundMessage::new("whatsapp", "15551234567", "hello"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("403"), "{error}");
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn normalize_api_base_sanitizes_credentials_and_query_on_ssrf_errors() {
        for bad_url in [
            "https://user:supersecret@graph.example:badport?token=tok123",
            "https://user:supersecret@/?token=tok123",
            "https://user:supersecret@127.0.0.1:8443/v1?token=tok123",
            "https://:supersecret@127.0.0.1/v1?token=tok123",
        ] {
            let error = normalize_api_base(bad_url, false).unwrap_err().to_string();
            assert!(!error.contains("supersecret"), "{bad_url} -> {error}");
            assert!(!error.contains("tok123"), "{bad_url} -> {error}");
        }
    }
}
