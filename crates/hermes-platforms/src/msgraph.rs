//! Microsoft Graph / Teams adapter.
//!
//! [`MsGraphAdapter`] consumes Microsoft Graph change notifications for Teams
//! chats and channels and sends plain-text messages back through the Graph
//! API:
//!
//! - subscription validation: [`MsGraphAdapter::validate_subscription_token`]
//!   bounds and sanitizes the `validationToken` echoed back to Graph so the
//!   value can never be abused for response-splitting or XSS;
//! - notification authentication: [`MsGraphAdapter::verify_client_state`]
//!   compares `clientState` values in constant time, and
//!   [`MsGraphAdapter::parse_notification_messages`] requires a matching
//!   `clientState` on every notification item before trusting it;
//! - sender authorization through a [`PairingGate`];
//! - outbound delivery: [`PlatformAdapter::send`] chunks long text at 4000
//!   characters and POSTs each chunk as a safe plain-text message
//!   (`body.contentType = "text"`, never HTML) to the Graph API with a bearer
//!   token, redirects disabled, and an SSRF-validated, address-pinned
//!   connection. Outbound text is bounded to 256 KiB across at most 32 chunks,
//!   and the pinned client is reused for every chunk of one send batch.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use serde_json::Value;
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    PairingAuth, pinned_http_client, post_bearer_json, resolve_and_validate,
    validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
const MSGRAPH_PLATFORM: &str = "msgraph";

/// Default Microsoft Graph REST API base URL.
const DEFAULT_MSGRAPH_API_BASE: &str = "https://graph.microsoft.com/v1.0";

/// Microsoft Graph chat message length limit, in characters.
const MSGRAPH_MAX_TEXT_CHARS: usize = 4_000;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum accepted subscription `validationToken` length, in characters.
const MAX_VALIDATION_TOKEN_CHARS: usize = 512;

/// Maximum tenant id length, in characters.
const MAX_TENANT_ID_CHARS: usize = 128;

/// Maximum channel/chat resource id length, in characters.
const MAX_CHANNEL_ID_CHARS: usize = 512;

/// Maximum short secret length, in characters.
const MAX_SECRET_CHARS: usize = 1024;

/// Maximum Graph access-token length, in characters.
const MAX_ACCESS_TOKEN_CHARS: usize = 16_384;

/// Configuration for the Microsoft Graph adapter.
///
/// Secrets are held in [`Zeroizing`] buffers and the [`Debug`] implementation
/// redacts every credential. The base URL is validated with
/// [`SsrfPolicy::validate_url`]; loopback targets require the test-only
/// `allow_private` flag.
#[derive(Clone)]
pub struct MsGraphConfig {
    /// Validated Graph API base URL without a trailing slash.
    api_base: String,
    /// Entra (Azure AD) tenant id, informational and validated.
    tenant_id: String,
    /// Graph API bearer token.
    access_token: Zeroizing<String>,
    /// Shared subscription `clientState` secret.
    client_state: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MsGraphConfig {
    /// Construct a configuration with the default Graph API base URL.
    pub fn new(
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(
            DEFAULT_MSGRAPH_API_BASE,
            tenant_id,
            access_token,
            client_state,
            false,
        )
    }

    /// Construct a configuration with a custom Graph API base URL.
    ///
    /// The base URL is validated by [`SsrfPolicy::validate_url`]; private and
    /// loopback hosts are refused.
    pub fn with_api_base(
        api_base: impl Into<String>,
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::with_private_access(api_base, tenant_id, access_token, client_state, false)
    }

    /// Construct a configuration with explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; scheme
    /// and embedded-credential checks still apply.
    pub fn with_private_access(
        api_base: impl Into<String>,
        tenant_id: impl Into<String>,
        access_token: impl Into<String>,
        client_state: impl Into<String>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(api_base, allow_private)?;
        let tenant_id = validate_tenant_id(&tenant_id.into())?;
        let access_token = Zeroizing::new(validate_secret(
            "Microsoft Graph access token",
            &access_token.into(),
            MAX_ACCESS_TOKEN_CHARS,
        )?);
        let client_state = Zeroizing::new(validate_secret(
            "Microsoft Graph client state",
            &client_state.into(),
            MAX_SECRET_CHARS,
        )?);
        Ok(Self {
            api_base,
            tenant_id,
            access_token,
            client_state,
            allow_private,
        })
    }

    /// Validated Graph API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Entra tenant id.
    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl fmt::Debug for MsGraphConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MsGraphConfig")
            .field("api_base", &self.api_base)
            .field("tenant_id", &self.tenant_id)
            .field("access_token", &"[REDACTED]")
            .field("client_state", &"[REDACTED]")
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
            "Microsoft Graph API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| crate::sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "Microsoft Graph API base URL must not contain a query or fragment".to_owned(),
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
            "Microsoft Graph API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate the Entra tenant id (GUID or domain form).
fn validate_tenant_id(raw: &str) -> HermesResult<String> {
    validate_identity_field("Microsoft Graph tenant id", raw, MAX_TENANT_ID_CHARS)?;
    let trimmed = raw.trim();
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'.')
    {
        return Err(HermesError::Validation(
            "Microsoft Graph tenant id must contain only ASCII letters, digits, '-', '.'"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a non-empty, bounded, control-character-free secret.
fn validate_secret(kind: &str, raw: &str, max_chars: usize) -> HermesResult<String> {
    validate_identity_field(kind, raw, max_chars)?;
    Ok(raw.to_owned())
}

/// Microsoft Graph / Teams adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MsGraphAdapter {
    /// Validated configuration.
    config: MsGraphConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl MsGraphAdapter {
    /// Construct an adapter from a validated configuration and pairing
    /// material (a [`PairingGate`] or a raw secret).
    pub fn new(config: MsGraphConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MsGraphConfig {
        &self.config
    }

    /// Validate a Graph subscription `validationToken` before echoing it back.
    ///
    /// Graph/Teams subscription creation sends a token that the webhook must
    /// return as the response body. The token is trimmed, bounded to 512
    /// characters, and rejected when it contains control characters or
    /// HTML-significant characters (`<`, `>`, `&`, quotes, backtick) so the
    /// echo can never be abused for XSS or response splitting.
    #[allow(clippy::unused_self)] // adapter-scoped API; keeps validation discoverable
    pub fn validate_subscription_token(&self, validation_token: &str) -> HermesResult<String> {
        let trimmed = validation_token.trim();
        if trimmed.is_empty() {
            return Err(HermesError::Validation(
                "subscription validation token must not be empty".to_owned(),
            ));
        }
        if trimmed.chars().count() > MAX_VALIDATION_TOKEN_CHARS {
            return Err(HermesError::Validation(format!(
                "subscription validation token must be at most {MAX_VALIDATION_TOKEN_CHARS} characters"
            )));
        }
        if trimmed.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "subscription validation token must not contain control characters".to_owned(),
            ));
        }
        if trimmed
            .chars()
            .any(|ch| matches!(ch, '<' | '>' | '&' | '"' | '\'' | '`'))
        {
            return Err(HermesError::Validation(
                "subscription validation token must not contain HTML-significant characters"
                    .to_owned(),
            ));
        }
        Ok(trimmed.to_owned())
    }

    /// Constant-time comparison of a notification `clientState` against the
    /// configured secret.
    pub fn verify_client_state(&self, provided: &str) -> bool {
        Redactor::constant_time_eq(provided.as_bytes(), self.config.client_state.as_bytes())
    }

    /// Extract chat/channel messages from a Graph change-notification batch.
    ///
    /// Every item under `value[]` must carry a `clientState` matching the
    /// configured secret (constant-time); any missing or mismatched state
    /// aborts the whole batch with a security refusal. Items with a missing or
    /// mismatched `tenantId` are skipped. For each trusted item the channel
    /// (`chatId`, `channelId`, or `conversationId`), sender
    /// (`from.user.id`, `from.id`, or `senderId`), and text (`body.content` or
    /// `content`) are extracted from `resourceData`; items without a channel,
    /// sender, or text are skipped.
    pub fn parse_notification_messages(
        &self,
        payload: &Value,
    ) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let Some(items) = payload.get("value").and_then(Value::as_array) else {
            return Ok(messages);
        };
        for item in items {
            let provided = item
                .get("clientState")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !self.verify_client_state(provided) {
                tracing::warn!("rejected Microsoft Graph notification: clientState mismatch");
                return Err(HermesError::Security(
                    "Microsoft Graph notification rejected: clientState mismatch".to_owned(),
                ));
            }
            let Some(tenant_id) = notification_str(item, &["tenantId", "tenant_id"])
                .filter(|tenant_id| !tenant_id.is_empty())
            else {
                tracing::warn!("skipping Microsoft Graph notification with missing tenantId");
                continue;
            };
            if tenant_id != self.config.tenant_id {
                tracing::warn!(
                    expected = self.config.tenant_id,
                    "skipping Microsoft Graph notification for another tenant"
                );
                continue;
            }
            let resource = item.get("resourceData").unwrap_or(item);
            let Some(channel) =
                notification_str(resource, &["chatId", "channelId", "conversationId"])
            else {
                continue;
            };
            let Some(sender) = notification_sender(resource) else {
                continue;
            };
            let Some(text) = notification_str(resource, &["content"])
                .or_else(|| resource.pointer("/body/content").and_then(Value::as_str))
            else {
                continue;
            };
            let timestamp = notification_timestamp(resource.get("createdDateTime"));
            messages.push(InboundMessage {
                platform: MSGRAPH_PLATFORM.to_owned(),
                channel_id: channel.to_owned(),
                sender_id: sender.to_owned(),
                text: text.to_owned(),
                timestamp,
            });
        }
        Ok(messages)
    }

    /// Authorize an inbound Microsoft Graph message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(MSGRAPH_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{MSGRAPH_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(MSGRAPH_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(MSGRAPH_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(MSGRAPH_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(MSGRAPH_PLATFORM, sender_id, code)
    }

    /// Resource path of the message endpoint for a chat or channel id.
    ///
    /// Ids shaped `teams/{team-id}/channels/{channel-id}` post to the Teams
    /// channel message endpoint; every other id posts to the chat message
    /// endpoint `/chats/{chat-id}/messages`.
    fn message_url(&self, channel: &str) -> String {
        if channel.starts_with("teams/") {
            format!("{}/{channel}/messages", self.config.api_base)
        } else {
            format!("{}/chats/{channel}/messages", self.config.api_base)
        }
    }

    /// POST one plain-text message chunk to a pre-resolved, address-pinned
    /// Graph API endpoint.
    async fn post_chat_message(
        &self,
        client: &reqwest::Client,
        url: &str,
        content: &str,
    ) -> HermesResult<()> {
        let payload = serde_json::json!({
            "body": { "contentType": "text", "content": content },
        });
        post_bearer_json(
            client,
            url,
            self.config.access_token.as_str(),
            &payload,
            "Microsoft Graph message POST",
        )
        .await
    }
}

impl fmt::Debug for MsGraphAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MsGraphAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MsGraphAdapter {
    fn platform(&self) -> &str {
        MSGRAPH_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MSGRAPH_PLATFORM)?;
        let channel = validate_channel_id(&msg.channel_id)?;
        if msg.text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "Microsoft Graph outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        let chunks = chunk_platform_text(&msg.text, MSGRAPH_MAX_TEXT_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "Microsoft Graph outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        // Every chunk posts to the same Graph endpoint, so resolve and pin once
        // for the whole batch instead of per chunk.
        let target = self.message_url(channel);
        let (url, addrs) = resolve_and_validate(&target, self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            self.post_chat_message(&client, url.as_str(), chunk).await?;
        }
        Ok(())
    }
}

/// First string field of `value` named by `keys`.
fn notification_str<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| value.get(*key).and_then(Value::as_str))
}

/// Sender id of a notification resource, trying the usual Graph shapes.
fn notification_sender(resource: &Value) -> Option<&str> {
    resource
        .pointer("/from/user/id")
        .and_then(Value::as_str)
        .or_else(|| resource.pointer("/from/id").and_then(Value::as_str))
        .or_else(|| resource.get("senderId").and_then(Value::as_str))
}

/// Parse an ISO-8601 `createdDateTime`, falling back to the current time.
fn notification_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    raw.and_then(Value::as_str)
        .and_then(|text| OffsetDateTime::parse(text, &Rfc3339).ok())
        .map_or_else(OffsetDateTime::now_utc, |stamp| {
            stamp.to_offset(UtcOffset::UTC)
        })
}

/// Validate a Teams chat/channel resource id used inside the request path.
///
/// Accepts either one slash-free Teams id segment or exactly
/// `teams/{team-id}/channels/{channel-id}`. Each id segment is bounded by the
/// overall length limit and restricted to URL-path-safe ASCII without
/// traversal, whitespace, query, or fragment characters.
fn validate_channel_id(raw: &str) -> HermesResult<&str> {
    let channel = raw.trim();
    if channel.is_empty() {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not be empty".to_owned(),
        ));
    }
    if channel.chars().count() > MAX_CHANNEL_ID_CHARS {
        return Err(HermesError::Validation(format!(
            "Microsoft Graph channel id must be at most {MAX_CHANNEL_ID_CHARS} characters"
        )));
    }
    if channel.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not contain control characters".to_owned(),
        ));
    }
    if channel.contains("..") {
        return Err(HermesError::Validation(
            "Microsoft Graph channel id must not contain path traversal".to_owned(),
        ));
    }
    if is_valid_channel_id_segment(channel) {
        return Ok(channel);
    }

    let mut segments = channel.split('/');
    match (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) {
        (Some("teams"), Some(team_id), Some("channels"), Some(channel_id), None)
            if is_valid_channel_id_segment(team_id)
                && is_valid_channel_id_segment(channel_id) =>
        {
            Ok(channel)
        }
        _ => Err(HermesError::Validation(
            "Microsoft Graph channel id must be a single id segment or teams/{team-id}/channels/{channel-id}"
                .to_owned(),
        )),
    }
}

/// Whether one Teams id segment can be safely embedded in a URL path.
fn is_valid_channel_id_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && !segment.contains("..")
        && segment.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(byte, b':' | b'@' | b'.' | b'_' | b'-' | b';' | b'=' | b',')
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use crate::testutil::MockServer;
    use axum::http::StatusCode;
    use serde_json::json;

    /// Adapter wired to the default (public) Graph API base URL.
    fn default_adapter() -> MsGraphAdapter {
        let config = MsGraphConfig::new(
            "11111111-2222-3333-4444-555555555555",
            "graph-access-token",
            "client-state-secret",
        )
        .unwrap();
        MsGraphAdapter::new(config, "pairing-secret-value").unwrap()
    }

    /// Adapter wired to a loopback mock server (private targets allowed).
    fn loopback_adapter(server: &MockServer) -> MsGraphAdapter {
        let config = MsGraphConfig::with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "11111111-2222-3333-4444-555555555555",
            "graph-access-token",
            "client-state-secret",
            true,
        )
        .unwrap();
        MsGraphAdapter::new(config, "pairing-secret-value").unwrap()
    }

    #[test]
    fn msgraph_config_validation_and_ssrf() {
        assert!(MsGraphConfig::new("", "t", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "t", "").is_err());
        assert!(MsGraphConfig::new("bad tenant!", "t", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "bad\n token", "c").is_err());
        assert!(MsGraphConfig::new("tenant", "a".repeat(2_500), "c").is_ok());
        assert!(MsGraphConfig::new("tenant", "a".repeat(MAX_ACCESS_TOKEN_CHARS), "c").is_ok());
        assert!(MsGraphConfig::new("tenant", "a".repeat(MAX_ACCESS_TOKEN_CHARS + 1), "c").is_err());
        assert!(MsGraphConfig::new("tenant", "t", "c".repeat(MAX_SECRET_CHARS + 1)).is_err());
        assert!(MsGraphConfig::with_api_base("http://127.0.0.1:9", "tenant", "t", "c").is_err());
        assert!(
            MsGraphConfig::with_private_access("http://127.0.0.1:9", "tenant", "t", "c", true)
                .is_ok()
        );

        let config = MsGraphConfig::new("tenant", "t", "c").unwrap();
        assert_eq!(config.api_base(), "https://graph.microsoft.com/v1.0");
        assert_eq!(config.tenant_id(), "tenant");
        assert!(!config.allows_private_targets());
    }

    #[test]
    fn api_base_rejects_non_loopback_http_query_and_fragment() {
        for raw in ["http://graph.microsoft.com/v1.0", "http://192.168.1.5/v1.0"] {
            for allow_private in [false, true] {
                assert!(
                    normalize_api_base(raw, allow_private).is_err(),
                    "{raw} passed with allow_private={allow_private}"
                );
            }
        }
        for raw in [
            "https://graph.microsoft.com/v1.0?tenant=example",
            "https://graph.microsoft.com/v1.0#fragment",
        ] {
            assert!(normalize_api_base(raw, false).is_err(), "{raw} passed");
        }
    }

    #[test]
    fn msgraph_debug_redacts_secrets() {
        let config = MsGraphConfig::new("tenant-id", "eyJ-access-token", "state-secret-1").unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("eyJ-access-token"), "{rendered}");
        assert!(!rendered.contains("state-secret-1"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let adapter = MsGraphAdapter::new(config, "pairing-secret-value").unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains("eyJ-access-token"), "{rendered}");
        assert!(!rendered.contains("pairing-secret-value"), "{rendered}");
    }

    #[test]
    fn subscription_token_validation_bounds_and_rejects_xss() {
        let adapter = default_adapter();
        assert_eq!(
            adapter
                .validate_subscription_token("  token-123  ")
                .unwrap(),
            "token-123"
        );
        assert_eq!(
            adapter
                .validate_subscription_token(&"x".repeat(MAX_VALIDATION_TOKEN_CHARS))
                .unwrap()
                .chars()
                .count(),
            MAX_VALIDATION_TOKEN_CHARS
        );

        assert!(adapter.validate_subscription_token("").is_err());
        assert!(adapter.validate_subscription_token("   ").is_err());
        assert!(
            adapter
                .validate_subscription_token(&"x".repeat(MAX_VALIDATION_TOKEN_CHARS + 1))
                .is_err()
        );
        assert!(
            adapter
                .validate_subscription_token("<script>alert(1)</script>")
                .is_err()
        );
        assert!(adapter.validate_subscription_token("a<b").is_err());
        assert!(adapter.validate_subscription_token("a>b").is_err());
        assert!(adapter.validate_subscription_token("a&b").is_err());
        assert!(adapter.validate_subscription_token("a\"b").is_err());
        assert!(adapter.validate_subscription_token("a'b").is_err());
        assert!(adapter.validate_subscription_token("bad\ntoken").is_err());
    }

    #[test]
    fn client_state_uses_constant_time_comparison() {
        let adapter = default_adapter();
        assert!(adapter.verify_client_state("client-state-secret"));
        assert!(!adapter.verify_client_state("client-state-secreT"));
        assert!(!adapter.verify_client_state(""));
        assert!(!adapter.verify_client_state("client-state-secret "));
        assert!(!adapter.verify_client_state("x"));
    }

    #[test]
    fn parse_notifications_require_matching_client_state_on_every_item() {
        let adapter = default_adapter();
        let ok = json!({
            "value": [{
                "clientState": "client-state-secret",
                "tenantId": "11111111-2222-3333-4444-555555555555",
                "resourceData": {
                    "chatId": "19:a@thread.tacv2",
                    "from": { "user": { "id": "user-1" } },
                    "body": { "content": "hello" }
                }
            }]
        });
        assert_eq!(adapter.parse_notification_messages(&ok).unwrap().len(), 1);

        let mixed = json!({
            "value": [
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "chatId": "19:a@x",
                        "from": { "user": { "id": "u" } },
                        "body": { "content": "one" }
                    }
                },
                {
                    "clientState": "attacker-guess",
                    "resourceData": {
                        "chatId": "19:b@x",
                        "from": { "user": { "id": "u" } },
                        "body": { "content": "two" }
                    }
                }
            ]
        });
        let error = adapter.parse_notification_messages(&mixed).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let missing = json!({
            "value": [{ "resourceData": { "chatId": "19:a@x" } }]
        });
        assert!(adapter.parse_notification_messages(&missing).is_err());
    }

    #[test]
    fn parse_notifications_extract_chat_channel_and_sender() {
        let adapter = default_adapter();
        let payload = json!({
            "value": [
                {
                    "subscriptionId": "sub-1",
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resource": "/chats/19:a@thread.tacv2/messages/1",
                    "resourceData": {
                        "@odata.type": "#Microsoft.Graph.chatMessage",
                        "id": "1",
                        "chatId": "19:a@thread.tacv2",
                        "from": { "user": { "id": "user-1", "displayName": "Ada" } },
                        "body": { "contentType": "text", "content": "hi there" },
                        "createdDateTime": "2026-01-02T03:04:05Z"
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "channelId": "19:channel@thread.tacv2",
                        "from": { "id": "user-2" },
                        "content": "channel text"
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "11111111-2222-3333-4444-555555555555",
                    "resourceData": { "chatId": "19:c@x" }
                }
            ]
        });

        let messages = adapter.parse_notification_messages(&payload).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].platform, "msgraph");
        assert_eq!(messages[0].channel_id, "19:a@thread.tacv2");
        assert_eq!(messages[0].sender_id, "user-1");
        assert_eq!(messages[0].text, "hi there");
        assert_eq!(
            messages[0].timestamp.format(&Rfc3339).unwrap(),
            "2026-01-02T03:04:05Z"
        );
        assert_eq!(messages[1].channel_id, "19:channel@thread.tacv2");
        assert_eq!(messages[1].sender_id, "user-2");
        assert_eq!(messages[1].text, "channel text");
        assert!(
            adapter
                .parse_notification_messages(&json!({}))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn parse_notifications_skip_missing_or_mismatched_tenant_ids() {
        let adapter = default_adapter();
        let payload = json!({
            "value": [
                {
                    "clientState": "client-state-secret",
                    "tenantId": "99999999-8888-7777-6666-555555555555",
                    "resourceData": {
                        "chatId": "19:wrong@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "wrong tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "resourceData": {
                        "chatId": "19:missing@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "missing tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenantId": "",
                    "resourceData": {
                        "chatId": "19:empty@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "empty tenant" }
                    }
                },
                {
                    "clientState": "client-state-secret",
                    "tenant_id": "11111111-2222-3333-4444-555555555555",
                    "resourceData": {
                        "chatId": "19:expected@thread.tacv2",
                        "from": { "user": { "id": "user-1" } },
                        "body": { "content": "expected tenant" }
                    }
                }
            ]
        });

        let messages = adapter.parse_notification_messages(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].channel_id, "19:expected@thread.tacv2");
        assert_eq!(messages[0].text, "expected tenant");
    }

    #[test]
    fn pairing_gate_authorizes_senders() {
        let adapter = default_adapter();
        assert!(!adapter.is_authorized("user-1"));
        assert!(adapter.authorize("user-1").is_err());

        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("user-1", &code).unwrap();
        assert!(adapter.is_authorized("user-1"));
        adapter.authorize("user-1").unwrap();

        let msg = InboundMessage::new("msgraph", "19:a@thread.tacv2", "user-1", "hi");
        adapter.authorize_inbound(&msg).unwrap();
        let foreign = InboundMessage::new("whatsapp", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[test]
    fn send_rejects_unsafe_channel_ids() {
        assert!(validate_channel_id("").is_err());
        assert!(validate_channel_id("  ").is_err());
        assert!(validate_channel_id("19:a@x?query=1").is_err());
        assert!(validate_channel_id("19:a@x#frag").is_err());
        assert!(validate_channel_id("has space").is_err());
        assert!(validate_channel_id("../escape").is_err());
        assert!(validate_channel_id("../x").is_err());
        assert!(validate_channel_id("/leading").is_err());
        assert!(validate_channel_id("trailing/").is_err());
        assert!(validate_channel_id(".").is_err());
        assert!(validate_channel_id("users/victim").is_err());
        assert!(validate_channel_id("teams/a/b/c").is_err());
        assert!(validate_channel_id("teams//channels/x").is_err());
        assert!(validate_channel_id("teams/a/channels/x/extra").is_err());
        assert!(validate_channel_id("teams/a/channels/").is_err());
        assert!(validate_channel_id(&"x".repeat(MAX_CHANNEL_ID_CHARS + 1)).is_err());
        assert!(validate_channel_id("19:ok@thread.tacv2").is_ok());
        assert!(validate_channel_id("19:x@thread.tacv2;messageid=123").is_ok());
        assert!(validate_channel_id("teams/tid/channels/19:ok@thread.tacv2").is_ok());
    }

    #[tokio::test]
    async fn send_posts_plain_text_chat_messages() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                "hello teams",
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].path, "/chats/19:abc@thread.tacv2/messages");
        assert_eq!(
            calls[0].authorization.as_deref(),
            Some("Bearer graph-access-token")
        );
        // Plain text only: never a contentType that Graph would render as HTML.
        assert_eq!(calls[0].body["body"]["contentType"], "text");
        assert_eq!(calls[0].body["body"]["content"], "hello teams");
    }

    #[tokio::test]
    async fn send_chunks_long_text_and_supports_channel_paths() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "b".repeat(9_500);

        adapter
            .send(OutboundMessage::new(
                "msgraph",
                "teams/tid-1/channels/19:chan@thread.tacv2",
                &text,
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        for call in &calls {
            assert_eq!(
                call.path,
                "/teams/tid-1/channels/19:chan@thread.tacv2/messages"
            );
            assert_eq!(call.body["body"]["contentType"], "text");
        }
        assert_eq!(
            calls[0].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_000
        );
        assert_eq!(
            calls[1].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4_000
        );
        assert_eq!(
            calls[2].body["body"]["content"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            1_500
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["body"]["content"].as_str().unwrap())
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
            chunk_platform_text(&oversized_bytes, MSGRAPH_MAX_TEXT_CHARS).len()
                <= MAX_OUTBOUND_CHUNKS
        );
        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                &oversized_bytes,
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // One chunk past the cap while still inside the byte bound.
        let too_many_chunks = "b".repeat(MSGRAPH_MAX_TEXT_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(too_many_chunks.len() <= MAX_OUTBOUND_BYTES);
        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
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
        let server = MockServer::spawn(StatusCode::UNAUTHORIZED).await;
        let adapter = loopback_adapter(&server);

        let error = adapter
            .send(OutboundMessage::new(
                "msgraph",
                "19:abc@thread.tacv2",
                "hello",
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("401"), "{error}");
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
