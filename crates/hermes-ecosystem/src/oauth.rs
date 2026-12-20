//! OAuth 2.0 PKCE (RFC 7636) and Device Authorization Grant (RFC 8628) client with
//! `Zeroizing` secret handling, SSRF guards, and `SecretScope` persistence.

use std::fmt;
use std::future::Future;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hermes_core::{HermesError, HermesResult, SecretScope, truncate_head_tail};
use hermes_security::{Redactor, SsrfPolicy};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime, UtcOffset};
use url::Url;
use zeroize::Zeroizing;

use crate::support::{
    DEFAULT_HTTP_TIMEOUT_SECS, read_bounded_bytes, reject_redirect, resolve_and_build_client,
};

/// Default Client ID Metadata Document (CIMD) URL used as the MCP OAuth `client_id`.
pub const MCP_CIMD_CLIENT_METADATA_URL: &str = "https://hermesagent.com/oauth/client-metadata.json";

/// Legacy CIMD URL retained so existing saved MCP server logins keep working.
pub const LEGACY_MCP_CIMD_CLIENT_METADATA_URL: &str =
    "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json";

/// Returns `true` when `url` is exactly one of the supported MCP CIMD document URLs.
///
/// Matching is deliberately exact: lookalike hosts, query strings, fragments, and
/// plain-HTTP variants are not valid client identifiers.
pub fn is_supported_mcp_cimd_url(url: &str) -> bool {
    url == MCP_CIMD_CLIENT_METADATA_URL || url == LEGACY_MCP_CIMD_CLIENT_METADATA_URL
}

/// Maximum accepted length of a CIMD `client_id` metadata URL in bytes.
pub const MAX_MCP_CIMD_CLIENT_ID_URL_BYTES: usize = 2_048;

/// Validated Client ID Metadata Document (CIMD) URL usable as an MCP OAuth `client_id`.
///
/// Construction enforces an absolute HTTPS URL with a document path, no userinfo,
/// query string, fragment, dot-segment traversal, or non-public SSRF destination.
/// The URL is public client identity, so [`fmt::Debug`] and [`fmt::Display`] show it
/// verbatim; no secret material is ever stored in this type.
#[derive(Clone, PartialEq, Eq)]
pub struct McpCimdClientId {
    url: Url,
}

impl McpCimdClientId {
    /// Validate a CIMD metadata URL for use as an OAuth `client_id`.
    ///
    /// Matching is fail-closed: plain HTTP, embedded credentials, query strings,
    /// fragments, root-only paths, `.`/`..` traversals (including percent-encoded
    /// forms), and loopback/private/link-local/metadata destinations are refused.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        let url = validate_mcp_cimd_client_id_url(raw)?;
        Ok(Self { url })
    }

    /// Access the canonical metadata URL.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }

    /// Whether this is the current or retained legacy published document URL.
    #[must_use]
    pub fn is_supported_document(&self) -> bool {
        is_supported_mcp_cimd_url(self.as_str())
    }
}

impl fmt::Debug for McpCimdClientId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpCimdClientId")
            .field("url", &self.as_str())
            .finish()
    }
}

impl fmt::Display for McpCimdClientId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

fn validate_mcp_cimd_client_id_url(raw: &str) -> HermesResult<Url> {
    if raw.is_empty() || raw.len() > MAX_MCP_CIMD_CLIENT_ID_URL_BYTES {
        return Err(HermesError::Validation(format!(
            "CIMD client_id metadata URL must be 1..={MAX_MCP_CIMD_CLIENT_ID_URL_BYTES} bytes"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain whitespace or control characters"
                .to_owned(),
        ));
    }
    if raw.contains('\\') {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain backslashes".to_owned(),
        ));
    }
    let url = Url::parse(raw).map_err(|_| {
        HermesError::Validation("CIMD client_id metadata URL must be an absolute URL".to_owned())
    })?;
    if url.scheme() != "https" {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must use HTTPS".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not embed credentials".to_owned(),
        ));
    }
    if url.query().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain a query string".to_owned(),
        ));
    }
    if url.fragment().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain a fragment".to_owned(),
        ));
    }
    if url.path().is_empty() || url.path() == "/" {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must name a metadata document path".to_owned(),
        ));
    }
    if cimd_url_has_traversal(raw) {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain dot-segment traversal".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(url.as_str(), false).map_err(|_| {
        HermesError::Security(
            "CIMD client_id metadata URL failed public HTTPS SSRF validation".to_owned(),
        )
    })?;
    Ok(url)
}

fn cimd_url_has_traversal(raw: &str) -> bool {
    let Some((_scheme, remainder)) = raw.split_once("://") else {
        return true;
    };
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let path = &remainder[authority_end..];
    let path = path.split(['?', '#']).next().unwrap_or_default();
    path.split('/').any(|segment| {
        let normalized = segment.to_ascii_lowercase().replace("%2e", ".");
        matches!(normalized.as_str(), "." | "..")
            || normalized.contains("%2f")
            || normalized.contains("%5c")
    })
}

/// PKCE code challenge method (always SHA-256 per RFC 7636).
pub const PKCE_METHOD_S256: &str = "S256";

/// Default expiration leeway in seconds when checking whether a token should be refreshed.
pub const DEFAULT_EXPIRY_LEEWAY_SECS: i64 = 30;

/// Maximum OAuth JSON response body size (256 KiB).
pub const MAX_OAUTH_RESPONSE_BYTES: usize = 256 * 1024;

/// Default RFC 8628 device flow polling interval in seconds.
const DEFAULT_DEVICE_POLL_INTERVAL_SECS: u64 = 5;

/// RFC 8628 `slow_down` increment in seconds.
const DEVICE_SLOW_DOWN_INCREMENT_SECS: u64 = 5;

/// Maximum accepted token lifetime.
const MAX_TOKEN_EXPIRES_IN_SECS: i64 = 365 * 24 * 3600;

/// Maximum accepted device-flow lifetime used for the polling deadline.
const MAX_DEVICE_FLOW_EXPIRES_IN_SECS: u64 = 3_600;

/// Maximum delay between device-flow token requests.
const MAX_DEVICE_POLL_INTERVAL_SECS: u64 = 60;

/// Maximum characters in device verification URLs.
const MAX_VERIFICATION_URI_CHARS: usize = 2_048;

/// Maximum characters preserved in sanitized OAuth error descriptions.
const MAX_OAUTH_ERROR_DESC_CHARS: usize = 240;

/// RFC 7636 PKCE verifier and S256 challenge pair.
///
/// The `verifier` is held in [`Zeroizing<String>`] and redacted from [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct PkceChallenge {
    /// High-entropy PKCE `code_verifier` (43..=128 URL-safe characters), zeroized on drop.
    pub verifier: Zeroizing<String>,
    /// Base64url-encoded SHA-256 `code_challenge`.
    pub challenge: String,
    /// Challenge method (`"S256"`).
    pub method: String,
}

impl fmt::Debug for PkceChallenge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkceChallenge")
            .field("verifier", &"[REDACTED]")
            .field("challenge", &self.challenge)
            .field("method", &self.method)
            .finish()
    }
}

impl PkceChallenge {
    /// Generate a cryptographically random 32-byte PKCE verifier and its S256 challenge.
    pub fn generate() -> Self {
        let mut entropy = [0_u8; 32];
        rand::rng().fill_bytes(&mut entropy);
        let verifier = URL_SAFE_NO_PAD.encode(entropy);
        let challenge = compute_s256_challenge(&verifier);
        Self {
            verifier: Zeroizing::new(verifier),
            challenge,
            method: PKCE_METHOD_S256.to_owned(),
        }
    }

    /// Construct a PKCE challenge from an explicit verifier string (validated per RFC 7636 §4.1).
    pub fn from_verifier(verifier: impl Into<String>) -> HermesResult<Self> {
        let verifier = verifier.into();
        let len = verifier.len();
        if !(43..=128).contains(&len) {
            return Err(HermesError::Validation(format!(
                "PKCE verifier length must be 43..=128 bytes, got {len}"
            )));
        }
        if !verifier
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~'))
        {
            return Err(HermesError::Validation(
                "PKCE verifier contains characters outside RFC 7636 unreserved set".to_owned(),
            ));
        }
        let challenge = compute_s256_challenge(&verifier);
        Ok(Self {
            verifier: Zeroizing::new(verifier),
            challenge,
            method: PKCE_METHOD_S256.to_owned(),
        })
    }

    /// Access the PKCE `code_verifier` secret string.
    pub fn verifier(&self) -> &str {
        self.verifier.as_str()
    }

    /// Access the derived S256 `code_challenge`.
    pub fn challenge(&self) -> &str {
        &self.challenge
    }

    /// Access the PKCE challenge method (`"S256"`).
    pub fn method(&self) -> &str {
        &self.method
    }
}

fn compute_s256_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Configuration for an OAuth 2.0 provider.
///
/// Every endpoint URL (`authorize_url`, `token_url`, `device_authorization_url`, and
/// `redirect_uri`) is validated against [`SsrfPolicy`]. Non-loopback endpoints require
/// HTTPS; loopback redirect URIs may use HTTP independently as permitted by RFC 8252.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthConfig {
    /// Logical provider name (used to derive `SecretScope` keys, e.g. `"github"`, `"openai"`).
    pub provider: String,
    /// OAuth 2.0 authorization endpoint URL.
    pub authorize_url: String,
    /// OAuth 2.0 token endpoint URL.
    pub token_url: String,
    /// Optional RFC 8628 device authorization endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_authorization_url: Option<String>,
    /// Public OAuth client identifier.
    pub client_id: String,
    /// Requested OAuth scopes.
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Optional redirect URI for authorization-code flows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redirect_uri: Option<String>,
}

impl OAuthConfig {
    /// Validate provider identifier, client ID, and all configured URLs under [`SsrfPolicy`].
    pub fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_provider_name(&self.provider)?;
        if self.client_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "OAuth client_id must not be empty".to_owned(),
            ));
        }
        validate_oauth_endpoint(&self.authorize_url, "authorize_url", allow_private, false)?;
        validate_oauth_endpoint(&self.token_url, "token_url", allow_private, false)?;
        if let Some(device_url) = self.device_authorization_url.as_deref() {
            validate_oauth_endpoint(device_url, "device_authorization_url", allow_private, false)?;
        }
        if let Some(redirect) = self.redirect_uri.as_deref() {
            validate_oauth_endpoint(redirect, "redirect_uri", allow_private, true)?;
        }
        Ok(())
    }
}

fn validate_oauth_endpoint(
    raw: &str,
    field: &str,
    allow_private: bool,
    rfc8252_loopback: bool,
) -> HermesResult<()> {
    let parsed = Url::parse(raw)
        .map_err(|_| HermesError::Security(format!("OAuth {field} is not a valid absolute URL")))?;
    let loopback = is_loopback_url(&parsed);
    let allow_private_target = allow_private || (rfc8252_loopback && loopback);
    let url = SsrfPolicy::validate_url(raw, allow_private_target)
        .map_err(|_| HermesError::Security(format!("OAuth {field} failed SSRF validation")))?;
    let loopback_http = loopback && (allow_private || rfc8252_loopback);
    if url.scheme() != "https" && !(loopback_http && url.scheme() == "http") {
        return Err(HermesError::Validation(format!(
            "OAuth {field} must use HTTPS (or loopback HTTP when permitted)"
        )));
    }
    Ok(())
}

fn is_loopback_url(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

/// Response from an RFC 8628 Device Authorization endpoint.
///
/// `device_code` is stored in [`Zeroizing<String>`] and redacted from [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct DeviceCodeResponse {
    /// Secret device verification code used to poll the token endpoint.
    pub device_code: Zeroizing<String>,
    /// Short user-facing verification code entered in the browser.
    pub user_code: String,
    /// Verification URL presented to the user.
    pub verification_uri: String,
    /// Optional verification URL with `user_code` pre-populated.
    pub verification_uri_complete: Option<String>,
    /// Lifetime of `device_code` and `user_code` in seconds.
    pub expires_in: u64,
    /// Minimum polling interval in seconds recommended by the server.
    pub interval: u64,
}

impl fmt::Debug for DeviceCodeResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceCodeResponse")
            .field("device_code", &"[REDACTED]")
            .field("user_code", &self.user_code)
            .field("verification_uri", &self.verification_uri)
            .field("verification_uri_complete", &self.verification_uri_complete)
            .field("expires_in", &self.expires_in)
            .field("interval", &self.interval)
            .finish()
    }
}

/// OAuth 2.0 token bundle with redacted [`fmt::Debug`] and zeroized token storage.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthTokenSet {
    /// Bearer access token, zeroized on drop.
    pub access_token: Zeroizing<String>,
    /// Optional refresh token, zeroized on drop.
    pub refresh_token: Option<Zeroizing<String>>,
    /// Token type reported by the authorization server (typically `"Bearer"`).
    pub token_type: String,
    /// Granted scope string, if returned.
    pub scope: Option<String>,
    /// UTC expiry instant computed from `expires_in`, if returned.
    pub expires_at: Option<OffsetDateTime>,
}

impl fmt::Debug for OAuthTokenSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OAuthTokenSet")
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("token_type", &self.token_type)
            .field("scope", &self.scope)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

impl OAuthTokenSet {
    /// Returns `true` if the token has an expiry timestamp and is expired (or within
    /// [`DEFAULT_EXPIRY_LEEWAY_SECS`] of expiry) relative to `OffsetDateTime::now_utc()`.
    pub fn is_expired(&self) -> bool {
        self.is_expired_at(OffsetDateTime::now_utc(), DEFAULT_EXPIRY_LEEWAY_SECS)
    }

    /// Deterministic expiry check relative to `now` with configurable `leeway_secs`.
    pub fn is_expired_at(&self, now: OffsetDateTime, leeway_secs: i64) -> bool {
        let Some(expires_at) = self.expires_at else {
            return false;
        };
        let Some(threshold) = now.checked_add(TimeDuration::seconds(leeway_secs.max(0))) else {
            return true;
        };
        expires_at <= threshold
    }
}

/// Prepared PKCE authorization request with CSRF `state` and verifier bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationRequest {
    /// Full provider authorize URL including PKCE `code_challenge` and CSRF `state`.
    pub url: Url,
    /// Random CSRF state token that must match the callback's `state` parameter.
    pub state: String,
    /// Associated PKCE verifier/challenge pair.
    pub pkce: PkceChallenge,
}

#[derive(Deserialize)]
struct WireDeviceCodeResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    expires_in: u64,
    #[serde(default = "default_device_interval")]
    interval: u64,
}

const fn default_device_interval() -> u64 {
    DEFAULT_DEVICE_POLL_INTERVAL_SECS
}

#[derive(Deserialize)]
struct WireTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default = "default_token_type")]
    token_type: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    expires_in: Option<i64>,
}

fn default_token_type() -> String {
    "Bearer".to_owned()
}

#[derive(Deserialize)]
struct WireOAuthError {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

/// Hardened OAuth 2.0 client supporting PKCE code exchange, RFC 8628 device flows,
/// token refresh, and [`SecretScope`] persistence.
#[derive(Debug, Clone)]
pub struct OAuthClient {
    config: OAuthConfig,
    allow_private: bool,
    timeout_secs: u64,
}

impl OAuthClient {
    /// Construct an OAuth client with strict public-only SSRF enforcement (`allow_private = false`).
    pub fn new(config: OAuthConfig) -> HermesResult<Self> {
        Self::new_with_allow_private(config, false)
    }

    /// Construct an OAuth client with explicit control over private/loopback SSRF allowance
    /// (intended for loopback mock-server tests or explicitly trusted local IdPs).
    pub fn new_with_allow_private(config: OAuthConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
        })
    }

    /// Access the validated [`OAuthConfig`].
    pub fn config(&self) -> &OAuthConfig {
        &self.config
    }

    /// Build a PKCE S256 authorization URL with a fresh random CSRF `state` token.
    pub fn build_authorize_request(&self) -> HermesResult<AuthorizationRequest> {
        let mut url = SsrfPolicy::validate_url(&self.config.authorize_url, self.allow_private)?;
        let pkce = PkceChallenge::generate();
        let state = generate_csrf_state();

        {
            let mut query = url.query_pairs_mut();
            query.append_pair("response_type", "code");
            query.append_pair("client_id", &self.config.client_id);
            if let Some(redirect_uri) = self.config.redirect_uri.as_deref() {
                query.append_pair("redirect_uri", redirect_uri);
            }
            if !self.config.scopes.is_empty() {
                query.append_pair("scope", &self.config.scopes.join(" "));
            }
            query.append_pair("state", &state);
            query.append_pair("code_challenge", pkce.challenge());
            query.append_pair("code_challenge_method", pkce.method());
        }

        Ok(AuthorizationRequest { url, state, pkce })
    }

    /// Verify that the callback's `returned_state` matches `expected_state` in constant time.
    pub fn verify_state(expected_state: &str, returned_state: &str) -> HermesResult<()> {
        if expected_state.is_empty() || returned_state.is_empty() {
            return Err(HermesError::Security(
                "OAuth CSRF state parameter must not be empty".to_owned(),
            ));
        }
        if !Redactor::constant_time_eq(expected_state.as_bytes(), returned_state.as_bytes()) {
            return Err(HermesError::Security(
                "OAuth CSRF state mismatch — possible cross-site request forgery".to_owned(),
            ));
        }
        Ok(())
    }

    /// Exchange an authorization `code` for an [`OAuthTokenSet`] after verifying CSRF `state`.
    pub async fn exchange_code(
        &self,
        code: &str,
        expected_state: &str,
        returned_state: &str,
        pkce: &PkceChallenge,
    ) -> HermesResult<OAuthTokenSet> {
        Self::verify_state(expected_state, returned_state)?;
        if code.trim().is_empty() {
            return Err(HermesError::Validation(
                "OAuth authorization code must not be empty".to_owned(),
            ));
        }

        let mut form: Vec<(&str, &str)> = vec![
            ("grant_type", "authorization_code"),
            ("code", code),
            ("client_id", &self.config.client_id),
            ("code_verifier", pkce.verifier()),
        ];
        if let Some(redirect_uri) = self.config.redirect_uri.as_deref() {
            form.push(("redirect_uri", redirect_uri));
        }

        let (status, body) = self.post_form(&self.config.token_url, &form).await?;
        parse_token_response(status, &body, None, &[code, pkce.verifier()])
    }

    /// Initiate an RFC 8628 Device Authorization flow and return the user/device code bundle.
    pub async fn start_device_flow(&self) -> HermesResult<DeviceCodeResponse> {
        let Some(device_url) = self.config.device_authorization_url.as_deref() else {
            return Err(HermesError::Config(format!(
                "OAuth provider '{}' has no device_authorization_url configured",
                self.config.provider
            )));
        };

        let scope_str = self.config.scopes.join(" ");
        let mut form: Vec<(&str, &str)> = vec![("client_id", &self.config.client_id)];
        if !scope_str.is_empty() {
            form.push(("scope", &scope_str));
        }

        let (status, body) = self.post_form(device_url, &form).await?;
        if !status.is_success() {
            return Err(parse_oauth_error(status, &body, &[]));
        }
        let wire: WireDeviceCodeResponse = serde_json::from_slice(&body)?;
        if wire.device_code.is_empty() || wire.user_code.is_empty() {
            return Err(HermesError::Protocol(
                "device authorization response missing device_code or user_code".to_owned(),
            ));
        }
        let verification_uri = validate_verification_uri(
            &wire.verification_uri,
            "verification_uri",
            self.allow_private,
        )?;
        let verification_uri_complete = wire
            .verification_uri_complete
            .as_deref()
            .map(|raw| {
                validate_verification_uri(raw, "verification_uri_complete", self.allow_private)
            })
            .transpose()?;
        Ok(DeviceCodeResponse {
            device_code: Zeroizing::new(wire.device_code),
            user_code: wire.user_code,
            verification_uri,
            verification_uri_complete,
            expires_in: wire.expires_in,
            interval: wire.interval.clamp(1, MAX_DEVICE_POLL_INTERVAL_SECS),
        })
    }

    /// Poll the token endpoint for an RFC 8628 device flow until a token is granted,
    /// handling `authorization_pending` and `slow_down` per RFC 8628 §3.5.
    ///
    /// Pass `poll_interval_override` (e.g. `Some(Duration::from_millis(5))`) in tests to avoid
    /// multi-second sleeps while still exercising `slow_down` backoff behavior.
    pub async fn poll_device_token(
        &self,
        device: &DeviceCodeResponse,
        max_attempts: usize,
        poll_interval_override: Option<Duration>,
    ) -> HermesResult<OAuthTokenSet> {
        self.poll_device_token_with_cancellation(device, max_attempts, poll_interval_override, None)
            .await
    }

    /// Poll a device flow while honoring an explicit cancellation watch.
    ///
    /// Cancellation interrupts both token requests and authorization backoff. Dropping
    /// the sender while its value is false leaves polling cancellation unavailable.
    pub async fn poll_device_token_with_cancellation(
        &self,
        device: &DeviceCodeResponse,
        max_attempts: usize,
        poll_interval_override: Option<Duration>,
        mut cancel: Option<tokio::sync::watch::Receiver<bool>>,
    ) -> HermesResult<OAuthTokenSet> {
        if max_attempts == 0 {
            return Err(HermesError::Validation(
                "device flow max_attempts must be >= 1".to_owned(),
            ));
        }

        let max_poll_interval = Duration::from_secs(MAX_DEVICE_POLL_INTERVAL_SECS);
        let mut interval = poll_interval_override
            .unwrap_or_else(|| Duration::from_secs(device.interval.max(1)))
            .min(max_poll_interval);
        let slow_down_step = poll_interval_override.map_or_else(
            || Duration::from_secs(DEVICE_SLOW_DOWN_INCREMENT_SECS),
            |base| base.max(Duration::from_millis(1)),
        );
        let device_lifetime =
            Duration::from_secs(device.expires_in.clamp(1, MAX_DEVICE_FLOW_EXPIRES_IN_SECS));
        let deadline = tokio::time::Instant::now()
            .checked_add(device_lifetime)
            .ok_or_else(|| {
                HermesError::Protocol("OAuth device flow expiry is out of range".to_owned())
            })?;
        let explicit_secrets = [device.device_code.as_str()];

        let form: [(&str, &str); 3] = [
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ("device_code", device.device_code.as_str()),
            ("client_id", &self.config.client_id),
        ];

        for attempt in 0..max_attempts {
            ensure_oauth_not_cancelled(cancel.as_ref())?;
            if tokio::time::Instant::now() >= deadline {
                return Err(HermesError::Timeout(
                    "OAuth device authorization code expired before completion".to_owned(),
                ));
            }

            let (status, body) = await_with_oauth_cancellation(
                &mut cancel,
                self.post_form(&self.config.token_url, &form),
            )
            .await??;
            ensure_oauth_not_cancelled(cancel.as_ref())?;
            if status.is_success() {
                return parse_token_response(status, &body, None, &explicit_secrets);
            }

            if let Ok(err_payload) = serde_json::from_slice::<WireOAuthError>(&body) {
                match err_payload.error.as_str() {
                    "authorization_pending" => {
                        if attempt + 1 < max_attempts {
                            wait_for_device_poll(&mut cancel, deadline, interval).await?;
                        }
                        continue;
                    }
                    "slow_down" => {
                        interval = interval
                            .saturating_add(slow_down_step)
                            .min(max_poll_interval);
                        if attempt + 1 < max_attempts {
                            wait_for_device_poll(&mut cancel, deadline, interval).await?;
                        }
                        continue;
                    }
                    "access_denied" => {
                        return Err(HermesError::Security(
                            "OAuth device authorization denied by user".to_owned(),
                        ));
                    }
                    "expired_token" => {
                        return Err(HermesError::Timeout(
                            "OAuth device authorization code expired".to_owned(),
                        ));
                    }
                    other => {
                        let code = sanitize_oauth_error_text(other, &explicit_secrets);
                        let desc =
                            err_payload
                                .error_description
                                .as_deref()
                                .map_or_default(|text| {
                                    sanitize_oauth_error_text(text, &explicit_secrets)
                                });
                        return Err(HermesError::Protocol(format!(
                            "OAuth device token error '{code}': {desc}"
                        )));
                    }
                }
            }

            return Err(HermesError::Protocol(format!(
                "OAuth device token polling failed with status {status}"
            )));
        }

        Err(HermesError::Timeout(format!(
            "OAuth device polling exhausted {max_attempts} attempts without authorization"
        )))
    }

    /// Refresh an [`OAuthTokenSet`] using its `refresh_token`.
    ///
    /// Preserves the existing `refresh_token` if the provider omits a rotated one.
    pub async fn refresh_token(&self, current: &OAuthTokenSet) -> HermesResult<OAuthTokenSet> {
        let Some(refresh) = current.refresh_token.as_ref() else {
            return Err(HermesError::Validation(format!(
                "cannot refresh OAuth token for '{}': no refresh_token present",
                self.config.provider
            )));
        };
        if refresh.is_empty() {
            return Err(HermesError::Validation(format!(
                "cannot refresh OAuth token for '{}': refresh_token is empty",
                self.config.provider
            )));
        }

        let scope_str = self.config.scopes.join(" ");
        let mut form: Vec<(&str, &str)> = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh.as_str()),
            ("client_id", &self.config.client_id),
        ];
        if !scope_str.is_empty() {
            form.push(("scope", &scope_str));
        }

        let (status, body) = self.post_form(&self.config.token_url, &form).await?;
        parse_token_response(
            status,
            &body,
            current.refresh_token.clone(),
            &[refresh.as_str()],
        )
    }

    /// Persist `tokens` for this client's provider into a profile-scoped [`SecretScope`].
    pub fn save_tokens(&self, tokens: &OAuthTokenSet, scope: &mut SecretScope) -> HermesResult<()> {
        persist_tokens(&self.config.provider, tokens, scope)
    }

    /// Load previously persisted tokens for this client's provider from [`SecretScope`].
    pub fn load_tokens(&self, scope: &SecretScope) -> HermesResult<Option<OAuthTokenSet>> {
        load_tokens(&self.config.provider, scope)
    }

    /// Remove persisted tokens for this client's provider from [`SecretScope`].
    pub fn clear_tokens(&self, scope: &mut SecretScope) -> HermesResult<()> {
        clear_tokens(&self.config.provider, scope)
    }

    async fn post_form(
        &self,
        raw_url: &str,
        form: &[(&str, &str)],
    ) -> HermesResult<(reqwest::StatusCode, Vec<u8>)> {
        let explicit_secrets: Vec<&str> = form
            .iter()
            .filter(|(key, value)| {
                matches!(
                    *key,
                    "code" | "code_verifier" | "client_secret" | "device_code" | "refresh_token"
                ) && !value.trim().is_empty()
            })
            .map(|(_, value)| *value)
            .collect();
        let (url, client) =
            resolve_and_build_client(raw_url, self.allow_private, self.timeout_secs).await?;
        let response = client
            .post(url)
            .header(reqwest::header::ACCEPT, "application/json")
            .form(form)
            .send()
            .await
            .map_err(|err| {
                let detail = redact_oauth_text(&err.without_url().to_string(), &explicit_secrets);
                HermesError::Protocol(format!("OAuth HTTP POST failed: {detail}"))
            })?;
        reject_redirect(&response)?;
        let status = response.status();
        let body = read_bounded_bytes(response, MAX_OAUTH_RESPONSE_BYTES).await?;
        Ok((status, body))
    }
}

fn ensure_oauth_not_cancelled(
    cancel: Option<&tokio::sync::watch::Receiver<bool>>,
) -> HermesResult<()> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(hermes_oauth_cancelled_error())
    } else {
        Ok(())
    }
}

fn hermes_oauth_cancelled_error() -> HermesError {
    HermesError::Cancelled("OAuth device authorization cancelled by user".to_owned())
}

async fn await_with_oauth_cancellation<T>(
    cancel: &mut Option<tokio::sync::watch::Receiver<bool>>,
    future: impl Future<Output = T>,
) -> HermesResult<T> {
    tokio::pin!(future);
    loop {
        ensure_oauth_not_cancelled(cancel.as_ref())?;
        let Some(receiver) = cancel.as_mut() else {
            return Ok(future.await);
        };
        tokio::select! {
            biased;
            changed = receiver.changed() => {
                if *receiver.borrow() {
                    return Err(hermes_oauth_cancelled_error());
                }
                if changed.is_err() {
                    return Ok(future.await);
                }
            }
            result = &mut future => return Ok(result),
        }
    }
}

async fn wait_for_device_poll(
    cancel: &mut Option<tokio::sync::watch::Receiver<bool>>,
    deadline: tokio::time::Instant,
    interval: Duration,
) -> HermesResult<()> {
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err(HermesError::Timeout(
            "OAuth device authorization code expired before completion".to_owned(),
        ));
    }
    await_with_oauth_cancellation(cancel, tokio::time::sleep(interval.min(remaining))).await
}

/// Persist an [`OAuthTokenSet`] under provider-namespaced keys inside [`SecretScope`].
pub fn persist_tokens(
    provider: &str,
    tokens: &OAuthTokenSet,
    scope: &mut SecretScope,
) -> HermesResult<()> {
    let prefix = provider_env_prefix(provider)?;
    scope.set(
        &format!("{prefix}_ACCESS_TOKEN"),
        tokens.access_token.as_str(),
    )?;
    scope.set(&format!("{prefix}_TOKEN_TYPE"), &tokens.token_type)?;
    if let Some(refresh) = tokens.refresh_token.as_ref() {
        scope.set(&format!("{prefix}_REFRESH_TOKEN"), refresh.as_str())?;
    } else {
        scope.remove(&format!("{prefix}_REFRESH_TOKEN"));
    }
    if let Some(granted_scope) = tokens.scope.as_deref() {
        scope.set(&format!("{prefix}_SCOPE"), granted_scope)?;
    } else {
        scope.remove(&format!("{prefix}_SCOPE"));
    }
    if let Some(expires_at) = tokens.expires_at {
        let expires_at = expires_at.format(&Rfc3339).map_err(|error| {
            HermesError::Config(format!("OAuth expiry timestamp is out of range: {error}"))
        })?;
        scope.set(
            &format!("{prefix}_EXPIRES_AT"),
            expires_at.replacen('Z', "+00:00", 1),
        )?;
    } else {
        scope.remove(&format!("{prefix}_EXPIRES_AT"));
    }
    Ok(())
}

/// Load a provider's [`OAuthTokenSet`] from [`SecretScope`], returning `None` if absent.
pub fn load_tokens(provider: &str, scope: &SecretScope) -> HermesResult<Option<OAuthTokenSet>> {
    let prefix = provider_env_prefix(provider)?;
    let Some(access_token) = scope.get(&format!("{prefix}_ACCESS_TOKEN")) else {
        return Ok(None);
    };
    let refresh_token = scope.get(&format!("{prefix}_REFRESH_TOKEN"));
    let token_type = scope
        .get(&format!("{prefix}_TOKEN_TYPE"))
        .map_or_else(default_token_type, |val| val.as_str().to_owned());
    let granted_scope = scope
        .get(&format!("{prefix}_SCOPE"))
        .map(|val| val.as_str().to_owned());
    let expires_at = match scope.get(&format!("{prefix}_EXPIRES_AT")) {
        Some(raw) => {
            let parsed = OffsetDateTime::parse(raw.as_str(), &Rfc3339).map_err(|err| {
                HermesError::Config(format!(
                    "invalid stored OAuth expiry timestamp for '{provider}': {err}"
                ))
            })?;
            Some(parsed.to_offset(UtcOffset::UTC))
        }
        None => None,
    };

    Ok(Some(OAuthTokenSet {
        access_token,
        refresh_token,
        token_type,
        scope: granted_scope,
        expires_at,
    }))
}

/// Remove all stored OAuth keys for `provider` from [`SecretScope`].
pub fn clear_tokens(provider: &str, scope: &mut SecretScope) -> HermesResult<()> {
    let prefix = provider_env_prefix(provider)?;
    for suffix in [
        "ACCESS_TOKEN",
        "REFRESH_TOKEN",
        "TOKEN_TYPE",
        "SCOPE",
        "EXPIRES_AT",
    ] {
        scope.remove(&format!("{prefix}_{suffix}"));
    }
    Ok(())
}

fn parse_token_response(
    status: reqwest::StatusCode,
    body: &[u8],
    fallback_refresh: Option<Zeroizing<String>>,
    explicit_secrets: &[&str],
) -> HermesResult<OAuthTokenSet> {
    if !status.is_success() {
        return Err(parse_oauth_error(status, body, explicit_secrets));
    }
    let wire: WireTokenResponse = serde_json::from_slice(body)?;
    if wire.access_token.trim().is_empty() {
        return Err(HermesError::Protocol(
            "OAuth token response contained an empty access_token".to_owned(),
        ));
    }
    let expires_at = wire.expires_in.map(token_expiry).transpose()?;
    let refresh_token = wire
        .refresh_token
        .filter(|tok| !tok.is_empty())
        .map(Zeroizing::new)
        .or(fallback_refresh);

    Ok(OAuthTokenSet {
        access_token: Zeroizing::new(wire.access_token),
        refresh_token,
        token_type: wire.token_type,
        scope: wire.scope,
        expires_at,
    })
}

fn token_expiry(secs: i64) -> HermesResult<OffsetDateTime> {
    if !(1..=MAX_TOKEN_EXPIRES_IN_SECS).contains(&secs) {
        return Err(HermesError::Protocol(format!(
            "OAuth token response expires_in must be 1..={MAX_TOKEN_EXPIRES_IN_SECS} seconds"
        )));
    }
    OffsetDateTime::now_utc()
        .checked_add(TimeDuration::seconds(secs))
        .ok_or_else(|| {
            HermesError::Protocol("OAuth token response expiry is out of range".to_owned())
        })
}

fn redact_oauth_text(raw: &str, explicit_secrets: &[&str]) -> String {
    let mut scrubbed = raw.to_owned();
    for &secret in explicit_secrets {
        if !secret.trim().is_empty() {
            scrubbed = scrubbed.replace(secret, "[REDACTED]");
        }
    }
    Redactor::redact_text(&scrubbed, None)
}

fn sanitize_oauth_error_text(raw: &str, explicit_secrets: &[&str]) -> String {
    let redacted = redact_oauth_text(raw, explicit_secrets);
    truncate_head_tail(&redacted, MAX_OAUTH_ERROR_DESC_CHARS)
}

fn parse_oauth_error(
    status: reqwest::StatusCode,
    body: &[u8],
    explicit_secrets: &[&str],
) -> HermesError {
    if let Ok(err) = serde_json::from_slice::<WireOAuthError>(body) {
        let code = sanitize_oauth_error_text(&err.error, explicit_secrets);
        let desc = err
            .error_description
            .as_deref()
            .map_or_default(|text| sanitize_oauth_error_text(text, explicit_secrets));
        return HermesError::Protocol(format!("OAuth endpoint error ({status}) '{code}': {desc}"));
    }
    HermesError::Protocol(format!("OAuth endpoint returned HTTP {status}"))
}

fn validate_verification_uri(raw: &str, field: &str, allow_private: bool) -> HermesResult<String> {
    if raw.is_empty() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not be empty"
        )));
    }
    if raw.chars().count() > MAX_VERIFICATION_URI_CHARS {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} exceeds {MAX_VERIFICATION_URI_CHARS} characters"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_whitespace() || character.is_control())
    {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not contain whitespace or control characters"
        )));
    }
    let url = Url::parse(raw)
        .map_err(|err| HermesError::Protocol(format!("OAuth {field} is invalid: {err}")))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not embed credentials"
        )));
    }
    let loopback = is_loopback_url(&url);
    let valid_scheme =
        url.scheme() == "https" || (allow_private && loopback && url.scheme() == "http");
    if !valid_scheme || url.host().is_none() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must use HTTPS (or loopback HTTP when explicitly allowed)"
        )));
    }
    Ok(url.to_string())
}

fn generate_csrf_state() -> String {
    let mut bytes = [0_u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

fn validate_provider_name(provider: &str) -> HermesResult<()> {
    if provider.is_empty() || provider.len() > 48 {
        return Err(HermesError::Validation(format!(
            "OAuth provider name '{provider}' must be 1..=48 characters"
        )));
    }
    if !provider
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(HermesError::Validation(format!(
            "invalid OAuth provider name '{provider}': only [A-Za-z0-9_-] allowed"
        )));
    }
    Ok(())
}

fn provider_env_prefix(provider: &str) -> HermesResult<String> {
    validate_provider_name(provider)?;
    let normalized: String = provider
        .bytes()
        .map(|b| {
            if b == b'-' {
                '_'
            } else {
                char::from(b).to_ascii_uppercase()
            }
        })
        .collect();
    if provider
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return Ok(format!("HERMES_OAUTH_{normalized}"));
    }
    let digest = Sha256::digest(provider.as_bytes());
    let suffix = hex::encode_upper(&digest[..4]);
    Ok(format!("HERMES_OAUTH_{normalized}_{suffix}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::{Json, Router};
    use serde_json::json;

    use super::*;

    #[test]
    fn mcp_cimd_urls_accept_default_and_legacy_but_reject_lookalikes() {
        assert_eq!(
            MCP_CIMD_CLIENT_METADATA_URL,
            "https://hermesagent.com/oauth/client-metadata.json"
        );
        assert_eq!(
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL,
            "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json"
        );
        assert!(is_supported_mcp_cimd_url(MCP_CIMD_CLIENT_METADATA_URL));
        assert!(is_supported_mcp_cimd_url(
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL
        ));

        for rejected in [
            "",
            "https://hermesagent.com/oauth/client-metadata.json/",
            "https://hermesagent.com/oauth/client-metadata.json?x=1",
            "https://hermesagent.com/oauth/client-metadata.json#fragment",
            "http://hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com.evil.example/oauth/client-metadata.json",
            "https://evil-hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com@evil.example/oauth/client-metadata.json",
            "https://nousresearch.github.io.evil.example/hermes-agent/docs/oauth/client-metadata.json",
            "https://evil-nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json",
            "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json?x=1",
            "http://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json",
            " https://hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com/oauth/client-metadata.json ",
        ] {
            assert!(
                !is_supported_mcp_cimd_url(rejected),
                "{rejected:?} must not be accepted as a CIMD client_id"
            );
        }
    }

    #[test]
    fn validated_cimd_client_id_renders_without_secret_material() {
        for raw in [
            MCP_CIMD_CLIENT_METADATA_URL,
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL,
            "https://client.example.com/oauth/client-metadata.json",
        ] {
            let client_id = McpCimdClientId::parse(raw).unwrap();
            assert_eq!(client_id.as_str(), raw);
            assert_eq!(client_id.to_string(), raw);
            let debug = format!("{client_id:?}");
            assert!(debug.contains("McpCimdClientId"), "{debug}");
            assert!(debug.contains(raw), "{debug}");
            assert!(!debug.contains("Bearer "), "{debug}");
            assert!(!format!("{client_id}").contains("Bearer "));
        }
        assert!(
            McpCimdClientId::parse(MCP_CIMD_CLIENT_METADATA_URL)
                .unwrap()
                .is_supported_document()
        );
        assert!(
            !McpCimdClientId::parse("https://client.example.com/oauth/client-metadata.json")
                .unwrap()
                .is_supported_document()
        );
    }

    #[test]
    fn cimd_client_id_validation_refuses_unsafe_urls_without_echoing_them() {
        for rejected in [
            "",
            "http://client.example.com/oauth/client-metadata.json",
            "http://127.0.0.1:8443/oauth/client-metadata.json",
            "ftp://client.example.com/oauth/client-metadata.json",
            "https://user:pass@client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json?tok=cimd-q77",
            "https://client.example.com/oauth/client-metadata.json#fragment",
            "https://169.254.169.254/latest/meta-data/iam/security-credentials",
            "https://metadata.google.internal/oauth/client-metadata.json",
            "https://127.0.0.1/oauth/client-metadata.json",
            "https://10.0.0.5/oauth/client-metadata.json",
            "https://[fe80::1]/oauth/client-metadata.json",
            "https://client.example.com/",
            "https://client.example.com",
            "https://client.example.com/oauth/../client-metadata.json",
            "https://client.example.com/oauth/%2e%2e/client-metadata.json",
            "https://client.example.com/oauth/.%2e/client-metadata.json",
            "https://client.example.com/oauth/%2E%2E/client-metadata.json",
            " https://client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json ",
            "https://client.example.com/oauth/client-metadata\\json",
        ] {
            let error = McpCimdClientId::parse(rejected).unwrap_err();
            let rendered = error.to_string();
            assert!(!rendered.contains("cimd-q77"), "{rejected:?}: {rendered}");
            assert!(!rendered.contains("user:pass"), "{rejected:?}: {rendered}");
            assert!(
                !rendered.contains("client.example.com"),
                "{rejected:?}: {rendered}"
            );
        }
    }

    fn public_oauth_config() -> OAuthConfig {
        OAuthConfig {
            provider: "test".to_owned(),
            authorize_url: "https://issuer.example/authorize".to_owned(),
            token_url: "https://issuer.example/token".to_owned(),
            device_authorization_url: None,
            client_id: "client".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        }
    }

    #[test]
    fn config_requires_https_for_non_loopback_endpoints() {
        let mut config = public_oauth_config();
        for allow_private in [false, true] {
            config.token_url = "http://issuer.example/token".to_owned();
            assert!(config.validate(allow_private).is_err());

            config.token_url = "https://issuer.example/token".to_owned();
            config.authorize_url = "http://issuer.example/authorize".to_owned();
            assert!(config.validate(allow_private).is_err());

            config.authorize_url = "https://issuer.example/authorize".to_owned();
            config.device_authorization_url = Some("http://issuer.example/device".to_owned());
            assert!(config.validate(allow_private).is_err());
            config.device_authorization_url = None;
        }

        config.token_url = "http://127.0.0.1:8080/token".to_owned();
        assert!(config.validate(false).is_err());

        config.token_url = "https://issuer.example:invalid/token?secret=raw-url-secret".to_owned();
        let message = config.validate(false).unwrap_err().to_string();
        assert!(message.contains("token_url"), "{message}");
        assert!(!message.contains("raw-url-secret"), "{message}");
    }

    #[test]
    fn config_allows_rfc8252_loopback_redirects_without_private_access() {
        let mut config = public_oauth_config();
        for redirect in [
            "http://127.0.0.1:8080/cb",
            "http://[::1]:8080/cb",
            "http://localhost:8080/cb",
        ] {
            config.redirect_uri = Some(redirect.to_owned());
            assert!(config.validate(false).is_ok(), "{redirect} was rejected");
        }

        for redirect in ["http://10.0.0.1/cb", "http://169.254.169.254/cb"] {
            config.redirect_uri = Some(redirect.to_owned());
            assert!(config.validate(false).is_err(), "{redirect} passed");
        }
    }

    #[test]
    fn provider_env_prefix_preserves_simple_names_and_disambiguates_variants() {
        assert_eq!(
            provider_env_prefix("openai").unwrap(),
            "HERMES_OAUTH_OPENAI"
        );

        for (left, right) in [
            ("foo-bar", "foo_bar"),
            ("foo-bar-baz", "foo_bar_baz"),
            ("Foo", "foo"),
        ] {
            let left_prefix = provider_env_prefix(left).unwrap();
            let right_prefix = provider_env_prefix(right).unwrap();
            assert_ne!(
                left_prefix, right_prefix,
                "{left:?} and {right:?} must not share an environment prefix"
            );
            for prefix in [left_prefix, right_prefix] {
                assert!(
                    prefix
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
                    "invalid environment-variable character in {prefix}"
                );
            }
        }
    }

    #[test]
    fn token_response_rejects_invalid_and_extreme_expirations() {
        for expires_in in [
            i128::from(i64::MAX),
            i128::from(u64::MAX),
            i128::from(MAX_TOKEN_EXPIRES_IN_SECS) + 1,
            0,
            -1,
        ] {
            let body = format!(r#"{{"access_token":"token","expires_in":{expires_in}}}"#);
            assert!(
                parse_token_response(reqwest::StatusCode::OK, body.as_bytes(), None, &[]).is_err(),
                "expires_in={expires_in} should be rejected"
            );
        }
        assert!(
            parse_token_response(
                reqwest::StatusCode::OK,
                br#"{"access_token":"token","expires_in":3600}"#,
                None,
                &[],
            )
            .is_ok()
        );
    }

    #[test]
    fn expiry_leeway_overflow_fails_closed() {
        let tokens = OAuthTokenSet {
            access_token: Zeroizing::new("token".to_owned()),
            refresh_token: None,
            token_type: default_token_type(),
            scope: None,
            expires_at: Some(OffsetDateTime::now_utc()),
        };
        assert!(tokens.is_expired_at(OffsetDateTime::now_utc(), i64::MAX));
    }

    #[tokio::test]
    async fn device_poll_caps_a_malicious_interval_at_the_deadline() {
        async fn pending() -> impl IntoResponse {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "authorization_pending"})),
            )
        }

        let app = Router::new().route("/token", post(pending));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let config = OAuthConfig {
            provider: "interval-cap".to_owned(),
            authorize_url: format!("{base}/authorize"),
            token_url: format!("{base}/token"),
            device_authorization_url: Some(format!("{base}/device")),
            client_id: "hermes-test".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        };
        let client = OAuthClient::new_with_allow_private(config, true).unwrap();
        let device = DeviceCodeResponse {
            device_code: Zeroizing::new("device-secret".to_owned()),
            user_code: "ABCD-1234".to_owned(),
            verification_uri: "https://verify.example/device".to_owned(),
            verification_uri_complete: None,
            expires_in: 1,
            interval: u64::MAX,
        };

        let result = tokio::time::timeout(
            Duration::from_secs(2),
            client.poll_device_token(&device, 3, None),
        )
        .await
        .expect("device polling did not expire promptly");
        let error = result.unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error:?}");
    }

    #[test]
    fn verification_uris_reject_insecure_schemes_and_control_characters() {
        let invalid = [
            "javascript:alert(1)",
            "http://evil.example/device",
            "https://verify.example/device\nnext",
            "https://verify.example/device\rnext",
            "https://verify.example/device\x1bnext",
        ];
        for field in ["verification_uri", "verification_uri_complete"] {
            for allow_private in [false, true] {
                for raw in invalid {
                    assert!(
                        validate_verification_uri(raw, field, allow_private).is_err(),
                        "{raw:?} passed for {field} with allow_private={allow_private}"
                    );
                }
            }
        }
    }

    #[test]
    fn verification_uris_allow_only_explicit_loopback_http() {
        assert_eq!(
            validate_verification_uri("https://verify.example/device", "verification_uri", false)
                .unwrap(),
            "https://verify.example/device"
        );
        assert!(
            validate_verification_uri("http://127.0.0.1:4123/device", "verification_uri", true,)
                .is_ok()
        );
        assert!(
            validate_verification_uri("http://127.0.0.1:4123/device", "verification_uri", false,)
                .is_err()
        );
        assert!(
            validate_verification_uri("http://192.168.1.2/device", "verification_uri", true)
                .is_err()
        );
        assert!(
            validate_verification_uri(
                "https://user:pass@verify.example/device",
                "verification_uri",
                false,
            )
            .is_err()
        );
        let oversized = format!("https://verify.example/{}", "a".repeat(2_048));
        assert!(validate_verification_uri(&oversized, "verification_uri", false).is_err());
    }

    #[test]
    fn oauth_error_scrubs_explicit_secrets_before_truncation() {
        let refresh = "opaque-refresh-secret-123";
        let device = "opaque-device-secret-456";
        let verifier = "opaque-verifier-secret-789";
        let description = format!(
            "{refresh} {} {device} {} {verifier}",
            "A".repeat(160),
            "B".repeat(160)
        );
        let body = serde_json::to_vec(&json!({
            "error": "invalid_grant",
            "error_description": description,
        }))
        .unwrap();
        let message = parse_oauth_error(
            reqwest::StatusCode::BAD_REQUEST,
            &body,
            &[refresh, device, verifier, "", " \t"],
        )
        .to_string();
        for secret in [refresh, device, verifier] {
            assert!(!message.contains(secret), "secret leaked: {message}");
        }
        assert!(message.contains("[REDACTED]"), "{message}");

        let blank_body = br#"{"error":"invalid_grant","error_description":"plain message"}"#;
        let blank_message =
            parse_oauth_error(reqwest::StatusCode::BAD_REQUEST, blank_body, &["", " \t"])
                .to_string();
        assert!(blank_message.contains("plain message"), "{blank_message}");
    }
}
