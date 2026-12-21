//! Browser URL admission and model-visible secret redaction.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use url::{Host, Url};

/// Maximum number of entries accepted by either optional domain list.
pub const MAX_DOMAIN_RULES: usize = 1_024;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: Semaphore = Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Run a blocking DNS lookup under the crate-wide 16-permit concurrency cap
/// and separate acquire/lookup timeouts (10 s each). The permit stays bound to
/// the blocking closure so a timed-out caller cannot spawn unbounded parked OS
/// threads inside `getaddrinfo`.
pub(crate) async fn run_bounded_dns_lookup<T, F>(label: &str, lookup: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let permit = timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| HermesError::Timeout(format!("{label} DNS resolution slot timed out")))?
        .map_err(|error| HermesError::Tool(format!("{label} DNS semaphore failed: {error}")))?;
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        lookup()
    });
    timeout(DNS_LOOKUP_TIMEOUT, task)
        .await
        .map_err(|_| HermesError::Timeout(format!("{label} DNS resolution timed out")))?
        .map_err(|error| {
            HermesError::Tool(format!("{label} DNS resolution task failed: {error}"))
        })?
}

/// Scrub a raw URL (credentials, path, query, and fragment) from a diagnostic
/// string and pass the result through [`Redactor`].
pub(crate) fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    if !raw_url.is_empty() {
        let trimmed = raw_url.trim();
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, "[REDACTED]");
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, "[REDACTED]");
            }
            if !url.username().is_empty() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
                if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                    sanitized = sanitized.replace(password, "[REDACTED]");
                }
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

/// Sanitize the message carried by a URL-resolution [`HermesError`].
pub(crate) fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        other => other,
    }
}

/// A URL whose literal authority and every resolved address passed SSRF checks.
///
/// The fields are private and the type is deliberately not deserializable:
/// values exist only as the output of [`BrowserUrlPolicy::resolve_and_validate_url`]
/// or the CDP resolver, so scheme, credential, and SSRF invariants cannot be
/// bypassed through direct construction or untrusted deserialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidatedBrowserUrl {
    /// Canonical parsed URL.
    #[serde(with = "url_string")]
    url: Url,
    /// Resolved socket addresses to which an outbound client should be pinned.
    addresses: Vec<SocketAddr>,
}

mod url_string {
    use serde::Serializer;
    use url::Url;

    pub fn serialize<S>(url: &Url, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(url.as_str())
    }
}

impl ValidatedBrowserUrl {
    /// Bind pre-validated URL parts, re-checking the structural invariants that
    /// every validated browser URL must satisfy.
    ///
    /// Only `http`/`https` URLs (with a host and at least one resolved address)
    /// and exactly `about:blank` (with none) are accepted, and userinfo
    /// credentials or control characters are rejected fail-closed. The
    /// constructor is deliberately crate-private: callers must first apply
    /// their policy-specific SSRF and domain checks to `url` and `addresses`.
    pub(crate) fn from_parts(url: Url, addresses: Vec<SocketAddr>) -> HermesResult<Self> {
        let scheme = url.scheme();
        if scheme != "about" && !matches!(scheme, "http" | "https") {
            return Err(HermesError::Security(format!(
                "validated browser URL scheme '{scheme}' is not http or https"
            )));
        }
        if scheme == "about" && url.as_str() != "about:blank" {
            return Err(HermesError::Security(
                "validated browser about URLs are limited to about:blank".to_owned(),
            ));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(HermesError::Security(
                "validated browser URLs must not embed userinfo credentials".to_owned(),
            ));
        }
        if url.as_str().chars().any(char::is_control) {
            return Err(HermesError::Security(
                "validated browser URLs must not contain control characters".to_owned(),
            ));
        }
        if scheme == "about" {
            if !addresses.is_empty() {
                return Err(HermesError::Security(
                    "about:blank must not carry resolved addresses".to_owned(),
                ));
            }
        } else {
            if url.host().is_none() {
                return Err(HermesError::Security(
                    "validated browser URLs must name a destination host".to_owned(),
                ));
            }
            if addresses.is_empty() {
                return Err(HermesError::Security(
                    "validated browser URLs must resolve to at least one address".to_owned(),
                ));
            }
        }
        Ok(Self { url, addresses })
    }

    /// Return the canonical parsed URL.
    #[must_use]
    pub const fn url(&self) -> &Url {
        &self.url
    }

    /// Return the resolved socket addresses used to pin outbound connections.
    #[must_use]
    pub fn addresses(&self) -> &[SocketAddr] {
        &self.addresses
    }

    /// Return the canonical URL as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }
}

/// Navigation policy layered on top of [`SsrfPolicy`].
///
/// Only `http` and `https` destinations are network navigable. `about:blank` is
/// accepted as a local empty document without DNS resolution. Every other
/// scheme, including `file`, `javascript`, `data`, `chrome`, and all other
/// `about` pages, is refused. Domain deny rules take precedence over allow
/// rules, and entries match either the exact host or one of its subdomains.
#[derive(Debug, Clone)]
pub struct BrowserUrlPolicy {
    ssrf: SsrfPolicy,
    allow_private: bool,
    allowed_domains: BTreeSet<String>,
    denied_domains: BTreeSet<String>,
}

impl Default for BrowserUrlPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl BrowserUrlPolicy {
    /// Construct a policy which permits public HTTP(S) destinations only.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ssrf: SsrfPolicy,
            allow_private: false,
            allowed_domains: BTreeSet::new(),
            denied_domains: BTreeSet::new(),
        }
    }

    /// Construct a policy which also permits explicitly trusted private targets.
    ///
    /// This is intended for deterministic loopback tests and administrator-
    /// configured internal browsers. Scheme, credential, and domain rules still
    /// apply.
    #[must_use]
    pub const fn new_allow_private() -> Self {
        Self {
            ssrf: SsrfPolicy,
            allow_private: true,
            allowed_domains: BTreeSet::new(),
            denied_domains: BTreeSet::new(),
        }
    }

    /// Whether private and loopback navigation is explicitly enabled.
    #[must_use]
    pub const fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Return the underlying Hermes SSRF policy.
    #[must_use]
    pub const fn ssrf_policy(&self) -> &SsrfPolicy {
        &self.ssrf
    }

    /// Restrict navigation to the supplied hostnames and their subdomains.
    pub fn with_domain_allowlist<I, S>(mut self, domains: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_domains = normalize_domain_rules(domains)?;
        Ok(self)
    }

    /// Deny navigation to the supplied hostnames and their subdomains.
    pub fn with_domain_denylist<I, S>(mut self, domains: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.denied_domains = normalize_domain_rules(domains)?;
        Ok(self)
    }

    /// Validate scheme, credentials, domain rules, and the literal host.
    ///
    /// Use [`BrowserUrlPolicy::resolve_and_validate_url`] before performing a
    /// request so DNS results are checked as well.
    pub fn validate_url(&self, raw: &str) -> HermesResult<Url> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("about:blank") {
            return Url::parse("about:blank").map_err(|error| {
                HermesError::Protocol(format!("cannot parse built-in about:blank URL: {error}"))
            });
        }
        let parsed = SsrfPolicy::validate_url(trimmed, self.allow_private)
            .map_err(|error| sanitize_url_error(error, trimmed))?;
        self.validate_domain(&parsed)?;
        Ok(parsed)
    }

    /// Resolve and validate a navigation target on a blocking DNS worker.
    ///
    /// The returned addresses include the URL port and must be used to pin the
    /// subsequent connection. `about:blank` returns no addresses because it is
    /// interpreted by the browser rather than fetched over a network.
    pub async fn resolve_and_validate_url(&self, raw: &str) -> HermesResult<ValidatedBrowserUrl> {
        let parsed = self.validate_url(raw)?;
        if parsed.scheme() == "about" {
            return ValidatedBrowserUrl::from_parts(parsed, Vec::new());
        }
        let raw_owned = parsed.as_str().to_owned();
        let allow_private = self.allow_private;
        let (url, addresses) = run_bounded_dns_lookup("browser", move || {
            SsrfPolicy::resolve_and_validate_url(&raw_owned, allow_private)
                .map_err(|error| sanitize_url_error(error, &raw_owned))
        })
        .await?;
        ValidatedBrowserUrl::from_parts(url, addresses)
    }

    fn validate_domain(&self, url: &Url) -> HermesResult<()> {
        let Some(host) = url.host() else {
            return Err(HermesError::Security(
                "browser URL has no destination host".to_owned(),
            ));
        };
        let host = match host {
            Host::Domain(domain) => domain.trim_end_matches('.').to_ascii_lowercase(),
            Host::Ipv4(address) => address.to_string(),
            Host::Ipv6(address) => address.to_string(),
        };
        if self
            .denied_domains
            .iter()
            .any(|rule| host_matches_rule(&host, rule))
        {
            return Err(HermesError::Security(format!(
                "browser destination host '{host}' is denied by domain policy"
            )));
        }
        if !self.allowed_domains.is_empty()
            && !self
                .allowed_domains
                .iter()
                .any(|rule| host_matches_rule(&host, rule))
        {
            return Err(HermesError::Security(format!(
                "browser destination host '{host}' is not in the domain allowlist"
            )));
        }
        Ok(())
    }
}

/// Redacts credentials from DOM, console, screenshot annotations, and previews.
///
/// Both configured [`SecretScope`] values and the credential shapes recognized
/// by [`Redactor`] are applied before content is returned to a model or UI.
#[derive(Debug, Clone, Default)]
pub struct VaultPreviewRedactor {
    secrets: Option<Arc<SecretScope>>,
}

impl VaultPreviewRedactor {
    /// Construct a redactor using built-in credential-shape rules only.
    #[must_use]
    pub const fn new() -> Self {
        Self { secrets: None }
    }

    /// Construct a redactor which also substitutes values from `secrets`.
    #[must_use]
    pub const fn with_secrets(secrets: Arc<SecretScope>) -> Self {
        Self {
            secrets: Some(secrets),
        }
    }

    /// Redact a model-visible preview using the configured scope.
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        Redactor::redact_text(input, self.secrets.as_deref())
    }

    /// Redact a DOM snapshot.
    #[must_use]
    pub fn redact_dom_snapshot(&self, input: &str) -> String {
        self.redact(input)
    }

    /// Redact one browser console message.
    #[must_use]
    pub fn redact_console_log(&self, input: &str) -> String {
        self.redact(input)
    }

    /// Redact with both the configured scope and an invocation-specific scope.
    #[must_use]
    pub fn redact_with_scope(&self, input: &str, scope: &SecretScope) -> String {
        if let Some(configured) = self.secrets.as_deref() {
            let first = configured.redact(input);
            Redactor::redact_text(&first, Some(scope))
        } else {
            Redactor::redact_text(input, Some(scope))
        }
    }

    /// Recursively redact every string in a JSON value.
    #[must_use]
    pub fn redact_json(&self, value: &Value) -> Value {
        redact_json_value(value, &|text| self.redact(text), false)
    }

    /// Recursively redact JSON with an additional invocation-specific scope.
    #[must_use]
    pub fn redact_json_with_scope(&self, value: &Value, scope: &SecretScope) -> Value {
        redact_json_value(value, &|text| self.redact_with_scope(text, scope), false)
    }

    /// Recursively redact JSON with an additional invocation-specific scope,
    /// exempting only a trusted top-level `image_base64` string when it is a
    /// strictly valid base64 PNG payload.
    ///
    /// Intended solely for tool outputs that directly embed a captured
    /// screenshot (`screenshot` and `annotate_preview`), never for untrusted
    /// page data such as `evaluate` or `navigate`.
    #[must_use]
    pub fn redact_json_with_scope_exempt_image(&self, value: &Value, scope: &SecretScope) -> Value {
        redact_json_value(value, &|text| self.redact_with_scope(text, scope), true)
    }
}

fn redact_json_value<F>(value: &Value, redact: &F, allow_top_level_image_base64: bool) -> Value
where
    F: Fn(&str) -> String,
{
    match value {
        Value::String(text) => Value::String(redact(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_json_value(item, redact, false))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| {
                    let redacted_key = redact(key);
                    let redacted_value = if allow_top_level_image_base64
                        && is_screenshot_field(key)
                        && item.as_str().is_some_and(is_valid_base64_png)
                    {
                        item.clone()
                    } else {
                        redact_json_value(item, redact, false)
                    };
                    (redacted_key, redacted_value)
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
}

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNG_IHDR_LENGTH_AND_TYPE: &[u8; 8] = b"\x00\x00\x00\x0dIHDR";

fn is_screenshot_field(key: &str) -> bool {
    key == "image_base64"
}

/// Return `true` when `value` is strictly valid standard base64 starting with
/// the 8-byte PNG signature (`\x89PNG\r\n\x1a\n`), and for payloads beyond the
/// 12-byte signature-only sentinel (`"iVBORw0KGgo="`), a standard 13-byte
/// `IHDR` chunk header at decoded bytes `8..16`.
fn is_valid_base64_png(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() < 12 || !bytes.len().is_multiple_of(4) || !bytes.starts_with(b"iVBORw0KGgo") {
        return false;
    }
    let body_end = if bytes.ends_with(b"==") {
        bytes.len() - 2
    } else if bytes.last() == Some(&b'=') {
        bytes.len() - 1
    } else {
        bytes.len()
    };
    if !bytes[..body_end]
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
    {
        return false;
    }
    if bytes == b"iVBORw0KGgo=" {
        return true;
    }
    if bytes.len() <= 16 {
        return false;
    }
    // 24 base64 characters decode to 16..=18 bytes, covering both the 8-byte
    // PNG signature (0..8) and the 13-byte IHDR length + chunk type (8..16).
    let Some(header_b64) = bytes.get(..24) else {
        return false;
    };
    let Ok(header) = base64::engine::general_purpose::STANDARD.decode(header_b64) else {
        return false;
    };
    header.len() >= 16
        && &header[..8] == PNG_SIGNATURE
        && &header[8..16] == PNG_IHDR_LENGTH_AND_TYPE
}

fn normalize_domain_rules<I, S>(domains: I) -> HermesResult<BTreeSet<String>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut normalized = BTreeSet::new();
    for raw in domains {
        if normalized.len() == MAX_DOMAIN_RULES {
            return Err(HermesError::Validation(format!(
                "browser domain policy accepts at most {MAX_DOMAIN_RULES} rules"
            )));
        }
        let candidate = raw.as_ref().trim().trim_end_matches('.');
        if candidate.is_empty()
            || candidate.len() > 253
            || candidate.contains(['/', '@', ':', '?', '#', '*'])
        {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': expected a hostname without scheme, port, path, or wildcard",
                raw.as_ref()
            )));
        }
        let parsed = Url::parse(&format!("http://{candidate}/")).map_err(|error| {
            HermesError::Validation(format!(
                "invalid browser domain rule '{}': {error}",
                raw.as_ref()
            ))
        })?;
        let Some(Host::Domain(domain)) = parsed.host() else {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': only DNS hostnames are supported",
                raw.as_ref()
            )));
        };
        if !domain.split('.').all(valid_domain_label) {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': malformed hostname label",
                raw.as_ref()
            )));
        }
        normalized.insert(domain.trim_end_matches('.').to_ascii_lowercase());
    }
    Ok(normalized)
}

fn valid_domain_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 63
        && !label.starts_with('-')
        && !label.ends_with('-')
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

fn host_matches_rule(host: &str, rule: &str) -> bool {
    host == rule
        || host
            .strip_suffix(rule)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn browser_policy_refuses_dangerous_schemes_and_local_targets() {
        let policy = BrowserUrlPolicy::new();
        for raw in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hello",
            "chrome://settings",
            "about:config",
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:8080/",
        ] {
            let error = policy.resolve_and_validate_url(raw).await.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{raw}: {error}");
        }
        let blank = policy
            .resolve_and_validate_url("about:blank")
            .await
            .unwrap();
        assert_eq!(blank.as_str(), "about:blank");
        assert_eq!(blank.addresses(), [] as [SocketAddr; 0]);
    }

    #[tokio::test]
    async fn browser_policy_pins_public_ip_and_checks_dns() {
        let policy = BrowserUrlPolicy::new();
        let checked = policy
            .resolve_and_validate_url("https://8.8.8.8/dns")
            .await
            .unwrap();
        assert_eq!(checked.as_str(), "https://8.8.8.8/dns");
        assert_eq!(checked.addresses()[0].port(), 443);
    }

    #[test]
    fn browser_domain_rules_are_scoped_and_deny_wins() {
        let policy = BrowserUrlPolicy::new_allow_private()
            .with_domain_allowlist(["example.com"])
            .unwrap()
            .with_domain_denylist(["private.example.com"])
            .unwrap();
        assert!(policy.validate_url("http://www.example.com:8080/").is_ok());
        assert!(
            policy
                .validate_url("http://example.com.evil.test/")
                .is_err()
        );
        assert!(policy.validate_url("http://private.example.com/").is_err());
        assert!(
            BrowserUrlPolicy::new()
                .with_domain_allowlist(["*.example.com"])
                .is_err()
        );
    }

    #[test]
    fn validated_browser_url_parts_enforce_structural_invariants_fail_closed() {
        let address: SocketAddr = "8.8.8.8:443".parse().unwrap();
        for (scheme, url) in [
            ("javascript", "javascript:alert(1)"),
            ("file", "file:///etc/passwd"),
            ("data", "data:text/html,hello"),
            ("chrome", "chrome://settings"),
            ("ftp", "ftp://example.test/"),
        ] {
            let error = ValidatedBrowserUrl::from_parts(Url::parse(url).unwrap(), vec![address])
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{scheme}: {error}"
            );
        }

        // Only exactly `about:blank` is accepted among `about` URLs.
        let error = ValidatedBrowserUrl::from_parts(Url::parse("about:config").unwrap(), vec![])
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let blank =
            ValidatedBrowserUrl::from_parts(Url::parse("about:blank").unwrap(), vec![]).unwrap();
        assert_eq!(blank.as_str(), "about:blank");
        assert_eq!(blank.addresses(), []);

        // http(s) URLs need a host and at least one resolved address.
        let error = ValidatedBrowserUrl::from_parts(
            Url::parse("https://example.test/").unwrap(),
            Vec::new(),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let checked = ValidatedBrowserUrl::from_parts(
            Url::parse("https://example.test/").unwrap(),
            vec![address],
        )
        .unwrap();
        assert_eq!(checked.url().as_str(), "https://example.test/");
        assert_eq!(checked.addresses(), &[address]);

        // Credentials are rejected even for otherwise valid http(s) targets.
        // (`Url` parsing always percent-encodes raw control characters, so the
        // control-character guard is unreachable through a parsed `Url` and is
        // retained in `from_parts` purely as fail-closed defense in depth.)
        for credential_url in [
            "https://user:secret@example.test/",
            "https://user@example.test/",
        ] {
            let error =
                ValidatedBrowserUrl::from_parts(Url::parse(credential_url).unwrap(), vec![address])
                    .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)) && error.to_string().contains("userinfo"),
                "{credential_url}: {error}"
            );
        }

        // Serialization remains available without exposing bypass construction.
        let value = serde_json::to_value(&checked).unwrap();
        assert_eq!(value["url"], "https://example.test/");
        assert_eq!(value["addresses"][0], "8.8.8.8:443");
    }

    #[test]
    fn vault_redactor_covers_shapes_scope_and_nested_json() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("VAULT_TOKEN", "vault-secret-42").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets));
        let input = serde_json::json!({
            "dom": "password=hunter2secret",
            "console": ["vault-secret-42", "token=abcdef123456"]
        });
        let output = redactor.redact_json(&input).to_string();
        assert!(!output.contains("hunter2secret"));
        assert!(!output.contains("vault-secret-42"));
        assert!(!output.contains("abcdef123456"));
        assert_eq!(output.matches("[REDACTED]").count(), 3);
    }

    #[test]
    fn vault_redactor_redacts_object_keys_and_skips_valid_base64_png() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("KEY_SECRET", "key-secret-value-99").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets));
        let valid_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
        let mut fake_png_secrets = SecretScope::in_memory();
        fake_png_secrets
            .set("FAKE_PNG", "sk-secret1234567890abcdef")
            .unwrap();
        // Register a substring that actually appears inside the PNG base64 to prove it is bypassed.
        fake_png_secrets.set("PNG_SUB", "AAAANSUhEUgAAAAE").unwrap();
        let non_ihdr_png = "iVBORw0KGgoAAAAAAAAAAAAA";
        let input = serde_json::json!({
            "key-secret-value-99": "ok",
            "password=topsecretkey": "value",
            "image_base64": valid_png,
            "data": valid_png,
            "screenshot": valid_png,
            "nested": {
                "image_base64": valid_png,
                "data": valid_png,
                "screenshot": valid_png,
            },
            "bad_data": "iVBORw0KGgo=not-base64 sk-secret1234567890abcdef",
            "bad_screenshot": "iVBORw0KGgo!",
            "plain_field": "AAAANSUhEUgAAAAE",
        });

        // Default `redact_json_with_scope` never exempts any field, even top-level `image_base64`.
        let strict = redactor.redact_json_with_scope(&input, &fake_png_secrets);
        assert!(
            strict["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(strict["data"].as_str().unwrap().contains("[REDACTED]"));
        assert!(
            strict["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            strict["nested"]["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        // `redact_json_with_scope_exempt_image` preserves only trusted top-level `image_base64`.
        let redacted = redactor.redact_json_with_scope_exempt_image(&input, &fake_png_secrets);
        let rendered = redacted.to_string();
        assert!(!rendered.contains("key-secret-value-99"), "{rendered}");
        assert!(!rendered.contains("topsecretkey"), "{rendered}");
        assert!(
            !rendered.contains("sk-secret1234567890abcdef"),
            "{rendered}"
        );
        assert_eq!(redacted["image_base64"], valid_png);
        assert!(redacted["data"].as_str().unwrap().contains("[REDACTED]"));
        assert!(
            redacted["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["data"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert_eq!(redacted["plain_field"], "[REDACTED]");
        assert!(!redacted["bad_data"].as_str().unwrap().contains("sk-secret"));
        assert!(is_valid_base64_png("iVBORw0KGgo="));
        assert!(is_valid_base64_png(valid_png));
        assert!(!is_valid_base64_png(non_ihdr_png));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgo"));
        assert!(!is_valid_base64_png("iVBORw0KGgo=a"));
        assert!(!is_valid_base64_png("notapng12345"));
    }

    #[test]
    fn sanitize_url_error_strips_credentials_query_and_fragment() {
        let raw = "https://alice:top_secret_pw@10.0.0.1:8443/private/path?token=tok_leak_99#frag";
        let err = HermesError::Security(format!("refused target {raw} because private"));
        let rendered = sanitize_url_error(err, raw).to_string();
        assert!(rendered.contains("https://10.0.0.1:8443"), "{rendered}");
        assert!(!rendered.contains("alice"), "{rendered}");
        assert!(!rendered.contains("top_secret_pw"), "{rendered}");
        assert!(!rendered.contains("tok_leak_99"), "{rendered}");
        assert!(!rendered.contains("frag"), "{rendered}");
        assert!(!rendered.contains("private/path"), "{rendered}");
    }
}
