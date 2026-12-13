//! Browser URL admission and model-visible secret redaction.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use url::{Host, Url};

/// Maximum number of entries accepted by either optional domain list.
pub const MAX_DOMAIN_RULES: usize = 1_024;

/// A URL whose literal authority and every resolved address passed SSRF checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedBrowserUrl {
    /// Canonical parsed URL.
    #[serde(with = "url_string")]
    pub url: Url,
    /// Resolved socket addresses to which an outbound client should be pinned.
    pub addresses: Vec<SocketAddr>,
}

mod url_string {
    use serde::{Deserialize, Deserializer, Serializer};
    use url::Url;

    pub fn serialize<S>(url: &Url, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(url.as_str())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Url, D::Error>
    where
        D: Deserializer<'de>,
    {
        let url = String::deserialize(deserializer)?;
        Url::parse(&url).map_err(serde::de::Error::custom)
    }
}

impl ValidatedBrowserUrl {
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
        let parsed = SsrfPolicy::validate_url(trimmed, self.allow_private)?;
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
            return Ok(ValidatedBrowserUrl {
                url: parsed,
                addresses: Vec::new(),
            });
        }
        let raw = parsed.as_str().to_owned();
        let allow_private = self.allow_private;
        let (url, addresses) = tokio::task::spawn_blocking(move || {
            SsrfPolicy::resolve_and_validate_url(&raw, allow_private)
        })
        .await
        .map_err(|error| {
            HermesError::Tool(format!("browser DNS resolution task failed: {error}"))
        })??;
        Ok(ValidatedBrowserUrl { url, addresses })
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
        let first = self.redact(input);
        Redactor::redact_text(&first, Some(scope))
    }

    /// Recursively redact every string in a JSON value.
    #[must_use]
    pub fn redact_json(&self, value: &Value) -> Value {
        redact_json_value(value, &|text| self.redact(text))
    }

    /// Recursively redact JSON with an additional invocation-specific scope.
    #[must_use]
    pub fn redact_json_with_scope(&self, value: &Value, scope: &SecretScope) -> Value {
        redact_json_value(value, &|text| self.redact_with_scope(text, scope))
    }
}

fn redact_json_value<F>(value: &Value, redact: &F) -> Value
where
    F: Fn(&str) -> String,
{
    match value {
        Value::String(text) => Value::String(redact(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_json_value(item, redact))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| (key.clone(), redact_json_value(item, redact)))
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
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
        assert_eq!(blank.addresses, [] as [SocketAddr; 0]);
    }

    #[tokio::test]
    async fn browser_policy_pins_public_ip_and_checks_dns() {
        let policy = BrowserUrlPolicy::new();
        let checked = policy
            .resolve_and_validate_url("https://8.8.8.8/dns")
            .await
            .unwrap();
        assert_eq!(checked.as_str(), "https://8.8.8.8/dns");
        assert_eq!(checked.addresses[0].port(), 443);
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
}
