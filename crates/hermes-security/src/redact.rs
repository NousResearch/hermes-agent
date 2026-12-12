//! Secret redaction for model-visible text, log scrubbing, and digest helpers.
//!
//! [`Redactor`] layers two defenses: known secret *values* held in a profile-scoped
//! [`hermes_core::SecretScope`] are substituted first, then a table of well-known
//! credential *shapes* (OpenAI keys, GitHub tokens, AWS access keys, Slack tokens,
//! bearer headers, PEM private key blocks, and generic `password =`-style assignments)
//! is applied so leaked material never reaches transcripts or logs.

use std::sync::LazyLock;

use hermes_core::SecretScope;
use regex::Regex;
use sha2::{Digest, Sha256};

/// Placeholder substituted for every redacted secret.
const REDACTED: &str = "[REDACTED]";

/// Well-known credential shapes replaced verbatim with `[REDACTED]`.
const VALUE_PATTERN_SPECS: &[&str] = &[
    // OpenAI-style API keys.
    r"sk-[A-Za-z0-9_-]{16,}",
    // GitHub classic and server tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`).
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    // GitHub fine-grained personal access tokens.
    r"github_pat_[A-Za-z0-9_]{20,}",
    // AWS access key IDs.
    r"AKIA[0-9A-Z]{16}",
    // Slack tokens (`xoxb-`, `xoxa-`, `xoxp-`, `xoxr-`, `xoxs-`).
    r"xox[baprs]-[A-Za-z0-9-]{10,}",
    // PEM private key blocks (RSA / EC / DSA / OPENSSH / ENCRYPTED ...).
    r"-----BEGIN[ A-Z0-9]+PRIVATE KEY-----[\s\S]*?-----END[ A-Z0-9]+PRIVATE KEY-----",
];

/// Bearer authorization headers; keeps the scheme, redacts the token.
const BEARER_SPEC: &str = r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]{16,}";

/// Generic `password: ...` / `token = ...` assignments; keeps the key, redacts the value.
///
/// Matches both shell/YAML-style (`password: hunter2`, `api_key = "value"`) and
/// JSON-quoted forms (`{"password": "secret123"}`): the optional quote before the
/// `:` or `=` separator absorbs the closing quote of a JSON key, and the optional
/// quote after it absorbs the opening quote of a JSON string value.
const ASSIGNMENT_SPEC: &str =
    r#"(?i)(password|secret|token|api_key)(\s*['"]?\s*[:=]\s*)['"]?([^\s'"]{6,})['"]?"#;

/// Compiled credential-shape patterns.
///
/// Patterns are compile-time constants; a spec that somehow failed to compile would be
/// silently skipped here, which the `redaction_patterns_all_compile` unit test asserts
/// never happens.
static VALUE_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    VALUE_PATTERN_SPECS
        .iter()
        .filter_map(|spec| Regex::new(spec).ok())
        .collect()
});

/// Compiled generic assignment pattern.
static ASSIGNMENT_PATTERN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(ASSIGNMENT_SPEC).ok());

/// Compiled bearer-header pattern.
static BEARER_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(BEARER_SPEC).ok());

/// Secret redaction and digest utilities.
///
/// The type is a stateless namespace: every operation is an associated function so the
/// redaction table is compiled exactly once per process.
#[derive(Debug, Clone, Copy)]
pub struct Redactor;

impl Redactor {
    /// Redact every secret found in `input`.
    ///
    /// Secret values held in `secrets` (see [`SecretScope::redact`]) are substituted
    /// first, longest match first, followed by the built-in credential-shape patterns
    /// and finally generic `password`/`secret`/`token`/`api_key` assignments.
    pub fn redact_text(input: &str, secrets: Option<&SecretScope>) -> String {
        let mut output = match secrets {
            Some(scope) => scope.redact(input),
            None => input.to_owned(),
        };
        for pattern in VALUE_PATTERNS.iter() {
            output = pattern.replace_all(&output, REDACTED).into_owned();
        }
        if let Some(pattern) = BEARER_PATTERN.as_ref() {
            output = pattern
                .replace_all(&output, format!("${{1}}{REDACTED}"))
                .into_owned();
        }
        if let Some(pattern) = ASSIGNMENT_PATTERN.as_ref() {
            output = pattern
                .replace_all(&output, format!("${{1}}${{2}}{REDACTED}"))
                .into_owned();
        }
        output
    }

    /// Compute the SHA-256 digest of `data` as a lowercase hex string.
    pub fn sha256_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    /// Compare two byte strings in constant time with respect to their contents.
    ///
    /// Returns `false` immediately when the lengths differ; the contents themselves are
    /// never compared with an early-exit operation.
    pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let mut diff = 0_u8;
        for (x, y) in a.iter().zip(b) {
            diff |= x ^ y;
        }
        diff == 0
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn redaction_patterns_all_compile() {
        assert_eq!(VALUE_PATTERNS.len(), VALUE_PATTERN_SPECS.len());
        assert!(BEARER_PATTERN.is_some());
        assert!(ASSIGNMENT_PATTERN.is_some());
    }

    #[test]
    fn redaction_covers_json_quoted_key_value_pairs() {
        let input = r#"{"password": "secret123", "api_key": "value123"}"#;
        let out = Redactor::redact_text(input, None);
        assert!(!out.contains("secret123"), "{out}");
        assert!(!out.contains("value123"), "{out}");
        assert_eq!(out.matches("[REDACTED]").count(), 2, "{out}");
        assert_eq!(out, r#"{"password": [REDACTED], "api_key": [REDACTED]}"#);
    }
}
