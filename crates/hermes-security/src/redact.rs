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
    // Slack browser session cookies with raw or URL-encoded bodies, including
    // a URL-encoded hyphen (`xoxd%2D` / `xoxd%2d`).
    r"xoxd(?:-|%2[dD])[A-Za-z0-9%+/=_-]{10,}",
    // Slack rotating user and bot tokens, including the `xoxe.` prefix.
    r"xoxe\.xox[bp]-[A-Za-z0-9-]{10,}",
    // Slack bot/user/app/refresh/session tokens, including client and rotation forms.
    r"xox[a-eprs]-[A-Za-z0-9-]{10,}",
    // PEM private key blocks (RSA / EC / DSA / OPENSSH / ENCRYPTED ...).
    r"-----BEGIN[ A-Z0-9]+PRIVATE KEY-----[\s\S]*?-----END[ A-Z0-9]+PRIVATE KEY-----",
];

/// Bearer authorization headers; keeps the scheme, redacts the token.
const BEARER_SPEC: &str = r"(?i)(\bbearer\s+)[a-z0-9._~+/=-]{16,}";

/// Assignment keys accepted by the redaction grammar. This is the single source
/// of truth used to build both the grammar and its fast prefilter.
const ASSIGNMENT_KEYWORDS: &[&str] = &["password", "secret", "token", "api_key"];

/// Broader necessary substrings for secret-bearing assignment grammars. Ordinary
/// progress output skips the assignment scan only when none of these occurs.
const ASSIGNMENT_GATE_WORDS: &[&str] = &[
    "cookie",
    "key",
    "token",
    "secret",
    "pass",
    "pw",
    "credential",
    "auth",
];

/// Whether the assignment grammar could match anywhere in `input`.
///
/// Non-ASCII input always takes the full regex path because Unicode case folding
/// is not equivalent to ASCII lowercasing. Every literal grammar keyword is covered
/// by [`ASSIGNMENT_GATE_WORDS`], a relationship pinned by an invariant test.
fn may_have_assignment_key(input: &str) -> bool {
    if !input.is_ascii() {
        return true;
    }
    let lowercase = input.to_ascii_lowercase();
    ASSIGNMENT_GATE_WORDS
        .iter()
        .any(|word| lowercase.contains(word))
}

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

/// Compiled generic assignment pattern, derived from [`ASSIGNMENT_KEYWORDS`].
///
/// Matches both shell/YAML-style (`password: hunter2`, `api_key = "value"`) and
/// JSON-quoted forms (`{"password": "secret123"}`). Captures preserve the key and
/// separator while replacing the complete value.
static ASSIGNMENT_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let spec = format!(
        r#"(?i)({})(\s*['"]?\s*[:=]\s*)['"]?([^\s'"]{{6,}})['"]?"#,
        ASSIGNMENT_KEYWORDS.join("|")
    );
    Regex::new(&spec).ok()
});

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
        if (input.contains('=') || input.contains(':'))
            && may_have_assignment_key(&output)
            && let Some(pattern) = ASSIGNMENT_PATTERN.as_ref()
        {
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
    fn slack_tokens_leave_no_eight_character_body_window() {
        let tokens = [
            format!("xoxb-{}-{}", "0".repeat(12), "a".repeat(14)),
            format!("xoxe-1-{}", "My0xLTEyMzQ1Njc4".repeat(4)),
            format!("xoxe.xoxp-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!("xoxe.xoxb-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!(
                "xoxc-1234567890-1234567890-{}",
                "0123456789abcdef".repeat(4)
            ),
            format!("xoxd-%2F{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2D{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2d{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            "xoxd-AbCdEf12+34/56==".to_owned(),
        ];

        for token in tokens {
            for (text, expected) in [
                (format!("leaked {token} here"), "leaked [REDACTED] here"),
                (format!("SLACK_TOKEN={token}"), "SLACK_TOKEN=[REDACTED]"),
            ] {
                let out = Redactor::redact_text(&text, None);
                assert_eq!(out, expected);
                for start in 0..=token.len().saturating_sub(8) {
                    let fragment = &token[start..start + 8];
                    assert!(
                        !out.contains(fragment),
                        "8-character token window at byte {start} survived: {out}"
                    );
                }
            }
        }
    }

    #[test]
    fn slack_rotating_bot_and_url_encoded_cookie_tokens_are_redacted() {
        for token in [
            format!("xoxe.xoxb-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)),
            format!("xoxd%2D{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
            format!("xoxd%2d{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
        ] {
            let input = format!("before {token} after");
            assert_eq!(
                Redactor::redact_text(&input, None),
                "before [REDACTED] after"
            );
        }
    }

    #[test]
    fn slack_cookie_header_redacts_value_and_preserves_later_pairs() {
        let input = "cookie=xoxd-AbCdEf12%2F34%2B56%3D%3D; next=val";
        let out = Redactor::redact_text(input, None);
        assert_eq!(out, "cookie=[REDACTED]; next=val");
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

    #[test]
    fn assignment_gate_admits_every_secret_keyword_in_the_grammar() {
        let pattern = ASSIGNMENT_PATTERN.as_ref().unwrap();
        for keyword in ASSIGNMENT_KEYWORDS {
            for separator in ["=", ":"] {
                let sample = format!("{keyword}{separator}synthetic-value-123");
                assert!(pattern.is_match(&sample), "grammar lost {sample}");
                assert!(
                    may_have_assignment_key(&sample),
                    "prefilter skipped grammar keyword {keyword}"
                );
                assert!(
                    Redactor::redact_text(&sample, None).contains("[REDACTED]"),
                    "redactor skipped {sample}"
                );
            }
        }
        for key in [
            "COOKIE",
            "KEY",
            "PW",
            "APP_PASS",
            "ACCESS_TOKEN",
            "AUTH",
            "api-key",
            "my.credential",
            "passWd",
        ] {
            assert!(may_have_assignment_key(&format!("{key}=value")), "{key}");
        }
        assert!(may_have_assignment_key("pāssword=value"));
    }

    #[test]
    fn assignment_fast_path_skips_only_impossible_progress_output() {
        let progress = "line42 val=128 ".repeat(400);
        assert!(!may_have_assignment_key(&progress));
        assert_eq!(Redactor::redact_text(&progress, None), progress);
        for keyword in ASSIGNMENT_KEYWORDS {
            assert!(
                ASSIGNMENT_GATE_WORDS
                    .iter()
                    .any(|gate_word| keyword.contains(gate_word)),
                "grammar keyword {keyword} is not represented in the prefilter"
            );
        }
    }
}
