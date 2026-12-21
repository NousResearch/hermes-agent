//! Output formatting and central redaction helpers.

use std::io::Write;

use hermes_core::{HermesConfig, HermesResult, SecretScope};
use hermes_security::Redactor;
use serde::Serialize;
use serde_json::Value;

/// Command output writer with an optional structured-JSON mode.
pub(crate) struct Printer<'a> {
    output: &'a mut dyn Write,
    pub(crate) json: bool,
}

impl<'a> Printer<'a> {
    /// Create a printer over any synchronous writer.
    pub(crate) fn new(output: &'a mut dyn Write, json: bool) -> Self {
        Self { output, json }
    }

    /// Write a line of human-readable text.
    pub(crate) fn line(&mut self, text: &str) -> HermesResult<()> {
        self.output.write_all(text.as_bytes())?;
        self.output.write_all(b"\n")?;
        Ok(())
    }

    /// Write arbitrary text, adding only a missing trailing newline.
    pub(crate) fn text(&mut self, text: &str) -> HermesResult<()> {
        self.output.write_all(text.as_bytes())?;
        if !text.ends_with('\n') {
            self.output.write_all(b"\n")?;
        }
        Ok(())
    }

    /// Write a serializable value as pretty JSON.
    pub(crate) fn value<T: Serialize + ?Sized>(&mut self, value: &T) -> HermesResult<()> {
        serde_json::to_writer_pretty(&mut self.output, value)?;
        self.output.write_all(b"\n")?;
        Ok(())
    }
}

/// Convert configuration to JSON while preventing credentials from being printed.
pub(crate) fn redacted_config_value(
    config: &HermesConfig,
    secrets: &SecretScope,
) -> HermesResult<Value> {
    let mut value = serde_json::to_value(config)?;
    redact_value(&mut value, secrets, None);
    Ok(value)
}

/// Redact arbitrary JSON strings, sensitive object values, and URL userinfo.
pub(crate) fn redact_value(value: &mut Value, secrets: &SecretScope, key: Option<&str>) {
    if key.is_some_and(is_sensitive_key) {
        *value = Value::String("[REDACTED]".to_owned());
        return;
    }

    match value {
        Value::String(text) => {
            *text = redact_display_text(text, secrets);
        }
        Value::Array(items) => {
            for item in items {
                redact_value(item, secrets, None);
            }
        }
        Value::Object(map) => {
            for (child_key, child) in map {
                redact_value(child, secrets, Some(child_key));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Apply both profile-scoped and pattern-based secret redaction to display text.
pub(crate) fn redact_display_text(text: &str, secrets: &SecretScope) -> String {
    let redacted = Redactor::redact_text(text, Some(secrets));
    redact_url_userinfo(&redacted)
}

/// Determine whether a configuration key conventionally contains a secret.
pub(crate) fn is_sensitive_key(key: &str) -> bool {
    key.split('.').any(is_sensitive_segment)
}

/// Determine whether one dot-separated key segment conventionally contains a secret.
fn is_sensitive_segment(segment: &str) -> bool {
    let lowered = segment.to_ascii_lowercase();
    if names_credential(&lowered) {
        return true;
    }
    let snake = camel_case_to_snake(segment);
    snake != lowered && names_credential(&snake)
}

/// Whether a lowercased, separator-normalized candidate names a credential.
///
/// Versioned or indexed names count as well: trailing ASCII digits are stripped
/// before matching (`token2`, `apiKey1`), while token counters (`maxTokens2`) do not
/// name a credential with or without their digits.
fn names_credential(candidate: &str) -> bool {
    if is_sensitive_root(candidate) || is_unseparated_sensitive_form(candidate) {
        return true;
    }
    let trimmed = candidate.trim_end_matches(|ch: char| ch.is_ascii_digit());
    !trimmed.is_empty() && (is_sensitive_root(trimmed) || is_unseparated_sensitive_form(trimmed))
}

/// Whether a lowercased, separator-normalized segment names a credential.
fn is_sensitive_root(segment: &str) -> bool {
    matches!(
        segment,
        "api_key"
            | "token"
            | "secret"
            | "password"
            | "authorization"
            | "credential"
            | "credentials"
            | "private_key"
            | "passphrase"
            | "cookie"
            | "api-key"
    ) || segment.ends_with("_api_key")
        || segment.ends_with("_token")
        || segment.ends_with("_secret")
        || segment.ends_with("_password")
        || segment.ends_with("_private_key")
        || segment.ends_with("_passphrase")
        || segment.ends_with("_cookie")
        || segment.ends_with("-api-key")
        || segment.ends_with("-token")
        || segment.ends_with("-secret")
        || segment.ends_with("-password")
}

/// Whether a lowercased segment is a known credential name spelled without separators.
///
/// Matches the bare root (`apikey`) and any `_`- or `-`-prefixed form ending in it
/// (`my_apikey`, `oauth-accesstoken`), so separator-free spellings stay covered.
fn is_unseparated_sensitive_form(segment: &str) -> bool {
    const ROOTS: [&str; 22] = [
        "apikey",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "bearertoken",
        "clientsecret",
        "privatekey",
        "signingkey",
        "encryptionkey",
        "passphrase",
        "authheader",
        "xapikey",
        "secretkey",
        "dbpassword",
        "userpassword",
        "authtoken",
        "jwttoken",
        "oauthtoken",
        "csrftoken",
        "sessioncookie",
        "sessiontoken",
        "masterkey",
    ];
    ROOTS.iter().any(|&root| {
        segment == root
            || segment
                .strip_suffix(root)
                .is_some_and(|prefix| prefix.ends_with('_') || prefix.ends_with('-'))
    })
}

/// Split camelCase / PascalCase word boundaries into a normalized snake-case form.
///
/// An uppercase run only starts a new word at its last character when a lowercase
/// letter follows (`APIKey` -> `api_key`, `HTTPAuth` -> `http_auth`), so acronym-to-
/// TitleCase transitions gain the boundary the plain lower-to-upper rule misses.
fn camel_case_to_snake(segment: &str) -> String {
    let mut snake = String::with_capacity(segment.len() + 4);
    let mut chars = segment.chars().peekable();
    let mut previous: Option<char> = None;
    while let Some(ch) = chars.next() {
        let next_is_lower = chars.peek().is_some_and(char::is_ascii_lowercase);
        let word_start = ch.is_ascii_uppercase()
            && previous.is_some_and(|before| {
                before.is_lowercase()
                    || before.is_ascii_digit()
                    || (before.is_ascii_uppercase() && next_is_lower)
            });
        if word_start {
            snake.push('_');
        }
        snake.push(ch.to_ascii_lowercase());
        previous = Some(ch);
    }
    snake
}

/// Remove URL userinfo and sensitive query or fragment values without requiring a URL dependency.
pub(crate) fn redact_url_userinfo(text: &str) -> String {
    redact_url_userinfo_inner(text, true)
}

/// Redaction pass with a toggle for inspecting percent-encoded nested URLs.
///
/// The toggle is disabled while inspecting an already-decoded value, so decoding
/// never recurses and inspection depth stays bounded at exactly one level.
fn redact_url_userinfo_inner(text: &str, decode_nested: bool) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(offset) = text[cursor..].find("://") {
        let scheme_end = cursor + offset;
        let authority_start = scheme_end + 3;
        redacted.push_str(&text[cursor..authority_start]);

        let authority_end = text[authority_start..]
            .char_indices()
            .find_map(|(offset, ch)| {
                (is_url_component_terminator(ch)
                    || ch == '/'
                    || ch == '?'
                    || (ch == ':' && text[authority_start + offset..].starts_with("://")))
                .then_some(authority_start + offset)
            })
            .unwrap_or(text.len());

        let authority = &text[authority_start..authority_end];
        if let Some(at) = authority.rfind('@') {
            redacted.push_str("[REDACTED]");
            redacted.push_str(&authority[at..]);
        } else {
            redacted.push_str(authority);
        }
        cursor = authority_end;
    }
    redacted.push_str(&text[cursor..]);
    redact_sensitive_query(&redacted, decode_nested)
}

/// Whether a character ends a query or fragment body embedded in surrounding text.
fn is_url_component_terminator(ch: char) -> bool {
    ch == '#' || ch.is_whitespace() || matches!(ch, '"' | '\'' | ')' | ']' | '>' | '}')
}

/// Redact query and fragment values whose keys indicate credentials.
fn redact_sensitive_query(text: &str, decode_nested: bool) -> String {
    let mut redacted = String::with_capacity(text.len());
    let mut cursor = 0;
    while let Some(offset) = text[cursor..].find(['?', '#']) {
        let marker = cursor + offset;
        let body_start = marker + 1;
        redacted.push_str(&text[cursor..body_start]);

        let body_end = text[body_start..]
            .char_indices()
            .find_map(|(offset, ch)| is_url_component_terminator(ch).then_some(body_start + offset))
            .unwrap_or(text.len());

        let body = &text[body_start..body_end];
        let (pairs, tail) = split_trailing_punctuation(body);
        if pairs.contains('=') {
            redacted.push_str(&redact_query_pairs(pairs, decode_nested));
            redacted.push_str(tail);
        } else {
            redacted.push_str(body);
        }
        cursor = body_end;
    }
    redacted.push_str(&text[cursor..]);
    redacted
}

/// Split trailing prose punctuation (`,`, `.`, `:`, `!`) off the end of a query or fragment body.
fn split_trailing_punctuation(body: &str) -> (&str, &str) {
    let trimmed = body.trim_end_matches([',', '.', ':', '!']);
    (trimmed, &body[trimmed.len()..])
}

/// Redact `&`- and `;`-separated query or fragment pairs.
fn redact_query_pairs(pairs: &str, decode_nested: bool) -> String {
    pairs
        .split('&')
        .map(|group| redact_query_group(group, decode_nested))
        .collect::<Vec<_>>()
        .join("&")
}

/// Redact one `&`-separated group, splitting on `;` only where a pair follows.
///
/// A `;` inside a value (`?apiKey=abc;def`) must not leak the value's tail, so a `;`
/// counts as a separator only when the segment after it, up to the next `&` or `;`,
/// contains an `=` and therefore looks like a new `key=value` pair. Splitting is also
/// fail-closed: once a segment names a credential, `;` stops acting as a separator and
/// the entire remainder of the group is consumed into that segment's redaction, so a
/// sensitive value containing `;` (`?mode=strict;token=abc;def=RAW`) cannot leak a
/// tail that looks like another pair.
fn redact_query_group(group: &str, decode_nested: bool) -> String {
    let mut segments: Vec<&str> = Vec::new();
    let mut start = 0;
    let mut cursor = 0;
    while let Some(offset) = group[cursor..].find(';') {
        let separator = cursor + offset;
        let candidate = &group[separator + 1..];
        let candidate_end = candidate.find(['&', ';']).unwrap_or(candidate.len());
        if candidate[..candidate_end].contains('=') {
            segments.push(&group[start..separator]);
            start = separator + 1;
        }
        cursor = separator + 1;
    }
    segments.push(&group[start..]);

    let mut redacted = String::with_capacity(group.len());
    for (index, segment) in segments.iter().enumerate() {
        if index > 0 {
            redacted.push(';');
        }
        if let Some((key, _)) = segment.split_once('=')
            && query_key_is_sensitive(key)
        {
            redacted.push_str(key);
            redacted.push_str("=[REDACTED]");
            return redacted;
        }
        redacted.push_str(&redact_query_pair(segment, decode_nested));
    }
    redacted
}

/// Redact one `&`- or `;`-separated pair, including pairs nested after a `?` in the value.
///
/// When `decode_nested` is set, a value containing percent escapes is inspected once:
/// it is decoded (at most two passes) and redacted with nested decoding disabled, and
/// any change fails closed to a full redaction of the pair.
fn redact_query_pair(pair: &str, decode_nested: bool) -> String {
    let Some((key, value)) = pair.split_once('=') else {
        return pair.to_owned();
    };
    if query_key_is_sensitive(key) {
        return format!("{key}=[REDACTED]");
    }
    if decode_nested && value.contains('%') && percent_decoding_reveals_secret(value) {
        return format!("{key}=[REDACTED]");
    }
    let Some((head, rest)) = value.split_once('?') else {
        return pair.to_owned();
    };
    let nested = rest
        .split('?')
        .map(|segment| match segment.split_once('=') {
            Some((nested_key, _)) if query_key_is_sensitive(nested_key) => {
                format!("{nested_key}=[REDACTED]")
            }
            _ => segment.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("?");
    format!("{key}={head}?{nested}")
}

/// Whether percent-decoding a value reveals content the redactor would mask.
///
/// Decoding runs at most two passes (a second only when the first still contains a
/// `%` escape), and the decoded result is redacted with nested decoding disabled, so
/// inspection is strictly one level deep and linear in the value's length.
fn percent_decoding_reveals_secret(value: &str) -> bool {
    let decoded = percent_decode_key(value);
    let decoded = if decoded.contains('%') {
        percent_decode_key(&decoded)
    } else {
        decoded
    };
    redact_url_userinfo_inner(&decoded, false) != decoded
}

/// Whether a query pair key names a credential, in raw or percent-decoded form.
///
/// A value may embed a nested query (`next=https://y.io?token=RAW` leaves a key like
/// `foo?token`), so the final `?`-separated leaf is checked in addition to the whole
/// key. Form-encoded padding is normalized first: surrounding ASCII whitespace and
/// `+` (which form encoding uses for spaces) are trimmed from the raw and decoded
/// forms, and `+` is additionally tested decoded as a space, so padded keys
/// (`%20api_key`, `+api_key`) match.
fn query_key_is_sensitive(key: &str) -> bool {
    let leaf = key.rsplit('?').next().unwrap_or(key);
    [key, leaf].into_iter().any(|form| {
        padded_key_is_sensitive(form) || padded_key_is_sensitive(&percent_decode_key(form))
    })
}

/// Whether one raw key form names a credential once form-encoded padding is trimmed.
fn padded_key_is_sensitive(form: &str) -> bool {
    is_sensitive_key(trim_form_padding(form)) || is_sensitive_key(form.replace('+', " ").trim())
}

/// Trim form-encoded padding: surrounding ASCII whitespace or `+` (an encoded space).
fn trim_form_padding(key: &str) -> &str {
    key.trim_matches(|ch: char| ch.is_ascii_whitespace() || ch == '+')
}

/// Decode valid `%HH` escapes in a query key so percent-encoded names still match.
///
/// Invalid or truncated escapes stay verbatim, and the decoded bytes are converted
/// lossily to UTF-8.
fn percent_decode_key(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if let Some(byte) = percent_escape(bytes, index) {
            decoded.push(byte);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Decode the `%HH` escape starting at `index`, when it is a valid hexadecimal escape.
fn percent_escape(bytes: &[u8], index: usize) -> Option<u8> {
    if bytes.get(index) != Some(&b'%') {
        return None;
    }
    let high = hex_digit(*bytes.get(index + 1)?)?;
    let low = hex_digit(*bytes.get(index + 2)?)?;
    Some(high * 16 + low)
}

/// Hexadecimal value of one ASCII byte, when it is a valid hex digit.
fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{camel_case_to_snake, is_sensitive_key, percent_decode_key, redact_url_userinfo};

    #[test]
    fn redacts_all_urls_and_sensitive_queries() {
        let input = "ok https://ok.example and https://user:pass@db.example/p?api_key=RAW&keep=1#frag and http://:p2@x.io?token=T2";
        assert_eq!(
            redact_url_userinfo(input),
            "ok https://ok.example and https://[REDACTED]@db.example/p?api_key=[REDACTED]&keep=1#frag and http://[REDACTED]@x.io?token=[REDACTED]"
        );
    }

    #[test]
    fn preserves_query_delimiters() {
        assert_eq!(
            redact_url_userinfo("(\"https://u:p@h.io?secret=S\")"),
            "(\"https://[REDACTED]@h.io?secret=[REDACTED]\")"
        );
    }

    #[test]
    fn redacts_userinfo_behind_nested_scheme_separators() {
        assert_eq!(
            redact_url_userinfo("foo://bar://u:p@h"),
            "foo://bar://[REDACTED]@h"
        );
        assert_eq!(
            redact_url_userinfo("https://https://u:p@db.example"),
            "https://https://[REDACTED]@db.example"
        );
        assert_eq!(
            redact_url_userinfo("foo://://u:p@h"),
            "foo://://[REDACTED]@h"
        );
    }

    #[test]
    fn redacts_sensitive_pairs_nested_after_query_values() {
        assert_eq!(
            redact_url_userinfo("https://a.io?next=https://y.io?token=RAW&keep=1"),
            "https://a.io?next=https://y.io?token=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io?token=a?b"),
            "https://a.io?token=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io?foo?token=RAW"),
            "https://a.io?foo?token=[REDACTED]"
        );
    }

    #[test]
    fn detects_sensitive_dot_path_leaves() {
        assert!(is_sensitive_key("foo.token"));
        assert!(is_sensitive_key("tls.private_key"));
        assert!(is_sensitive_key("x.api-key"));
        assert!(!is_sensitive_key("foo.name"));
    }

    #[test]
    fn detects_sensitive_non_leaf_dot_segments() {
        assert!(is_sensitive_key("foo.credentials.raw"));
    }

    #[test]
    fn redacts_sensitive_pairs_after_commas_and_semicolons() {
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?fields=id,name&api_key=example_val_1"),
            "https://api.example/v1?fields=id,name&api_key=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?mode=strict;token=secret_semi_999"),
            "https://api.example/v1?mode=strict;token=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?mode=strict;token=secret_semi_999&keep=1"),
            "https://api.example/v1?mode=strict;token=[REDACTED]&keep=1"
        );
    }

    #[test]
    fn preserves_commas_and_semicolons_inside_benign_query_values() {
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?fields=id,name;limit=3&keep=1"),
            "https://api.example/v1?fields=id,name;limit=3&keep=1"
        );
    }

    #[test]
    fn redacts_sensitive_oauth_fragment_pairs() {
        assert_eq!(
            redact_url_userinfo("https://app.example/cb#access_token=oauth_tok_123&state=xyz"),
            "https://app.example/cb#access_token=[REDACTED]&state=xyz"
        );
        assert_eq!(
            redact_url_userinfo("https://app.example/cb#refresh_token=oauth_r_9;state=xyz"),
            "https://app.example/cb#refresh_token=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo(
                "https://app.example/cb?code=abc&state=xyz#access_token=tok_1&scope=read"
            ),
            "https://app.example/cb?code=abc&state=xyz#access_token=[REDACTED]&scope=read"
        );
        assert_eq!(
            redact_url_userinfo("see #access_token=t_9 now"),
            "see #access_token=[REDACTED] now"
        );
    }

    #[test]
    fn leaves_fragments_without_pairs_verbatim() {
        assert_eq!(
            redact_url_userinfo("https://app.example/cb#anchor"),
            "https://app.example/cb#anchor"
        );
        assert_eq!(
            redact_url_userinfo("see #frag and what? why"),
            "see #frag and what? why"
        );
    }

    #[test]
    fn redacts_userinfo_with_commas_or_semicolons_in_passwords() {
        assert_eq!(
            redact_url_userinfo("https://admin:p,ass@example.com/v1"),
            "https://[REDACTED]@example.com/v1"
        );
        assert_eq!(
            redact_url_userinfo("https://admin:p;ass@example.com/v1"),
            "https://[REDACTED]@example.com/v1"
        );
        assert_eq!(
            redact_url_userinfo("https://admin:p,ass@example.com/v1?token=t_1"),
            "https://[REDACTED]@example.com/v1?token=[REDACTED]"
        );
    }

    #[test]
    fn preserves_trailing_punctuation_after_redacted_values() {
        assert_eq!(
            redact_url_userinfo("see https://h.example?token=abc, then rest"),
            "see https://h.example?token=[REDACTED], then rest"
        );
        assert_eq!(
            redact_url_userinfo("see https://h.example?token=abc."),
            "see https://h.example?token=[REDACTED]."
        );
        assert_eq!(
            redact_url_userinfo("see https://h.example/cb#access_token=abc."),
            "see https://h.example/cb#access_token=[REDACTED]."
        );
    }

    #[test]
    fn redacts_camel_case_query_keys() {
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?apiKey=camel_secret_1&lang=en"),
            "https://api.example/v1?apiKey=[REDACTED]&lang=en"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?clientSecret=cs_99;user=bob"),
            "https://api.example/v1?clientSecret=[REDACTED]"
        );
    }

    #[test]
    fn detects_sensitive_camel_case_keys() {
        assert!(is_sensitive_key("apiKey"));
        assert!(is_sensitive_key("accessToken"));
        assert!(is_sensitive_key("clientSecret"));
        assert!(is_sensitive_key("bearerToken"));
        assert!(is_sensitive_key("privateKey"));
        assert!(is_sensitive_key("nested.refreshToken"));
        assert!(is_sensitive_key("xApiKey"));
        assert!(is_sensitive_key("authPassword"));
        assert!(is_sensitive_key("sessionCookie"));
        assert!(is_sensitive_key("myApiKey"));
        assert!(!is_sensitive_key("max_tokens"));
        assert!(!is_sensitive_key("prompt_tokens"));
        assert!(!is_sensitive_key("output_tokens"));
        assert!(!is_sensitive_key("completion_tokens"));
        assert!(!is_sensitive_key("token_budget"));
        assert!(!is_sensitive_key("token_limit"));
        assert!(!is_sensitive_key("token_count"));
        assert!(!is_sensitive_key("tokens"));
        assert!(!is_sensitive_key("maxTokens"));
        assert!(!is_sensitive_key("tokenBudget"));
        assert!(!is_sensitive_key("model"));
        assert!(!is_sensitive_key("provider"));
    }

    #[test]
    fn detects_sensitive_unseparated_key_forms() {
        assert!(is_sensitive_key("apikey"));
        assert!(is_sensitive_key("xapikey"));
        assert!(is_sensitive_key("APIKey"));
        assert!(is_sensitive_key("authheader"));
        assert!(is_sensitive_key("signingkey"));
        assert!(!is_sensitive_key("tokenlist"));
    }

    #[test]
    fn redacts_semicolons_inside_sensitive_values() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?apiKey=abc;def"),
            "https://h.example/?apiKey=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?mode=strict;token=abc;def&ok=1"),
            "https://h.example/?mode=strict;token=[REDACTED]&ok=1"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?token=abc;."),
            "https://h.example/?token=[REDACTED]."
        );
    }

    #[test]
    fn redacts_percent_encoded_sensitive_query_keys() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?api%4Bey=SUPER-SECRET-123"),
            "https://h.example/?api%4Bey=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?api%5Fkey=SUPER-SECRET-123"),
            "https://h.example/?api%5Fkey=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io?next=https://y.io?api%4Bey=RAW"),
            "https://a.io?next=[REDACTED]"
        );
    }

    #[test]
    fn decodes_percent_escapes_only_when_valid() {
        assert_eq!(percent_decode_key("api%4Bey"), "apiKey");
        assert_eq!(percent_decode_key("api%5Fkey"), "api_key");
        assert_eq!(percent_decode_key("a%41%42c"), "aABc");
        assert_eq!(percent_decode_key("api%zz"), "api%zz");
        assert_eq!(percent_decode_key("100%"), "100%");
        assert_eq!(percent_decode_key("trailing%4"), "trailing%4");
    }

    #[test]
    fn splits_acronym_boundaries_into_snake_case() {
        assert_eq!(camel_case_to_snake("APIKey"), "api_key");
        assert_eq!(camel_case_to_snake("HTTPAuth"), "http_auth");
        assert_eq!(camel_case_to_snake("myAPIKey"), "my_api_key");
        assert_eq!(camel_case_to_snake("providerAPIKey"), "provider_api_key");
        assert_eq!(camel_case_to_snake("maxTokens"), "max_tokens");
        assert_eq!(camel_case_to_snake("plain"), "plain");
    }

    #[test]
    fn detects_prefixed_acronym_and_unseparated_key_forms() {
        assert!(is_sensitive_key("myAPIKey"));
        assert!(is_sensitive_key("providerAPIKey"));
        assert!(is_sensitive_key("oauthAccessToken"));
        assert!(is_sensitive_key("customBearerToken"));
        assert!(is_sensitive_key("my_apikey"));
        assert!(is_sensitive_key("my-apikey"));
        assert!(!is_sensitive_key("maxTokens"));
        assert!(!is_sensitive_key("promptTokens"));
        assert!(!is_sensitive_key("tokenBudget"));
        assert!(!is_sensitive_key("max_tokens"));
        assert!(!is_sensitive_key("prompt_tokens"));
        assert!(!is_sensitive_key("my_api_keys"));
    }

    #[test]
    fn redacts_prefixed_acronym_query_keys() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?myAPIKey=secret_1"),
            "https://h.example/?myAPIKey=[REDACTED]"
        );
    }

    #[test]
    fn redacts_sensitive_pairs_in_spa_hash_routers() {
        assert_eq!(
            redact_url_userinfo("https://app.io/#/callback?token=RAW&keep=1"),
            "https://app.io/#/callback?token=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://app.io/path??api_key=RAW"),
            "https://app.io/path??api_key=[REDACTED]"
        );
    }

    #[test]
    fn redacts_sensitive_keys_with_trailing_version_digits() {
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?apiKey1=RAW&lang=en"),
            "https://api.example/v1?apiKey1=[REDACTED]&lang=en"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?token2=RAW&keep=1"),
            "https://api.example/v1?token2=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?maxTokens2=100&keep=1"),
            "https://api.example/v1?maxTokens2=100&keep=1"
        );
        assert!(!is_sensitive_key("maxTokens2"));
        assert!(!is_sensitive_key("maxTokens"));
        assert!(!is_sensitive_key("promptTokens"));
        assert!(!is_sensitive_key("tokenBudget"));
        assert!(!is_sensitive_key("max_tokens"));
        assert!(!is_sensitive_key("prompt_tokens"));
    }

    #[test]
    fn redacts_newly_added_unseparated_sensitive_forms() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?dbpassword=RAW&keep=1"),
            "https://h.example/?dbpassword=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?jwttoken=RAW"),
            "https://h.example/?jwttoken=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?csrftoken=RAW"),
            "https://h.example/?csrftoken=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?sessioncookie=RAW"),
            "https://h.example/?sessioncookie=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?secretkey=RAW"),
            "https://h.example/?secretkey=[REDACTED]"
        );
    }

    #[test]
    fn redacts_whitespace_padded_query_keys() {
        assert_eq!(
            redact_url_userinfo("https://a.io/?%20api_key=RAW&keep=1"),
            "https://a.io/?%20api_key=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io/?%20api_key=RAW"),
            "https://a.io/?%20api_key=[REDACTED]"
        );
    }

    #[test]
    fn redacts_sensitive_values_fail_closed_across_semicolons() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?apiKey=abc;def=RAW"),
            "https://h.example/?apiKey=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?mode=strict;token=abc;def=RAW&ok=1"),
            "https://h.example/?mode=strict;token=[REDACTED]&ok=1"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?mode=strict;token=secret_semi_999&keep=1"),
            "https://api.example/v1?mode=strict;token=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?fields=id,name;limit=3&keep=1"),
            "https://api.example/v1?fields=id,name;limit=3&keep=1"
        );
    }

    #[test]
    fn redacts_percent_encoded_nested_urls() {
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%3A%2F%2Fy.io%3FmyAPIKey=RAWSECRET"),
            "https://a.io/?next=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%3A%2F%2Fy.io%3FmyAPIKey%3DRAWSECRET"),
            "https://a.io/?next=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%3A%2F%2Fu%3Ap%40y.io"),
            "https://a.io/?next=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%3A%2F%2Fy.io%3Fpage%3D1"),
            "https://a.io/?next=https%3A%2F%2Fy.io%3Fpage%3D1"
        );
    }

    #[test]
    fn redacts_double_percent_encoded_nested_urls() {
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%253A%2F%2Fy.io%253Ftoken%253DRAW"),
            "https://a.io/?next=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://a.io/?next=https%253A%2F%2Fy.io%253Fpage%253D1"),
            "https://a.io/?next=https%253A%2F%2Fy.io%253Fpage%253D1"
        );
    }

    #[test]
    fn redacts_form_padded_query_keys() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?+myAPIKey=RAWSECRET"),
            "https://h.example/?+myAPIKey=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?++api_key=RAWSECRET&keep=1"),
            "https://h.example/?++api_key=[REDACTED]&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?%2Btoken=RAWSECRET"),
            "https://h.example/?%2Btoken=[REDACTED]"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?maxTokens=100&keep=1"),
            "https://api.example/v1?maxTokens=100&keep=1"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?promptTokens=10"),
            "https://api.example/v1?promptTokens=10"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?tokenBudget=5"),
            "https://api.example/v1?tokenBudget=5"
        );
        assert_eq!(
            redact_url_userinfo("https://api.example/v1?maxTokens2=100"),
            "https://api.example/v1?maxTokens2=100"
        );
    }

    #[test]
    fn preserves_exclamation_after_redacted_values() {
        assert_eq!(
            redact_url_userinfo("https://h.example/?token=RAW!"),
            "https://h.example/?token=[REDACTED]!"
        );
        assert_eq!(
            redact_url_userinfo("see https://h.example/cb#access_token=abc!"),
            "see https://h.example/cb#access_token=[REDACTED]!"
        );
        assert_eq!(
            redact_url_userinfo("https://h.example/?q=hello!"),
            "https://h.example/?q=hello!"
        );
    }
}
