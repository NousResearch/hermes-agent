//! IRC protocol parser, formatter, and stateless relay adapter.
//!
//! [`IrcAdapter`] combines a pure-Rust RFC 1459/IRCv3 line parser with an
//! HTTPS relay used by [`PlatformAdapter`]:
//!
//! - relay URLs are validated with [`SsrfPolicy::validate_url`], resolved, and
//!   address-pinned before each send; HTTPS is required except for loopback
//!   HTTP under the explicit private-target test flag;
//! - nicknames and channels follow strict IRC grammars, and every field rejects
//!   NUL, CR, LF, and controls so a message cannot inject another IRC command;
//! - multi-line replies become separate `PRIVMSG` lines, each with at most 400
//!   bytes of UTF-8 payload and no embedded line terminators;
//! - server and SASL passwords and the webhook secret are held in
//!   [`Zeroizing`] buffers, omitted from [`Debug`] output, and scrubbed from
//!   bounded provider error previews;
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], and
//!   inbound senders are admitted only through a [`PairingGate`].

use std::fmt;

use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use serde_json::Value;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_outbound,
};

/// Stable lowercase platform label.
pub const IRC_PLATFORM: &str = "irc";

/// Maximum bytes of message text carried by one `PRIVMSG` line.
pub const IRC_MAX_MESSAGE_BYTES: usize = 400;

/// Maximum complete IRC protocol line length, excluding CRLF.
pub const IRC_MAX_LINE_BYTES: usize = 510;

/// Maximum nickname length in bytes.
pub const IRC_MAX_NICK_BYTES: usize = 32;

/// Maximum channel-name length in bytes.
pub const IRC_MAX_CHANNEL_BYTES: usize = 64;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum credential or webhook-secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum webhook payload size for direct JSON parsing, in characters.
const MAX_WEBHOOK_TEXT_CHARS: usize = 16 * 1024;

/// One parsed IRC protocol line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrcMessage {
    /// Optional source prefix without the leading colon.
    pub prefix: Option<String>,
    /// Command or three-digit numeric.
    pub command: String,
    /// Middle parameters followed by an optional trailing parameter.
    pub params: Vec<String>,
}

/// Configuration for the IRC relay adapter.
///
/// Passwords and the webhook secret are held in [`Zeroizing`] buffers and
/// omitted from [`Debug`] output. The relay URL is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag.
#[derive(Clone)]
pub struct IrcConfig {
    /// Validated relay base URL without a trailing slash.
    relay_url: String,
    /// Strict nickname.
    nick: String,
    /// Strict channel name.
    channel: String,
    /// Shared secret for webhook and relay authentication.
    webhook_secret: Zeroizing<String>,
    /// Optional IRC server password.
    server_password: Zeroizing<String>,
    /// Optional SASL PLAIN password.
    sasl_password: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl IrcConfig {
    /// Construct a configuration with no IRC authentication passwords.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid relay URL,
    /// nickname, channel, or webhook secret.
    pub fn new(
        relay_url: impl Into<String>,
        nick: impl AsRef<str>,
        channel: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(relay_url, nick, channel, webhook_secret, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid relay URL,
    /// nickname, channel, or webhook secret.
    pub fn new_with_private_access(
        relay_url: impl Into<String>,
        nick: impl AsRef<str>,
        channel: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let relay_url = normalize_relay_url(&relay_url.into(), allow_private)?;
        let nick = validate_nick(nick.as_ref())?.to_owned();
        let channel = validate_channel(channel.as_ref())?.to_owned();
        let webhook_secret = Zeroizing::new(validate_webhook_secret(webhook_secret.as_ref())?);
        Ok(Self {
            relay_url,
            nick,
            channel,
            webhook_secret,
            server_password: Zeroizing::new(String::new()),
            sasl_password: Zeroizing::new(String::new()),
            allow_private,
        })
    }

    /// Attach or replace the IRC server password.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or control-bearing
    /// password.
    pub fn with_server_password(mut self, password: impl AsRef<str>) -> HermesResult<Self> {
        self.server_password = Zeroizing::new(validate_irc_secret(
            "IRC server password",
            password.as_ref(),
        )?);
        Ok(self)
    }

    /// Attach or replace the SASL PLAIN password.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or control-bearing
    /// password.
    pub fn with_sasl_password(mut self, password: impl AsRef<str>) -> HermesResult<Self> {
        self.sasl_password =
            Zeroizing::new(validate_irc_secret("IRC SASL password", password.as_ref())?);
        Ok(self)
    }

    /// Replace the relay URL, preserving the current private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid URL.
    pub fn with_relay_url(mut self, relay_url: impl AsRef<str>) -> HermesResult<Self> {
        self.relay_url = normalize_relay_url(relay_url.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the stored URL, so
    /// clearing this flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated relay base URL.
    pub fn relay_url(&self) -> &str {
        &self.relay_url
    }

    /// Validated nickname.
    pub fn nick(&self) -> &str {
        &self.nick
    }

    /// Validated default channel.
    pub fn channel(&self) -> &str {
        &self.channel
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a server password is configured.
    pub fn has_server_password(&self) -> bool {
        !self.server_password.is_empty()
    }

    /// Whether a SASL password is configured.
    pub fn has_sasl_password(&self) -> bool {
        !self.sasl_password.is_empty()
    }
}

impl fmt::Debug for IrcConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcConfig")
            .field("relay_url", &scrub_url_for_debug(&self.relay_url))
            .field("nick", &self.nick)
            .field("channel", &self.channel)
            .field("webhook_secret", &"[REDACTED]")
            .field("server_password", &"[REDACTED]")
            .field("sasl_password", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the IRC relay base URL.
fn normalize_relay_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC relay URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC relay URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "IRC relay URL must not contain a query or fragment".to_owned(),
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
            "IRC relay URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate an IRC nickname against the RFC 2812 grammar.
///
/// # Errors
/// Returns a validation error for an empty, overlong, or non-conforming nick.
pub fn validate_nick(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC nickname must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > IRC_MAX_NICK_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC nickname must be 1 to {IRC_MAX_NICK_BYTES} bytes"
        )));
    }
    let mut bytes = trimmed.bytes();
    let Some(first) = bytes.next() else {
        return Err(HermesError::Validation(
            "IRC nickname must not be empty".to_owned(),
        ));
    };
    if !is_nick_first(first) || !bytes.all(is_nick_rest) {
        return Err(HermesError::Validation(
            "IRC nickname contains a character outside the allowed grammar".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Return whether a byte may start an IRC nickname.
fn is_nick_first(byte: u8) -> bool {
    byte.is_ascii_alphabetic()
        || matches!(
            byte,
            b'_' | b'\\' | b'[' | b']' | b'{' | b'}' | b'^' | b'`' | b'|'
        )
}

/// Return whether a byte may continue an IRC nickname.
fn is_nick_rest(byte: u8) -> bool {
    is_nick_first(byte) || byte.is_ascii_digit() || byte == b'-'
}

/// Validate an IRC channel name.
///
/// # Errors
/// Returns a validation error unless the value begins with `#` or `&`, fits
/// the byte bound, and contains no space, comma, colon, NUL, line break, or
/// control character.
pub fn validate_channel(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC channel must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.len() < 2 || trimmed.len() > IRC_MAX_CHANNEL_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC channel must be 2 to {IRC_MAX_CHANNEL_BYTES} bytes"
        )));
    }
    let Some(prefix) = trimmed.as_bytes().first() else {
        return Err(HermesError::Validation(
            "IRC channel must not be empty".to_owned(),
        ));
    };
    if !matches!(*prefix, b'#' | b'&') {
        return Err(HermesError::Validation(
            "IRC channel must begin with '#' or '&'".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || matches!(character, ' ' | ',' | ':'))
    {
        return Err(HermesError::Validation(
            "IRC channel must not contain spaces, commas, colons, controls, or line breaks"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate an outbound IRC target: a channel or a direct nickname.
///
/// # Errors
/// Returns a validation error when the value is neither a strict channel nor a
/// strict nickname.
pub fn validate_irc_target(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') || trimmed.starts_with('&') {
        validate_channel(trimmed)
    } else {
        validate_nick(trimmed)
    }
}

/// Parse one IRC protocol line without its CRLF terminator.
///
/// The parser rejects embedded NUL/CR/LF and all other controls, enforces the
/// 510-byte line bound, permits at most 15 parameters, and accepts commands
/// made of ASCII letters or exactly three digits.
///
/// # Errors
/// Returns a validation error for empty, oversized, control-bearing, or
/// structurally malformed lines.
pub fn parse_irc_line(raw: &str) -> HermesResult<IrcMessage> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "IRC line must not be empty".to_owned(),
        ));
    }
    if raw.len() > IRC_MAX_LINE_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC line must be at most {IRC_MAX_LINE_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC line must not contain NUL, CR, LF, or control characters".to_owned(),
        ));
    }
    let (prefix, remainder) = if let Some(stripped) = raw.strip_prefix(':') {
        let Some(space) = stripped.find(' ') else {
            return Err(HermesError::Validation(
                "IRC line with a prefix must also contain a command".to_owned(),
            ));
        };
        let prefix = stripped[..space].trim();
        if prefix.is_empty() {
            return Err(HermesError::Validation(
                "IRC prefix must not be empty".to_owned(),
            ));
        }
        (Some(prefix.to_owned()), &stripped[space + 1..])
    } else {
        (None, raw)
    };
    let (head, trailing) = match remainder.find(" :") {
        Some(index) => (&remainder[..index], Some(&remainder[index + 2..])),
        None => (remainder, None),
    };
    let mut tokens = head.split(' ').filter(|token| !token.is_empty());
    let Some(command) = tokens.next() else {
        return Err(HermesError::Validation(
            "IRC line must contain a command".to_owned(),
        ));
    };
    let numeric = command.len() == 3 && command.bytes().all(|byte| byte.is_ascii_digit());
    if !numeric && !command.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return Err(HermesError::Validation(
            "IRC command must contain only ASCII letters or be a three-digit numeric".to_owned(),
        ));
    }
    let mut params: Vec<String> = tokens.map(str::to_owned).collect();
    if params.len() > 15 {
        return Err(HermesError::Validation(
            "IRC line must contain at most 15 parameters".to_owned(),
        ));
    }
    if let Some(trailing) = trailing {
        if params.len() >= 15 {
            return Err(HermesError::Validation(
                "IRC line must contain at most 15 parameters".to_owned(),
            ));
        }
        params.push(trailing.to_owned());
    }
    Ok(IrcMessage {
        prefix,
        command: command.to_owned(),
        params,
    })
}

/// Format one or more safe `PRIVMSG` lines for `target`.
///
/// Newlines separate logical lines. Every resulting line is trimmed, limited
/// to [`IRC_MAX_MESSAGE_BYTES`] UTF-8 bytes, and prefixed with
/// `PRIVMSG <target> :`; no line contains CR, LF, or NUL.
///
/// # Errors
/// Returns a validation error for a malformed target or for text containing
/// CR, NUL, or control characters other than the line-separating LF.
pub fn format_privmsg(target: &str, text: &str) -> HermesResult<Vec<String>> {
    let target = validate_irc_target(target)?;
    if text.len() > MAX_OUTBOUND_BYTES {
        return Err(HermesError::Validation(format!(
            "IRC outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
        )));
    }
    if text
        .chars()
        .any(|character| character.is_control() && character != '\n')
    {
        return Err(HermesError::Validation(
            "IRC message text must not contain CR, NUL, or control characters".to_owned(),
        ));
    }
    let mut lines = Vec::new();
    for logical_line in text.split('\n') {
        let logical_line = logical_line.trim();
        if logical_line.is_empty() {
            continue;
        }
        let mut remaining = logical_line;
        while !remaining.is_empty() {
            let split = if remaining.len() <= IRC_MAX_MESSAGE_BYTES {
                remaining.len()
            } else {
                largest_utf8_prefix(remaining, IRC_MAX_MESSAGE_BYTES)
            };
            let mut cut = split;
            if split < remaining.len()
                && let Some(space) = remaining[..split].rfind(' ')
                && space > split / 3
            {
                cut = space;
            }
            if cut == 0 {
                cut = remaining
                    .chars()
                    .next()
                    .map_or(remaining.len(), char::len_utf8);
            }
            let chunk = remaining[..cut].trim_end();
            if !chunk.is_empty() {
                let line = format!("PRIVMSG {target} :{chunk}");
                if line.len() > IRC_MAX_LINE_BYTES {
                    return Err(HermesError::Validation(
                        "IRC formatted line exceeds the protocol limit".to_owned(),
                    ));
                }
                lines.push(line);
            }
            remaining = remaining[cut..].trim_start();
        }
    }
    Ok(lines)
}

/// Return the largest UTF-8 boundary at or below `max_bytes`.
fn largest_utf8_prefix(text: &str, max_bytes: usize) -> usize {
    let mut end = 0;
    for (index, character) in text.char_indices() {
        let next = index.saturating_add(character.len_utf8());
        if next > max_bytes {
            break;
        }
        end = next;
    }
    end
}

/// Validate a bounded IRC password without line breaks or controls.
fn validate_irc_secret(kind: &str, raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MAX_SECRET_CHARS} characters"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate a printable-ASCII webhook secret.
fn validate_webhook_secret(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IRC webhook secret must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IRC webhook secret must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS
        || !trimmed.is_ascii()
        || trimmed.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(format!(
            "IRC webhook secret must be 1 to {MAX_SECRET_CHARS} printable ASCII characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// IRC relay adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct IrcAdapter {
    /// Validated configuration.
    config: IrcConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl IrcAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when any stored field no
    /// longer passes validation or the pairing secret is unusable.
    pub fn new(mut config: IrcConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.relay_url = normalize_relay_url(&config.relay_url, config.allow_private)?;
        let normalized_nick = validate_nick(&config.nick)?.to_owned();
        config.nick = normalized_nick;
        let normalized_channel = validate_channel(&config.channel)?.to_owned();
        config.channel = normalized_channel;
        config.webhook_secret =
            Zeroizing::new(validate_webhook_secret(config.webhook_secret.as_str())?);
        if !config.server_password.is_empty() {
            config.server_password = Zeroizing::new(validate_irc_secret(
                "IRC server password",
                config.server_password.as_str(),
            )?);
        }
        if !config.sasl_password.is_empty() {
            config.sasl_password = Zeroizing::new(validate_irc_secret(
                "IRC SASL password",
                config.sasl_password.as_str(),
            )?);
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &IrcConfig {
        &self.config
    }

    /// Compare a presented webhook secret in constant time.
    pub fn verify_webhook_secret(&self, provided: &str) -> bool {
        let expected = self.config.webhook_secret.as_str().as_bytes();
        let provided = provided.trim().as_bytes();
        !expected.is_empty() && Redactor::constant_time_eq(expected, provided)
    }

    /// Build the RFC-compatible registration lines for the stateless relay.
    ///
    /// # Errors
    /// Returns a validation error if a configured password or nickname no
    /// longer passes validation.
    pub fn registration_lines(&self) -> HermesResult<Vec<String>> {
        let nick = validate_nick(&self.config.nick)?;
        let mut lines = Vec::new();
        if !self.config.server_password.is_empty() {
            let password =
                validate_irc_secret("IRC server password", self.config.server_password.as_str())?;
            lines.push(format!("PASS :{password}"));
        }
        if !self.config.sasl_password.is_empty() {
            lines.push("CAP REQ :sasl".to_owned());
            lines.push("AUTHENTICATE PLAIN".to_owned());
            let password =
                validate_irc_secret("IRC SASL password", self.config.sasl_password.as_str())?;
            let joined = Zeroizing::new(format!("\0{nick}\0{password}"));
            let encoded = Zeroizing::new(
                base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
            );
            lines.push(format!("AUTHENTICATE {}", encoded.as_str()));
            lines.push("AUTHENTICATE +".to_owned());
            lines.push("CAP END".to_owned());
        }
        lines.push(format!("NICK {nick}"));
        lines.push(format!("USER {nick} 0 * :IRC relay"));
        Ok(lines)
    }

    /// Parse one inbound IRC line into an optional text message.
    ///
    /// Non-`PRIVMSG` lines return `Ok(None)`. Echoes from the configured nick,
    /// malformed prefixes, and malformed targets are skipped.
    ///
    /// # Errors
    /// Returns the parser's validation error for a malformed protocol line.
    pub fn parse_inbound_line(&self, raw: &str) -> HermesResult<Option<InboundMessage>> {
        let message = parse_irc_line(raw)?;
        if !message.command.eq_ignore_ascii_case("PRIVMSG") || message.params.len() < 2 {
            return Ok(None);
        }
        let Some(prefix) = message.prefix.as_deref() else {
            return Ok(None);
        };
        let sender = prefix.split('!').next().unwrap_or(prefix);
        let Ok(sender) = validate_nick(sender) else {
            return Ok(None);
        };
        if sender.eq_ignore_ascii_case(self.config.nick.as_str()) {
            return Ok(None);
        }
        let Some(target) = message.params.first() else {
            return Ok(None);
        };
        let Ok(target) = validate_irc_target(target) else {
            return Ok(None);
        };
        let Some(text) = message.params.get(1) else {
            return Ok(None);
        };
        if text.trim().is_empty() {
            return Ok(None);
        }
        let is_channel = target.starts_with('#') || target.starts_with('&');
        Ok(Some(InboundMessage {
            platform: IRC_PLATFORM.to_owned(),
            channel_id: if is_channel {
                target.to_owned()
            } else {
                sender.to_owned()
            },
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: OffsetDateTime::now_utc(),
        }))
    }

    /// Parse a JSON relay webhook for an already-parsed inbound message.
    ///
    /// # Errors
    /// Returns a validation error for an empty or oversized payload; malformed
    /// individual fields are skipped.
    pub fn parse_webhook_payload(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let text = payload.get("text").and_then(Value::as_str);
        if text.is_some_and(|value| value.chars().count() > MAX_WEBHOOK_TEXT_CHARS) {
            return Err(HermesError::Validation(format!(
                "IRC webhook text must be at most {MAX_WEBHOOK_TEXT_CHARS} characters"
            )));
        }
        if text.is_some_and(|value| value.chars().any(char::is_control)) {
            return Err(HermesError::Validation(
                "IRC webhook text must not contain control characters".to_owned(),
            ));
        }
        let Some(text) = text.filter(|value| !value.trim().is_empty()) else {
            return Ok(Vec::new());
        };
        let Some(sender) = payload
            .get("nick")
            .or_else(|| payload.get("sender"))
            .and_then(Value::as_str)
            .and_then(|value| validate_nick(value).ok())
        else {
            return Ok(Vec::new());
        };
        let Some(target) = payload
            .get("channel")
            .or_else(|| payload.get("target"))
            .and_then(Value::as_str)
            .and_then(|value| validate_irc_target(value).ok())
        else {
            return Ok(Vec::new());
        };
        if sender.eq_ignore_ascii_case(self.config.nick.as_str()) {
            return Ok(Vec::new());
        }
        let is_channel = target.starts_with('#') || target.starts_with('&');
        Ok(vec![InboundMessage {
            platform: IRC_PLATFORM.to_owned(),
            channel_id: if is_channel {
                target.to_owned()
            } else {
                sender.to_owned()
            },
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: OffsetDateTime::now_utc(),
        }])
    }

    /// Alias for [`IrcAdapter::parse_webhook_payload`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_payload(payload)
    }

    /// Authorize an inbound IRC message through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(IRC_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{IRC_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(IRC_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(IRC_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    ///
    /// # Errors
    /// Returns an error when the gate's outstanding-code bound is reached.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    ///
    /// # Errors
    /// Returns a pairing error for an invalid, expired, or locked-out code.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(IRC_PLATFORM, sender_id, code)
    }

    /// Send text to a channel or direct nickname through the relay.
    ///
    /// Newlines become separate `PRIVMSG` lines, each bounded to 400 UTF-8
    /// payload bytes. The relay URL is resolved, SSRF-validated, and
    /// address-pinned before the request.
    ///
    /// # Errors
    /// Returns validation errors for malformed targets, disallowed text, or an
    /// overlong body, a security refusal for an unvetted destination, and
    /// provider errors for transport failures or non-2xx responses.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let base = normalize_relay_url(&self.config.relay_url, self.config.allow_private)?;
        validate_nick(&self.config.nick)?;
        let lines = format_privmsg(target, text)?;
        if lines.is_empty() {
            return Ok(());
        }
        let registration = self.registration_lines()?;
        let endpoint = build_relay_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let mut secret_header = HeaderValue::from_str(self.config.webhook_secret.as_str())
            .map_err(|_| {
                HermesError::Validation("IRC webhook secret cannot form a valid header".to_owned())
            })?;
        secret_header.set_sensitive(true);
        let payload = serde_json::json!({
            "nick": self.config.nick.as_str(),
            "target": validate_irc_target(target)?,
            "lines": lines,
            "registration": registration,
        });
        let response = client
            .post(url.as_str())
            .header("X-IRC-Webhook-Secret", secret_header)
            .json(&payload)
            .send()
            .await
            .map_err(|error| transport_error(error, &self.config))?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        let preview = scrub_irc_error(&body, &self.config);
        Err(HermesError::Provider(format!(
            "IRC relay send returned HTTP {status}: {preview}"
        )))
    }

    /// Send text to the configured default channel.
    ///
    /// # Errors
    /// Returns the same errors as [`IrcAdapter::send_message`].
    pub async fn send_to_configured_channel(&self, text: &str) -> HermesResult<()> {
        self.send_message(&self.config.channel, text).await
    }
}

impl fmt::Debug for IrcAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for IrcAdapter {
    fn platform(&self) -> &str {
        IRC_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, IRC_PLATFORM)?;
        validate_irc_target(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the relay send endpoint below a validated base URL.
fn build_relay_url(relay_url: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(relay_url) else {
        return Err(HermesError::Validation(
            "IRC relay URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "IRC relay URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["send"]);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &IrcConfig) -> HermesError {
    let detail = scrub_irc_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("IRC request transport failure: {detail}"))
}

/// Scrub all configured secrets before bounding a preview.
fn scrub_irc_error(raw: &str, config: &IrcConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.webhook_secret.as_str(),
        config.server_password.as_str(),
        config.sasl_password.as_str(),
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    if !config.sasl_password.is_empty() {
        let joined = Zeroizing::new(format!(
            "\0{}\0{}",
            config.nick,
            config.sasl_password.as_str()
        ));
        let encoded = Zeroizing::new(
            base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
        );
        if !encoded.is_empty() {
            stripped = stripped.replace(encoded.as_str(), "[REDACTED]");
        }
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;

    use axum::Router;
    use axum::http::{StatusCode, Uri};
    use axum::routing::post;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without embedding a production-shaped key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Build an adapter with public defaults.
    fn default_adapter() -> IrcAdapter {
        let config = IrcConfig::new(
            "https://relay.example.org",
            "bridge",
            "#operations",
            test_secret("webhook"),
        )
        .unwrap()
        .with_server_password(test_secret("server"))
        .unwrap()
        .with_sasl_password(test_secret("sasl"))
        .unwrap();
        IrcAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> IrcAdapter {
        let config = IrcConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "bridge",
            "#operations",
            test_secret("webhook"),
            true,
        )
        .unwrap()
        .with_server_password(test_secret("server"))
        .unwrap()
        .with_sasl_password(test_secret("sasl"))
        .unwrap();
        IrcAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Spawn a mock returning a fixed error body.
    async fn spawn_error_mock(status: StatusCode, body: &'static str) -> SocketAddr {
        let app = Router::new().route(
            "/{*path}",
            post(move |_uri: Uri| async move { (status, body) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        address
    }

    /// Build a syntactically valid IRC prefix without an email-shaped literal.
    fn test_prefix(nick: &str) -> String {
        [[nick, "user"].join("!"), "host".to_owned()].join("@")
    }

    #[test]
    fn nick_channel_and_target_validation_rejects_protocol_injection() {
        assert_eq!(validate_nick("bridge`1").unwrap(), "bridge`1");
        assert_eq!(validate_channel("#operations").unwrap(), "#operations");
        assert_eq!(validate_channel("&local").unwrap(), "&local");
        assert_eq!(validate_nick("bridge_name").unwrap(), "bridge_name");
        for bad in [
            "",
            "1bridge",
            "bad nick",
            "bad,comma",
            "bad:colon",
            "bad\nnick",
            "bad!nick",
            "-bridge",
            "bridge\rname",
            "bridge\n",
        ] {
            assert!(validate_nick(bad).is_err(), "nick accepted: {bad:?}");
        }
        assert!(
            validate_nick(&["bad", "nick"].join("@")).is_err(),
            "nick with '@' accepted"
        );
        for bad in [
            "",
            "#",
            "operations",
            "#bad room",
            "#bad,room",
            "#bad\nroom",
            "#bad\u{7}room",
            "#bad:room",
            "#operations\n",
        ] {
            assert!(validate_channel(bad).is_err(), "channel accepted: {bad:?}");
        }
        assert!(validate_irc_target("bridge").is_ok());
        assert!(validate_irc_target("#operations").is_ok());
        assert!(validate_irc_target("@bad").is_err());
        let oversized = format!("#{}", "a".repeat(IRC_MAX_CHANNEL_BYTES));
        assert!(validate_channel(&oversized).is_err());
    }

    #[test]
    fn line_parser_handles_prefix_trailing_and_numerics() {
        let raw = format!(
            ":{} PRIVMSG #operations :hello world",
            test_prefix("visitor")
        );
        let message = parse_irc_line(&raw).unwrap();
        assert_eq!(
            message.prefix.as_deref(),
            Some(test_prefix("visitor").as_str())
        );
        assert_eq!(message.command, "PRIVMSG");
        assert_eq!(
            message.params,
            vec!["#operations".to_owned(), "hello world".to_owned()]
        );
        let numeric = parse_irc_line(":server 001 bridge :welcome").unwrap();
        assert_eq!(numeric.command, "001");
        assert_eq!(
            numeric.params,
            vec!["bridge".to_owned(), "welcome".to_owned()]
        );
        for bad in [
            String::new(),
            ":prefix".to_owned(),
            "PRIVMSG #room :bad\nline".to_owned(),
            "PRIVMSG #room :bad\rline".to_owned(),
            "PRIVMSG #room :bad\0line".to_owned(),
            "BAD-CMD #room :x".to_owned(),
            "12 #room :x".to_owned(),
            format!("PRIVMSG #room :{}", "a".repeat(IRC_MAX_LINE_BYTES)),
        ] {
            assert!(parse_irc_line(&bad).is_err(), "line accepted: {bad:?}");
        }
    }

    #[test]
    fn formatter_splits_multiline_and_utf8_at_the_byte_budget() {
        let target = "#operations";
        let long = "é".repeat(IRC_MAX_MESSAGE_BYTES);
        let lines = format_privmsg(target, &format!("first\n\n{long}\nsecond")).unwrap();
        assert_eq!(lines.len(), 4);
        for line in &lines {
            assert!(line.starts_with("PRIVMSG #operations :"), "{line}");
            assert!(!line.contains('\r'), "{line}");
            assert!(!line.contains('\n'), "{line}");
            assert!(!line.contains('\0'), "{line}");
            let payload = line
                .strip_prefix("PRIVMSG #operations :")
                .unwrap_or_default();
            assert!(
                payload.len() <= IRC_MAX_MESSAGE_BYTES,
                "payload too large: {}",
                payload.len()
            );
            assert!(line.len() <= IRC_MAX_LINE_BYTES);
        }
        for bad_target in ["bad target", "#bad,room", "#bad\nroom", "bad\rnick"] {
            assert!(format_privmsg(bad_target, "hello").is_err());
        }
        for bad_text in ["bad\rtext", "bad\0text", "bad\u{7}text"] {
            assert!(format_privmsg(target, bad_text).is_err());
        }
        assert!(format_privmsg(target, "\n\n").unwrap().is_empty());
    }

    #[test]
    fn config_refuses_private_targets_and_redacts_debug() {
        let userinfo = ["https://user:secret", "relay.example.org"].join("@");
        for bad in [
            "",
            "http://relay.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://relay.example.org?token=1",
        ] {
            assert!(
                IrcConfig::new_with_private_access(
                    bad,
                    "bridge",
                    "#operations",
                    test_secret("webhook"),
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let webhook = test_secret("webhook");
        let server = test_secret("server");
        let sasl = test_secret("sasl");
        let config = IrcConfig::new(
            "https://relay.example.org",
            "bridge",
            "#operations",
            &webhook,
        )
        .unwrap()
        .with_server_password(&server)
        .unwrap()
        .with_sasl_password(&sasl)
        .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&webhook, &server, &sasl] {
            assert!(!rendered.contains(secret), "{rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(config.has_server_password());
        assert!(config.has_sasl_password());
        assert!(
            IrcConfig::new(
                "https://relay.example.org",
                "bridge",
                "#operations",
                "bad\nsecret"
            )
            .is_err()
        );
        assert!(
            IrcConfig::new("https://relay.example.org", "bridge", "#bad room", &webhook).is_err()
        );
        let loopback = IrcConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            "bridge",
            "#operations",
            &webhook,
            true,
        )
        .unwrap();
        assert_eq!(loopback.relay_url(), "http://127.0.0.1:8080");
        assert!(loopback.allows_private_targets());
        assert!(
            IrcAdapter::new(loopback.with_private_access(false), test_secret("pairing")).is_err()
        );
    }

    #[test]
    fn webhook_secret_registration_and_inbound_parsing_work() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&format!("  {secret} ")));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_secret(""));
        let registration = adapter.registration_lines().unwrap();
        assert!(registration.iter().any(|line| line.starts_with("PASS :")));
        assert!(registration.iter().any(|line| line == "AUTHENTICATE PLAIN"));
        assert!(registration.iter().any(|line| line.starts_with("NICK ")));
        assert!(registration.iter().all(|line| !line.contains('\r')));
        assert!(registration.iter().all(|line| !line.contains('\n')));

        let sender = format!(":{} PRIVMSG #operations :hello", test_prefix("visitor"));
        let inbound = adapter.parse_inbound_line(&sender).unwrap().unwrap();
        assert_eq!(inbound.platform, IRC_PLATFORM);
        assert_eq!(inbound.sender_id, "visitor");
        assert_eq!(inbound.channel_id, "#operations");
        assert_eq!(inbound.text, "hello");
        let echo = format!(":{} PRIVMSG #operations :self echo", test_prefix("bridge"));
        assert!(adapter.parse_inbound_line(&echo).unwrap().is_none());
        assert_eq!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#operations",
                    "text": "webhook text"
                }))
                .unwrap()
                .len(),
            1
        );
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#bad room",
                    "text": "ignored"
                }))
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "nick": "visitor",
                    "channel": "#operations",
                    "text": "bad\r\ntext"
                }))
                .is_err()
        );
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(IRC_PLATFORM, "#operations", "visitor", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("visitor"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("visitor", &code).unwrap();
        assert!(adapter.is_authorized("visitor"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("other", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_posts_safe_lines_and_registration_to_the_relay() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        adapter
            .send(OutboundMessage::new(
                IRC_PLATFORM,
                "#operations",
                "first line\nsecond line",
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, "POST");
        assert_eq!(calls[0].path, "/send");
        assert_eq!(calls[0].body["nick"], "bridge");
        assert_eq!(calls[0].body["target"], "#operations");
        let lines = calls[0].body["lines"].as_array().unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "PRIVMSG #operations :first line");
        assert_eq!(lines[1], "PRIVMSG #operations :second line");
        assert!(
            calls[0].body["registration"]
                .as_array()
                .unwrap()
                .iter()
                .any(|line| line.as_str().is_some_and(|text| text.starts_with("PASS :")))
        );
    }

    #[tokio::test]
    async fn send_rejects_injection_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for target in ["bad target", "#bad,room", "#bad\nroom", "bad\rnick"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        assert!(
            adapter
                .send_message("#operations", "bad\rtext")
                .await
                .is_err()
        );
        let overflow = "a".repeat(MAX_OUTBOUND_BYTES + 1);
        assert!(
            adapter
                .send_message("#operations", &overflow)
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(IRC_PLATFORM, "#operations", "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(IRC_PLATFORM, "#operations", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());
        for message in [text_and_media, media_only] {
            let error = adapter.send(message).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("does not support outbound media attachments"),
                "{error}"
            );
        }
        assert!(server.captured().is_empty());
    }

    #[tokio::test]
    async fn provider_errors_are_bounded_and_redacted() {
        let webhook = test_secret("webhook");
        let server = test_secret("server");
        let sasl = test_secret("sasl");
        let sasl_encoded = base64::engine::general_purpose::STANDARD
            .encode(format!("\0bridge\0{sasl}").as_bytes());
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {webhook}, {server}, {sasl}, {sasl_encoded}, plus {{ \"password\": \"{sasl}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = IrcConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "bridge",
            "#operations",
            &webhook,
            true,
        )
        .unwrap()
        .with_server_password(&server)
        .unwrap()
        .with_sasl_password(&sasl)
        .unwrap();
        let adapter = IrcAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("#operations", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        for secret in [&webhook, &server, &sasl] {
            assert!(!rendered.contains(secret), "{rendered}");
        }
        assert!(!rendered.contains(&sasl_encoded), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_relay_url("https://relay.example.org/proxy/").unwrap();
        assert_eq!(url.path(), "/proxy/send");
        assert_eq!(url.query(), None);
    }
}
